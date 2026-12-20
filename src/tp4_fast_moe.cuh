#pragma once
// Included inside kernels_mxfp4_moe.cu after the shared routed layout helpers.
// TP4 MXFP4 W13 + persistent, strictly expert-ordered W2 for GB10.
namespace tp4_moe {
constexpr int Hidden = HIDDEN_DIM, Intermediate = 576, TopK = 6;
using Tile = TileDesc;
namespace detail {
using byte = uint8_t;
using u32 = uint32_t;
using u64 = unsigned long long;
struct Acc {
    float d[4];
};

__device__ __forceinline__ u64 keep() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ u64 stream() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 0.125;" : "=l"(p));
    return p;
}
__device__ __forceinline__ u64 reuse() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 0.125;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void copy_async(u32 dst, const void* src, u64 policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src),
                 "l"(policy)
                 : "memory");
}

__device__ __forceinline__ uint4 load_a(u32 addr) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                 : "r"(addr)
                 : "memory");
    return a;
}
// Use the original E4M3 MMA after lossless nibble expansion for both
// stages. Native E2M1 MMA can change low FP32 bits before the shared add.
__device__ __forceinline__ void mma(Acc& acc, uint4 a, u32 b0, u32 b1, u32 sa, u32 sb, int kb) {
    float* d = acc.d;
    w2_mma_scales(d[0],d[1],d[2],d[3],a.x,a.y,a.z,a.w,b0,b1,sa,sb,kb);
}
__device__ __forceinline__ uint16_t pack2(float x, float y) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(y), "f"(x));
    return r;
}

// Each lane owns two columns at each of four offsets in the same block.
// The four lanes of a quad have a common row. The final BF16 rounding
// before MX quantization matches the prefill kernel.
__device__ __forceinline__ void swiglu(Acc (&g)[8], int half, float weight, byte* dst, byte* scale,
                                       int quad_lane) {
    float y[4][2], maxv = 1.e-4f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float gate = fminf(gate_bf16(g[j].d[half * 2 + c]), SWIGLU_LIMIT);
            float up = fmaxf(-SWIGLU_LIMIT, fminf(SWIGLU_LIMIT, gate_bf16(g[4 + j].d[half * 2 + c])));
            y[j][c] = gate_bf16((gate / (1.f + expf(-gate))) * up * weight);
            maxv = fmaxf(maxv, fabsf(y[j][c]));
        }
    }
    const unsigned mask = 0xfu << ((threadIdx.x & 31) & ~3);
#pragma unroll
    for (int offset = 2; offset; offset >>= 1) maxv = fmaxf(maxv, __shfl_xor_sync(mask, maxv, offset, 4));
    u32 sc = (__float_as_uint(maxv * (1.f / 448.f)) + 0x7fffffu) >> 23;
    float inv = __uint_as_float((254u - sc) << 23);
#pragma unroll
    for (int j = 0; j < 4; j++)
        reinterpret_cast<uint16_t*>(dst)[j * 4 + quad_lane] = pack2(y[j][0] * inv, y[j][1] * inv);
    if (!quad_lane) *scale = byte(sc);
}

template <int Rows> constexpr int stage_size = Rows * 128 + 192 * 64 + (Rows + 192) * 16;
template <int Rows, bool Packed, bool Scale3>
__global__ __launch_bounds__(Rows * 3, Rows == 64 ? 2 : 1) void w13(
    const byte* __restrict__ x, const byte* __restrict__ xs, const Tile* __restrict__ tiles,
    const int* tile_count, const int* __restrict__ token, const float* __restrict__ weight, const byte* __restrict__ w1,
    const byte* __restrict__ s1, const byte* __restrict__ w3, const byte* __restrict__ s3,
    byte* __restrict__ y, byte* __restrict__ ys) {
    static_assert(Rows == 64 && (!Scale3 || Packed));
    constexpr int MT = 2, Threads = Rows * 3, Step = stage_size<Rows>, B = Rows * 128, S = B + 192 * 64;
    constexpr int Copies = (Rows * 8 + Threads - 1) / Threads;
    constexpr int Weights = 384 / Threads, Scales = (Rows + 192 + Threads - 1) / Threads;
    extern __shared__ __align__(16) unsigned char mem[];
    const u32 base = u32(__cvta_generic_to_shared(mem));
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, q = lane & 3, group = lane >> 2;
    // Each warp covers 32 pairs and 32 columns of both projections.
    const int m = (warp % (Rows / 32)) * 32, n = (warp / (Rows / 32)) * 32;
    // Group neighboring row tiles. In the 64-row kernel, also split
    // each group at expert boundaries to maximize shared weight reads.
    // Issue the same column across those tiles while W1 and W3 are hot.
    constexpr int Group = 8;
    const int row_tile = blockIdx.x / 6;
    const int total = *tile_count;
    if (row_tile >= total) return;
    const int base_tile = (row_tile / Group) * Group;
    const int end_tile = min(base_tile + Group, total);
    int first_tile = base_tile, stop = end_tile;
    {
        int e = tiles[row_tile].e;
#pragma unroll
        for (int i = 0; i < Group; ++i) {
            int j = base_tile + i;
            if (j < end_tile) {
                int other = tiles[j].e;
                if (other != e && j < row_tile) first_tile = j + 1;
                if (other != e && j > row_tile) stop = min(stop, j);
            }
        }
    }
    const int local = blockIdx.x - first_tile * 6;
    const int span = stop - first_tile;
    const Tile tile = tiles[first_tile + local % span];
    const int first = tile.pair_start, cnt = tile.count, col = (local / span) * 96;
    // CUDA 13.0 ptxas can generate an invalid uniform address/descriptor
    // pair for a hinted LDGSTS. Identity shuffles keep the shared address
    // in a general register. All 32 lanes participate in each B copy.
    u32 bdst[Weights];
    int bsrc[Weights];
#pragma unroll
    for (int i = 0; i < Weights; ++i) {
        int j = t + i * Threads;
        int row = col + (j >> 2);
        bdst[i] = __shfl_sync(0xffffffff, base + B + ((j ^ ((j >> 3) & 3)) * 16), lane);
        bsrc[i] = tile.e * Intermediate * (Hidden / 2) +
                  routed_offset<Packed,Intermediate,128,2560>(row,0) + (j & 3) * 16;
    }
    const byte* scale[Scales];
#pragma unroll
    for (int i = 0; i < Scales; ++i) {
        int j = t + i * Threads;
        if (Packed && j >= Rows) continue;
        const int sr = max(0,min(j - Rows, 191));
        const int scidx = (tile.e * Intermediate + col + (sr < 96 ? sr : sr - 96)) * 160;
        scale[i] = j < Rows ? xs + token[first + min(j, cnt - 1)] * 160 : ((sr < 96 ? s1 : s3) + scidx);
    }
    // Packed W13 K256 blocks span exactly two K128 stages.
    const int scrow = col + t % 96;
    const byte* scbase = (t < 96 ? s1 : s3) + tile.e * Intermediate * (Scale3 ? 160 : 80);
    int aoff[Copies];
#pragma unroll
    for (int i = 0; i < Copies; ++i)
        aoff[i] = token[first + min((t + Threads * i) >> 3, cnt - 1)] * Hidden + (t & 7) * 16;
    auto stage = [&](int k, u32 dst) {
#pragma unroll
        for (int i = 0; i < Weights; ++i) {
            const int off = bsrc[i] + (Packed ? (k / 2) * Intermediate * 128 + (k & 1) * 64 : k * 64);
            copy_async(dst - base + bdst[i], w1 + off, stream());
            copy_async(dst - base + bdst[i] + 96 * 64, w3 + off, stream());
        }
#pragma unroll
        for (int i = 0; i < Copies; ++i) {
            int j = t + Threads * i;
            if (j < Rows * 8 && j < cnt * 8)
                copy_async(__shfl_sync(__activemask(), dst + ((j ^ ((j >> 3) & 7)) * 16), lane),
                           x + aoff[i] + k * 128, reuse());
        }
        // Each 16-byte scale copy covers four K128 stages. Alternate the
        // two scale buffers every fourth stage, independently of A and B.
#pragma unroll
        for (int i = 0; i < Scales; ++i) {
            int j = t + i * Threads;
            if (j < (Packed ? Rows : Rows + 192) && (k & 3) == 0)
                copy_async(__shfl_sync(0xffffffff, base + ((k >> 2) & 1) * Step + S + j * 16, lane),
                           scale[i] + k * 4, reuse());
        }
        if constexpr (Packed) {
            if (!(k & 1)) {
                const uint2 scales = routed_w13_scales<Intermediate,true,Scale3>(scbase,scrow,k/2);
                *reinterpret_cast<uint2*>(mem + ((k >> 2) & 1)*Step + S + (Rows+t)*16 + (k & 2)*4) = scales;
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    Acc acc[MT][8] = {};
    stage(0, base);

#pragma unroll 1
    for (int k = 0; k < 40; k++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k + 1 < 40) stage(k + 1, base + ((k + 1) % 2) * Step);
        auto* sm = mem + k % 2 * Step;
        const u32* scales = reinterpret_cast<const u32*>(mem + ((k >> 2) & 1) * Step + S) + (k & 3);
        if (m >= cnt) continue;
#pragma unroll
        for (int kb = 0; kb < 4; kb++) {
            uint4 a[MT];
#pragma unroll
            for (int r = 0; r < MT; r++) {
                int row = m + 16 * r + (lane & 15);
                a[r] = load_a(base + k % 2 * Step + row * 128 + ((kb * 2 + (lane >> 4)) ^ (row & 7)) * 16);
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int row = n + group + (j & 3) * 8 + (j >= 4 ? 96 : 0);
                auto* p = sm + B + row * 64 + (kb ^ ((row >> 1) & 3)) * 16 + q * 2;
                u32 b0 = expand_w13<true>(*reinterpret_cast<const uint16_t*>(p));
                u32 b1 = expand_w13<true>(*reinterpret_cast<const uint16_t*>(p+8));
#pragma unroll
                for (int r = 0; r < MT; r++)
                    mma(acc[r][j], a[r], b0, b1, scales[4 * (m + 16 * r + group + (q & 1) * 8)],
                        scales[4 * (Rows + row)], kb);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < MT * 2; h++) {
        int row = m + group + 8 * h;
        if (row < cnt) {
            int p = first + row;
            swiglu(acc[h / 2], h & 1, weight[p], y + p * Intermediate + col + n,
                   ys + p * (Intermediate / 32) + (col + n) / 32, q);
        }
    }
}
__device__ __forceinline__ u64 cold() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

constexpr int QueueSmem = 2 * 128 * (208 + 112) + 256 * 18;

// Each ticket owns one (expert row tile, 128 output columns) rectangle.
// The issuing warp never claims a second ticket before the whole CTA
// has finished publishing its first. Every wait edge points to a lower
// ticket, already issued by atomicAdd. Thus the smallest unfinished
// ticket can always run to completion assuming resident warp progress.
template <int Band, bool Packed, bool Scale3, bool BF16>
__global__ __launch_bounds__(512, 1) void w2_queue(const byte* __restrict__ y, const byte* __restrict__ ys,
                                                   const byte* __restrict__ w, const byte* __restrict__ ws,
                                                   const Tile* __restrict__ tiles,
                                                   const int* __restrict__ pair,
                                                   float* shared, float* scratch,
                                                   __nv_bfloat16* __restrict__ out, int base_col,
                                                   int rows, const int* tile_count, int* next, int* done) {
    constexpr int MT = 128, NT = 128, K = 192, AS = 208, BS = 112, Step = MT * AS + NT * BS, T = 512;
    constexpr int Groups = Intermediate / K, Depth = 2;
    static_assert(Depth * Step + (MT + NT) * 18 == QueueSmem && QueueSmem >= MT * NT * 4);
    extern __shared__ __align__(16) byte data[];
    uint16_t* scales = reinterpret_cast<uint16_t*>(data + Depth * Step);
    __shared__ int ticket;
    int t = threadIdx.x, warp = t >> 5, l = t & 31, q = l & 3, g = l >> 2;
    int m = warp / 4 * 32, n = warp % 4 * 32;
    const u32 sm = u32(__cvta_generic_to_shared(data));
    constexpr int nt = Band/NT;
    const int total = *tile_count * nt;
    while (true) {
        if (!t) ticket = atomicAdd(next, 1);
        __syncthreads();
        int id = ticket;
        if (id >= total) break;
        Tile tile = tiles[id / nt];
        int bn = id % nt, col = base_col + bn * NT;
        int p = tile.pair_start, cnt = tile.count, wr = tile.e * Hidden + col;
        // Stream inputs at low priority, leaving ordinary L2 capacity
        // for the dirty FP32 partial sums. No context cache changes.
        auto stage = [&](int k, int ofs) {
#pragma unroll
            for (int i = 0; i < (MT * (K / 16) + T - 1) / T; i++) {
                int a = t + i * T, r = a / (K / 16), j = a % (K / 16);
                if (r < cnt)
                    copy_async(sm + ofs + r * AS + j * 16, y + (p + r) * Intermediate + k * K + j * 16,
                               cold());
            }
#pragma unroll
            for (int i = 0; i < (NT * (K / 32) + T - 1) / T; i++) {
                int b = t + i * T, r = b / (K / 32), j = b % (K / 32);
                if (b < NT * (K / 32))
                    copy_async(sm + ofs + MT * AS + r * BS + j * 16,
                               w + (Packed ? tile.e * Hidden * 288 +
                                   routed_offset<true,Hidden,96,288>(col+r,k)
                                   : (wr + r) * 288 + k * (K / 2)) + j * 16, cold());
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        stage(0, 0);
#pragma unroll
        for (int i = 0; i < 3; i++) {
            int a = i * T + t;
            if (a < cnt * 9) {
                uint16_t sc;
                asm volatile("ld.global.L2::cache_hint.u16 %0,[%1],%2;"
                             : "=h"(sc)
                             : "l"(ys + p * 18 + a * 2), "l"(cold()));
                scales[a] = sc;
            }
        }
        if constexpr (Packed) {
            if (t < NT * Groups) {
                const int r = t % NT, k = t / NT;
                const byte* base = ws + tile.e * Hidden * (Scale3 ? 18 : 12);
                auto chunk = Scale3 ? w2_scale3_chunk<6,18>(base,col+r,k)
                                    : unpack_w2_scales<6>(base + (k*Hidden + col+r)*4);
                store_scale_chunk<6>(reinterpret_cast<byte*>(scales + (MT+r)*9 + k*3), chunk);
            }
        } else if (t < NT * 18 / 16) {
            uint4 v;
            asm volatile("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3},[%4],%5;"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(ws + wr * 18 + t * 16), "l"(cold()));
            reinterpret_cast<uint4*>(scales + MT * 9)[t] = v;
        }
        // One warp owns eight rows of 128 columns after redistribution.
        // Lane h handles the readiness signal for row warp + h*16.
        int idx[8];
#pragma unroll
        for (int h = 0; h < 8; h++)
            idx[h] = pair[p + min(warp + h * (MT / 8), cnt - 1)];

        int flag = pair[p + min((l & 7) * (MT / 8) + warp, cnt - 1)];
        int* signal = done + (bn * rows + flag / TopK);
        int rank = flag % TopK;
        Acc acc[2][4] = {};
#pragma unroll
        for (int k = 0; k < Groups; k++) {
            int ofs = k % Depth * Step;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + Depth - 1 < Groups) stage(k + Depth - 1, (k + Depth - 1) % Depth * Step);
            if (m >= cnt) continue;
#pragma unroll
            for (int b = 0; b < K / 32; b++) {
                uint4 a[2];
#pragma unroll
                for (int r = 0; r < 2; r++)
                    a[r] = load_a(sm + ofs + (m + r * 16 + (l & 15)) * AS + b * 32 + (l & 16));
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int c = n + 8 * j + g;
                    byte* src = data + ofs + MT * AS + c * BS + b * 16 + q * 2;
                    u32 b0 = expand_w13<true>(*reinterpret_cast<uint16_t*>(src));
                    u32 b1 = expand_w13<true>(*reinterpret_cast<uint16_t*>(src + 8));
                    u32 sb = scales[(MT + c) * 9 + (k * (K / 32) + b) / 2];
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        u32 sa = scales[(m + r * 16 + g + 8 * (q & 1)) * 9 + (k * (K / 32) + b) / 2];
                        mma(acc[r][j], a[r], b0, b1, sa, sb, (k * (K / 32) + b) & 1);
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 4; h++) {
            int r = m + g + h * 8;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float* val = &acc[h / 2][j].d[2 * (h & 1)];
                reinterpret_cast<float2*>(data)[r * 64 + ((n / 2 + j * 4 + q) ^ ((r & 7) * 4))] = {val[0],
                                                                                                   val[1]};
            }
        }
        __syncthreads();
        // Acquires precede the warp barrier so every reader sees the
        // complete row. Each 128-column slice has its own signal array.
        if (l < 8 && l * (MT / 8) + warp < cnt && rank) {
            int v;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(signal) : "memory");
            } while (v != rank);
        }
        __syncwarp();
        // Issue all eight possible reads before consuming any result.
        // Rank 0 adds positive zero just like the slot reducer.
        float4 prevs[8] = {};
#pragma unroll
        for (int h = 0; h < 8; h++) {
            int row = idx[h] / TopK, k = idx[h] % TopK;
            float4* dst = reinterpret_cast<float4*>(scratch) + (bn * rows + row) * 32 + l;
            // At 8K the wider band leaves more independent work between
            // this prefetch and conversion. Request each cache line once.
            if constexpr (Band >= 512) {
                if (k == TopK - 1 && (l & 7) == 0 && warp + h * (MT / 8) < cnt)
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(shared + row * Hidden + col + l * 4)
                                 : "memory");
            }
            float4& prev = prevs[h];
            if (warp + h * (MT / 8) < cnt && k)
                asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                             : "=f"(prev.x), "=f"(prev.y), "=f"(prev.z), "=f"(prev.w)
                             : "l"(dst), "l"(keep())
                             : "memory");
        }
#pragma unroll
        for (int h = 0; h < 8; h++) {
            int r = warp + h * (MT / 8);
            if (r >= cnt) continue;
            int row = idx[h] / TopK, k = idx[h] % TopK;
            float4* dst = reinterpret_cast<float4*>(scratch) + (bn * rows + row) * 32 + l;
            float4 v = reinterpret_cast<float4*>(data)[r * 32 + (l ^ ((r & 7) * 2))];
            float4 prev = prevs[h];
            v.x = __fadd_rn(prev.x, v.x);
            v.y = __fadd_rn(prev.y, v.y);
            v.z = __fadd_rn(prev.z, v.z);
            v.w = __fadd_rn(prev.w, v.w);
            if (k == TopK - 1) {
                int pos = row * Hidden + col + l * 4;
                float4 z;
                asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                             : "=f"(z.x), "=f"(z.y), "=f"(z.z), "=f"(z.w)
                             : "l"(shared + pos), "l"(cold())
                             : "memory");
                // SP sends one BF16 round. Ordinary TP replaces its shared
                // scratch in place, keeping all four sums in FP32.
                if constexpr (BF16) {
                    struct alignas(8) B4 { __nv_bfloat162 a, b; };
                    B4 res = {__floats2bfloat162_rn(v.x + z.x, v.y + z.y),
                              __floats2bfloat162_rn(v.z + z.z, v.w + z.w)};
                    u64 bits;
                    memcpy(&bits, &res, sizeof(bits));
                    asm volatile("st.global.L2::cache_hint.u64 [%0], %1, %2;" ::"l"(out + pos), "l"(bits),
                                 "l"(cold()) : "memory");
                } else {
                    *reinterpret_cast<float4*>(shared + pos) = {v.x+z.x, v.y+z.y, v.z+z.z, v.w+z.w};
                }
                // All 32 lanes consumed their last read of this row.
                // The next band starts after this kernel, with rank 0.
                __syncwarp();
                if (!(l & 7)) asm volatile("discard.global.L2 [%0], 128;" ::"l"(dst) : "memory");
            } else {
                asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(dst), "f"(v.x),
                             "f"(v.y), "f"(v.z), "f"(v.w), "l"(keep())
                             : "memory");
            }
        }
        // Publish only after every lane's partial store. Rank five has
        // no successor. No cross-CTA fence is needed beyond release/acquire.
        __syncwarp();
        if (l < 8 && l * (MT / 8) + warp < cnt && rank < TopK - 1)
            asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(signal), "r"(rank + 1) : "memory");
        __syncthreads();
    }
}

} // namespace detail

// W2 uses 128-row tiles over the same pairs as W13. Entries
// must cover all 6*m sorted pairs once, with 1..128 consecutive pairs of
// one expert per tile. Each token's six distinct experts MUST occur in
// strictly increasing ID order, with sorted_pair[p] = 6*token + rank.
// A missing or out-of-order predecessor could make the queue spin forever.
// Use disjoint, 16-byte aligned buffers, and cudaMalloc (128-byte aligned)
// scratch of queue_scratch_bytes(m, band) bytes, including counters.
constexpr int queue_band(int m) { return m <= 8192 ? 512 : 256; }
constexpr size_t queue_scratch_bytes(int m, int band) {
    return m > 0 ? sizeof(float) * size_t(m) * band +
                       sizeof(int) * (1 + size_t(m) * (band / 128))
                 : 0;
}
template<bool Packed, bool Scale3>
inline cudaError_t launch_tp4_w2_slotless(const uint8_t* y, const uint8_t* ys, const uint8_t* w,
                                          const uint8_t* ws, const Tile* tiles, const int* ntiles, int m,
                                          const int* sorted_pair, float* shared, float* scratch,
                                          __nv_bfloat16* out, cudaStream_t stream, int band,
                                          const cudaEvent_t* quarter_done = nullptr) {
    // Five 256-column stores per event, including at M=8192 where the
    // normal 512-column bands would straddle a quarter boundary.
    constexpr int quarter = Hidden / 4;
    static_assert(Hidden == 4 * 5 * 256);
    if (quarter_done) band = 256;
    if (!band) band = queue_band(m);
    if (band != 256 && band != 512 && band != 1024) return cudaErrorInvalidValue;
    const int nt = band / 128;
    auto choose = [&](auto bf16) {
        constexpr bool bf = decltype(bf16)::value;
        return band == 1024 ? detail::w2_queue<1024,Packed,Scale3,bf>
             : band == 512 ? detail::w2_queue<512,Packed,Scale3,bf>
                           : detail::w2_queue<256,Packed,Scale3,bf>;
    };
    auto kernel = out ? choose(std::true_type{}) : choose(std::false_type{});
    cudaError_t err;
    int* next = reinterpret_cast<int*>(scratch + m * band);
    // GB10 has 48 SMs. The 86,528-byte shared memory footprint permits
    // one worker per SM. Only the counter and readiness words need clearing.
    for (int base = 0; base < Hidden; base += band) {
        err = cudaMemsetAsync(next, 0, (1 + m * nt) * sizeof(int), stream);
        if (err != cudaSuccess) return err;
        kernel<<<48, 512, detail::QueueSmem, stream>>>(y, ys, w, ws, tiles, sorted_pair, shared, scratch, out,
                                                       base, m, ntiles, next, next + 1);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        if (quarter_done && (base + band) % quarter == 0) {
            err = cudaEventRecord(quarter_done[base / quarter], stream);
            if (err != cudaSuccess) return err;
        }
    }
    return cudaSuccess;
}
template<bool Packed, bool Scale3>
inline cudaError_t configure() {
    for (auto kernel : {detail::w2_queue<1024,Packed,Scale3,true>, detail::w2_queue<1024,Packed,Scale3,false>,
                        detail::w2_queue<512,Packed,Scale3,true>, detail::w2_queue<256,Packed,Scale3,true>,
                        detail::w2_queue<512,Packed,Scale3,false>, detail::w2_queue<256,Packed,Scale3,false>}) {
        auto e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::QueueSmem);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}
} // namespace tp4_moe
