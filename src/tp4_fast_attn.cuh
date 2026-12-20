#pragma once
// V2 prefill attention. Use the engine's absolute YaRN table and
// [old ring | current panel] KV layout. Null topk means window only.
namespace aldrise_dsv41::tp4fast {
constexpr int P16_HEADS = 16;
static_assert(HEAD_DIM == 512 && ROPE_DIM == 64 && INDEX_TOPK == 512 && WINDOW_SIZE == 128);

// Four warps own one query. Pair two queries in a CTA to reuse hot KV lines
// through L1. Each team has its own barrier, gather list and softmax state.
template<bool Wide, bool KV>
__device__ __forceinline__ void p16_load16(const __nv_bfloat16* src, uint32_t (&v)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if constexpr (Wide) {
        if constexpr (KV) {
            asm volatile("ld.global.L1::evict_last.L2::evict_last.v8.u32 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                         : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
                           "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "l"(src));
        } else {
            asm volatile("ld.global.L1::evict_first.L2::evict_first.v8.u32 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                         : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
                           "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "l"(src));
        }
    } else
#endif
    {
        // Also accept subviews with less than 32-byte alignment.
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            v[j] = __bfloat16_as_ushort(src[2*j]) | (uint32_t(__bfloat16_as_ushort(src[2*j+1])) << 16);
    }
}

__device__ __forceinline__ void p16_mma(float (&z)[4], unsigned a0, unsigned a1,
                                        unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<bool Wide, bool RotateQ>
__global__ __launch_bounds__(256, 1)
void k_sparse_attn_p16_fused_fp8(const __nv_bfloat16* __restrict__ q,
                          const __nv_bfloat16* __restrict__ window_kv,
                          const __nv_bfloat16* __restrict__ comp_kv,
                          const int32_t* __restrict__ topk,
                          const float* __restrict__ sink,
                          const float* __restrict__ freq,
                          int M, int start_pos,
                          uint8_t* __restrict__ out_fp8,
                          uint8_t* __restrict__ out_scale, bool precise) {
    constexpr int tile_size = 16, max_keys = WINDOW_SIZE + INDEX_TOPK;
    const int first = blockIdx.x * 2;
    if (first >= M) return;
    const int team = threadIdx.x / 128;
    const int tid = threadIdx.x % 128;
    const int warp = tid / 32, lane = tid % 32;
    const int group = lane / 4, t4 = lane % 4;

    // Estimate a useful row separation once per group of 512 queries. Every
    // warp samples the same IDs. Look for a neighbor whose first key occurs
    // in the first 16 entries of the anchor list. This only permutes rows.
    const int base = first & ~511;
    const int delta = (lane & 15) + 1;
    const int id = !topk ? -1 : lane < 16 ? topk[size_t(base) * INDEX_TOPK + lane]
                             : topk[size_t(min(base + delta, M - 1)) * INDEX_TOPK];
    const unsigned peers = __match_any_sync(~0u, id);
    const unsigned hits = __ballot_sync(~0u, id >= 0 && base + delta < M && (peers & 0xffff));
    const int dist = max(1, __ffs(hits >> 16));
    // Pair the two halves of each full 2*dist run. Keep the tail sequential.
    const int rem = ((first - base) / 2) % dist;
    const int start = first - 2 * rem;
    const int row = start + 2 * dist <= min(base + 512, M)
                  ? start + rem + team * dist : first + team;
    if (row >= M) return;
    auto sync_team = [&]() {
        asm volatile("barrier.sync %0,128;" :: "r"(team + 1) : "memory");
    };

    const int pos = start_pos + row;
    const int lo = max(0, pos - (WINDOW_SIZE - 1));
    const int wc = pos - lo + 1;
    const int extra = topk ? INDEX_TOPK : 0;
    const int tiles = (wc + extra + tile_size - 1) / tile_size;
    const int32_t* tk = topk ? topk + size_t(row) * INDEX_TOPK : nullptr;
    __shared__ const __nv_bfloat16* ptrs[2][max_keys];
    __shared__ int valid[2][max_keys];
    __shared__ float2 scores[2][2][4][128];
    __shared__ unsigned probs[2][2][128];
    __shared__ float alpha[2][2][16], inv[2][16];

    // Each warp owns 128 dimensions. A lane loads two runs of 16 BF16s
    // per head/key. The same permutation of D is used for Q, K and output.
    const int d = warp * 128 + t4 * 16;
    struct Tile { unsigned v[2][2][8]; };
    Tile query;
    auto load_query = [&] {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const auto* src = q + (size_t(row) * P16_HEADS + group + h*8) * HEAD_DIM + d;
            #pragma unroll
            for (int j = 0; j < 2; ++j) p16_load16<Wide, false>(src + j*64, query.v[h][j]);
        }
    };
    // Preserve the pre-rotated kernel's original schedule for comparison.
    if constexpr (!RotateQ) load_query();

    if (tid < wc) {
        const int p = lo + tid;
        const int slot = p < start_pos ? p & (WINDOW_SIZE - 1) : WINDOW_SIZE + p - start_pos;
        ptrs[team][tid] = window_kv + size_t(slot) * HEAD_DIM;
        valid[team][tid] = 1;
    }
    const auto* pad = window_kv + WINDOW_SIZE * HEAD_DIM;
    if (tk) {
        #pragma unroll
        for (int j = 0; j < INDEX_TOPK; j += 128) {
            const int i = tid + j, g = tk[i];
            ptrs[team][wc + i] = g < 0 ? pad : comp_kv + size_t(g) * HEAD_DIM;
            valid[team][wc + i] = g >= 0;
        }
    }
    if (wc + tid < WINDOW_SIZE) {
        ptrs[team][wc + extra + tid] = pad;
        valid[team][wc + extra + tid] = 0;
    }
    if constexpr (RotateQ) load_query();
    sync_team();

    auto fetch = [&](int t, Tile& kv) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const auto* src = ptrs[team][t*16 + group + k*8] + d;
            #pragma unroll
            for (int j = 0; j < 2; ++j) p16_load16<Wide, true>(src + j*64, kv.v[k][j]);
        }
    };

    Tile kv;
    float acc[2][8][4] = {};
    unsigned vt[2][8][2];
    auto pv = [&](int slot) {
        const float a0 = alpha[team][slot][group], a1 = alpha[team][slot][group + 8];
        const unsigned* p = probs[team][slot];
        const unsigned p0 = p[lane], p1 = p[lane + 32];
        const unsigned p2 = p[(lane ^ 16) + 64], p3 = p[(lane ^ 16) + 96];
        if (__any_sync(~0u, a0 != 1.f || a1 != 1.f)) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[j][i][0] *= a0;
                    acc[j][i][1] *= a0;
                    acc[j][i][2] *= a1;
                    acc[j][i][3] *= a1;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                p16_mma(acc[j][i], p0, p1, p2, p3, vt[j][i][0], vt[j][i][1]);
        }
    };

    auto dot = [&](int slot) {
        float sc[2][4] = {};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned* q0 = query.v[0][j];
            const unsigned* q1 = query.v[1][j];
            #pragma unroll
            for (int i = 0; i < 8; i += 2) {
                #pragma unroll
                for (int k = 0; k < 2; ++k)
                    p16_mma(sc[k], q0[i], q1[i], q0[i+1], q1[i+1], kv.v[k][j][i], kv.v[k][j][i+1]);
            }
        }
        // XOR swizzles keep both the MMA and softmax accesses bank-friendly.
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int offset = k*64 + (lane ^ (k*8));
            scores[team][slot][warp][offset] = make_float2(sc[k][0], sc[k][1]);
            scores[team][slot][warp][offset+32] = make_float2(sc[k][2], sc[k][3]);
        }
    };

    const int h = warp*4 + lane/8, sub = lane % 8;
    const int pair = (sub/4)*64 + h*4 + sub%4;
    constexpr float log2e = 1.442695040889f;
    float m = -1.e30f, l = 0.f;
    auto softmax = [&](int t, int slot) {
        float2 v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = scores[team][slot][j][pair ^ ((sub/4)*8)];
        const float scale = rsqrtf(float(HEAD_DIM)) * log2e;
        const float neg_inf = __int_as_float(0xff800000);
        const int key = t*16 + sub*2;
        float a = (v[0].x + v[1].x) + (v[2].x + v[3].x);
        float b = (v[0].y + v[1].y) + (v[2].y + v[3].y);
        a = valid[team][key] ? a * scale : neg_inf;
        b = valid[team][key+1] ? b * scale : neg_inf;
        float mx = fmaxf(a, b);
        #pragma unroll
        for (int off = 4; off; off >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, off, 8));
        const float old = m;
        m = fmaxf(old, mx);
        const float x = exp2f(a - m), y = exp2f(b - m), rescale = exp2f(old - m);
        // All eight lanes use the same maximum. Reduce their sums only once.
        l = l * rescale + (x + y);
        unsigned packed;
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(packed) : "f"(y), "f"(x));
        probs[team][slot][pair ^ ((sub/4)*16)] = packed;
        if (!sub) alpha[team][slot][h] = rescale;
    };
    auto transpose = [&]() {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int k = 0; k < 2; ++k)
                    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0,%1;"
                                 : "=r"(vt[j][i][k]) : "r"(kv.v[k][j][i]));
            }
        }
    };

    // The barrier publishes
    // QK(t) and P(t-1). Alternating slots protect both from early reuse.
    fetch(0, kv);
    // Rotate while the first KV tile is in flight.
    // Warp 3's second 64-wide stripe is exactly the rotary tail. Both
    // heads use the same eight frequency pairs at the absolute row position.
    if constexpr (RotateQ) {
        if (warp == 3) {
            const float* table = freq + size_t(pos)*ROPE_DIM + t4*16;
            #pragma unroll
            for (int i=0; i<8; ++i) {
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    auto& bits = query.v[h][1][i];
                    const float re = __bfloat162float(__ushort_as_bfloat16(uint16_t(bits)));
                    const float im = __bfloat162float(__ushort_as_bfloat16(uint16_t(bits >> 16)));
                    const auto z = nsa_detail::rope_pair(re,im,table[2*i],table[2*i+1],precise);
                    bits = __bfloat16_as_ushort(z.x) | (uint32_t(__bfloat16_as_ushort(z.y)) << 16);
                }
            }
        }
    }

    Tile second = {};
    if (tiles > 1) fetch(1, second);
    dot(0);
    sync_team();
    softmax(0, 0);
    transpose();
    kv = second;
    #pragma unroll 2
    for (int t = 1; t < tiles; ++t) {
        const int slot = t & 1;
        Tile next = {};
        if (t + 1 < tiles) fetch(t + 1, next);
        dot(slot);
        sync_team();
        pv(slot ^ 1);
        softmax(t, slot);
        transpose();
        kv = next;
    }
    sync_team();
    pv((tiles - 1) & 1);

    #pragma unroll
    for (int off = 4; off; off >>= 1) l += __shfl_xor_sync(~0u, l, off, 8);
    if (!sub) inv[team][h] = 1.f / (l + exp2f(sink[h] * log2e - m));
    sync_team();

    // Each pair of lanes owns one block-32 scale. Round attention to BF16
    // before the inverse rotation and round the rotated pairs once more.
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int head = group + f*8, col = d + j*64;
            const size_t rh = size_t(row) * P16_HEADS + head;
            const float norm = inv[team][head];
            float2 vals[8];
            float am = 1.e-4f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 z = __bfloat1622float2(__floats2bfloat162_rn(
                    acc[j][i][2*f] * norm, acc[j][i][2*f + 1] * norm));
                if (col >= HEAD_DIM - ROPE_DIM) {
                    const float* cs = freq + size_t(pos)*ROPE_DIM + (col - (HEAD_DIM - ROPE_DIM)) + 2*i;
                    z = __bfloat1622float2(__floats2bfloat162_rn(
                        z.x*cs[0] + z.y*cs[1], z.y*cs[0] - z.x*cs[1]));
                }
                vals[i] = z;
                am = fmaxf(am, fmaxf(fabsf(z.x), fabsf(z.y)));
            }
            am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
            const uint8_t ue = float_to_ue8m0_ceil(am, 1.f / 448.f);
            const float s = 1.f / ue8m0_to_float(ue);
            uint8_t* dst = out_fp8 + rh*HEAD_DIM + col;
            ulonglong2 packed = {};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint16_t p = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[i].x*s, vals[i].y*s), __NV_SATFINITE, __NV_E4M3);
                if constexpr (Wide) {
                    if (i < 4) packed.x |= uint64_t(p) << (16*i);
                    else       packed.y |= uint64_t(p) << (16*(i-4));
                } else {
                    dst[2*i] = uint8_t(p);
                    dst[2*i+1] = uint8_t(p >> 8);
                }
            }
            if constexpr (Wide) {
                unsigned long long policy;
                asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
                asm volatile("st.global.L2::cache_hint.v2.u64 [%0],{%1,%2},%3;"
                             :: "l"(dst), "l"(packed.x), "l"(packed.y), "l"(policy) : "memory");
            }
            if (!(t4 & 1)) out_scale[rh*16 + col/32] = ue;
        }
    }
}

template<bool RotateQ = true>
static inline void sparse_attn_p16_fused_fp8(const __nv_bfloat16* q,
                                             const __nv_bfloat16* window_kv,
                                             const __nv_bfloat16* comp_kv,
                                             const int32_t* topk,
                                             const float* sink,
                                             const float* freq,
                                             int M, int start_pos,
                                             uint8_t* out_fp8,
                                             uint8_t* out_scale,
                                             cudaStream_t stream = 0, bool precise = false) {
    if (M <= 0) return;
    const int blocks = (M + 1) / 2;
    const bool aligned = !((uintptr_t(q) | uintptr_t(window_kv) | uintptr_t(comp_kv)) & 31)
                         && !(uintptr_t(out_fp8) & 15);
    if (aligned)
        k_sparse_attn_p16_fused_fp8<true,RotateQ><<<blocks, 256, 0, stream>>>(
            q, window_kv, comp_kv, topk, sink, freq, M, start_pos, out_fp8, out_scale, precise);
    else
        k_sparse_attn_p16_fused_fp8<false,RotateQ><<<blocks, 256, 0, stream>>>(
            q, window_kv, comp_kv, topk, sink, freq, M, start_pos, out_fp8, out_scale, precise);
}

} // namespace aldrise_dsv41::tp4fast
