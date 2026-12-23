#pragma once
// One TP=4 rank, CUDA 13, -gencode arch=compute_121a,code=sm_121a -lcuda
#include <cuda.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include "v2_rank_map.cuh"

namespace v2_moe {
using byte = uint8_t;
using u32 = uint32_t;
using u64 = unsigned long long;
constexpr int H = 5120, I = 576, E = 384, K = 6, TP = 4;
// Device tile arrays partition all m*K pairs in ascending expert order.
// Each tile covers [begin,begin+count) of a single expert, 1..128 rows.
// A token must occur in six distinct experts. In this sorted order,
// token[p] indexes X, weight[p] is the corresponding route multiplier,
// and pair[p] = token[p]*6 + its zero-based expert ordinal.
// Both launches can use the same list. Invalid ordering can deadlock W2.
struct Tile {
    int e, begin, count;
};

namespace detail {
// Byte-exact static layout transform. The last 64 W2 inputs of two
// consecutive output rows form one TMA row. No additional tail storage.
template <bool Down> __global__ void pack(const uint4* w, uint4* dst, const uint4* scales, uint4* sdst) {
    constexpr int N = Down ? H : I, D = Down ? I : H;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = i / (D / 32), j = i % (D / 32);
    int e = r / N, n = r % N;
    int offset = ((e * (D / 128) + j / 4) * N + n) * 4 + (j & 3);
    if constexpr (Down) {
        if (j >= 16) offset = E * H * 16 + r * 2 + (j - 16);
    } else if (i < E * I * 10) {
        int sr = i / 10;
        sdst[((sr / I) * 10 + i % 10) * I + sr % I] = scales[i];
    }
    dst[offset] = w[i];
}
} // namespace detail

// Run once when loading weights. dst and sdst must be disjoint from
// the sources, with exactly the same sizes. W2 scales remain row-major.
// All arrays are row-major on input, first value in the low nibble.
//   W1/W3 [E,I,H/2], scales [E,I,H/32], W2 [E,H,I/2], scales [E,H,I/32].
// Use cudaMalloc or equivalent alignment. Packed bytes are grouped as
// [expert, K-block, output channel, 64] and W13 scales in 16-byte chunks.
// Free the original weights after packing if no reference needs them.
inline cudaError_t pack_w13(const byte* w, const byte* scales, byte* dst, byte* sdst,
                            cudaStream_t stream = 0) {
    detail::pack<false><<<E * I * H / 32 / 256, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(w), reinterpret_cast<uint4*>(dst),
        reinterpret_cast<const uint4*>(scales), reinterpret_cast<uint4*>(sdst));
    return cudaGetLastError();
}
inline cudaError_t pack_w2(const byte* w, byte* dst, cudaStream_t stream = 0) {
    detail::pack<true><<<E * I * H / 32 / 256, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(w), reinterpret_cast<uint4*>(dst), nullptr, nullptr);
    return cudaGetLastError();
}
namespace detail {
inline cudaError_t map_swz(CUtensorMap& tm, const byte* ptr, int width, int rows, int experts, int bw, int bh,
                           bool fp4, CUtensorMapSwizzle swz) {
    cuuint64_t dim[] = {unsigned(fp4 ? width * 2 : width), unsigned(rows), unsigned(experts)};
    cuuint64_t stride[] = {unsigned(width), size_t(width) * rows};
    cuuint32_t box[] = {unsigned(bw), unsigned(bh), 1}, elem[] = {1, 1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &tm, fp4 ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_UINT8, 3,
        const_cast<byte*>(ptr), dim, stride, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swz, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}
inline cudaError_t map(CUtensorMap& tm, const byte* ptr, int width, int rows, int experts, int bw, int bh,
                       bool fp4, bool swizzle) {
    return map_swz(tm, ptr, width, rows, experts, bw, bh, fp4,
                   swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE);
}
#define V2_MOE_D __device__ __forceinline__
V2_MOE_D u32 elect_one() {
    u32 pred;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }" : "=r"(pred));
    return pred;
}
V2_MOE_D u32 swz64(int row, int chunk) {
    return u32(row * 64 + 16 * (chunk ^ ((row >> 1) & 3)));
}
V2_MOE_D u32 expand_u16_to_w(uint16_t s) {
    // Verified 0/128 bit-exact vs 16U4_ALIGN16B + ldmatrix.m8n16.x4.b4x16_p64 on sm_121a.
    // Zero __shfl_sync instructions (direct conflict-free LDS.U16 from SWIZZLE_64B SMEM).
    const u32 t = __byte_perm(u32(s), 0u, 0x4140u);
    return ((t & 0x000F000Fu) << 2) | ((t & 0x00F000F0u) << 6);
}
V2_MOE_D u32 expand_u16_to_w_fast(uint16_t s) {
    // Wave 73-r37: 4-instruction (SHL+SHL+PRMT+AND vs 6-op) 0-BIT verified FP4->QMMA unpack.
    const u32 u = u32(s);
    return __byte_perm(u << 2, u << 6, 0x6150u) & 0x3C3C3C3Cu;
}
V2_MOE_D void expand_fp4_pair(u32 p, u32& w0, u32& w1) {
    // Verified 0/128 bit-exact vs 16U4_ALIGN16B + ldmatrix.m8n16.x4.b4x16_p64 on sm_121a.
    const int l = threadIdx.x & 31, base = l & ~3, q = l & 3;
    const u32 lo_lane = __shfl_sync(0xffffffffu, p, base | (q >> 1));
    const u32 hi_lane = __shfl_sync(0xffffffffu, p, base | (2 | (q >> 1)));
    const u32 sel0 = (q & 1) ? (lo_lane >> 16) : (lo_lane & 0xffffu);
    const u32 sel1 = (q & 1) ? (hi_lane >> 16) : (hi_lane & 0xffffu);
    const u32 t0 = __byte_perm(sel0, 0, 0x4140);
    w0 = ((t0 & 0x000F000Fu) << 2) | ((t0 & 0x00F000F0u) << 6);
    const u32 t1 = __byte_perm(sel1, 0, 0x4140);
    w1 = ((t1 & 0x000F000Fu) << 2) | ((t1 & 0x00F000F0u) << 6);
}
V2_MOE_D void w2_scatter_owner_local(const aldrise_dsv41::V2RankMap& rmap, int token,
                                     int& owner, int& lrow) {
    if (rmap.balanced) {
        owner = token & 3;
        lrow = token >> 2;
    } else {
        const int p = token & 127;
        owner = int(rmap.owner[p]);
        lrow = (token >> 7) * int(rmap.w[owner]) + int(rmap.lslot[p]);
    }
}
V2_MOE_D size_t w2_scatter_bf16_index(const aldrise_dsv41::V2RankMap& rmap, int token,
                                      int bands, int b, int loc_pad, int width_band,
                                      int col_in_band) {
    int owner = 0, lrow = 0;
    w2_scatter_owner_local(rmap, token, owner, lrow);
    return (size_t(owner * bands + b) * size_t(loc_pad) + size_t(lrow)) * size_t(width_band) +
           size_t(col_in_band);
}
V2_MOE_D u32 sm(const void* p) {
    return u32(__cvta_generic_to_shared(p));
}
V2_MOE_D u64 stream_hint() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 0.125;" : "=l"(p));
    return p;
}
V2_MOE_D u64 keep_hint() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
V2_MOE_D void init(u32 b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
V2_MOE_D void publish() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
V2_MOE_D void wait(u32 b, int phase) {
    asm volatile(
        "{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }" ::"r"(b),
        "r"(phase)
        : "memory");
}
V2_MOE_D void arrive(u32 b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}
V2_MOE_D void expect(u32 b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
}
V2_MOE_D void tma(u32 dst, const CUtensorMap& obj, int x, int y, int z, u32 bar, u64 hint) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1, {%2,%3,%4}], [%5], %6;" ::"r"(dst),
                 "l"(&obj), "r"(x), "r"(y), "r"(z), "r"(bar), "l"(hint)
                 : "memory");
}
V2_MOE_D void tma_gather4(u32 dst, const CUtensorMap& obj, int c0,
                          int r0, int r1, int r2, int r3, u32 bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
        :: "r"(dst), "l"(&obj), "r"(c0), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(bar)
        : "memory");
}
V2_MOE_D void cp16(u32 dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
V2_MOE_D uint4 x4(u32 addr) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                 : "r"(addr)
                 : "memory");
    return a;
}
// The TMA descriptor inserts eight bytes of space after each group of
// 16 nibbles. LDSM expands these into bytes. QMMA reads bits 5:2.
V2_MOE_D uint4 w4(u32 addr) {
    uint4 b;
    asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64 {%0,%1,%2,%3}, [%4];"
                 : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "r"(addr)
                 : "memory");
    return {b.x << 2, b.y << 2, b.z << 2, b.w << 2};
}
struct Acc {
    float d[4];
};
V2_MOE_D void mma(Acc& a, uint4 x, u32 w0, u32 w1, u32 sx, u32 sw, int j) {
    float* d = a.d;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
                 "f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w), "r"(w0), "r"(w1), "r"(sx), "h"(uint16_t(j)),
                   "r"(sw));
}
V2_MOE_D float bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
V2_MOE_D uint16_t fp8(float x, float y) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(r) : "f"(y), "f"(x));
    return r;
}
V2_MOE_D u64 cold() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
V2_MOE_D u64 half_cold() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 0.5;" : "=l"(p));
    return p;
}
V2_MOE_D void activate(Acc (&acc)[8], int h, float weight, byte* y, byte* ys, int q) {
    float a[4][2], peak = 1.e-4f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float gate = fminf(10.f, bf(acc[j].d[2 * h + i]));
            float up = fminf(10.f, fmaxf(-10.f, bf(acc[j + 4].d[2 * h + i])));
            float v = bf((gate / (1.f + expf(-gate))) * up * weight);
            peak = fmaxf(peak, fabsf(v));
            a[j][i] = v;
        }
    }
    unsigned mask = 15u << (threadIdx.x & 28);
    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 2, 4));
    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 1, 4));
    u32 s = (__float_as_uint(peak * (1.f / 448.f)) + 0x7fffffu) >> 23;
    float mul = __uint_as_float((254 - s) << 23);
    // Wave 72 (P5.2): 4x4 quad-transpose of 16-bit FP8 pairs -> one coalesced
    // 8-byte cold() store per lane (4x fewer global stores, 0-ULP bit-exact).
    uint16_t hh[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) hh[j] = fp8(a[j][0] * mul, a[j][1] * mul);
    {
        uint16_t t0 = (q & 2) ? hh[0] : hh[2];
        uint16_t t1 = (q & 2) ? hh[1] : hh[3];
        uint16_t s0 = __shfl_xor_sync(mask, t0, 2, 4);
        uint16_t s1 = __shfl_xor_sync(mask, t1, 2, 4);
        if (!(q & 2)) { hh[2] = s0; hh[3] = s1; } else { hh[0] = s0; hh[1] = s1; }
    }
    {
        uint16_t u0 = (q & 1) ? hh[0] : hh[1];
        uint16_t u1 = (q & 1) ? hh[2] : hh[3];
        uint16_t r0 = __shfl_xor_sync(mask, u0, 1, 4);
        uint16_t r1 = __shfl_xor_sync(mask, u1, 1, 4);
        if (!(q & 1)) { hh[1] = r0; hh[3] = r1; } else { hh[0] = r0; hh[2] = r1; }
    }
    const u32 w0 = u32(hh[0]) | (u32(hh[1]) << 16);
    const u32 w1 = u32(hh[2]) | (u32(hh[3]) << 16);
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 ::"l"(y + q * 8), "r"(w0), "r"(w1), "l"(cold()) : "memory");
    if (!q) *ys = byte(s);
}

template <int M, int N, int D> struct Up {
    static constexpr int P = M, C = M / 32 * (N / 32), T = C * 32 + P;
    static constexpr int step = (M + 2 * N) * 128, bytes = D * step + (M + 2 * N) * 32;
};
template <int M, int N, int D, bool DirectRx = false>
__global__ __launch_bounds__(Up<M, N, D>::T,
                             1) void w13(const __grid_constant__ CUtensorMap w1,
                                         const __grid_constant__ CUtensorMap w3,
                                         const __grid_constant__ CUtensorMap s1,
                                         const __grid_constant__ CUtensorMap s3, const byte* __restrict__ x,
                                         const byte* __restrict__ xs, const Tile* tiles, const int* token,
                                         const float* rw, byte* __restrict__ y, byte* __restrict__ ys,
                                         const int* nt_dev, int ldx, int ldxs,
                                         const byte* rx_tx = nullptr, u32 rx_bank = 0,
                                         const u32* rx_seq = nullptr, u32 rx_stride = 0,
                                         int rx_rank = -1) {
    using U = Up<M, N, D>;
    constexpr int C = U::C, Step = U::step, W = M * 128, S = (M + 2 * N) * 16;
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[2 * D];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const u32 base = sm(data), full = sm(bars), empty = sm(bars + D);
    if (!t) {
#pragma unroll
        for (int i = 0; i < D; ++i) {
            init(full + 8 * i, M + 1);
            // Wave 72: per-thread mbarrier.arrive drops __syncwarp() on every K-step.
            init(empty + 8 * i, C * 32);
        }
        publish();
    }
    __syncthreads();
    // Persistent on-device schedule: nt is read directly from device memory,
    // eliminating the host readback and cudaStreamSynchronize per layer.
    const int nt = nt_dev ? *nt_dev : int(gridDim.x) / (I / N);
    const int total = nt * (I / N);
    const int stride = nt_dev ? int(gridDim.x) : total;
    // Traverse neighboring row tiles at a common N before changing columns.
    constexpr int G = 6;
    const int m = (warp % (M / 32)) * 32, n = (warp / (M / 32)) * 32;
    const int g = lane / 4, q = lane & 3;
    for (int b0 = int(blockIdx.x); b0 < total; b0 += stride) {
        const int start = (b0 / (G * (I / N))) * G;
        const int span = min(G, nt - start);
        const int off = b0 - start * (I / N);
        const Tile tile = tiles[start + off % span];
        const int p = tile.begin, cnt = tile.count, col = (off / span) * N;
        // A full slot needs one TMA transaction count and M completions
        // from the gather warps. Empty slots need one arrival per consumer.
        // The two scale buffers each remain live for four K128 steps.
        if (warp >= C) {
            const byte* rxbase = nullptr;
            if constexpr (DirectRx) {
                u32 seqv;
                asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(seqv) : "l"(rx_seq) : "memory");
                rxbase = rx_tx + size_t(rx_bank) * size_t(1u + (seqv & 1u));
            }
            int u = t - C * 32;
            int row = token[p + min(u, cnt - 1)];
            const byte* xs_row = DirectRx
                ? ((((row & 3) == rx_rank) ? rx_tx : (rxbase + size_t(row & 3) * size_t(rx_stride)))
                   + size_t(row >> 2) * 5328u + 5120u)
                : (xs + size_t(row) * ldxs);
            const byte* xbase[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int a = u + i * M;
                int rtok = token[p + min(a / 8, cnt - 1)];
                xbase[i] = DirectRx
                    ? ((((rtok & 3) == rx_rank) ? rx_tx : (rxbase + size_t(rtok & 3) * size_t(rx_stride)))
                       + size_t(rtok >> 2) * 5328u + (a % 8) * 16)
                    : (x + size_t(rtok) * ldx + (a % 8) * 16);
            }
#pragma unroll 1
            for (int k = 0; k < H / 128; ++k) {
                int slot = k % D;
                u32 fb = full + slot * 8, dst = base + slot * Step;
                u32 sc = base + D * Step + ((k / 4) & 1) * S;
                if (k >= D) wait(empty + slot * 8, ((k / D) - 1) & 1);
                if (warp == C && elect_one()) {
                    // Transaction accounting counts packed bytes read by TMA.
                    // Keep stream_hint() so G=6 same-expert tiles reuse W1/W3 in L2;
                    // elect.sync lets ptxas emit uniform UTMALDG.
                    const u64 wh = stream_hint();
                    expect(fb, 2 * N * 64 + ((k & 3) ? 0 : 2 * N * 16));
                    tma(dst + W, w1, 0, col, tile.e * 40 + k, fb, wh);
                    tma(dst + W + N * 128, w3, 0, col, tile.e * 40 + k, fb, wh);
                    if (!(k & 3)) {
                        tma(sc + M * 16, s1, 0, col, tile.e * 10 + k / 4, fb, wh);
                        tma(sc + (M + N) * 16, s3, 0, col, tile.e * 10 + k / 4, fb, wh);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int a = u + i * M;
                    if (a < cnt * 8) cp16(dst + (a ^ ((a / 8) & 7)) * 16, xbase[i] + k * 128);
                }
                if (!(k & 3)) cp16(sc + u * 16, xs_row + k * 4);
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(fb) : "memory");
            }
        } else {
            Acc acc[2][8] = {};
#pragma unroll 1
            for (int k = 0; k < H / 128; ++k) {
                int slot = k % D;
                u32 buf = base + slot * Step;
                auto sc = reinterpret_cast<const u32*>(data + D * Step + ((k / 4) & 1) * S) + (k & 3);
                wait(full + 8 * slot, (k / D) & 1);
                if (m < cnt) {
                    u32 as[2], bs[8];
#pragma unroll
                    for (int r = 0; r < 2; ++r) as[r] = sc[4 * (m + 16 * r + g + (q & 1) * 8)];
#pragma unroll
                    for (int j = 0; j < 8; ++j) bs[j] = sc[4 * (M + n + (j / 4) * N + (j & 3) * 8 + g)];
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        uint4 a[2];
                        int aoff = (m + (lane & 15)) * 128 + ((2 * b + lane / 16) ^ (lane & 7)) * 16;
#pragma unroll
                        for (int r = 0; r < 2; ++r) a[r] = x4(buf + aoff + r * 16 * 128);
#pragma unroll
                        for (int j = 0; j < 8; j += 2) {
                            int row = n + (j / 4) * N + (j & 3) * 8 + (lane & 7) + (lane / 16) * 8;
                            auto v = w4(buf + W + row * 128 + ((2 * b + ((lane / 8) & 1)) ^ (lane & 7)) * 16);
                            // Wave 72: early SMEM stage release right after last ldmatrix (b==3, j==6),
                            // overlapping next K-stage TMA/cp.async with the final 4 MMAs.
                            if (b == 3 && j == 6) arrive(empty + 8 * slot);
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                mma(acc[r][j], a[r], v.x, v.y, as[r], bs[j], b);
                                mma(acc[r][j + 1], a[r], v.z, v.w, as[r], bs[j + 1], b);
                            }
                        }
                    }
                } else {
                    arrive(empty + 8 * slot);
                }
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                int r = m + g + 8 * h, pos = (p + r) * I + col + n;
                if (r < cnt) activate(acc[h / 2], h & 1, rw[p + r], y + pos, ys + pos / 32, q);
            }
        }
        __syncthreads();
    }
}

// Wave 72-r11: Blackwell hardware TMA 2D tile::gather4 with CU_TENSOR_MAP_SWIZZLE_128B.
// Replaces all 1,024 per-thread cp16 scatter-gathers/K-step with 32 uniform TMA gather4 ops,
// writing the bit-identical swizzled SMEM layout so the consumer MMA loop is untouched.
template <int M, int N, int D>
__global__ __launch_bounds__(Up<M, N, D>::T, 1)
void w13_gather4(const __grid_constant__ CUtensorMap w1,
                 const __grid_constant__ CUtensorMap w3,
                 const __grid_constant__ CUtensorMap s1,
                 const __grid_constant__ CUtensorMap s3,
                 const __grid_constant__ CUtensorMap x_map,
                 const byte* __restrict__ xs, const Tile* tiles, const int* token,
                 const float* rw, byte* __restrict__ y, byte* __restrict__ ys,
                 const int* nt_dev, int ldxs) {
    using U = Up<M, N, D>;
    constexpr int C = U::C, Step = U::step, W = M * 128, S = (M + 2 * N) * 16;
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[2 * D];
    __shared__ int tok_s[M];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const u32 base = sm(data), full = sm(bars), empty = sm(bars + D);
    if (!t) {
#pragma unroll
        for (int i = 0; i < D; ++i) {
            init(full + 8 * i, M + 2);
            init(empty + 8 * i, C * 32);
        }
        publish();
    }
    __syncthreads();
    const int nt = nt_dev ? *nt_dev : int(gridDim.x) / (I / N);
    const int total = nt * (I / N);
    const int stride = nt_dev ? int(gridDim.x) : total;
    constexpr int G = 6;
    const int m = (warp % (M / 32)) * 32, n = (warp / (M / 32)) * 32;
    const int g = lane / 4, q = lane & 3;
    for (int b0 = int(blockIdx.x); b0 < total; b0 += stride) {
        const int start = (b0 / (G * (I / N))) * G;
        const int span = min(G, nt - start);
        const int off = b0 - start * (I / N);
        const Tile tile = tiles[start + off % span];
        const int p = tile.begin, cnt = tile.count, col = (off / span) * N;
        if (warp >= C) {
            const int u = t - C * 32;
            const int row = token[p + min(u, cnt - 1)];
            tok_s[u] = row;
            const byte* xs_row = xs + size_t(row) * ldxs;
            asm volatile("bar.sync 1, 128;" ::: "memory");
#pragma unroll 1
            for (int k = 0; k < H / 128; ++k) {
                const int slot = k % D;
                const u32 fb = full + slot * 8, dst = base + slot * Step;
                const u32 sc = base + D * Step + ((k / 4) & 1) * S;
                if (k >= D) wait(empty + slot * 8, ((k / D) - 1) & 1);
                if (warp == C && elect_one()) {
                    const u64 wh = stream_hint();
                    expect(fb, 2 * N * 64 + ((k & 3) ? 0 : 2 * N * 16));
                    tma(dst + W, w1, 0, col, tile.e * 40 + k, fb, wh);
                    tma(dst + W + N * 128, w3, 0, col, tile.e * 40 + k, fb, wh);
                    if (!(k & 3)) {
                        tma(sc + M * 16, s1, 0, col, tile.e * 10 + k / 4, fb, wh);
                        tma(sc + (M + N) * 16, s3, 0, col, tile.e * 10 + k / 4, fb, wh);
                    }
                } else if (warp == C + 1 && elect_one()) {
                    expect(fb, M * 128);
                    const int c0 = k * 128;
#pragma unroll
                    for (int g4 = 0; g4 < M / 4; ++g4) {
                        tma_gather4(dst + u32(g4 * 512), x_map, c0,
                                    tok_s[g4 * 4 + 0], tok_s[g4 * 4 + 1],
                                    tok_s[g4 * 4 + 2], tok_s[g4 * 4 + 3], fb);
                    }
                }
                if (!(k & 3)) {
                    cp16(sc + u * 16, xs_row + k * 4);
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(fb) : "memory");
                } else {
                    arrive(fb);
                }
            }
        } else {
            Acc acc[2][8] = {};
#pragma unroll 1
            for (int k = 0; k < H / 128; ++k) {
                const int slot = k % D;
                const u32 buf = base + slot * Step;
                auto sc = reinterpret_cast<const u32*>(data + D * Step + ((k / 4) & 1) * S) + (k & 3);
                wait(full + 8 * slot, (k / D) & 1);
                if (m < cnt) {
                    u32 as[2], bs[8];
#pragma unroll
                    for (int r = 0; r < 2; ++r) as[r] = sc[4 * (m + 16 * r + g + (q & 1) * 8)];
#pragma unroll
                    for (int j = 0; j < 8; ++j) bs[j] = sc[4 * (M + n + (j / 4) * N + (j & 3) * 8 + g)];
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        uint4 a[2];
                        int aoff = (m + (lane & 15)) * 128 + ((2 * b + lane / 16) ^ (lane & 7)) * 16;
#pragma unroll
                        for (int r = 0; r < 2; ++r) a[r] = x4(buf + aoff + r * 16 * 128);
#pragma unroll
                        for (int j = 0; j < 8; j += 2) {
                            int row = n + (j / 4) * N + (j & 3) * 8 + (lane & 7) + (lane / 16) * 8;
                            auto v = w4(buf + W + row * 128 + ((2 * b + ((lane / 8) & 1)) ^ (lane & 7)) * 16);
                            if (b == 3 && j == 6) arrive(empty + 8 * slot);
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                mma(acc[r][j], a[r], v.x, v.y, as[r], bs[j], b);
                                mma(acc[r][j + 1], a[r], v.z, v.w, as[r], bs[j + 1], b);
                            }
                        }
                    }
                } else {
                    arrive(empty + 8 * slot);
                }
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                int r = m + g + 8 * h, pos = (p + r) * I + col + n;
                if (r < cnt) activate(acc[h / 2], h & 1, rw[p + r], y + pos, ys + pos / 32, q);
            }
        }
        __syncthreads();
    }
}

// ==================== Wave 73-r21: M=64, N=192 Split-W1/W3 16U4 LDSM W13 ====================
// Splits M<=128 expert tiles into M<=64 tiles on-device (preserving exact expert order).
// 1 block of 256 threads: ~2 us for nt<=2000.
static __global__ void k_split_tiles_64(const Tile* __restrict__ in_tiles, const int* __restrict__ in_nt,
                                 Tile* __restrict__ out_tiles, int* __restrict__ out_nt) {
    const int tid = threadIdx.x;
    const int nt = *in_nt;
    __shared__ int sh_warp[8];
    const int lane = tid & 31, warp = tid >> 5;
    int out_base = 0;
    for (int base = 0; base < nt; base += 256) {
        const int i = base + tid;
        Tile ti{0, 0, 0};
        int n_out = 0;
        if (i < nt) {
            ti = in_tiles[i];
            n_out = (ti.count > 64) ? 2 : 1;
        }
        int x = n_out;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) x += y;
        }
        if (lane == 31) sh_warp[warp] = x;
        __syncthreads();
        if (warp == 0) {
            int wv = (lane < 8) ? sh_warp[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += y;
            }
            if (lane < 8) sh_warp[lane] = wv;
        }
        __syncthreads();
        const int prev_warps = (warp > 0) ? sh_warp[warp - 1] : 0;
        const int out_pos = out_base + prev_warps + (x - n_out);
        if (i < nt) {
            if (n_out == 1) {
                out_tiles[out_pos] = ti;
            } else {
                out_tiles[out_pos + 0] = {ti.e, ti.begin, 64};
                out_tiles[out_pos + 1] = {ti.e, ti.begin + 64, ti.count - 64};
            }
        }
        out_base += sh_warp[7];
        __syncthreads();
    }
    if (tid == 0) {
        out_nt[0] = out_base;
        out_nt[1] = 0; // reset dynamic claim counter (nt_dev[2]) for OrderMode==2
    }
}

template <int Dx, int Dw>
struct UpW13_64x192 {
    static constexpr int M = 64, N = 192, C = 12, P = 2, T = (C + P) * 32;
    static constexpr int X_step = M * 128;        // 8,192 B
    static constexpr int W_step = N * 128;        // 24,576 B (one of W1 or W3)
    static constexpr int S_x = M * 16;            // 1,024 B (2 bufs = 2,048 B)
    static constexpr int S_w = N * 16;            // 3,072 B (each of s1, s3)
    static constexpr int W_off = Dx * X_step;
    static constexpr int SX_off = W_off + Dw * W_step;
    static constexpr int SW_off = SX_off + 2 * S_x;
    static constexpr int SW_bufs = (Dw == 2) ? 2 : 1;
    static constexpr int bytes = SW_off + SW_bufs * (2 * S_w);
};

// M=64, N=192, BK=128 split-W1/W3 16U4_ALIGN16B LDSM persistent W13 (strict 0-ULP, STACK:0).
// - Cuts X gather volume by 2x (I/N=3 vs 6) and M-padding waste by 2x (M=64 vs 128).
// - Decouples Warp C (pure W1/W3/s1/s3 TMA) from Warp C+1 (pure cnt-trimmed X gather4 + xs cp16).
// - Subpartition-balanced 2M x 6N consumers + 16-row r=1 skip + ZERO inter-tile __syncthreads() drain.
// - OrderMode=0: G=16 wave-locked (16*3=48 CTAs = 1 GB10 wave).
// - OrderMode=1: static OrderB (tile = b0/3, col = (b0%3)*192).
// - OrderMode=2: Dynamic Atomic (tile, col) claim + per-expert L2 cold/stream hints (0 inter-tile sync).
template <int Dx, int Dw, int OrderMode>
__global__ __launch_bounds__(UpW13_64x192<Dx, Dw>::T, 1)
void w13_64x192(const __grid_constant__ CUtensorMap w1,
                const __grid_constant__ CUtensorMap w3,
                const __grid_constant__ CUtensorMap s1,
                const __grid_constant__ CUtensorMap s3,
                const __grid_constant__ CUtensorMap x_map,
                const byte* __restrict__ xs, const Tile* __restrict__ tiles,
                const int* __restrict__ token, const float* __restrict__ rw,
                byte* __restrict__ y, byte* __restrict__ ys,
                const int* __restrict__ nt_dev, int ldxs,
                int* __restrict__ claim_ctr = nullptr) {
    using U = UpW13_64x192<Dx, Dw>;
    constexpr int M = U::M, N = U::N, C = U::C;
    constexpr int X_step = U::X_step, W_step = U::W_step;
    constexpr int W_off = U::W_off, SX_off = U::SX_off, SW_off = U::SW_off;
    constexpr int S_x = U::S_x, S_w = U::S_w, SW_bufs = U::SW_bufs;
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 x_full[Dx], x_empty[Dx];
    __shared__ u64 w_full[Dw], w_empty[Dw];
    __shared__ int tok_s[M];
    __shared__ int s_b0[4];
    __shared__ u64 b0_bar[4];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const u32 base = sm(data);
    const u32 xf_b = sm(x_full), xe_b = sm(x_empty);
    const u32 wf_b = sm(w_full), we_b = sm(w_empty);
    if (!t) {
#pragma unroll
        for (int i = 0; i < Dx; ++i) {
            init(xf_b + 8 * i, 33);
            init(xe_b + 8 * i, C * 32);
        }
#pragma unroll
        for (int i = 0; i < Dw; ++i) {
            init(wf_b + 8 * i, 1);
            init(we_b + 8 * i, C * 32);
        }
        if constexpr (OrderMode == 2) {
            const u32 b0_b = sm(b0_bar);
#pragma unroll
            for (int i = 0; i < 4; ++i) init(b0_b + 8 * i, 1);
        }
        publish();
    }
    __syncthreads();
    const int nt = *nt_dev;
    const int total = nt * 3;
    const int stride = int(gridDim.x);

    auto decode_b0 = [&](int b0, int& tidx, int& col) {
        if constexpr (OrderMode == 0) {
            constexpr int G = 16;
            const int start = (b0 / (G * 3)) * G;
            const int span = min(G, nt - start);
            const int off = b0 - start * 3;
            tidx = start + off % span;
            col = (off / span) * N;
        } else {
            tidx = b0 / 3;
            col = (b0 - tidx * 3) * N;
        }
    };

    if (warp == C) {
        if (elect_one()) {
            int w_step = 0;
            const u64 sh_hint = stream_hint();
            const u64 ch_hint = cold();
            for (int b0 = int(blockIdx.x); ; ) {
                if constexpr (OrderMode == 2) {
                    const int ti = w_step / 80;
                    b0 = atomicAdd(claim_ctr, 1);
                    s_b0[ti & 3] = b0;
                    arrive(sm(b0_bar) + 8 * (ti & 3));
                    if (b0 >= total) break;
                } else {
                    if (b0 >= total) break;
                }
                int tidx, col;
                decode_b0(b0, tidx, col);
                const Tile tile = tiles[tidx];
                const int e40 = tile.e * 40;
                const int e10 = tile.e * 10;
                const u64 wh = (OrderMode == 2 && ((tidx + 1 >= nt) || (tiles[tidx + 1].e != tile.e)))
                    ? ch_hint : sh_hint;
#pragma unroll 1
                for (int k = 0; k < H / 128; ++k) {
                    const int sbuf = (SW_bufs == 2) ? (((w_step >> 3) & 1) * (2 * S_w)) : 0;
                    {
                        const int ws = w_step % Dw;
                        const u32 wfb = wf_b + 8 * ws, web = we_b + 8 * ws;
                        if (w_step >= Dw) wait(web, ((w_step / Dw) - 1) & 1);
                        if constexpr (SW_bufs == 1) {
                            if (!(k & 3) && w_step >= 2) {
                                const int prev_w1 = w_step - 2;
                                wait(we_b + 8 * (prev_w1 % Dw), (prev_w1 / Dw) & 1);
                            }
                        }
                        expect(wfb, N * 64 + ((k & 3) ? 0 : N * 16));
                        tma(base + W_off + ws * W_step, w1, 0, col, e40 + k, wfb, wh);
                        if (!(k & 3)) tma(base + SW_off + sbuf, s1, 0, col, e10 + (k >> 2), wfb, wh);
                        ++w_step;
                    }
                    {
                        const int ws = w_step % Dw;
                        const u32 wfb = wf_b + 8 * ws, web = we_b + 8 * ws;
                        if (w_step >= Dw) wait(web, ((w_step / Dw) - 1) & 1);
                        if constexpr (SW_bufs == 1) {
                            if (!(k & 3) && w_step >= 2) {
                                const int prev_w3 = w_step - 2;
                                wait(we_b + 8 * (prev_w3 % Dw), (prev_w3 / Dw) & 1);
                            }
                        }
                        expect(wfb, N * 64 + ((k & 3) ? 0 : N * 16));
                        tma(base + W_off + ws * W_step, w3, 0, col, e40 + k, wfb, wh);
                        if (!(k & 3)) tma(base + SW_off + sbuf + S_w, s3, 0, col, e10 + (k >> 2), wfb, wh);
                        ++w_step;
                    }
                }
                if constexpr (OrderMode != 2) b0 += stride;
            }
        }
    } else if (warp == C + 1) {
        int x_step = 0;
        for (int b0 = int(blockIdx.x); ; ) {
            if constexpr (OrderMode == 2) {
                const int ti = x_step / 40;
                wait(sm(b0_bar) + 8 * (ti & 3), (ti >> 2) & 1);
                b0 = s_b0[ti & 3];
                if (b0 >= total) break;
            } else {
                if (b0 >= total) break;
            }
            int tidx, col;
            decode_b0(b0, tidx, col);
            const Tile tile = tiles[tidx];
            const int p = tile.begin, cnt = tile.count;
            const int n_g4 = (cnt + 3) >> 2;
            const int r0 = token[p + min(lane, cnt - 1)];
            const int r1 = token[p + min(lane + 32, cnt - 1)];
            tok_s[lane] = r0;
            tok_s[lane + 32] = r1;
            const byte* xs_r0 = xs + size_t(r0) * ldxs;
            const byte* xs_r1 = xs + size_t(r1) * ldxs;
            __syncwarp();
#pragma unroll 1
            for (int k = 0; k < H / 128; ++k) {
                const int xs_slot = x_step % Dx;
                const u32 xfb = xf_b + 8 * xs_slot, xeb = xe_b + 8 * xs_slot;
                const u32 xdst = base + xs_slot * X_step;
                const u32 scx = base + SX_off + ((x_step >> 2) & 1) * S_x;
                if (x_step >= Dx) wait(xeb, ((x_step / Dx) - 1) & 1);
                if (elect_one()) {
                    expect(xfb, n_g4 * 512);
                    const int c0 = k * 128;
                    for (int g4 = 0; g4 < n_g4; ++g4) {
                        tma_gather4(xdst + u32(g4 * 512), x_map, c0,
                                    tok_s[g4 * 4 + 0], tok_s[g4 * 4 + 1],
                                    tok_s[g4 * 4 + 2], tok_s[g4 * 4 + 3], xfb);
                    }
                }
                if (!(k & 3)) {
                    if (lane < cnt) cp16(scx + lane * 16, xs_r0 + k * 4);
                    if (lane + 32 < cnt) cp16(scx + (lane + 32) * 16, xs_r1 + k * 4);
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(xfb) : "memory");
                } else {
                    arrive(xfb);
                }
                ++x_step;
            }
            // Ensure Lane 0 finishes reading tok_s[0..63] for k=39 before Lanes 1..31 overwrite tok_s on the next tile.
            __syncwarp();
            if constexpr (OrderMode != 2) b0 += stride;
        }
    } else {
        const int m = (warp / 6) * 32, n = (warp % 6) * 32;
        const int g = lane / 4, q = lane & 3;
        const int w_lane = n + (lane & 7) + (lane >> 4) * 8;
        const int x_row0 = m + (lane & 15);
        int x_step = 0, w_step = 0;

        for (int b0 = int(blockIdx.x); ; ) {
            if constexpr (OrderMode == 2) {
                const int ti = x_step / 40;
                wait(sm(b0_bar) + 8 * (ti & 3), (ti >> 2) & 1);
                b0 = s_b0[ti & 3];
                if (b0 >= total) break;
            } else {
                if (b0 >= total) break;
            }
            int tidx_pre, col_pre;
            decode_b0(b0, tidx_pre, col_pre);
            const int cnt_pre = tiles[tidx_pre].count;

            Acc acc[2][8] = {};
            const bool do_r0 = (m < cnt_pre);
            const bool do_r1 = (m + 16 < cnt_pre);

#pragma unroll 1
            for (int k = 0; k < H / 128; ++k) {
                const int xs_slot = x_step % Dx;
                const u32 xbuf = base + xs_slot * X_step;
                const int sbuf = (SW_bufs == 2) ? (((w_step >> 3) & 1) * (2 * S_w)) : 0;
                auto scx = reinterpret_cast<const u32*>(data + SX_off + ((x_step >> 2) & 1) * S_x) + (k & 3);
                auto scw1 = reinterpret_cast<const u32*>(data + SW_off + sbuf) + (k & 3);
                auto scw3 = reinterpret_cast<const u32*>(data + SW_off + sbuf + S_w) + (k & 3);

                const int ws1 = w_step % Dw;
                const u32 w1buf = base + W_off + ws1 * W_step;
                wait(xf_b + 8 * xs_slot, (x_step / Dx) & 1);
                wait(wf_b + 8 * ws1, (w_step / Dw) & 1);

                if (do_r0) {
                    const u32 as0 = scx[4 * (m + g + (q & 1) * 8)];
                    const u32 as1 = do_r1 ? scx[4 * (m + 16 + g + (q & 1) * 8)] : 0u;
                    u32 bs[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) bs[j] = scw1[4 * (n + j * 8 + g)];

                    auto run_half = [&](u32 wbuf, u32 rel_w, bool rel_x, u32 rel_xb, int acc_off) {
                        if (do_r1) {
                            uint4 a0_c = x4(xbuf + x_row0 * 128 + ((lane >> 4) ^ (lane & 7)) * 16);
                            uint4 a1_c = x4(xbuf + (x_row0 + 16) * 128 + ((lane >> 4) ^ (lane & 7)) * 16);
                            uint4 v0_c = w4(wbuf + w_lane * 128 + (((lane >> 3) & 1) ^ (lane & 7)) * 16);
#pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const int w_col = ((2 * b + ((lane >> 3) & 1)) ^ (lane & 7)) * 16;
                                const uint4 v1_c = w4(wbuf + (w_lane + 16) * 128 + w_col);
                                uint4 a0_n, a1_n, v0_n;
                                if (b < 3) {
                                    const int bn = b + 1;
                                    const int aoff_n = x_row0 * 128 + ((2 * bn + (lane >> 4)) ^ (lane & 7)) * 16;
                                    a0_n = x4(xbuf + aoff_n);
                                    a1_n = x4(xbuf + aoff_n + 16 * 128);
                                    const int w_coln = ((2 * bn + ((lane >> 3) & 1)) ^ (lane & 7)) * 16;
                                    v0_n = w4(wbuf + w_lane * 128 + w_coln);
                                } else {
                                    if (rel_x) arrive(rel_xb);
                                    arrive(rel_w);
                                }
                                mma(acc[0][acc_off + 0], a0_c, v0_c.x, v0_c.y, as0, bs[0], b);
                                mma(acc[0][acc_off + 1], a0_c, v0_c.z, v0_c.w, as0, bs[1], b);
                                mma(acc[1][acc_off + 0], a1_c, v0_c.x, v0_c.y, as1, bs[0], b);
                                mma(acc[1][acc_off + 1], a1_c, v0_c.z, v0_c.w, as1, bs[1], b);
                                mma(acc[0][acc_off + 2], a0_c, v1_c.x, v1_c.y, as0, bs[2], b);
                                mma(acc[0][acc_off + 3], a0_c, v1_c.z, v1_c.w, as0, bs[3], b);
                                mma(acc[1][acc_off + 2], a1_c, v1_c.x, v1_c.y, as1, bs[2], b);
                                mma(acc[1][acc_off + 3], a1_c, v1_c.z, v1_c.w, as1, bs[3], b);
                                a0_c = a0_n; a1_c = a1_n; v0_c = v0_n;
                            }
                        } else {
#pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const int aoff = x_row0 * 128 + ((2 * b + (lane >> 4)) ^ (lane & 7)) * 16;
                                const uint4 a0 = x4(xbuf + aoff);
                                if (b == 3 && rel_x) arrive(rel_xb);
                                const int w_col = ((2 * b + ((lane >> 3) & 1)) ^ (lane & 7)) * 16;
                                const uint4 v0 = w4(wbuf + w_lane * 128 + w_col);
                                const uint4 v1 = w4(wbuf + (w_lane + 16) * 128 + w_col);
                                if (b == 3) arrive(rel_w);
                                mma(acc[0][acc_off + 0], a0, v0.x, v0.y, as0, bs[0], b);
                                mma(acc[0][acc_off + 1], a0, v0.z, v0.w, as0, bs[1], b);
                                mma(acc[0][acc_off + 2], a0, v1.x, v1.y, as0, bs[2], b);
                                mma(acc[0][acc_off + 3], a0, v1.z, v1.w, as0, bs[3], b);
                            }
                        }
                    };

                    run_half(w1buf, we_b + 8 * ws1, false, 0u, 0);
                    ++w_step;

                    const int ws3 = w_step % Dw;
                    const u32 w3buf = base + W_off + ws3 * W_step;
                    wait(wf_b + 8 * ws3, (w_step / Dw) & 1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) bs[j] = scw3[4 * (n + j * 8 + g)];
                    run_half(w3buf, we_b + 8 * ws3, true, xe_b + 8 * xs_slot, 4);
                    ++w_step;
                } else {
                    arrive(we_b + 8 * ws1);
                    ++w_step;
                    const int ws3 = w_step % Dw;
                    wait(wf_b + 8 * ws3, (w_step / Dw) & 1);
                    arrive(xe_b + 8 * xs_slot);
                    arrive(we_b + 8 * ws3);
                    ++w_step;
                }
                ++x_step;
            }
            int tidx_ep, col_ep;
            decode_b0(b0, tidx_ep, col_ep);
            const Tile tile_ep = tiles[tidx_ep];
            const int p = tile_ep.begin, cnt = tile_ep.count;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                int r = m + g + 8 * h, pos = (p + r) * I + col_ep + n;
                if (r < cnt) activate(acc[h / 2], h & 1, rw[p + r], y + pos, ys + pos / 32, q);
            }
            if constexpr (OrderMode != 2) b0 += stride;
        }
    }
}
} // namespace detail

// The GB10 configuration has 12 consumer and 4 producer warps.
// The TMA issuer is lane zero of the first producer warp.
constexpr int Rows13 = 128, Cols13 = 96, Depth13 = 2;
struct W13Maps {
    CUtensorMap w1, w3, s1, s3;
    CUtensorMap w1_192, w3_192, s1_192, s3_192;
    bool has_192 = false;
    bool ok_dw3 = false;
};
inline int w73_w13_l2_mode() {
    static const int m = [] {
        const char* v = std::getenv("DSV41_W73_W13_L2");
        if (!v || !*v) return 0; // 0=NONE (GB10 24 MiB L2-safe), 1=128B, 2=256B
        int x = std::atoi(v);
        return (x >= 0 && x <= 2) ? x : 0;
    }();
    return m;
}
inline CUtensorMapL2promotion w73_w13_l2_promo() {
    const int m = w73_w13_l2_mode();
    if (m == 1) return CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    if (m == 2) return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
    return CU_TENSOR_MAP_L2_PROMOTION_NONE;
}
// Build descriptors after allocating the packed weights. Reuse them until
// a pointer changes. These setup functions do not enqueue GPU work.
inline cudaError_t prepare_w13(W13Maps& d, const byte* w1, const byte* s1, const byte* w3, const byte* s3) {
    if (!w1 || !s1 || !w3 || !s3) return cudaErrorInvalidValue;
    using namespace detail;
    for (int i = 0; i < 2; ++i) {
        auto err = map(i ? d.w3 : d.w1, i ? w3 : w1, 64, I, E * 40, 128, Cols13, true, true);
        if (err != cudaSuccess) return err;
        err = map(i ? d.s3 : d.s1, i ? s3 : s1, 16, I, E * 10, 16, Cols13, false, false);
        if (err != cudaSuccess) return err;
    }
    d.has_192 = false;
    d.ok_dw3 = false;
    {
        bool ok192 = true;
        const CUtensorMapL2promotion l2p = w73_w13_l2_promo();
        for (int i = 0; i < 2 && ok192; ++i) {
            cuuint64_t dim[] = {128ull, unsigned(I), unsigned(E * 40)};
            cuuint64_t stride[] = {64ull, size_t(64) * I};
            cuuint32_t box[] = {128u, 192u, 1u}, elem[] = {1u, 1u, 1u};
            CUresult res = cuTensorMapEncodeTiled(
                &(i ? d.w3_192 : d.w1_192), CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 3,
                const_cast<byte*>(i ? w3 : w1), dim, stride, box, elem,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (res != CUDA_SUCCESS) ok192 = false;
            if (ok192 && map(i ? d.s3_192 : d.s1_192, i ? s3 : s1, 16, I, E * 10, 16, 192, false, false) != cudaSuccess)
                ok192 = false;
        }
        if (ok192) {
            using U32 = UpW13_64x192<3, 2>;
            using U23 = UpW13_64x192<2, 3>;
            if (cudaFuncSetAttribute(w13_64x192<3, 2, 0>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     U32::bytes) == cudaSuccess &&
                cudaFuncSetAttribute(w13_64x192<3, 2, 2>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     U32::bytes) == cudaSuccess) {
                d.has_192 = true;
                int max_smem = 0;
                if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) == cudaSuccess &&
                    max_smem >= U23::bytes + 1024 &&
                    cudaFuncSetAttribute(w13_64x192<2, 3, 0>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         U23::bytes) == cudaSuccess &&
                    cudaFuncSetAttribute(w13_64x192<2, 3, 1>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         U23::bytes) == cudaSuccess &&
                    cudaFuncSetAttribute(w13_64x192<2, 3, 2>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         U23::bytes) == cudaSuccess) {
                    d.ok_dw3 = true;
                }
            }
        }
    }
    cudaError_t e1 = cudaFuncSetAttribute(w13<Rows13, Cols13, Depth13, false>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          Up<Rows13, Cols13, Depth13>::bytes);
    if (e1 != cudaSuccess) return e1;
    cudaError_t e2 = cudaFuncSetAttribute(w13<Rows13, Cols13, Depth13, true>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          Up<Rows13, Cols13, Depth13>::bytes);
    if (e2 != cudaSuccess) return e2;
    return cudaFuncSetAttribute(w13_gather4<Rows13, Cols13, Depth13>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                Up<Rows13, Cols13, Depth13>::bytes);
}
inline cudaError_t prepare_x_gather4(CUtensorMap& tm, const byte* fp8_full, int max_rows) {
    if (!fp8_full || max_rows <= 0) return cudaErrorInvalidValue;
    cuuint64_t dim[2] = {5120ull, uint64_t(max_rows)};
    cuuint64_t stride[1] = {5328ull};
    cuuint32_t box[2] = {128u, 1u};
    cuuint32_t elem[2] = {1u, 1u};
    CUresult res = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
        const_cast<byte*>(fp8_full), dim, stride, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        w73_w13_l2_promo(),
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}
inline cudaError_t launch_v2_tma_w13_64x192_dev(const W13Maps& d, const CUtensorMap& x_map,
                                                const byte* xs, const Tile* tiles_in,
                                                const int* nt_in, Tile* tiles64_buf, int* nt64_buf,
                                                const int* token, const float* weight,
                                                byte* y, byte* ys, int ldxs, int mode = 2,
                                                int blocks = 48, cudaStream_t stream = 0) {
    if (!d.has_192 || !nt_in || !tiles_in || !tiles64_buf || !nt64_buf || blocks <= 0 ||
        !xs || !token || !weight || !y || !ys)
        return cudaErrorInvalidValue;
    detail::k_split_tiles_64<<<1, 256, 0, stream>>>(tiles_in, nt_in, tiles64_buf, nt64_buf);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (mode >= 5) {
        using U = detail::UpW13_64x192<3, 2>;
        detail::w13_64x192<3, 2, 2><<<blocks, U::T, U::bytes, stream>>>(
            d.w1_192, d.w3_192, d.s1_192, d.s3_192, x_map, xs, tiles64_buf, token, weight,
            y, ys, nt64_buf, ldxs, nt64_buf + 1);
    } else if (mode == 4) {
        if (d.ok_dw3) {
            using U = detail::UpW13_64x192<2, 3>;
            detail::w13_64x192<2, 3, 2><<<blocks, U::T, U::bytes, stream>>>(
                d.w1_192, d.w3_192, d.s1_192, d.s3_192, x_map, xs, tiles64_buf, token, weight,
                y, ys, nt64_buf, ldxs, nt64_buf + 1);
        } else {
            using U = detail::UpW13_64x192<3, 2>;
            detail::w13_64x192<3, 2, 2><<<blocks, U::T, U::bytes, stream>>>(
                d.w1_192, d.w3_192, d.s1_192, d.s3_192, x_map, xs, tiles64_buf, token, weight,
                y, ys, nt64_buf, ldxs, nt64_buf + 1);
        }
    } else if (mode == 3 && d.ok_dw3) {
        using U = detail::UpW13_64x192<2, 3>;
        detail::w13_64x192<2, 3, 1><<<blocks, U::T, U::bytes, stream>>>(
            d.w1_192, d.w3_192, d.s1_192, d.s3_192, x_map, xs, tiles64_buf, token, weight,
            y, ys, nt64_buf, ldxs);
    } else if (mode >= 2 && d.ok_dw3) {
        using U = detail::UpW13_64x192<2, 3>;
        detail::w13_64x192<2, 3, 0><<<blocks, U::T, U::bytes, stream>>>(
            d.w1_192, d.w3_192, d.s1_192, d.s3_192, x_map, xs, tiles64_buf, token, weight,
            y, ys, nt64_buf, ldxs);
    } else {
        using U = detail::UpW13_64x192<3, 2>;
        detail::w13_64x192<3, 2, 0><<<blocks, U::T, U::bytes, stream>>>(
            d.w1_192, d.w3_192, d.s1_192, d.s3_192, x_map, xs, tiles64_buf, token, weight,
            y, ys, nt64_buf, ldxs);
    }
    return cudaGetLastError();
}
inline cudaError_t launch_v2_tma_w13_gather4_dev(const W13Maps& d, const CUtensorMap& x_map,
                                                 const byte* xs, const Tile* tiles,
                                                 const int* nt_dev, const int* token,
                                                 const float* weight, byte* y, byte* ys,
                                                 int ldxs, int blocks = 48,
                                                 cudaStream_t stream = 0) {
    if (!nt_dev || blocks <= 0 || !tiles || !xs || !token || !weight || !y || !ys)
        return cudaErrorInvalidValue;
    using U = detail::Up<Rows13, Cols13, Depth13>;
    detail::w13_gather4<Rows13, Cols13, Depth13><<<blocks, U::T, U::bytes, stream>>>(
        d.w1, d.w3, d.s1, d.s3, x_map, xs, tiles, token, weight, y, ys, nt_dev, ldxs);
    return cudaGetLastError();
}
// x[m,H], xs[m,H/32], token and weight [m*K]. Outputs y[m*K,I] and
// ys[m*K,I/32] are dense. Each W2 TMA load swizzles Y for ldmatrix.x4.
inline cudaError_t launch_v2_tma_w13(const W13Maps& d, const byte* x, const byte* xs, const Tile* tiles,
                                     int nt, const int* token, const float* weight, byte* y, byte* ys,
                                     cudaStream_t stream = 0) {
    if (nt <= 0 || !tiles || !x || !xs || !token || !weight || !y || !ys) return cudaErrorInvalidValue;
    using U = detail::Up<Rows13, Cols13, Depth13>;
    detail::w13<Rows13, Cols13, Depth13, false><<<nt*(I / Cols13), U::T, U::bytes, stream>>>(
        d.w1, d.w3, d.s1, d.s3, x, xs, tiles, token, weight, y, ys, nullptr, H, H / 32);
    return cudaGetLastError();
}
// D2 prefill: persistent 48-CTA grid, nt read on device, optional packed
// activation rows (ldx=5328, xs=fp8_full+5120, ldxs=5328) to skip unpack,
// or zero-copy RX direct reads when rx_tx != nullptr.
inline cudaError_t launch_v2_tma_w13_dev(const W13Maps& d, const byte* x, const byte* xs, const Tile* tiles,
                                         const int* nt_dev, const int* token, const float* weight, byte* y, byte* ys,
                                         int ldx, int ldxs, int blocks = 48, cudaStream_t stream = 0,
                                         const byte* rx_tx = nullptr, uint32_t rx_bank = 0,
                                         const uint32_t* rx_seq = nullptr, uint32_t rx_stride = 0,
                                         int rx_rank = -1) {
    if (!nt_dev || blocks <= 0 || !tiles || !x || !xs || !token || !weight || !y || !ys) return cudaErrorInvalidValue;
    using U = detail::Up<Rows13, Cols13, Depth13>;
    if (rx_tx) {
        detail::w13<Rows13, Cols13, Depth13, true><<<blocks, U::T, U::bytes, stream>>>(
            d.w1, d.w3, d.s1, d.s3, x, xs, tiles, token, weight, y, ys, nt_dev, ldx, ldxs,
            rx_tx, rx_bank, rx_seq, rx_stride, rx_rank);
    } else {
        detail::w13<Rows13, Cols13, Depth13, false><<<blocks, U::T, U::bytes, stream>>>(
            d.w1, d.w3, d.s1, d.s3, x, xs, tiles, token, weight, y, ys, nt_dev, ldx, ldxs);
    }
    return cudaGetLastError();
}
constexpr int Rows2 = 128;
struct W2Maps {
    CUtensorMap y, w, tail, w64, tail64, y_tail, w_u8, tail_u8;
    int rows = 0;
};
namespace detail {
V2_MOE_D float4 read4(const float* p, u64 hint) {
    float4 a;
    asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w)
                 : "l"(p), "l"(hint)
                 : "memory");
    return a;
}
V2_MOE_D void write4(float* p, float4 a) {
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(a.x), "f"(a.y),
                 "f"(a.z), "f"(a.w), "l"(keep_hint())
                 : "memory");
}
V2_MOE_D void red_add2(float* p, float v0, float v1) {
    asm volatile("red.global.L2::cache_hint.add.v2.f32 [%0], {%1,%2}, %3;" ::"l"(p), "f"(v0), "f"(v1),
                 "l"(keep_hint())
                 : "memory");
}
V2_MOE_D void acquire(const int* flag, int target) {
    int v;
    do {
        asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(flag) : "memory");
    } while (v != target);
}
V2_MOE_D void acquire_backoff(const int* flag, int target) {
    int v;
    asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(flag) : "memory");
    if (v != target) {
        do {
            __nanosleep(64);
            asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(flag) : "memory");
        } while (v != target);
    }
}
V2_MOE_D void acquire_backoff32(const int* flag, int target) {
    int v;
    asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(flag) : "memory");
    if (v != target) {
        do {
            __nanosleep(32);
            asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(flag) : "memory");
        } while (v != target);
    }
}
V2_MOE_D void release(int* flag, int value) {
    asm volatile("st.release.gpu.global.u32 [%0],%1;" ::"l"(flag), "r"(value) : "memory");
}
constexpr int DownBytes = 2 * 256 * 128 + 2 * 128 * 18;
template <int bands, int group, bool FlatOut = false>
__global__ __launch_bounds__(512, 1) void w2(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap w,
    const __grid_constant__ CUtensorMap tail, const byte* __restrict__ ys, const byte* __restrict__ ws,
    const Tile* tiles, int nt_host, const int* nt_dev, const int* pair, int rows, const float* __restrict__ shared, float* tmp,
    __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    const __grid_constant__ aldrise_dsv41::V2RankMap rmap, int loc_pad) {
    const int nt = nt_dev ? *nt_dev : nt_host;
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[2];
    constexpr int Step = 256 * 128;
    auto scales = reinterpret_cast<uint16_t*>(data + 2 * Step);
    int t = threadIdx.x, warp = t / 32, l = t & 31, q = l & 3, g = l / 4;
    int m = warp / 4 * 32, n = warp % 4 * 32;
    const u32 base = sm(data), bar = sm(bars);
    // One signal per token and concurrent 128-column slice, and one
    // claim counter per chunk. Initialize in this launch. The epoch
    // distinguishes reused signal words without a reset between chunks.
    int* flags = reinterpret_cast<int*>(tmp + group * rows * 128);
    for (int a = blockIdx.x * 512 + t; a < rows * group; a += gridDim.x * 512) flags[a] = 0;
    int* counters = flags + rows * group;
    if (!blockIdx.x && t < H / 128) counters[t] = 0;
    __shared__ int tk;
    if (!t) {
        init(bar, 1);
        init(bar + 8, 1);
        publish();
    }
    grid.sync();
    const int width = H / bands;
    int iter = 0;
#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += group * 128) {
            int slices = min(group, (width - start) / 128);
            // Reserve H distinct offsets per band. Using the band width here
            // caused CUDA 13.0.88 ptxas to spill in the reduction loop.
            int epoch = (b * H + start) * K;
            // Each CTA claims one task and publishes all its updates before
            // the next claim. Dependencies point to strictly smaller task
            // numbers. All predecessors have been claimed, and the lowest
            // outstanding task can progress on the cooperative grid.
            for (;;) {
                if (!t) tk = atomicAdd(counters + (b * width + start) / 128, 1);
                __syncthreads();
                int task = tk;
                if (task >= nt * slices) break;
                const Tile tile = tiles[task / slices];
                int slice = task % slices, col = b * width + start + slice * 128;
                int first = tile.begin, cnt = tile.count;
                auto stage = [&](int k) {
                    int s = (iter + k) & 1;
                    if (!t) {
                        // Transfer Y in 32-row pieces to skip unused rows.
                        // TMA zero-fills the 64 out-of-range Y bytes at K512.
                        u32 dst = base + s * Step, fb = bar + 8 * s;
                        expect(fb, (k == 4 ? 64 : 128) * 64 + ((cnt + 31) / 32) * 32 * 128);
                        tma(dst, y, 128 * k, first, 0, fb, cold());
#pragma unroll
                        for (int u = 32; u < 128; u += 32)
                            if (u < cnt) tma(dst + u * 128, y, 128 * k, first + u, 0, fb, cold());
                        if (k == 4)
                            tma(dst + 128 * 128, tail, 0, col / 2, tile.e, fb, cold());
                        else
                            tma(dst + 128 * 128, w, 0, col, tile.e * 4 + k, fb, cold());
                    }
                };
                stage(0);
                stage(1);
                // Scales have an unpadded 18-byte pitch.
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    int a = t + i * 512;
                    if (a < cnt * 9) scales[a] = reinterpret_cast<const uint16_t*>(ys)[first * 9 + a];
                }
                if (t < 144)
                    reinterpret_cast<uint4*>(scales + 128 * 9)[t] =
                        reinterpret_cast<const uint4*>(ws + (tile.e * H + col) * 18)[t];
                // Wave 65-B: prefetch shared addend without keeping id[8]/sig/flag live across MMA.
                if (shared) {
                    int sig_pf = pair[first + min(warp + (l & 7) * 16, cnt - 1)];
                    if (sig_pf % K == K - 1)
                        asm volatile("prefetch.global.L2 [%0];" ::"l"(shared + (sig_pf / K) * H + col + (l / 8) * 32)
                                     : "memory");
                }
                Acc acc[2][4] = {};
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 5; ++k) {
                    int s = (iter + k) & 1;
                    u32 buf = base + s * Step;
                    wait(bar + 8 * s, ((iter + k) / 2) & 1);
                    if (m < cnt) {
#pragma unroll
                        for (int j = 0; j < (k == 4 ? 2 : 4); ++j) {
                            uint4 a[2];
                            int off = (m + (l & 15)) * 128 + ((2 * j + l / 16) ^ (l & 7)) * 16;
#pragma unroll
                            for (int r = 0; r < 2; ++r) a[r] = x4(buf + off + r * 16 * 128);
#pragma unroll
                            for (int c = 0; c < 4; c += 2) {
                                int row = n + c * 8 + (l & 7) + (l / 16) * 8;
                                int wr = k == 4 ? row / 2 : row;
                                int seg = 2 * j + ((l / 8) & 1) + (k == 4 ? (row & 1) * 4 : 0);
                                uint4 v = w4(buf + 128 * 128 + wr * 128 + (seg ^ (wr & 7)) * 16);
                                int si = 2 * k + j / 2;
                                int sb = (128 + n + c * 8 + g) * 9 + si;
#pragma unroll
                                for (int r = 0; r < 2; ++r) {
                                    u32 sa = scales[(m + 16 * r + g + (q & 1) * 8) * 9 + si];
                                    mma(acc[r][c], a[r], v.x, v.y, sa, scales[sb], j & 1);
                                    mma(acc[r][c + 1], a[r], v.z, v.w, sa, scales[sb + 72], j & 1);
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (k < 3) stage(k + 2);
                }
                iter += 5;
                // Redistribute to a whole warp per token and 128-column slice.
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    int r = m + g + 8 * h;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        auto d = acc[h / 2][c].d + 2 * (h & 1);
                        reinterpret_cast<float2*>(data)[r * 64 + ((n / 2 + c * 4 + q) ^ ((r & 7) * 4))] = {
                            d[0], d[1]};
                    }
                }
                __syncthreads();
                // Wave 65-B: reload sig/flag/id after MMA accumulators die -> 0B STACK across all 8 variants!
                int sig = pair[first + min(warp + (l & 7) * 16, cnt - 1)];
                int* flag = flags + slice * rows + sig / K;
                // Only the eight responsible lanes wait. The warp barrier
                // carries their acquires to the lanes doing the FP32 reads.
                if (l < 8 && warp + 16 * l < cnt && sig % K) acquire(flag, epoch + sig % K);
                __syncwarp();
                constexpr int Halves = FlatOut ? 2 : 1;
                constexpr int Chunk = 8 / Halves;
#pragma unroll 1
                for (int half_h = 0; half_h < Halves; ++half_h) {
                    int id[Chunk];
                    float4 prev[Chunk] = {};
#pragma unroll
                    for (int hh = 0; hh < Chunk; ++hh) {
                        int h = half_h * Chunk + hh;
                        id[hh] = pair[first + min(warp + h * 16, cnt - 1)];
                        int token = id[hh] / K;
                        if (warp + h * 16 < cnt && id[hh] % K)
                            prev[hh] = read4(tmp + (slice * rows + token) * 128 + l * 4, keep_hint());
                    }
#pragma unroll
                    for (int hh = 0; hh < Chunk; ++hh) {
                        int h = half_h * Chunk + hh;
                        int r = warp + 16 * h;
                        if (r >= cnt) continue;
                        int token = id[hh] / K;
                        float* ptr = tmp + (slice * rows + token) * 128 + l * 4;
                        float4 a = reinterpret_cast<float4*>(data)[r * 32 + (l ^ ((r & 7) * 2))];
                        float4 p = prev[hh];
                        float4 v = {p.x + a.x, p.y + a.y, p.z + a.z, p.w + a.w};
                        if (id[hh] % K == K - 1) {
                            float4 z = shared ? read4(shared + token * H + col + l * 4, cold())
                                              : make_float4(0.f, 0.f, 0.f, 0.f);
                            struct alignas(8) Pack {
                                __nv_bfloat162 x, y;
                            };
                            Pack vv = {__floats2bfloat162_rn(v.x + z.x, v.y + z.y),
                                       __floats2bfloat162_rn(v.z + z.z, v.w + z.w)};
                            u64 bits;
                            memcpy(&bits, &vv, sizeof(bits));
                            if constexpr (FlatOut) {
                                asm volatile("st.global.L2::cache_hint.u64 [%0],%1,%2;" ::"l"(
                                                 mr + (size_t)token * H + col + l * 4),
                                             "l"(bits), "l"(cold())
                                             : "memory");
                            } else {
                                int owner = 0, lrow = 0;
                                w2_scatter_owner_local(rmap, token, owner, lrow);
                                int pos = ((owner * bands + b) * loc_pad + lrow) * width + start +
                                          slice * 128 + l * 4;
                                asm volatile("st.global.L2::cache_hint.u64 [%0],%1,%2;" ::"l"(mr + pos), "l"(bits),
                                             "l"(cold())
                                             : "memory");
                            }
                            __syncwarp();
                            // Rank five is the last reader. Every group of eight
                            // lanes consumed one aligned 128-byte scratch line.
                            if (!(l & 7)) asm volatile("discard.global.L2 [%0],128;" ::"l"(ptr) : "memory");
                        } else
                            write4(ptr, v);
                    }
                }
                __syncwarp();
                if (l < 8 && warp + 16 * l < cnt && sig % K != K - 1) release(flag, epoch + sig % K + 1);
                publish();
                __syncthreads();
            }
            // Joins all writers and excludes reuse of live partials.
            grid.sync();
        }
        if constexpr (!FlatOut) {
            if (!blockIdx.x && !t) {
                if (ready_value) sequence = *ready_value;
                __threadfence_system();
                asm volatile("st.release.sys.global.u32 [%0],%1;" ::"l"(ready + b), "r"(sequence) : "memory");
            }
        }
    }
}
// Wave 50-C. The TMA FP4 map expands packed W into 128-byte rows on
// load, but accounts for the packed bytes on the transaction barrier.
// After the last W load the two stages become the 64 x 128 FP32 transpose.
constexpr int YBytes = 64 * I, WStage = 128 * 128, WScale = 128 * (I / 32);
constexpr int TileYBytes = YBytes + 2 * WStage + 64 * (I / 32) + 2 * WScale;
static_assert(TileYBytes == 75392);
template<int bands>
__global__ __launch_bounds__(512, 1) void w2_tile_y(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap w,
    const __grid_constant__ CUtensorMap tail, const byte* __restrict__ ys, const byte* __restrict__ ws,
    const Tile* tiles, const int* nt_dev, const int* pair, int rows, const float* __restrict__ shared,
    float* tmp, __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad, const byte* y_raw, int group) {
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[3], sbars[2];
    __shared__ int claim;
    const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
    const int m = (warp / 4) * 16, n = (warp % 4) * 32;
    const int nt = *nt_dev;
    constexpr int width = H / bands;
    byte* const stage_mem = data + YBytes;
    auto sy = reinterpret_cast<uint16_t*>(stage_mem + 2 * WStage);
    auto sw = sy + 64 * 9;
    const u32 base = sm(data), bar = sm(bars);
    int* flags = reinterpret_cast<int*>(tmp + group * rows * 128);
    int* counters = flags + group * rows;
    for (int i = blockIdx.x * 512 + t; i < group * rows; i += gridDim.x * 512) flags[i] = 0;
    if (!blockIdx.x && t < H / 128) counters[t] = 0;
    if (!t) {
        init(bar, 1);
        init(bar + 8, 1);
        init(bar + 16, 1);
        init(sm(sbars), 1);
        init(sm(sbars + 1), 1);
        publish();
    }
    grid.sync();
    int iter = 0, yphase = 0, sphase = 0;
#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += group * 128) {
            const int slices = min(group, (width - start) / 128);
            const int epoch = (b * H + start) * K;
            for (;;) {
                // Claim both halves in expert order. A skipped high half
                // must also finish reading claim before lane zero reuses it.
                if (!t) claim = atomicAdd(counters + (b * width + start) / 128, 1);
                __syncthreads();
                const int task = claim;
                __syncthreads();
                if (task >= 2 * nt) break;
                const Tile tile = tiles[task >> 1];
                const int sub = (task & 1) * 64;
                const int first = tile.begin + sub, cnt = min(64, tile.count - sub);
                if (cnt <= 0) continue;

                // Four swizzled K128 slabs. Pack the last K64 explicitly
                // so the TMA zero-fill doesn't consume an extra 4096 bytes.
                if (!t) {
                    expect(bar + 16, (cnt > 32 ? 64 : 32) * 512);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const u32 dst = base + k * 64 * 128;
                        tma(dst, y, 128 * k, first, 0, bar + 16, cold());
                        if (cnt > 32) tma(dst + 4096, y, 128 * k, first + 32, 0, bar + 16, cold());
                    }
                }
                if (t < cnt * 4) {
                    const int r = t >> 2, seg = t & 3;
                    cp16(base + 64 * 512 + r * 64 + ((seg ^ (r & 3)) * 16),
                         y_raw + (first + r) * I + 512 + seg * 16);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                for (int i = t; i < cnt * 9; i += 512)
                    sy[i] = reinterpret_cast<const uint16_t*>(ys)[first * 9 + i];
                int id[4];
#pragma unroll
                for (int h = 0; h < 4; ++h) id[h] = pair[first + min(warp + 16 * h, cnt - 1)];
                const int sig = pair[first + min(warp + 16 * (l & 3), cnt - 1)];
#pragma unroll 1
                for (int slice = 0; slice < slices; ++slice) {
                    const int col = b * width + start + 128 * slice;
                    auto sc = sw + (slice & 1) * (WScale / 2);
                    auto stage = [&](int k) {
                        if (t) return;
                        const int s = (iter + k) & 1;
                        const u32 dst = base + YBytes + s * WStage, fb = bar + s * 8;
                        expect(fb, (k == 4 ? 64 : 128) * 64);
                        if (k == 4) tma(dst, tail, 0, col / 2, tile.e, fb, cold());
                        else tma(dst, w, 0, col, tile.e * 4 + k, fb, cold());
                    };
                    // Scale rows are contiguous across the slice. Prefetch
                    // the next bank while computing the current one.
                    auto scales = [&](int sl) {
                        if (t) return;
                        expect(sm(&sbars[sl & 1]), WScale);
                        const u32 dst = sm(sw) + (sl & 1) * WScale;
                        const byte* src = ws + (tile.e * H + b * width + start + sl * 128) * 18;
                        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                     "[%0], [%1], %2, [%3];" ::
                                     "r"(dst), "l"(src), "r"(WScale), "r"(sm(&sbars[sl & 1])) : "memory");
                    };
                    stage(0);
                    stage(1);
                    if (!slice) {
                        scales(0);
                        asm volatile("cp.async.wait_group 0;" ::: "memory");
                        wait(bar + 16, yphase);
                        yphase ^= 1;
                    }
                    if (slice + 1 < slices) scales(slice + 1);
                    __syncthreads();
                    wait(sm(&sbars[slice & 1]), (sphase >> (slice & 1)) & 1);
                    sphase ^= 1 << (slice & 1);
                    Acc acc[4] = {};
#pragma unroll
                    for (int k = 0; k < 5; ++k) {
                        const int s = (iter + k) & 1;
                        const u32 buf = base + YBytes + s * WStage;
                        wait(bar + 8 * s, ((iter + k) / 2) & 1);
                        if (m < cnt) {
#pragma unroll
                            for (int j = 0; j < (k == 4 ? 2 : 4); ++j) {
                                const int yr = m + (l & 15);
                                const int seg_y = (2 * j + l / 16) ^ (l & (k == 4 ? 3 : 7));
                                const uint4 a = x4(base + k * 64 * 128 + yr * (k == 4 ? 64 : 128) + seg_y * 16);
                                const int si = 2 * k + j / 2;
                                const u32 sa = sy[(m + g + (q & 1) * 8) * 9 + si];
#pragma unroll
                                for (int c = 0; c < 4; c += 2) {
                                    const int row = n + c * 8 + (l & 7) + (l / 16) * 8;
                                    const int wr = k == 4 ? row / 2 : row;
                                    const int seg = 2 * j + ((l / 8) & 1) + (k == 4 ? (row & 1) * 4 : 0);
                                    const uint4 v = w4(buf + wr * 128 + (seg ^ (wr & 7)) * 16);
                                    const int sb = (n + c * 8 + g) * 9 + si;
                                    mma(acc[c], a, v.x, v.y, sa, sc[sb], j & 1);
                                    mma(acc[c + 1], a, v.z, v.w, sa, sc[sb + 72], j & 1);
                                }
                            }
                        }
                        __syncthreads();
                        if (k < 3) stage(k + 2);
                    }
                    iter += 5;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r = m + g + 8 * h;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const auto* d = acc[c].d + 2 * h;
                            reinterpret_cast<float2*>(stage_mem)[r * 64 + ((n / 2 + c * 4 + q) ^ ((r & 7) * 4))] =
                                make_float2(d[0], d[1]);
                        }
                    }
                    __syncthreads();
                    int* flag = flags + slice * rows + sig / K;
                    if (l < 4 && warp + 16 * l < cnt && sig % K) acquire(flag, epoch + sig % K);
                    __syncwarp();
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const int r = warp + 16 * h;
                        if (r >= cnt) continue;
                        const int token = id[h] / K;
                        float* ptr = tmp + (slice * rows + token) * 128 + l * 4;
                        const float4 p = id[h] % K ? read4(ptr, keep_hint()) : make_float4(0, 0, 0, 0);
                        const float4 a = reinterpret_cast<float4*>(stage_mem)[r * 32 + (l ^ ((r & 7) * 2))];
                        const float4 v = {p.x + a.x, p.y + a.y, p.z + a.z, p.w + a.w};
                        if (id[h] % K == K - 1) {
                            const float4 z = shared ? read4(shared + token * H + col + l * 4, cold())
                                                    : make_float4(0, 0, 0, 0);
                            const __nv_bfloat162 vv[] = {__floats2bfloat162_rn(v.x + z.x, v.y + z.y),
                                                         __floats2bfloat162_rn(v.z + z.z, v.w + z.w)};
                            u64 bits;
                            memcpy(&bits, vv, sizeof(bits));
                            const size_t pos = w2_scatter_bf16_index(rmap, token, bands, b, loc_pad, width,
                                                                     start + slice * 128 + l * 4);
                            asm volatile("st.global.L2::cache_hint.u64 [%0],%1,%2;" ::
                                         "l"(mr + pos), "l"(bits), "l"(cold()) : "memory");
                            __syncwarp();
                            if (!(l & 7)) asm volatile("discard.global.L2 [%0],128;" :: "l"(ptr) : "memory");
                        } else write4(ptr, v);
                    }
                    __syncwarp();
                    if (l < 4 && warp + 16 * l < cnt && sig % K != K - 1)
                        release(flag, epoch + sig % K + 1);
                    publish();
                    __syncthreads();
                }
            }
            grid.sync();
        }
        if (!blockIdx.x && !t) {
            if (ready_value) sequence = *ready_value;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(ready + b), "r"(sequence) : "memory");
        }
    }
}

// Wave 72: 128-row Resident-Y MXFP8 x MXFP4 W2 kernel (N_TILE=64, WarpEpi).
// Holds ALL 128 rows x 576 B of MXFP8 Y (73,728 B) in SMEM once per tile so W2
// weights are read ONCE (vs 2x in 64-row w2_tile_y) and Y is read 8x..16x (vs
// 40x in w2), with 4x4 warp-shuffle epilogue (0 SMEM transpose, 0 spills).
// Dynamic SMEM: 73,728 (Y) + 16,384 (2x W64) + 2,304 (sy) + 2,304 (2x sw64) = 94,720 B (92.5 KiB).
constexpr int YBytes128 = 128 * I;
constexpr int WStage64 = 64 * 128;
constexpr int WScale64 = 64 * (I / 32);
constexpr int TileYW72Bytes = YBytes128 + 2 * WStage64 + 128 * (I / 32) + 2 * WScale64;
static_assert(TileYW72Bytes == 94720);

V2_MOE_D uint4 ld_hint_u4_w72(const void* p, u64 h) {
    uint4 r;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(h) : "memory");
    return r;
}
V2_MOE_D void st_hint_u4_w72(void* p, uint4 v, u64 h) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(h) : "memory");
}
V2_MOE_D void st_wt_u4_w73(void* p, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
V2_MOE_D void st_hint_u2_w72(void* p, uint2 v, u64 h) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "l"(h) : "memory");
}
V2_MOE_D uint8_t mxfp8_scale_w72(float amax) {
    if (amax <= 0.0f) return uint8_t(0);
    float s = fmaxf(amax, 1e-30f) * (1.0f / 448.0f);
    u32 bits = __float_as_uint(s);
    int e = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return uint8_t(e);
}
V2_MOE_D float e8m0_inv_w72(uint8_t e) {
    if (e == 0u) return 0.0f;
    if (e >= 254u) return e == 255u ? __uint_as_float(0x7fc00000u) : __uint_as_float(0x00400000u);
    return __uint_as_float(u32(254u - e) << 23);
}
__host__ __device__ constexpr int mxfp8_rs_ss_w72(int bands) {
    return bands == 4 ? 48 : (bands == 8 ? 32 : 16);
}

template <int bands, bool Bf16Part, bool RsFp8>
__global__ __launch_bounds__(512, 1) void w2_tile_y_fp8_w72(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap w64,
    const __grid_constant__ CUtensorMap tail64, const byte* __restrict__ ys, const byte* __restrict__ ws,
    const Tile* tiles, const int* nt_dev, const int* pair, int rows, const float* __restrict__ shared,
    float* tmp, __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad, const byte* y_raw, int group) {
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[3], sbars[2];
    __shared__ int claim;
    __shared__ uint8_t s_sc[128][2];
    const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
    const int mq = warp >> 1, cq = warp & 1;
    const int m = mq * 16, n = cq * 32;
    const int nt = *nt_dev;
    constexpr int width = H / bands;
    byte* const stage_mem = data + YBytes128;
    auto sy = reinterpret_cast<uint16_t*>(stage_mem + 2 * WStage64);
    auto sw = sy + 128 * 9;
    const u32 base = sm(data), bar = sm(bars);
    const u64 kh = keep_hint(), ch = cold(), sh = stream_hint();
    byte* const tmpb = reinterpret_cast<byte*>(tmp);
    const size_t part_bytes = (size_t)group * (size_t)rows * 64u * (Bf16Part ? sizeof(__nv_bfloat16) : sizeof(float));
    int* flags = reinterpret_cast<int*>(tmpb + part_bytes);
    int* counters = flags + (size_t)group * rows;
    for (int i = blockIdx.x * 512 + t; i < group * rows; i += gridDim.x * 512) flags[i] = 0;
    if (!blockIdx.x && t < H / 64) counters[t] = 0;
    if (!t) {
        init(bar, 1);
        init(bar + 8, 1);
        init(bar + 16, 1);
        init(sm(sbars), 1);
        init(sm(sbars + 1), 1);
        publish();
    }
    grid.sync();
    const int rs_ss = mxfp8_rs_ss_w72(bands);
    const size_t rs_band_bytes = (size_t)loc_pad * (size_t)(width + rs_ss);
    byte* const mrb = reinterpret_cast<byte*>(mr);
    int iter = 0, yphase = 0, sphase = 0;
#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += group * 64) {
            const int slices = min(group, (width - start) / 64);
            const int epoch = (b * H + start) * K;
            for (;;) {
                if (!t) claim = atomicAdd(counters + (b * width + start) / 64, 1);
                __syncthreads();
                const int task = claim;
                __syncthreads();
                if (task >= nt) break;
                const Tile tile = tiles[task];
                const int first = tile.begin, cnt = tile.count;
                if (cnt <= 0) continue;
                const int pcs = (cnt + 31) >> 5;
                // Load all <=128 rows of Y once: K0..511 via TMA (4x 16 KiB slabs), K512..575 via cp16 (8 KiB).
                if (!t) {
                    expect(bar + 16, 4 * pcs * 32 * 128);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const u32 dst = base + k * 128 * 128;
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            if (p < pcs) tma(dst + p * 4096, y, 128 * k, first + p * 32, 0, bar + 16, ch);
                    }
                }
                if (t < cnt * 4) {
                    const int r = t >> 2, seg = t & 3;
                    cp16(base + 65536 + r * 64 + ((seg ^ (r & 3)) * 16),
                         y_raw + (size_t)(first + r) * I + 512 + seg * 16);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                for (int i = t; i < cnt * 9; i += 512)
                    sy[i] = reinterpret_cast<const uint16_t*>(ys)[(size_t)first * 9 + i];
                const int row_l = m + (l & 15);
                const int sig_l = pair[first + min(row_l, cnt - 1)];
#pragma unroll 1
                for (int slice = 0; slice < slices; ++slice) {
                    const int col = b * width + start + 64 * slice;
                    auto sc = sw + (slice & 1) * (WScale64 / 2);
                    auto stage = [&](int k) {
                        if (t) return;
                        const int s = (iter + k) & 1;
                        const u32 dst = base + YBytes128 + s * WStage64, fb = bar + s * 8;
                        expect(fb, (k == 4 ? 32 : 64) * 64);
                        if (k == 4) tma(dst, tail64, 0, col >> 1, tile.e, fb, sh);
                        else tma(dst, w64, 0, col, tile.e * 4 + k, fb, sh);
                    };
                    auto scales = [&](int sl) {
                        if (t) return;
                        expect(sm(&sbars[sl & 1]), WScale64);
                        const u32 dst = sm(sw) + (sl & 1) * WScale64;
                        const byte* src = ws + ((size_t)tile.e * H + b * width + start + sl * 64) * 18;
                        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                     "[%0], [%1], %2, [%3];" ::
                                     "r"(dst), "l"(src), "r"(WScale64), "r"(sm(&sbars[sl & 1])) : "memory");
                    };
                    stage(0);
                    stage(1);
                    if (!slice) {
                        scales(0);
                        asm volatile("cp.async.wait_group 0;" ::: "memory");
                        wait(bar + 16, yphase);
                        yphase ^= 1;
                    }
                    if (slice + 1 < slices) scales(slice + 1);
                    __syncthreads();
                    wait(sm(&sbars[slice & 1]), (sphase >> (slice & 1)) & 1);
                    sphase ^= 1 << (slice & 1);
                    Acc acc[4] = {};
#pragma unroll
                    for (int k = 0; k < 5; ++k) {
                        const int s = (iter + k) & 1;
                        const u32 buf = base + YBytes128 + s * WStage64;
                        wait(bar + 8 * s, ((iter + k) / 2) & 1);
                        if (m < cnt) {
#pragma unroll
                            for (int j = 0; j < (k == 4 ? 2 : 4); ++j) {
                                const int yr = m + (l & 15);
                                const int seg_y = (2 * j + (l >> 4)) ^ (l & (k == 4 ? 3 : 7));
                                const uint4 a = (k == 4)
                                    ? x4(base + 65536 + yr * 64 + seg_y * 16)
                                    : x4(base + k * 16384 + yr * 128 + seg_y * 16);
                                const int si = 2 * k + (j >> 1);
                                int sr = m + g + (q & 1) * 8;
                                if (sr >= cnt) sr = cnt - 1;
                                const u32 sa = sy[sr * 9 + si];
#pragma unroll
                                for (int c = 0; c < 4; c += 2) {
                                    const int row = n + c * 8 + (l & 7) + (l >> 4) * 8;
                                    const int wr = (k == 4) ? (row >> 1) : row;
                                    const int seg = 2 * j + ((l >> 3) & 1) + ((k == 4) ? (row & 1) * 4 : 0);
                                    const uint4 v = w4(buf + wr * 128 + (seg ^ (wr & 7)) * 16);
                                    const int sb = (n + c * 8 + g) * 9 + si;
                                    mma(acc[c], a, v.x, v.y, sa, sc[sb], j & 1);
                                    mma(acc[c + 1], a, v.z, v.w, sa, sc[sb + 72], j & 1);
                                }
                            }
                        }
                        __syncthreads();
                        if (k < 3) stage(k + 2);
                    }
                    iter += 5;
                    // WarpEpi: 4x4 warp-shuffle transpose -> 8 contiguous cols/lane (zero SMEM transpose).
                    int* myflag = flags + (size_t)slice * rows + sig_l / K;
                    if (cq == 0 && l < 16 && row_l < cnt && (sig_l % K))
                        acquire(myflag, epoch + sig_l % K);
                    asm volatile("bar.sync %0, 64;" ::"r"(1 + mq) : "memory");
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int lrow = g + 8 * half;
                        const int rr = m + lrow;
                        const int idh = __shfl_sync(0xffffffffu, sig_l, lrow);
                        float2 a[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                            a[c] = make_float2(acc[c].d[2 * half], acc[c].d[2 * half + 1]);
#pragma unroll
                        for (int bb = 1; bb >= 0; --bb) {
                            const int msk = 1 << bb;
                            float2 old[4];
#pragma unroll
                            for (int c = 0; c < 4; ++c) old[c] = a[c];
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 src = old[c ^ msk];
                                float2 sh;
                                sh.x = __shfl_xor_sync(0xffffffffu, src.x, msk);
                                sh.y = __shfl_xor_sync(0xffffffffu, src.y, msk);
                                a[c] = (((c >> bb) & 1) != ((q >> bb) & 1)) ? sh : old[c];
                            }
                        }
                        float* fp_discard = nullptr;
                        if (rr < cnt) {
                            const int token = idh / K, ord = idh % K;
                            const int coloff = n + 8 * q;
                            if constexpr (Bf16Part) {
                                __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(tmpb) +
                                                     ((size_t)slice * rows + token) * 64 + coloff;
                                if (ord) {
                                    uint4 raw = ld_hint_u4_w72(ptr, kh);
                                    __nv_bfloat162 p0, p1, p2, p3;
                                    memcpy(&p0, &raw.x, 4); memcpy(&p1, &raw.y, 4);
                                    memcpy(&p2, &raw.z, 4); memcpy(&p3, &raw.w, 4);
                                    float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                                    float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
                                    a[0].x += f0.x; a[0].y += f0.y;
                                    a[1].x += f1.x; a[1].y += f1.y;
                                    a[2].x += f2.x; a[2].y += f2.y;
                                    a[3].x += f3.x; a[3].y += f3.y;
                                }
                                if (ord == K - 1) {
                                    if (shared) {
                                        float4 z0 = read4(shared + (size_t)token * H + col + coloff, ch);
                                        float4 z1 = read4(shared + (size_t)token * H + col + coloff + 4, ch);
                                        a[0].x += z0.x; a[0].y += z0.y; a[1].x += z0.z; a[1].y += z0.w;
                                        a[2].x += z1.x; a[2].y += z1.y; a[3].x += z1.z; a[3].y += z1.w;
                                    }
                                    if constexpr (RsFp8) {
                                        float amax = 0.f;
#pragma unroll
                                        for (int c = 0; c < 4; ++c)
                                            amax = fmaxf(amax, fmaxf(fabsf(a[c].x), fabsf(a[c].y)));
                                        const unsigned qmask = 15u << (l & 28);
                                        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1, 4));
                                        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2, 4));
                                        const uint8_t scb = mxfp8_scale_w72(amax);
                                        const float inv = e8m0_inv_w72(scb);
                                        const u32 w0 = u32(fp8(a[0].x * inv, a[0].y * inv)) |
                                                       (u32(fp8(a[1].x * inv, a[1].y * inv)) << 16);
                                        const u32 w1 = u32(fp8(a[2].x * inv, a[2].y * inv)) |
                                                       (u32(fp8(a[3].x * inv, a[3].y * inv)) << 16);
                                        int owner = 0, lrow2 = 0;
                                        w2_scatter_owner_local(rmap, token, owner, lrow2);
                                        byte* bbase = mrb + (size_t)(owner * bands + b) * rs_band_bytes;
                                        st_hint_u2_w72(bbase + (size_t)lrow2 * width + start + slice * 64 + coloff,
                                                       make_uint2(w0, w1), ch);
                                        if (q == 0) s_sc[rr][cq] = scb;
                                    } else {
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        const size_t pos = w2_scatter_bf16_index(
                                            rmap, token, bands, b, loc_pad, width, start + slice * 64 + coloff);
                                        st_hint_u4_w72(mr + pos, bits, ch);
                                    }
                                } else {
                                    struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                    Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                               __floats2bfloat162_rn(a[1].x, a[1].y)};
                                    Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                               __floats2bfloat162_rn(a[3].x, a[3].y)};
                                    uint4 bits;
                                    memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                    st_hint_u4_w72(ptr, bits, kh);
                                }
                            } else {
                                float* ptr = tmp + ((size_t)slice * rows + token) * 64 + coloff;
                                if (ord) {
                                    float4 p0 = read4(ptr, kh);
                                    float4 p1 = read4(ptr + 4, kh);
                                    a[0].x += p0.x; a[0].y += p0.y; a[1].x += p0.z; a[1].y += p0.w;
                                    a[2].x += p1.x; a[2].y += p1.y; a[3].x += p1.z; a[3].y += p1.w;
                                }
                                if (ord == K - 1) {
                                    fp_discard = ptr;
                                    if (shared) {
                                        float4 z0 = read4(shared + (size_t)token * H + col + coloff, ch);
                                        float4 z1 = read4(shared + (size_t)token * H + col + coloff + 4, ch);
                                        a[0].x += z0.x; a[0].y += z0.y; a[1].x += z0.z; a[1].y += z0.w;
                                        a[2].x += z1.x; a[2].y += z1.y; a[3].x += z1.z; a[3].y += z1.w;
                                    }
                                    if constexpr (RsFp8) {
                                        float amax = 0.f;
#pragma unroll
                                        for (int c = 0; c < 4; ++c)
                                            amax = fmaxf(amax, fmaxf(fabsf(a[c].x), fabsf(a[c].y)));
                                        const unsigned qmask = 15u << (l & 28);
                                        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1, 4));
                                        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2, 4));
                                        const uint8_t scb = mxfp8_scale_w72(amax);
                                        const float inv = e8m0_inv_w72(scb);
                                        const u32 w0 = u32(fp8(a[0].x * inv, a[0].y * inv)) |
                                                       (u32(fp8(a[1].x * inv, a[1].y * inv)) << 16);
                                        const u32 w1 = u32(fp8(a[2].x * inv, a[2].y * inv)) |
                                                       (u32(fp8(a[3].x * inv, a[3].y * inv)) << 16);
                                        int owner = 0, lrow2 = 0;
                                        w2_scatter_owner_local(rmap, token, owner, lrow2);
                                        byte* bbase = mrb + (size_t)(owner * bands + b) * rs_band_bytes;
                                        st_hint_u2_w72(bbase + (size_t)lrow2 * width + start + slice * 64 + coloff,
                                                       make_uint2(w0, w1), ch);
                                        if (q == 0) s_sc[rr][cq] = scb;
                                    } else {
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        const size_t pos = w2_scatter_bf16_index(
                                            rmap, token, bands, b, loc_pad, width, start + slice * 64 + coloff);
                                        st_hint_u4_w72(mr + pos, bits, ch);
                                    }
                                } else {
                                    write4(ptr, make_float4(a[0].x, a[0].y, a[1].x, a[1].y));
                                    write4(ptr + 4, make_float4(a[2].x, a[2].y, a[3].x, a[3].y));
                                }
                            }
                        }
                        __syncwarp();
                        if constexpr (!Bf16Part) {
                            if (fp_discard && q == 0)
                                asm volatile("discard.global.L2 [%0],128;" ::"l"(fp_discard) : "memory");
                        }
                    }
                    asm volatile("bar.sync %0, 64;" ::"r"(1 + mq) : "memory");
                    if constexpr (RsFp8) {
                        if (cq == 0 && l < 16 && row_l < cnt && (sig_l % K == K - 1)) {
                            const int token = sig_l / K;
                            int owner = 0, lrow2 = 0;
                            w2_scatter_owner_local(rmap, token, owner, lrow2);
                            byte* bbase = mrb + (size_t)(owner * bands + b) * rs_band_bytes;
                            byte* sptr = bbase + (size_t)loc_pad * width + (size_t)lrow2 * rs_ss +
                                         (size_t)(start + slice * 64) / 32;
                            const uint16_t sc2 = uint16_t(s_sc[row_l][0]) | (uint16_t(s_sc[row_l][1]) << 8);
                            asm volatile("st.global.L2::cache_hint.u16 [%0],%1,%2;"
                                         ::"l"(sptr), "h"(sc2), "l"(ch) : "memory");
                        }
                    }
                    if (cq == 0 && l < 16 && row_l < cnt) {
                        if (sig_l % K != K - 1) {
                            release(myflag, epoch + sig_l % K + 1);
                        } else if constexpr (Bf16Part) {
                            byte* dp = tmpb + ((size_t)slice * rows + (sig_l / K)) * 128u;
                            asm volatile("discard.global.L2 [%0],128;" ::"l"(dp) : "memory");
                        }
                    }
                    publish();
                    __syncthreads();
                }
            }
            grid.sync();
        }
        if (!blockIdx.x && !t) {
            if (ready_value) sequence = *ready_value;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(ready + b), "r"(sequence) : "memory");
        }
    }
}

// Wave 72 (Stage B / P1): 128-row Resident-Y MXFP8 x MXFP4 W2 kernel (N_TILE=128, K_STAGE=64, WarpEpi).
// - Resident Y (128 x 576 B = 73,728 B): 4x (128x128 SWIZZLE_128B) + 1x (128x64 SWIZZLE_64B) via 5-warp parallel TMA.
// - 2-stage K=64 W ring (2 x 128 x 64 B = 16,384 B): full N_TILE=128 -> 2x arithmetic intensity vs N_TILE=64, 1.00x W reads.
// - Continuous mbarrier K-loop (0 per-K __syncthreads(), per-thread early empty arrive, elect.sync TMA).
// - TmpMode: 0 = FP32_EXACT (0-ULP), 1 = BF16 (-0.00003 nats), 2 = BFP16_15B (15-bit signed mantissa + UE8M0/32-col, 0.000000 nats).
// Dynamic SMEM: 73,728 (Y) + 16,384 (2x W_K64) + 2,304 (sy) + 4,608 (2x sw128) = 97,024 B (94.75 KiB).
constexpr int WStage128K64 = 128 * 64;
constexpr int WScale128 = 128 * (I / 32);
constexpr int TileY128Bytes = YBytes128 + 2 * WStage128K64 + 128 * (I / 32) + 2 * WScale128;
static_assert(TileY128Bytes == 97024);

V2_MOE_D uint8_t bfp15_exp_w72(float amax) {
    if (amax <= 0.0f) return uint8_t(0);
    u32 bits = __float_as_uint(fmaxf(amax, 1e-30f));
    int e = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    return uint8_t(e);
}
V2_MOE_D float bfp15_decode_scale(uint8_t e) {
    if (e == 0u) return 0.0f;
    return __uint_as_float(u32(e) << 23) * (1.0f / 16384.0f);
}
V2_MOE_D float bfp15_encode_scale(uint8_t e) {
    if (e == 0u) return 0.0f;
    if (e >= 254u) return 0.0f;
    return __uint_as_float(u32(254u - e) << 23) * 16384.0f;
}
V2_MOE_D u32 pack_i16x2_w72(float lo, float hi, float inv) {
    int a = __float2int_rn(lo * inv);
    int b = __float2int_rn(hi * inv);
    a = max(-32767, min(32767, a));
    b = max(-32767, min(32767, b));
    return (u32(uint16_t(int16_t(a)))) | (u32(uint16_t(int16_t(b))) << 16);
}
V2_MOE_D void red_add_bf16x8(void* p, uint4 v, u64 hint) {
    asm volatile("red.global.L2::cache_hint.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(hint) : "memory");
}
V2_MOE_D uint4 add_shared_bf16x8(uint4 raw, const float* __restrict__ shared, int token, int col, u64 ch) {
    float4 z0 = read4(shared + (size_t)token * H + col, ch);
    float4 z1 = read4(shared + (size_t)token * H + col + 4, ch);
    __nv_bfloat162 p0, p1, p2, p3;
    memcpy(&p0, &raw.x, 4); memcpy(&p1, &raw.y, 4);
    memcpy(&p2, &raw.z, 4); memcpy(&p3, &raw.w, 4);
    float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
    float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
    p0 = __floats2bfloat162_rn(f0.x + z0.x, f0.y + z0.y);
    p1 = __floats2bfloat162_rn(f1.x + z0.z, f1.y + z0.w);
    p2 = __floats2bfloat162_rn(f2.x + z1.x, f2.y + z1.y);
    p3 = __floats2bfloat162_rn(f3.x + z1.z, f3.y + z1.w);
    memcpy(&raw.x, &p0, 4); memcpy(&raw.y, &p1, 4);
    memcpy(&raw.z, &p2, 4); memcpy(&raw.w, &p3, 4);
    return raw;
}

template <int bands, int TmpMode, int MrMode = 0>
__global__ __launch_bounds__(512, 1) void w2_tile_y_128(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap y_tail,
    const __grid_constant__ CUtensorMap w_u8, const __grid_constant__ CUtensorMap tail_u8,
    const byte* __restrict__ ys, const byte* __restrict__ ws,
    const Tile* tiles, const int* nt_dev, const int* pair, int rows, const float* __restrict__ shared,
    float* tmp, __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad, int group, const int* tile_offsets = nullptr,
    int cold_w = 0) {
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[5], sbars[2];
    __shared__ int claim;
    const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
    const int mq = warp >> 2, cq = warp & 3;
    const int m = mq * 32, n = cq * 32;
    const int nt = *nt_dev;
    constexpr int width = H / bands;
    byte* const stage_mem = data + YBytes128;
    auto sy = reinterpret_cast<uint16_t*>(stage_mem + 2 * WStage128K64);
    auto sw = sy + 128 * 9;
    const u32 base = sm(data), bar = sm(bars);
    const u64 kh = keep_hint(), ch = cold(), sh = stream_hint(), hc = half_cold();
    byte* const tmpb = reinterpret_cast<byte*>(tmp);
    const size_t part_bytes = (size_t)group * (size_t)rows * 128u *
                              ((TmpMode == 0 || TmpMode == 3) ? sizeof(float) : sizeof(uint16_t));
    uint8_t* exp_arr = (TmpMode == 2) ? (tmpb + part_bytes) : nullptr;
    const size_t exp_bytes = (TmpMode == 2) ? (((size_t)group * (size_t)rows * 4u + 15u) & ~size_t(15u)) : 0u;
    int* flags = reinterpret_cast<int*>(tmpb + part_bytes + exp_bytes);
    int* counters = (TmpMode == 3 || TmpMode == 4) ? flags : (flags + (size_t)group * rows);
    if constexpr (TmpMode == 3) {
        const size_t init4 = (size_t)group * (size_t)rows * 32u;
        for (size_t i = (size_t)blockIdx.x * 512u + t; i < init4; i += (size_t)gridDim.x * 512u)
            write4(tmp + i * 4, make_float4(0.f, 0.f, 0.f, 0.f));
    } else if constexpr (TmpMode == 4) {
        const size_t n4 = part_bytes >> 4;
        uint4* z = reinterpret_cast<uint4*>(tmpb);
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (size_t i = (size_t)blockIdx.x * 512u + t; i < n4; i += (size_t)gridDim.x * 512u)
            st_hint_u4_w72(z + i, zero4, kh);
    } else {
        for (int i = blockIdx.x * 512 + t; i < group * rows; i += gridDim.x * 512) flags[i] = 0;
    }
    if (!blockIdx.x && t < H / 128) counters[t] = 0;
    if (!t) {
        init(bar, 1);
        init(bar + 8, 1);
        init(bar + 16, 512);
        init(bar + 24, 512);
        init(bar + 32, 5);
        init(sm(sbars), 1);
        init(sm(sbars + 1), 1);
        publish();
    }
    grid.sync();
    int iter = 0, yphase = 0, sphase = 0;
#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += group * 128) {
            const int slices = min(group, (width - start) / 128);
            const int epoch = (b * H + start) * K;
            for (;;) {
                if (!t) claim = atomicAdd(counters + (b * width + start) / 128, 1);
                __syncthreads();
                const int cidx = claim;
                __syncthreads();
                int t_begin, t_end;
                if (tile_offsets) {
                    if (cidx >= E) break;
                    t_begin = tile_offsets[cidx];
                    t_end = tile_offsets[cidx + 1];
                    if (t_begin >= t_end) continue;
                } else {
                    if (cidx >= nt) break;
                    t_begin = cidx;
                    t_end = cidx + 1;
                }
                for (int ti = t_begin; ti < t_end; ++ti) {
                const Tile tile = tiles[ti];
                const int first = tile.begin, cnt = tile.count;
                if (cnt <= 0) continue;
                const bool last_exp = (ti + 1 >= nt) || (tiles[ti + 1].e != tile.e);
                const u64 w_hint = tile_offsets ? ((ti + 1 < t_end) ? kh : ch)
                                 : (cold_w == 2 ? ch
                                 : (cold_w == 3 ? (last_exp ? ch : hc)
                                 : (cold_w == 1 && last_exp ? ch : sh)));
                const int pcs = (cnt + 31) >> 5;
                // 5-warp parallel TMA load of all <=128 rows of Y (K0..511 SWIZZLE_128B + K512..575 SWIZZLE_64B).
                if (warp < 5 && elect_one()) {
                    const u32 yb = bar + 32;
                    if (warp < 4) {
                        expect(yb, pcs * 32 * 128);
                        const u32 dst = base + warp * 16384;
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            if (p < pcs) tma(dst + p * 4096, y, 128 * warp, first + p * 32, 0, yb, ch);
                    } else {
                        expect(yb, pcs * 32 * 64);
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            if (p < pcs) tma(base + 65536 + p * 2048, y_tail, 512, first + p * 32, 0, yb, ch);
                    }
                }
                for (int i = t; i < cnt * 9; i += 512)
                    sy[i] = reinterpret_cast<const uint16_t*>(ys)[(size_t)first * 9 + i];
                const int row_l = m + l;
                const int sig_l = pair[first + min(row_l, cnt - 1)];
                auto stage_w = [&](int sl, int k, int it_base) {
                    const int s = (it_base + k) & 1;
                    const u32 dst = base + YBytes128 + s * WStage128K64, fb = bar + s * 8;
                    const int ccol = b * width + start + 128 * sl;
                    if (k == 4) {
                        expect(fb, 4096);
                        tma(dst, tail_u8, 0, ccol >> 1, tile.e, fb, w_hint);
                    } else {
                        expect(fb, 8192);
                        tma(dst, w_u8, 0, ccol, tile.e * 4 + k, fb, w_hint);
                    }
                };
                auto scales = [&](int sl) {
                    expect(sm(&sbars[sl & 1]), WScale128);
                    const u32 dst = sm(sw) + (sl & 1) * WScale128;
                    const byte* src = ws + ((size_t)tile.e * H + b * width + start + sl * 128) * 18;
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1], %2, [%3];" ::
                                 "r"(dst), "l"(src), "r"(WScale128), "r"(sm(&sbars[sl & 1])) : "memory");
                };
                if (warp == 0 && elect_one()) {
                    stage_w(0, 0, iter);
                    stage_w(0, 1, iter);
                    scales(0);
                }
                wait(bar + 32, yphase);
                yphase ^= 1;
                __syncthreads();
#pragma unroll 1
                for (int slice = 0; slice < slices; ++slice) {
                    const int col = b * width + start + 128 * slice;
                    auto sc = sw + (slice & 1) * (WScale128 / 2);
                    if (slice + 1 < slices && warp == 0 && elect_one()) scales(slice + 1);
                    wait(sm(&sbars[slice & 1]), (sphase >> (slice & 1)) & 1);
                    sphase ^= 1 << (slice & 1);
                    Acc acc[2][4] = {};
#pragma unroll
                    for (int k = 0; k < 5; ++k) {
                        const int s = (iter + k) & 1;
                        const byte* const buf_ptr = stage_mem + s * WStage128K64;
                        wait(bar + 8 * s, ((iter + k) >> 1) & 1);
                        if (m < cnt) {
                            const int nj = (k == 4) ? 2 : 4;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (j >= nj) break;
                                uint4 a[2];
                                if (k == 4) {
                                    const int chunk_y = 2 * j + (l >> 4);
#pragma unroll
                                    for (int r = 0; r < 2; ++r) {
                                        const int yr = m + 16 * r + (l & 15);
                                        a[r] = x4(base + 65536 + swz64(yr, chunk_y));
                                    }
                                } else {
                                    const int off_y = (m + (l & 15)) * 128 + ((2 * j + (l >> 4)) ^ (l & 7)) * 16;
#pragma unroll
                                    for (int r = 0; r < 2; ++r)
                                        a[r] = x4(base + k * 16384 + off_y + r * 16 * 128);
                                }
                                // Zero-shuffle conflict-free LDS.U16 directly from SWIZZLE_64B SMEM (0/128 diffs).
                                uint16_t s0[4], s1[4];
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    const int row = n + c * 8 + g;
                                    const byte* wp = (k == 4)
                                        ? (buf_ptr + swz64(row >> 1, j + (row & 1) * 2))
                                        : (buf_ptr + swz64(row, j));
                                    s0[c] = *reinterpret_cast<const uint16_t*>(wp + 2 * q);
                                    s1[c] = *reinterpret_cast<const uint16_t*>(wp + 8 + 2 * q);
                                }
                                const int si = 2 * k + (j >> 1);
                                u32 sb[4];
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    sb[c] = sc[(n + c * 8 + g) * 9 + si];
                                }
                                if (j == nj - 1) arrive(bar + 16 + 8 * s);
                                u32 sa[2];
#pragma unroll
                                for (int r = 0; r < 2; ++r) {
                                    int sr = m + 16 * r + g + (q & 1) * 8;
                                    if (sr >= cnt) sr = cnt - 1;
                                    sa[r] = sy[sr * 9 + si];
                                }
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    const u32 w0 = expand_u16_to_w(s0[c]);
                                    const u32 w1 = expand_u16_to_w(s1[c]);
                                    mma(acc[0][c], a[0], w0, w1, sa[0], sb[c], j & 1);
                                    mma(acc[1][c], a[1], w0, w1, sa[1], sb[c], j & 1);
                                }
                            }
                        } else {
                            arrive(bar + 16 + 8 * s);
                        }
                        if (warp == 0 && elect_one()) {
                            if (k < 3) {
                                wait(bar + 16 + 8 * s, ((iter + k) >> 1) & 1);
                                stage_w(slice, k + 2, iter);
                            } else if (slice + 1 < slices) {
                                wait(bar + 16 + 8 * s, ((iter + k) >> 1) & 1);
                                stage_w(slice + 1, k - 3, iter + 5);
                            }
                        }
                    }
                    iter += 5;
                    if constexpr (TmpMode == 4) {
                        // Wave 72-r13 (K6): 4-instr 4x4 quad-transpose + 16B v4.bf16x2 hardware atomic.
                        // Zero acquire spin-waits, zero bar.sync 128, zero random C2C mr scatter.
                        __nv_bfloat16* const tmp_bf16 = reinterpret_cast<__nv_bfloat16*>(tmpb);
                        const int chunk_cols = slices * 128;
                        const unsigned qmask = 15u << (l & 28);
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                const int lrow = g + 16 * r + 8 * half;
                                const int rr = m + lrow;
                                const int idh = __shfl_sync(0xffffffffu, sig_l, lrow);
                                u32 p[4];
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    __nv_bfloat162 vv = __floats2bfloat162_rn(
                                        acc[r][c].d[2 * half + 0], acc[r][c].d[2 * half + 1]);
                                    memcpy(&p[c], &vv, 4);
                                }
                                {
                                    u32 t0 = (q & 2) ? p[0] : p[2];
                                    u32 t1 = (q & 2) ? p[1] : p[3];
                                    u32 s0 = __shfl_xor_sync(qmask, t0, 2, 4);
                                    u32 s1 = __shfl_xor_sync(qmask, t1, 2, 4);
                                    if (!(q & 2)) { p[2] = s0; p[3] = s1; } else { p[0] = s0; p[1] = s1; }
                                }
                                {
                                    u32 u0 = (q & 1) ? p[0] : p[1];
                                    u32 u1 = (q & 1) ? p[2] : p[3];
                                    u32 r0 = __shfl_xor_sync(qmask, u0, 1, 4);
                                    u32 r1 = __shfl_xor_sync(qmask, u1, 1, 4);
                                    if (!(q & 1)) { p[1] = r0; p[3] = r1; } else { p[0] = r0; p[2] = r1; }
                                }
                                if (rr < cnt) {
                                    const int token = idh / K;
                                    __nv_bfloat16* dst = tmp_bf16 + (size_t)token * (size_t)chunk_cols +
                                                         (size_t)slice * 128u + n + 8 * q;
                                    red_add_bf16x8(dst, make_uint4(p[0], p[1], p[2], p[3]), kh);
                                }
                            }
                        }
                        if (slice == slices - 1) __syncthreads();
                    } else if constexpr (TmpMode == 3) {
                        // Wave 72 Lock-Free Resident-Y Atomic FP32 Epilogue: zero acquire spin-wait,
                        // zero WarpEpi shuffles, zero bar.sync, full FP32 accumulation (0.0000 NLL).
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                const int lrow = g + 16 * r + 8 * half;
                                const int rr = m + lrow;
                                const int idh = __shfl_sync(0xffffffffu, sig_l, lrow);
                                if (rr < cnt) {
                                    const int token = idh / K;
                                    float* base_t = tmp + ((size_t)slice * rows + token) * 128u + n + 2 * q;
#pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        red_add2(base_t + c * 8,
                                                 acc[r][c].d[2 * half + 0],
                                                 acc[r][c].d[2 * half + 1]);
                                    }
                                }
                            }
                        }
                        if (slice == slices - 1) __syncthreads();
                    } else {
                    // WarpEpi: 4x4 warp-shuffle transpose, 128-thread per-mq group sync.
                    int* myflag = flags + (size_t)slice * rows + sig_l / K;
                    if (cq == 0 && row_l < cnt && (sig_l % K))
                        acquire(myflag, epoch + sig_l % K);
                    asm volatile("bar.sync %0, 128;" ::"r"(1 + mq) : "memory");
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int lrow = g + 16 * r + 8 * half;
                            const int rr = m + lrow;
                            const int idh = __shfl_sync(0xffffffffu, sig_l, lrow);
                            float2 a[4];
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                a[c] = make_float2(acc[r][c].d[2 * half], acc[r][c].d[2 * half + 1]);
#pragma unroll
                            for (int bb = 1; bb >= 0; --bb) {
                                const int msk = 1 << bb;
                                float2 old[4];
#pragma unroll
                                for (int c = 0; c < 4; ++c) old[c] = a[c];
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    const float2 src = old[c ^ msk];
                                    float2 sh;
                                    sh.x = __shfl_xor_sync(0xffffffffu, src.x, msk);
                                    sh.y = __shfl_xor_sync(0xffffffffu, src.y, msk);
                                    a[c] = (((c >> bb) & 1) != ((q >> bb) & 1)) ? sh : old[c];
                                }
                            }
                            float* fp_discard = nullptr;
                            if (rr < cnt) {
                                const int token = idh / K, ord = idh % K;
                                const int coloff = n + 8 * q;
                                if constexpr (TmpMode == 0) {
                                    float* ptr = tmp + ((size_t)slice * rows + token) * 128 + coloff;
                                    if (ord) {
                                        float4 p0 = read4(ptr, kh);
                                        float4 p1 = read4(ptr + 4, kh);
                                        a[0].x += p0.x; a[0].y += p0.y; a[1].x += p0.z; a[1].y += p0.w;
                                        a[2].x += p1.x; a[2].y += p1.y; a[3].x += p1.z; a[3].y += p1.w;
                                    }
                                    if (ord == K - 1) {
                                        fp_discard = ptr;
                                        if (shared) {
                                            float4 z0 = read4(shared + (size_t)token * H + col + coloff, ch);
                                            float4 z1 = read4(shared + (size_t)token * H + col + coloff + 4, ch);
                                            a[0].x += z0.x; a[0].y += z0.y; a[1].x += z0.z; a[1].y += z0.w;
                                            a[2].x += z1.x; a[2].y += z1.y; a[3].x += z1.z; a[3].y += z1.w;
                                        }
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        const size_t pos = w2_scatter_bf16_index(
                                            rmap, token, bands, b, loc_pad, width, start + slice * 128 + coloff);
                                        st_hint_u4_w72(mr + pos, bits, ch);
                                    } else {
                                        write4(ptr, make_float4(a[0].x, a[0].y, a[1].x, a[1].y));
                                        write4(ptr + 4, make_float4(a[2].x, a[2].y, a[3].x, a[3].y));
                                    }
                                } else if constexpr (TmpMode == 1) {
                                    __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(tmpb) +
                                                         ((size_t)slice * rows + token) * 128 + coloff;
                                    if (ord) {
                                        uint4 raw = ld_hint_u4_w72(ptr, kh);
                                        __nv_bfloat162 p0, p1, p2, p3;
                                        memcpy(&p0, &raw.x, 4); memcpy(&p1, &raw.y, 4);
                                        memcpy(&p2, &raw.z, 4); memcpy(&p3, &raw.w, 4);
                                        float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                                        float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
                                        a[0].x += f0.x; a[0].y += f0.y; a[1].x += f1.x; a[1].y += f1.y;
                                        a[2].x += f2.x; a[2].y += f2.y; a[3].x += f3.x; a[3].y += f3.y;
                                    }
                                    if constexpr (MrMode == 2) {
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        st_hint_u4_w72(ptr, bits, kh);
                                    } else if (ord == K - 1) {
                                        if (shared) {
                                            float4 z0 = read4(shared + (size_t)token * H + col + coloff, ch);
                                            float4 z1 = read4(shared + (size_t)token * H + col + coloff + 4, ch);
                                            a[0].x += z0.x; a[0].y += z0.y; a[1].x += z0.z; a[1].y += z0.w;
                                            a[2].x += z1.x; a[2].y += z1.y; a[3].x += z1.z; a[3].y += z1.w;
                                        }
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        const size_t pos = w2_scatter_bf16_index(
                                            rmap, token, bands, b, loc_pad, width, start + slice * 128 + coloff);
                                        if constexpr (MrMode == 1) st_wt_u4_w73(mr + pos, bits);
                                        else st_hint_u4_w72(mr + pos, bits, ch);
                                    } else {
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        st_hint_u4_w72(ptr, bits, kh);
                                    }
                                } else {
                                    // TmpMode == 2: BFP16_15B (15-bit signed mantissa + UE8M0 per 32-col quad)
                                    int16_t* ptr = reinterpret_cast<int16_t*>(tmpb) +
                                                   ((size_t)slice * rows + token) * 128 + coloff;
                                    uint8_t* eptr = exp_arr + ((size_t)slice * rows + token) * 4 + cq;
                                    if (ord) {
                                        const float sc_prev = bfp15_decode_scale(*eptr);
                                        uint4 raw = ld_hint_u4_w72(ptr, kh);
                                        const int16_t* iv = reinterpret_cast<const int16_t*>(&raw);
                                        a[0].x += float(iv[0]) * sc_prev; a[0].y += float(iv[1]) * sc_prev;
                                        a[1].x += float(iv[2]) * sc_prev; a[1].y += float(iv[3]) * sc_prev;
                                        a[2].x += float(iv[4]) * sc_prev; a[2].y += float(iv[5]) * sc_prev;
                                        a[3].x += float(iv[6]) * sc_prev; a[3].y += float(iv[7]) * sc_prev;
                                    }
                                    if (ord == K - 1) {
                                        if (shared) {
                                            float4 z0 = read4(shared + (size_t)token * H + col + coloff, ch);
                                            float4 z1 = read4(shared + (size_t)token * H + col + coloff + 4, ch);
                                            a[0].x += z0.x; a[0].y += z0.y; a[1].x += z0.z; a[1].y += z0.w;
                                            a[2].x += z1.x; a[2].y += z1.y; a[3].x += z1.z; a[3].y += z1.w;
                                        }
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        const size_t pos = w2_scatter_bf16_index(
                                            rmap, token, bands, b, loc_pad, width, start + slice * 128 + coloff);
                                        st_hint_u4_w72(mr + pos, bits, ch);
                                    } else {
                                        float amax = 0.f;
#pragma unroll
                                        for (int c = 0; c < 4; ++c)
                                            amax = fmaxf(amax, fmaxf(fabsf(a[c].x), fabsf(a[c].y)));
                                        const unsigned qmask = 15u << (l & 28);
                                        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1, 4));
                                        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2, 4));
                                        const uint8_t en = bfp15_exp_w72(amax);
                                        const float inv = bfp15_encode_scale(en);
                                        uint4 bits;
                                        bits.x = pack_i16x2_w72(a[0].x, a[0].y, inv);
                                        bits.y = pack_i16x2_w72(a[1].x, a[1].y, inv);
                                        bits.z = pack_i16x2_w72(a[2].x, a[2].y, inv);
                                        bits.w = pack_i16x2_w72(a[3].x, a[3].y, inv);
                                        st_hint_u4_w72(ptr, bits, kh);
                                        if (q == 0) *eptr = en;
                                    }
                                }
                            }
                            __syncwarp();
                            if constexpr (TmpMode == 0) {
                                if (fp_discard && q == 0)
                                    asm volatile("discard.global.L2 [%0],128;" ::"l"(fp_discard) : "memory");
                            }
                        }
                    }
                    asm volatile("bar.sync %0, 128;" ::"r"(1 + mq) : "memory");
                    if (cq == 0 && row_l < cnt) {
                        if (sig_l % K != K - 1) {
                            release(myflag, epoch + sig_l % K + 1);
                        } else if constexpr (TmpMode != 0 && !(TmpMode == 1 && MrMode == 2)) {
                            // Discard dead 256 B partial row from L2 so dirty partials never write back to DRAM.
                            byte* dp = tmpb + ((size_t)slice * rows + (sig_l / K)) * 256u;
                            asm volatile("discard.global.L2 [%0],128;" ::"l"(dp) : "memory");
                            asm volatile("discard.global.L2 [%0],128;" ::"l"(dp + 128) : "memory");
                        }
                    }
                    if constexpr (MrMode == 0) {
                        publish();
                        if (slice == slices - 1) __syncthreads();
                    }
                    } // end if constexpr (TmpMode != 3)
                }
                } // end for (int ti = t_begin; ti < t_end; ++ti)
            }
            if constexpr (TmpMode == 4) {
                __threadfence();
                grid.sync();
                __nv_bfloat16* const tmp_bf16 = reinterpret_cast<__nv_bfloat16*>(tmpb);
                const int chunk_cols = slices * 128;
                const bool last_pass = (b == bands - 1) && (start + group * 128 >= width);
                const u32 vecs_per_row = u32(chunk_cols >> 3);
                const u32 total_v = u32(rows) * vecs_per_row;
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                const u32 step = u32(gridDim.x) * 512u;
                const u32 n_iters = (total_v + step - 1u) / step;
                for (u32 it = 0; it < n_iters; ++it) {
                    const u32 idx = it * step + u32(blockIdx.x) * 512u + u32(t);
                    __nv_bfloat16* tptr_disc = nullptr;
                    if (idx < total_v) {
                        const u32 rord = idx / vecs_per_row;
                        const int vcol = int(idx - rord * vecs_per_row);
                        const int lcol = vcol << 3;
                        int token;
                        size_t pos;
                        if (rmap.balanced) {
                            const int owner = int(rord / u32(loc_pad));
                            const int lrow  = int(rord - u32(owner) * u32(loc_pad));
                            token = (lrow << 2) + owner;
                            pos = ((size_t)(owner * bands + b) * (size_t)loc_pad + (size_t)lrow) * (size_t)width +
                                  (size_t)(start + lcol);
                        } else {
                            token = int(rord);
                            pos = w2_scatter_bf16_index(rmap, token, bands, b, loc_pad, width, start + lcol);
                        }
                        __nv_bfloat16* tptr = tmp_bf16 + (size_t)token * (size_t)chunk_cols + lcol;
                        uint4 raw = ld_hint_u4_w72(tptr, last_pass ? ch : kh);
                        if (shared) raw = add_shared_bf16x8(raw, shared, token, b * width + start + lcol, ch);
                        st_hint_u4_w72(mr + pos, raw, ch);
                        if (!last_pass) st_hint_u4_w72(tptr, zero4, kh);
                        else if ((vcol & 7) == 0) tptr_disc = tptr;
                    }
                    if (last_pass) {
                        __syncwarp();
                        if (tptr_disc) asm volatile("discard.global.L2 [%0],128;" :: "l"(tptr_disc) : "memory");
                    }
                }
                __threadfence();
                grid.sync();
            } else if constexpr (TmpMode == 3) {
                __threadfence();
                grid.sync();
                const size_t total4 = (size_t)slices * (size_t)rows * 32u;
                for (size_t i = (size_t)blockIdx.x * 512u + t; i < total4; i += (size_t)gridDim.x * 512u) {
                    const size_t ridx = i >> 5;
                    const int c4 = int(i & 31u);
                    const int slice_i = int(ridx / (size_t)rows);
                    const int token = int(ridx - (size_t)slice_i * (size_t)rows);
                    const int local_col = c4 << 2;
                    const int col = b * width + start + slice_i * 128 + local_col;
                    float4 a = read4(tmp + i * 4, kh);
                    if (shared) {
                        float4 z = read4(shared + (size_t)token * H + col, ch);
                        a.x += z.x; a.y += z.y; a.z += z.z; a.w += z.w;
                    }
                    struct alignas(8) Pack { __nv_bfloat162 x, y; };
                    Pack vv = {__floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w)};
                    u64 bits;
                    memcpy(&bits, &vv, sizeof(bits));
                    const size_t pos = w2_scatter_bf16_index(
                        rmap, token, bands, b, loc_pad, width, start + slice_i * 128 + local_col);
                    asm volatile("st.global.L2::cache_hint.u64 [%0],%1,%2;" :: "l"(mr + pos), "l"(bits), "l"(ch) : "memory");
                    write4(tmp + i * 4, make_float4(0.f, 0.f, 0.f, 0.f));
                }
                __threadfence();
                grid.sync();
            } else if constexpr (TmpMode == 1 && MrMode == 2) {
                // Wave 73-r29 (0-BIT exact TY=7): 100% coalesced 512B warp-burst WT linear drain
                // tmp -> mr (zero random 64B C2C scatter / zero L2 RFO) + immediate L2 discard.
                __threadfence();
                grid.sync();
                __nv_bfloat16* const tmp_bf16 = reinterpret_cast<__nv_bfloat16*>(tmpb);
                const int chunk_cols = slices * 128;
                const u32 vecs_per_row = u32(chunk_cols >> 3);
                const u32 total_v = u32(rows) * vecs_per_row;
                const u32 step = u32(gridDim.x) * 512u;
                const u32 n_iters = (total_v + step - 1u) / step;
                for (u32 it = 0; it < n_iters; ++it) {
                    const u32 idx = it * step + u32(blockIdx.x) * 512u + u32(t);
                    __nv_bfloat16* tptr_disc = nullptr;
                    if (idx < total_v) {
                        const u32 rord = idx / vecs_per_row;
                        const int vcol = int(idx - rord * vecs_per_row);
                        const int lcol = vcol << 3;
                        const int owner = int(rord / u32(loc_pad));
                        const int lrow = int(rord - u32(owner) * u32(loc_pad));
                        const int token = (lrow << 2) + owner;
                        const int slice_i = lcol >> 7;
                        const int col_in_slice = lcol & 127;
                        __nv_bfloat16* tptr = tmp_bf16 +
                            ((size_t)slice_i * (size_t)rows + (size_t)token) * 128u + (size_t)col_in_slice;
                        const uint4 raw = ld_hint_u4_w72(tptr, ch);
                        const size_t pos =
                            ((size_t)(owner * bands + b) * (size_t)loc_pad + (size_t)lrow) * (size_t)width +
                            (size_t)(start + lcol);
                        st_wt_u4_w73(mr + pos, raw);
                        if ((vcol & 7) == 0) tptr_disc = tptr;
                    }
                    __syncwarp();
                    if (tptr_disc) asm volatile("discard.global.L2 [%0],128;" :: "l"(tptr_disc) : "memory");
                }
                __threadfence();
                grid.sync();
            } else {
                grid.sync();
            }
        }
        if (!blockIdx.x && !t) {
            if (ready_value) sequence = *ready_value;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(ready + b), "r"(sequence) : "memory");
        }
    }
}

// Wave 73-r37: 0-BIT Exact High-Throughput TY=7 (TmpMode=1) W2 Kernel (DSV41_W73_W2_FAST=1).
// Verified 0/83,886,080 bit diffs vs w2_tile_y_128<bands, 1>, REG<=128, STACK:0:
//   1. 4-op expand_u16_to_w_fast (SHL+SHL+PRMT+AND vs 6-op) + hoisted sa/sb per 2-j pair
//   2. Inter-tile TMA prefetch (pre-claim next tile at slice=slices-1, overlap 73.7 KiB Y +
//      16 KiB W + 2.3 KiB sw + sy behind slice=slices-1 epilogue)
//   3. 32-SHFL 4x4 quad-transpose BEFORE acquire/bar + packed tok|ord (0 div/mod in 5-slice loop)
//   4. 4x L2 MLP back-to-back ld_hint_u4_w72 loads + dead __syncwarp()/publish() removed
//   5. Compile-time HasShared specialization (eliminates cold shared branch on all V2 prefill layers)
template <int bands, bool HasShared>
__global__ __launch_bounds__(512, 1) void w2_tile_y_128_fast(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap y_tail,
    const __grid_constant__ CUtensorMap w_u8, const __grid_constant__ CUtensorMap tail_u8,
    const byte* __restrict__ ys, const byte* __restrict__ ws,
    const Tile* tiles, const int* nt_dev, const int* pair, int rows, const float* __restrict__ shared,
    float* tmp, __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad, int group, int cold_w) {
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[5], sbars[2];
    __shared__ int claim, next_claim;
    const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
    const int mq = warp >> 2, cq = warp & 3;
    const int m = mq * 32, n = cq * 32;
    const int nt = *nt_dev;
    constexpr int width = H / bands;

    byte* const stage_mem = data + YBytes128;
    auto sy = reinterpret_cast<uint16_t*>(stage_mem + 2 * WStage128K64);
    auto sw = sy + 128 * 9;
    const u32 base = sm(data), bar = sm(bars);
    const u64 kh = keep_hint(), ch = cold(), sh = stream_hint(), hc = half_cold();
    byte* const tmpb = reinterpret_cast<byte*>(tmp);
    const size_t part_bytes = (size_t)group * (size_t)rows * 128u * sizeof(uint16_t);
    int* flags = reinterpret_cast<int*>(tmpb + part_bytes);
    int* counters = flags + (size_t)group * rows;
    for (int i = blockIdx.x * 512 + t; i < group * rows; i += gridDim.x * 512) flags[i] = 0;
    if (!blockIdx.x && t < H / 128) counters[t] = 0;
    if (!t) {
        init(bar, 1); init(bar + 8, 1);
        init(bar + 16, 512); init(bar + 24, 512);
        init(bar + 32, 5);
        init(sm(sbars), 1); init(sm(sbars + 1), 1);
        publish();
    }
    grid.sync();

    const uint16_t* const ys16 = reinterpret_cast<const uint16_t*>(ys);
    const unsigned qmask = 15u << (l & 28);
    const int coloff = n + 8 * q;
    int iter = 0, yphase = 0, sphase = 0;

#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += group * 128) {
            const int slices = min(group, (width - start) / 128);
            const int epoch = (b * H + start) * K;
            int* const ctr = counters + (b * width + start) / 128;

            auto stage_tile_tma = [&](int tile_idx, const Tile& tl, int it_base) {
                const int first = tl.begin, cnt = tl.count;
                const int pcs = (cnt + 31) >> 5;
                const bool last_exp = (tile_idx + 1 >= nt) || (tiles[tile_idx + 1].e != tl.e);
                const u64 wh = (cold_w == 2 ? ch : (cold_w == 3 ? (last_exp ? ch : hc)
                               : (cold_w == 1 && last_exp ? ch : sh)));
                if (warp < 5 && elect_one()) {
                    const u32 yb = bar + 32;
                    if (warp < 4) {
                        expect(yb, pcs * 32 * 128);
                        const u32 dst = base + warp * 16384;
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            if (p < pcs) tma(dst + p * 4096, y, 128 * warp, first + p * 32, 0, yb, ch);
                    } else {
                        expect(yb, pcs * 32 * 64);
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            if (p < pcs) tma(base + 65536 + p * 2048, y_tail, 512, first + p * 32, 0, yb, ch);
                    }
                }
                if (warp == 0 && elect_one()) {
                    const int ccol = b * width + start;
                    const int s0 = it_base & 1, s1 = (it_base + 1) & 1;
                    expect(bar + s0 * 8, 8192);
                    tma(base + YBytes128 + s0 * WStage128K64, w_u8, 0, ccol, tl.e * 4 + 0, bar + s0 * 8, wh);
                    expect(bar + s1 * 8, 8192);
                    tma(base + YBytes128 + s1 * WStage128K64, w_u8, 0, ccol, tl.e * 4 + 1, bar + s1 * 8, wh);
                    expect(sm(&sbars[0]), WScale128);
                    const byte* src = ws + ((size_t)tl.e * H + ccol) * 18;
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1], %2, [%3];" ::
                                 "r"(sm(sw)), "l"(src), "r"(WScale128), "r"(sm(&sbars[0])) : "memory");
                }
                for (int i = t; i < cnt * 9; i += 512)
                    sy[i] = ys16[(size_t)first * 9 + i];
            };

            if (!t) claim = atomicAdd(ctr, 1);
            __syncthreads();
            int cur_ti = claim;
            bool prefetched = false;
            if (cur_ti < nt && tiles[cur_ti].count > 0) {
                stage_tile_tma(cur_ti, tiles[cur_ti], iter);
                prefetched = true;
            }

            for (;;) {
                const int ti = cur_ti;
                if (ti >= nt) break;
                const Tile tile = tiles[ti];
                const int first = tile.begin, cnt = tile.count;
                if (cnt <= 0) {
                    if (!t) claim = atomicAdd(ctr, 1);
                    __syncthreads();
                    cur_ti = claim;
                    prefetched = false;
                    if (cur_ti < nt && tiles[cur_ti].count > 0) {
                        stage_tile_tma(cur_ti, tiles[cur_ti], iter);
                        prefetched = true;
                    }
                    continue;
                }
                if (!prefetched) stage_tile_tma(ti, tile, iter);
                const bool last_exp = (ti + 1 >= nt) || (tiles[ti + 1].e != tile.e);
                const u64 w_hint = (cold_w == 2 ? ch : (cold_w == 3 ? (last_exp ? ch : hc)
                                   : (cold_w == 1 && last_exp ? ch : sh)));

                const int row_l = m + l;
                const int sig_l = pair[first + min(row_l, cnt - 1)];
                const int tok_l = sig_l / K;
                const int ord_l = sig_l - tok_l * K;
                const int sig_pk = (tok_l << 3) | ord_l;
                const int sr0_base = min(m + g + (q & 1) * 8, cnt - 1) * 9;
                const int sr1_base = min(m + 16 + g + (q & 1) * 8, cnt - 1) * 9;
                const int sc_row_base = (n + g) * 9;

                auto stage_w = [&](int sl, int k, int it_base) {
                    const int s = (it_base + k) & 1;
                    const u32 dst = base + YBytes128 + s * WStage128K64, fb = bar + s * 8;
                    const int ccol = b * width + start + 128 * sl;
                    if (k == 4) { expect(fb, 4096); tma(dst, tail_u8, 0, ccol >> 1, tile.e, fb, w_hint); }
                    else        { expect(fb, 8192); tma(dst, w_u8, 0, ccol, tile.e * 4 + k, fb, w_hint); }
                };
                auto scales = [&](int sl) {
                    expect(sm(&sbars[sl & 1]), WScale128);
                    const u32 dst = sm(sw) + (sl & 1) * WScale128;
                    const byte* src = ws + ((size_t)tile.e * H + b * width + start + sl * 128) * 18;
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1], %2, [%3];" ::
                                 "r"(dst), "l"(src), "r"(WScale128), "r"(sm(&sbars[sl & 1])) : "memory");
                };

                wait(bar + 32, yphase);
                yphase ^= 1;
                __syncthreads();

#pragma unroll 1
                for (int slice = 0; slice < slices; ++slice) {
                    const int col = b * width + start + 128 * slice;
                    auto sc = sw + (slice & 1) * (WScale128 / 2);
                    if (slice + 1 < slices && warp == 0 && elect_one()) scales(slice + 1);
                    if (slice == slices - 1 && !t) next_claim = atomicAdd(ctr, 1);
                    wait(sm(&sbars[slice & 1]), (sphase >> (slice & 1)) & 1);
                    sphase ^= 1 << (slice & 1);
                    Acc acc[2][4] = {};
#pragma unroll
                    for (int k = 0; k < 5; ++k) {
                        const int s = (iter + k) & 1;
                        const byte* const buf_ptr = stage_mem + s * WStage128K64;
                        wait(bar + 8 * s, ((iter + k) >> 1) & 1);
                        if (m < cnt) {
                            const int nj = (k == 4) ? 2 : 4;
                            const int yr0 = m + (l & 15);
                            const int yr1 = yr0 + 16;
                            u32 sa0 = 0, sa1 = 0, sb0 = 0, sb1 = 0, sb2 = 0, sb3 = 0;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (j >= nj) break;
                                if ((j & 1) == 0) {
                                    const int si = 2 * k + (j >> 1);
                                    sa0 = sy[sr0_base + si];
                                    sa1 = sy[sr1_base + si];
                                    sb0 = sc[sc_row_base + 0 * 72 + si];
                                    sb1 = sc[sc_row_base + 1 * 72 + si];
                                    sb2 = sc[sc_row_base + 2 * 72 + si];
                                    sb3 = sc[sc_row_base + 3 * 72 + si];
                                }
                                uint4 a[2];
                                if (k == 4) {
                                    const int chunk_y = 2 * j + (l >> 4);
                                    a[0] = x4(base + 65536 + swz64(yr0, chunk_y));
                                    a[1] = x4(base + 65536 + swz64(yr1, chunk_y));
                                } else {
                                    const int off_y = yr0 * 128 + ((2 * j + (l >> 4)) ^ (l & 7)) * 16;
                                    a[0] = x4(base + k * 16384 + off_y);
                                    a[1] = x4(base + k * 16384 + off_y + 16 * 128);
                                }
                                uint16_t s0[4], s1[4];
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    const int row = n + c * 8 + g;
                                    const byte* wp = (k == 4)
                                        ? (buf_ptr + swz64(row >> 1, j + (row & 1) * 2))
                                        : (buf_ptr + swz64(row, j));
                                    s0[c] = *reinterpret_cast<const uint16_t*>(wp + 2 * q);
                                    s1[c] = *reinterpret_cast<const uint16_t*>(wp + 8 + 2 * q);
                                }
                                if (j == nj - 1) arrive(bar + 16 + 8 * s);
                                const u32 sba[4] = {sb0, sb1, sb2, sb3};
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    const u32 w0 = expand_u16_to_w_fast(s0[c]);
                                    const u32 w1 = expand_u16_to_w_fast(s1[c]);
                                    mma(acc[0][c], a[0], w0, w1, sa0, sba[c], j & 1);
                                    mma(acc[1][c], a[1], w0, w1, sa1, sba[c], j & 1);
                                }
                            }
                        } else {
                            arrive(bar + 16 + 8 * s);
                        }
                        if (warp == 0 && elect_one()) {
                            if (k < 3) {
                                wait(bar + 16 + 8 * s, ((iter + k) >> 1) & 1);
                                stage_w(slice, k + 2, iter);
                            } else if (slice + 1 < slices) {
                                wait(bar + 16 + 8 * s, ((iter + k) >> 1) & 1);
                                stage_w(slice + 1, k - 3, iter + 5);
                            }
                        }
                    }
                    iter += 5;

                    if (slice == slices - 1) {
                        __syncthreads();
                        cur_ti = next_claim;
                        prefetched = false;
                        if (cur_ti < nt && tiles[cur_ti].count > 0) {
                            stage_tile_tma(cur_ti, tiles[cur_ti], iter);
                            prefetched = true;
                        }
                    }

                    // 32-SHFL 4x4 quad-transpose BEFORE acquire/bar
                    float2 tacc[4][4];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int idx4 = r * 2 + half;
                            float2 a[4];
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                a[c] = make_float2(acc[r][c].d[2 * half], acc[r][c].d[2 * half + 1]);
                            {
                                const float2 u0 = (q & 2) ? a[0] : a[2];
                                const float2 u1 = (q & 2) ? a[1] : a[3];
                                const float2 s0 = make_float2(__shfl_xor_sync(qmask, u0.x, 2, 4),
                                                              __shfl_xor_sync(qmask, u0.y, 2, 4));
                                const float2 s1 = make_float2(__shfl_xor_sync(qmask, u1.x, 2, 4),
                                                              __shfl_xor_sync(qmask, u1.y, 2, 4));
                                if (!(q & 2)) { a[2] = s0; a[3] = s1; } else { a[0] = s0; a[1] = s1; }
                            }
                            {
                                const float2 u0 = (q & 1) ? a[0] : a[1];
                                const float2 u1 = (q & 1) ? a[2] : a[3];
                                const float2 r0 = make_float2(__shfl_xor_sync(qmask, u0.x, 1, 4),
                                                              __shfl_xor_sync(qmask, u0.y, 1, 4));
                                const float2 r1 = make_float2(__shfl_xor_sync(qmask, u1.x, 1, 4),
                                                              __shfl_xor_sync(qmask, u1.y, 1, 4));
                                if (!(q & 1)) { a[1] = r0; a[3] = r1; } else { a[0] = r0; a[2] = r1; }
                            }
#pragma unroll
                            for (int c = 0; c < 4; ++c) tacc[idx4][c] = a[c];
                        }
                    }

                    int* myflag = flags + (size_t)slice * rows + tok_l;
                    if (cq == 0 && row_l < cnt && ord_l) acquire(myflag, epoch + ord_l);
                    asm volatile("bar.sync %0, 128;" ::"r"(1 + mq) : "memory");

                    int tok4[4], ord4[4];
                    bool val4[4];
                    __nv_bfloat16* ptr4[4];
                    uint4 raw4[4];
                    __nv_bfloat16* const slice_tmp = reinterpret_cast<__nv_bfloat16*>(tmpb) +
                                                     (size_t)slice * rows * 128u + coloff;
#pragma unroll
                    for (int idx4 = 0; idx4 < 4; ++idx4) {
                        const int lrow = g + idx4 * 8;
                        const int pk = __shfl_sync(0xffffffffu, sig_pk, lrow);
                        tok4[idx4] = pk >> 3;
                        ord4[idx4] = pk & 7;
                        val4[idx4] = (m + lrow) < cnt;
                        ptr4[idx4] = slice_tmp + (size_t)tok4[idx4] * 128u;
                        if (val4[idx4] && ord4[idx4]) raw4[idx4] = ld_hint_u4_w72(ptr4[idx4], kh);
                    }
#pragma unroll
                    for (int idx4 = 0; idx4 < 4; ++idx4) {
                        if (!val4[idx4]) continue;
                        float2 a[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) a[c] = tacc[idx4][c];
                        if (ord4[idx4]) {
                            __nv_bfloat162 p0, p1, p2, p3;
                            memcpy(&p0, &raw4[idx4].x, 4); memcpy(&p1, &raw4[idx4].y, 4);
                            memcpy(&p2, &raw4[idx4].z, 4); memcpy(&p3, &raw4[idx4].w, 4);
                            float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                            float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
                            a[0].x += f0.x; a[0].y += f0.y; a[1].x += f1.x; a[1].y += f1.y;
                            a[2].x += f2.x; a[2].y += f2.y; a[3].x += f3.x; a[3].y += f3.y;
                        }
                        if constexpr (HasShared) {
                            if (ord4[idx4] == K - 1) {
                                float4 z0 = read4(shared + (size_t)tok4[idx4] * H + col + coloff, ch);
                                float4 z1 = read4(shared + (size_t)tok4[idx4] * H + col + coloff + 4, ch);
                                a[0].x += z0.x; a[0].y += z0.y; a[1].x += z0.z; a[1].y += z0.w;
                                a[2].x += z1.x; a[2].y += z1.y; a[3].x += z1.z; a[3].y += z1.w;
                            }
                        }
                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                        uint4 bits;
                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                        if (ord4[idx4] == K - 1) {
                            const size_t pos = w2_scatter_bf16_index(
                                rmap, tok4[idx4], bands, b, loc_pad, width, start + slice * 128 + coloff);
                            st_hint_u4_w72(mr + pos, bits, ch);
                        } else {
                            st_hint_u4_w72(ptr4[idx4], bits, kh);
                        }
                    }
                    asm volatile("bar.sync %0, 128;" ::"r"(1 + mq) : "memory");
                    if (cq == 0 && row_l < cnt) {
                        if (ord_l != K - 1) {
                            release(myflag, epoch + ord_l + 1);
                        } else {
                            byte* dp = tmpb + ((size_t)slice * rows + tok_l) * 256u;
                            asm volatile("discard.global.L2 [%0],128;" ::"l"(dp) : "memory");
                            asm volatile("discard.global.L2 [%0],128;" ::"l"(dp + 128) : "memory");
                        }
                    }
                }
            }
            grid.sync();
        }
        if (!blockIdx.x && !t) {
            if (ready_value) sequence = *ready_value;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(ready + b), "r"(sequence) : "memory");
        }
    }
}

// Wave 73 (Fixed 16-Warp Zero-Spill Hardware-LDSM W2, 512 threads = 16 warps, 128-reg budget, STACK:0).
// Fixes w2_tile_y_128_ws's 544-thread (17-warp -> 5 warps/SMSP -> 96-reg hard cap -> 96-112 B STACK / 91 LDL+STL
// local-memory spills) regression while keeping hardware 16U4_ALIGN16B w64/tail64 TMA + ldmatrix.m8n16.x4.b4x16_p64
// (eliminating w2_tile_y_128's 458 LDS.U16 + 758 LOP3 + 320 PRMT software FP4 unpack):
//   - 512 threads = 16 warps (8M x 2N = 16x64/warp across nh=0..1), 4 warps/SMSP -> 128 regs/thread, 0 spills!
//   - Reloads x4 per (nh, j) instead of holding 16-reg a_cache[4] -> ~102 regs/thread with ample scheduling headroom
//   - 5-warp parallel TMA load of Y (73,728 B) + 512-thread parallel sy load (16x faster than 1-warp ws)
//   - Continuous 2-stage K=128 N=64 hardware-w4 TMA ring (10 half-steps/slice, cross-slice prefetch, last_exp cold())
//   - 16-row bar.sync 64 (2x finer than w2_tile_y_128's 128) + acquire_backoff32 + 32-SHFL 4x4 transpose
//   - Strict 0-ULP bit-identical math to certified w2_tile_y_128<bands, TmpMode> (TmpMode 0=FP32, 1=BF16).
template <int bands, int TmpMode>
__global__ __launch_bounds__(512, 1) void w2_tile_y_128_w4_16w(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap y_tail,
    const __grid_constant__ CUtensorMap w64, const __grid_constant__ CUtensorMap tail64,
    const byte* __restrict__ ys, const byte* __restrict__ ws,
    const Tile* tiles, const int* nt_dev, const int* pair, int rows, const float* __restrict__ shared,
    float* tmp, __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad, int group) {
    static_assert(TmpMode == 0 || TmpMode == 1, "w2_tile_y_128_w4_16w supports exact TmpMode 0 (FP32) or 1 (BF16)");
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[5], sbars[2];
    __shared__ int claim;

    const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
    const int mq = warp >> 1, cq = warp & 1;
    const int m = mq * 16, n = cq * 32;
    const int nt = *nt_dev;
    constexpr int width = H / bands;

    byte* const stage_mem = data + YBytes128;
    auto sy = reinterpret_cast<uint16_t*>(stage_mem + 2 * WStage64);
    auto sw = sy + 128 * 9;
    const u32 base = sm(data), bar = sm(bars);
    const u64 kh = keep_hint(), ch = cold(), sh = stream_hint();
    byte* const tmpb = reinterpret_cast<byte*>(tmp);
    const size_t part_bytes = (size_t)group * (size_t)rows * 128u *
                              (TmpMode == 0 ? sizeof(float) : sizeof(uint16_t));
    int* flags = reinterpret_cast<int*>(tmpb + part_bytes);
    int* counters = flags + (size_t)group * rows;

    for (int i = blockIdx.x * 512 + t; i < group * rows; i += gridDim.x * 512) flags[i] = 0;
    if (!blockIdx.x && t < H / 128) counters[t] = 0;
    if (!t) {
        init(bar, 1);
        init(bar + 8, 1);
        init(bar + 16, 512);
        init(bar + 24, 512);
        init(bar + 32, 5);
        init(sm(&sbars[0]), 1);
        init(sm(&sbars[1]), 1);
        publish();
    }
    grid.sync();

    const uint16_t* const ys16 = reinterpret_cast<const uint16_t*>(ys);
    const unsigned qmask = 15u << (l & 28);
    int iter = 0, yphase = 0, sphase = 0;
#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += group * 128) {
            const int slices = min(group, (width - start) / 128);
            const int epoch = (b * H + start) * K;
            for (;;) {
                if (!t) claim = atomicAdd(counters + (b * width + start) / 128, 1);
                __syncthreads();
                const int task = claim;
                __syncthreads();
                if (task >= nt) break;
                const Tile tile = tiles[task];
                const int first = tile.begin, cnt = tile.count;
                if (cnt <= 0) continue;
                const int pcs = (cnt + 31) >> 5;
                const bool last_exp = (task + 1 >= nt) || (tiles[task + 1].e != tile.e);
                const u64 w_hint = last_exp ? ch : sh;

                // 5-warp parallel TMA load of all <=128 rows of Y (K0..511 SWIZZLE_128B + K512..575 SWIZZLE_64B).
                if (warp < 5 && elect_one()) {
                    const u32 yb = bar + 32;
                    if (warp < 4) {
                        expect(yb, pcs * 32 * 128);
                        const u32 dst = base + warp * 16384;
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            if (p < pcs) tma(dst + p * 4096, y, 128 * warp, first + p * 32, 0, yb, ch);
                    } else {
                        expect(yb, pcs * 32 * 64);
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            if (p < pcs) tma(base + 65536 + p * 2048, y_tail, 512, first + p * 32, 0, yb, ch);
                    }
                }
                for (int i = t; i < cnt * 9; i += 512)
                    sy[i] = ys16[(size_t)first * 9 + i];
                const int row_l = m + (l & 15);
                const int sig_l = pair[first + min(row_l, cnt - 1)];

                auto stage_w = [&](int sl, int step, int it_base) {
                    const int s = (it_base + step) & 1;
                    const int k = step >> 1, nh = step & 1;
                    const u32 dst = base + YBytes128 + s * WStage64, fb = bar + s * 8;
                    const int ccol = b * width + start + 128 * sl + 64 * nh;
                    if (k == 4) {
                        expect(fb, 32 * 64);
                        tma(dst, tail64, 0, ccol >> 1, tile.e, fb, w_hint);
                    } else {
                        expect(fb, 64 * 64);
                        tma(dst, w64, 0, ccol, tile.e * 4 + k, fb, w_hint);
                    }
                };
                auto scales = [&](int sl) {
                    expect(sm(&sbars[sl & 1]), WScale128);
                    const u32 dst = sm(sw) + (sl & 1) * WScale128;
                    const byte* src = ws + ((size_t)tile.e * H + b * width + start + sl * 128) * 18;
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1], %2, [%3];" ::
                                 "r"(dst), "l"(src), "r"(WScale128), "r"(sm(&sbars[sl & 1])) : "memory");
                };
                if (warp == 0 && elect_one()) {
                    stage_w(0, 0, iter);
                    stage_w(0, 1, iter);
                    scales(0);
                }
                wait(bar + 32, yphase);
                yphase ^= 1;
                __syncthreads();

#pragma unroll 1
                for (int slice = 0; slice < slices; ++slice) {
                    const int col = b * width + start + 128 * slice;
                    const uint16_t* const sc = sw + (slice & 1) * (WScale128 / 2);
                    if (slice + 1 < slices && warp == 0 && elect_one()) scales(slice + 1);
                    wait(sm(&sbars[slice & 1]), (sphase >> (slice & 1)) & 1);
                    sphase ^= 1 << (slice & 1);
                    Acc acc[2][4] = {};

#pragma unroll
                    for (int step = 0; step < 10; ++step) {
                        const int k = step >> 1, nh = step & 1;
                        const int s = (iter + step) & 1;
                        const u32 wbuf = base + YBytes128 + s * WStage64;
                        const uint16_t* const sc_nh = sc + nh * (64 * 9);
                        wait(bar + 8 * s, ((iter + step) >> 1) & 1);
                        if (m < cnt) {
                            const int nj = (k == 4) ? 2 : 4;
                            const int yr = m + (l & 15);
                            int sr = m + g + (q & 1) * 8;
                            if (sr >= cnt) sr = cnt - 1;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (j >= nj) break;
                                uint4 a;
                                if (k == 4) {
                                    const int chunk_y = 2 * j + (l >> 4);
                                    a = x4(base + 65536 + swz64(yr, chunk_y));
                                } else {
                                    const int seg_y = (2 * j + (l >> 4)) ^ (l & 7);
                                    a = x4(base + k * 16384 + yr * 128 + seg_y * 16);
                                }
                                const int si = 2 * k + (j >> 1);
                                const u32 sa = sy[sr * 9 + si];
#pragma unroll
                                for (int c = 0; c < 4; c += 2) {
                                    const int row = n + c * 8 + (l & 7) + (l >> 4) * 8;
                                    const int wr = (k == 4) ? (row >> 1) : row;
                                    const int seg = 2 * j + ((l >> 3) & 1) + ((k == 4) ? (row & 1) * 4 : 0);
                                    const uint4 v = w4(wbuf + wr * 128 + (seg ^ (wr & 7)) * 16);
                                    const int sb = (n + c * 8 + g) * 9 + si;
                                    const u32 sb0 = sc_nh[sb];
                                    const u32 sb1 = sc_nh[sb + 72];
                                    if (j == nj - 1 && c == 2) arrive(bar + 16 + 8 * s);
                                    mma(acc[nh][c],     a, v.x, v.y, sa, sb0, j & 1);
                                    mma(acc[nh][c + 1], a, v.z, v.w, sa, sb1, j & 1);
                                }
                            }
                        } else {
                            arrive(bar + 16 + 8 * s);
                        }
                        if (warp == 0 && elect_one()) {
                            if (step < 8) {
                                wait(bar + 16 + 8 * s, ((iter + step) >> 1) & 1);
                                stage_w(slice, step + 2, iter);
                            } else if (slice + 1 < slices) {
                                wait(bar + 16 + 8 * s, ((iter + step) >> 1) & 1);
                                stage_w(slice + 1, step - 8, iter + 10);
                            }
                        }
                    }
                    iter += 10;

                    // 16-row per-mq ordered epilogue (bar.sync 64) + 32-SHFL fast 4x4 transpose.
                    int* myflag = flags + (size_t)slice * rows + sig_l / K;
                    if (cq == 0 && l < 16 && row_l < cnt && (sig_l % K))
                        acquire_backoff32(myflag, epoch + sig_l % K);
                    asm volatile("bar.sync %0, 64;" :: "r"(1 + mq) : "memory");
#pragma unroll
                    for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int lrow = g + 8 * half;
                            const int rr = m + lrow;
                            const int idh = __shfl_sync(0xffffffffu, sig_l, lrow);
                            float2 a[4];
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                a[c] = make_float2(acc[nh][c].d[2 * half], acc[nh][c].d[2 * half + 1]);
                            {
                                const float2 t0 = (q & 2) ? a[0] : a[2];
                                const float2 t1 = (q & 2) ? a[1] : a[3];
                                const float2 s0 = make_float2(__shfl_xor_sync(qmask, t0.x, 2, 4),
                                                              __shfl_xor_sync(qmask, t0.y, 2, 4));
                                const float2 s1 = make_float2(__shfl_xor_sync(qmask, t1.x, 2, 4),
                                                              __shfl_xor_sync(qmask, t1.y, 2, 4));
                                if (!(q & 2)) { a[2] = s0; a[3] = s1; } else { a[0] = s0; a[1] = s1; }
                            }
                            {
                                const float2 u0 = (q & 1) ? a[0] : a[1];
                                const float2 u1 = (q & 1) ? a[2] : a[3];
                                const float2 r0 = make_float2(__shfl_xor_sync(qmask, u0.x, 1, 4),
                                                              __shfl_xor_sync(qmask, u0.y, 1, 4));
                                const float2 r1 = make_float2(__shfl_xor_sync(qmask, u1.x, 1, 4),
                                                              __shfl_xor_sync(qmask, u1.y, 1, 4));
                                if (!(q & 1)) { a[1] = r0; a[3] = r1; } else { a[0] = r0; a[2] = r1; }
                            }
                            if (rr < cnt) {
                                const int token = idh / K, ord = idh % K;
                                const int coloff = nh * 64 + n + 8 * q;
                                if constexpr (TmpMode == 0) {
                                    float* ptr = tmp + ((size_t)slice * rows + token) * 128 + coloff;
                                    if (ord) {
                                        float4 p0 = read4(ptr, kh);
                                        float4 p1 = read4(ptr + 4, kh);
                                        a[0].x += p0.x; a[0].y += p0.y; a[1].x += p0.z; a[1].y += p0.w;
                                        a[2].x += p1.x; a[2].y += p1.y; a[3].x += p1.z; a[3].y += p1.w;
                                    }
                                    if (ord == K - 1) {
                                        if (shared) {
                                            float4 z0 = read4(shared + (size_t)token * H + col + coloff, ch);
                                            float4 z1 = read4(shared + (size_t)token * H + col + coloff + 4, ch);
                                            a[0].x += z0.x; a[0].y += z0.y; a[1].x += z0.z; a[1].y += z0.w;
                                            a[2].x += z1.x; a[2].y += z1.y; a[3].x += z1.z; a[3].y += z1.w;
                                        }
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        const size_t pos = w2_scatter_bf16_index(
                                            rmap, token, bands, b, loc_pad, width, start + slice * 128 + coloff);
                                        st_hint_u4_w72(mr + pos, bits, ch);
                                    } else {
                                        write4(ptr, make_float4(a[0].x, a[0].y, a[1].x, a[1].y));
                                        write4(ptr + 4, make_float4(a[2].x, a[2].y, a[3].x, a[3].y));
                                    }
                                } else {
                                    __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(tmpb) +
                                                         ((size_t)slice * rows + token) * 128 + coloff;
                                    if (ord) {
                                        uint4 raw = ld_hint_u4_w72(ptr, kh);
                                        __nv_bfloat162 p0, p1, p2, p3;
                                        memcpy(&p0, &raw.x, 4); memcpy(&p1, &raw.y, 4);
                                        memcpy(&p2, &raw.z, 4); memcpy(&p3, &raw.w, 4);
                                        float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                                        float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
                                        a[0].x += f0.x; a[0].y += f0.y; a[1].x += f1.x; a[1].y += f1.y;
                                        a[2].x += f2.x; a[2].y += f2.y; a[3].x += f3.x; a[3].y += f3.y;
                                    }
                                    if (ord == K - 1) {
                                        if (shared) {
                                            float4 z0 = read4(shared + (size_t)token * H + col + coloff, ch);
                                            float4 z1 = read4(shared + (size_t)token * H + col + coloff + 4, ch);
                                            a[0].x += z0.x; a[0].y += z0.y; a[1].x += z0.z; a[1].y += z0.w;
                                            a[2].x += z1.x; a[2].y += z1.y; a[3].x += z1.z; a[3].y += z1.w;
                                        }
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        const size_t pos = w2_scatter_bf16_index(
                                            rmap, token, bands, b, loc_pad, width, start + slice * 128 + coloff);
                                        st_hint_u4_w72(mr + pos, bits, ch);
                                    } else {
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        st_hint_u4_w72(ptr, bits, kh);
                                    }
                                }
                            }
                        }
                    }
                    asm volatile("bar.sync %0, 64;" :: "r"(1 + mq) : "memory");
                    if (cq == 0 && l < 16 && row_l < cnt) {
                        if (sig_l % K != K - 1) {
                            release(myflag, epoch + sig_l % K + 1);
                        } else if constexpr (TmpMode == 0) {
                            byte* dp = tmpb + ((size_t)slice * rows + (sig_l / K)) * 512u;
                            asm volatile("discard.global.L2 [%0],128;" :: "l"(dp) : "memory");
                            asm volatile("discard.global.L2 [%0],128;" :: "l"(dp + 128) : "memory");
                            asm volatile("discard.global.L2 [%0],128;" :: "l"(dp + 256) : "memory");
                            asm volatile("discard.global.L2 [%0],128;" :: "l"(dp + 384) : "memory");
                        } else {
                            byte* dp = tmpb + ((size_t)slice * rows + (sig_l / K)) * 256u;
                            asm volatile("discard.global.L2 [%0],128;" :: "l"(dp) : "memory");
                            asm volatile("discard.global.L2 [%0],128;" :: "l"(dp + 128) : "memory");
                        }
                    }
                    if (slice == slices - 1) __syncthreads();
                }
            }
            grid.sync();
        }
        if (!blockIdx.x && !t) {
            if (ready_value) sequence = *ready_value;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(ready + b), "r"(sequence) : "memory");
        }
    }
}

// Wave 73: Warp-Specialized Hardware-LDSM 128-row Resident-Y W2 kernel (N_TILE=128, 544 threads).
// Eliminates w2_tile_y_128's software FP4 unpack bottleneck (212 LDS.U16 + 138 PRMT + 307 LOP3 +
// 283 SHL per slice) by using hardware 16U4_ALIGN16B w64/tail64 TMA descriptors + native
// ldmatrix.m8n16.x4.b4x16_p64 (w4) inside the identical 97,024 B SMEM budget:
//   - 16 consumer warps (8M x 2N = 16x64/warp across nh=0..1) + 1 dedicated TMA producer warp (warp 16)
//   - Register-cached Y/sy (a_cache[4], sa_cache[2]) reused across nh=0 and nh=1 (18 LDSM.M88 + 72 w4)
//   - Early y_empty/w_empty/s_empty release overlaps next-slice W/sw AND next-tile Y/sy behind epilogue
//   - Expert-last L2::evict_first on W2 TMA protects 20 MiB tmp in GB10's 24 MiB L2
//   - 16-row bar.sync 64 (2x finer spin-wait grain) + acquire_backoff (__nanosleep(64)) + 32-SHFL transpose
//   - Strict 0-ULP bit-identical math to certified w2_tile_y_128<bands, TmpMode> (TmpMode 0=FP32, 1=BF16).
template <int bands, int TmpMode>
__global__ __launch_bounds__(544, 1) void w2_tile_y_128_ws(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap y_tail,
    const __grid_constant__ CUtensorMap w64, const __grid_constant__ CUtensorMap tail64,
    const byte* __restrict__ ys, const byte* __restrict__ ws,
    const Tile* tiles, const int* nt_dev, const int* pair, int rows, const float* __restrict__ shared,
    float* tmp, __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad, int group) {
    static_assert(TmpMode == 0 || TmpMode == 1, "w2_tile_y_128_ws supports exact TmpMode 0 (FP32) or 1 (BF16)");
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 w_full[2], w_empty[2], s_full[2], s_empty[2], y_full, y_empty;
    __shared__ int s_tile_begin, s_tile_cnt;

    const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
    const int mq = warp >> 1, cq = warp & 1;
    const int m = mq * 16, n = cq * 32;
    const int nt = *nt_dev;
    constexpr int width = H / bands;

    byte* const stage_mem = data + YBytes128;
    auto sy = reinterpret_cast<uint16_t*>(stage_mem + 2 * WStage64);
    auto sw = sy + 128 * 9;
    const u32 base = sm(data);
    const u64 kh = keep_hint(), ch = cold(), sh = stream_hint();
    byte* const tmpb = reinterpret_cast<byte*>(tmp);
    const size_t part_bytes = (size_t)group * (size_t)rows * 128u *
                              (TmpMode == 0 ? sizeof(float) : sizeof(uint16_t));
    int* flags = reinterpret_cast<int*>(tmpb + part_bytes);
    int* counters = flags + (size_t)group * rows;

    for (int i = blockIdx.x * 544 + t; i < group * rows; i += gridDim.x * 544) flags[i] = 0;
    if (!blockIdx.x && t < H / 128) counters[t] = 0;
    if (!t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            init(sm(&w_full[i]), 1);
            init(sm(&w_empty[i]), 512);
            init(sm(&s_full[i]), 1);
            init(sm(&s_empty[i]), 512);
        }
        init(sm(&y_full), 33);
        init(sm(&y_empty), 512);
        publish();
    }
    grid.sync();

    const uint16_t* const ys16 = reinterpret_cast<const uint16_t*>(ys);
    int yf_iter = 0, ye_iter = 0, w_iter = 0, sw_iter = 0;
    bool ye_pending = false;

#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += group * 128) {
            const int slices = min(group, (width - start) / 128);
            const int epoch = (b * H + start) * K;
            if (warp == 16) {
                for (;;) {
                    int task = 0;
                    if (l == 0) {
                        for (;;) {
                            task = atomicAdd(counters + (b * width + start) / 128, 1);
                            if (task >= nt || tiles[task].count > 0) break;
                        }
                    }
                    task = __shfl_sync(0xffffffffu, task, 0);
                    if (ye_pending) {
                        wait(sm(&y_empty), ye_iter & 1);
                        ++ye_iter;
                        ye_pending = false;
                    }
                    if (task >= nt) {
                        if (elect_one()) {
                            s_tile_cnt = -1;
                            arrive(sm(&y_full));
                        }
                        __syncwarp();
                        arrive(sm(&y_full));
                        ++yf_iter;
                        break;
                    }
                    const Tile tile = tiles[task];
                    const int first = tile.begin, cnt = tile.count;
                    const int pcs = (cnt + 31) >> 5;
                    const bool last_exp = (task + 1 >= nt) || (tiles[task + 1].e != tile.e);
                    const u64 w_hint = last_exp ? ch : sh;
                    if (elect_one()) {
                        const u32 yf = sm(&y_full);
                        s_tile_begin = first;
                        s_tile_cnt = cnt;
                        expect(yf, pcs * (4 * 32 * 128 + 32 * 64));
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const u32 dst = base + k * 16384;
#pragma unroll
                            for (int p = 0; p < 4; ++p)
                                if (p < pcs) tma(dst + p * 4096, y, 128 * k, first + p * 32, 0, yf, ch);
                        }
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            if (p < pcs) tma(base + 65536 + p * 2048, y_tail, 512, first + p * 32, 0, yf, ch);
                    }
                    __syncwarp();
                    for (int i = l; i < cnt * 9; i += 32)
                        sy[i] = ys16[(size_t)first * 9 + i];
                    arrive(sm(&y_full));
                    ++yf_iter;
                    ye_pending = true;

#pragma unroll 1
                    for (int slice = 0; slice < slices; ++slice) {
                        const int col = b * width + start + 128 * slice;
                        const int sw_slot = sw_iter & 1;
                        if (elect_one()) {
                            if (sw_iter >= 2) wait(sm(&s_empty[sw_slot]), ((sw_iter - 2) >> 1) & 1);
                            const u32 sfb = sm(&s_full[sw_slot]);
                            expect(sfb, WScale128);
                            const u32 sdst = sm(sw + sw_slot * (128 * 9));
                            const byte* ssrc = ws + ((size_t)tile.e * H + col) * 18;
                            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                         "[%0], [%1], %2, [%3];" ::
                                         "r"(sdst), "l"(ssrc), "r"(WScale128), "r"(sfb) : "memory");
                        }
                        ++sw_iter;
#pragma unroll
                        for (int k = 0; k < 5; ++k) {
#pragma unroll
                            for (int nh = 0; nh < 2; ++nh) {
                                const int w_slot = w_iter & 1;
                                if (elect_one()) {
                                    if (w_iter >= 2) wait(sm(&w_empty[w_slot]), ((w_iter - 2) >> 1) & 1);
                                    const u32 wfb = sm(&w_full[w_slot]);
                                    const u32 wdst = base + YBytes128 + w_slot * WStage64;
                                    const int ccol = col + nh * 64;
                                    if (k == 4) {
                                        expect(wfb, 32 * 64);
                                        tma(wdst, tail64, 0, ccol >> 1, tile.e, wfb, w_hint);
                                    } else {
                                        expect(wfb, 64 * 64);
                                        tma(wdst, w64, 0, ccol, tile.e * 4 + k, wfb, w_hint);
                                    }
                                }
                                ++w_iter;
                            }
                        }
                    }
                }
            } else {
                const unsigned qmask = 15u << (l & 28);
                for (;;) {
                    wait(sm(&y_full), yf_iter & 1);
                    ++yf_iter;
                    const int cnt = s_tile_cnt;
                    if (cnt < 0) break;
                    const int first = s_tile_begin;
                    const int row_l = m + (l & 15);
                    const int sig_l = pair[first + min(row_l, cnt - 1)];

#pragma unroll 1
                    for (int slice = 0; slice < slices; ++slice) {
                        const int col = b * width + start + 128 * slice;
                        const int sw_slot = sw_iter & 1;
                        const uint16_t* const sc = sw + sw_slot * (128 * 9);
                        wait(sm(&s_full[sw_slot]), (sw_iter >> 1) & 1);
                        Acc acc[2][4] = {};

#pragma unroll
                        for (int k = 0; k < 5; ++k) {
                            const int nj = (k == 4) ? 2 : 4;
                            uint4 a_cache[4];
                            u32 sa_cache[2];
                            if (m < cnt) {
                                const int yr = m + (l & 15);
                                int sr = m + g + (q & 1) * 8;
                                if (sr >= cnt) sr = cnt - 1;
                                sa_cache[0] = sy[sr * 9 + 2 * k];
                                if (k < 4) sa_cache[1] = sy[sr * 9 + 2 * k + 1];
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    if (j >= nj) break;
                                    if (k == 4) {
                                        const int chunk_y = 2 * j + (l >> 4);
                                        a_cache[j] = x4(base + 65536 + swz64(yr, chunk_y));
                                    } else {
                                        const int seg_y = (2 * j + (l >> 4)) ^ (l & 7);
                                        a_cache[j] = x4(base + k * 16384 + yr * 128 + seg_y * 16);
                                    }
                                }
                            }
                            if (slice == slices - 1 && k == 4) arrive(sm(&y_empty));

#pragma unroll
                            for (int nh = 0; nh < 2; ++nh) {
                                const int w_slot = w_iter & 1;
                                const u32 wbuf = base + YBytes128 + w_slot * WStage64;
                                const uint16_t* const sc_nh = sc + nh * (64 * 9);
                                wait(sm(&w_full[w_slot]), (w_iter >> 1) & 1);
                                if (m < cnt) {
#pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        if (j >= nj) break;
                                        const int si = 2 * k + (j >> 1);
                                        const u32 sa = sa_cache[j >> 1];
#pragma unroll
                                        for (int c = 0; c < 4; c += 2) {
                                            const int row = n + c * 8 + (l & 7) + (l >> 4) * 8;
                                            const int wr = (k == 4) ? (row >> 1) : row;
                                            const int seg = 2 * j + ((l >> 3) & 1) + ((k == 4) ? (row & 1) * 4 : 0);
                                            const uint4 v = w4(wbuf + wr * 128 + (seg ^ (wr & 7)) * 16);
                                            const int sb = (n + c * 8 + g) * 9 + si;
                                            const u32 sb0 = sc_nh[sb];
                                            const u32 sb1 = sc_nh[sb + 72];
                                            if (j == nj - 1 && c == 2) {
                                                arrive(sm(&w_empty[w_slot]));
                                                if (k == 4 && nh == 1) arrive(sm(&s_empty[sw_slot]));
                                            }
                                            mma(acc[nh][c],     a_cache[j], v.x, v.y, sa, sb0, j & 1);
                                            mma(acc[nh][c + 1], a_cache[j], v.z, v.w, sa, sb1, j & 1);
                                        }
                                    }
                                } else {
                                    arrive(sm(&w_empty[w_slot]));
                                    if (k == 4 && nh == 1) arrive(sm(&s_empty[sw_slot]));
                                }
                                ++w_iter;
                            }
                        }
                        ++sw_iter;

                        // 16-row per-mq ordered epilogue (bar.sync 64) + 32-SHFL fast 4x4 transpose
                        int* myflag = flags + (size_t)slice * rows + sig_l / K;
                        if (cq == 0 && l < 16 && row_l < cnt && (sig_l % K))
                            acquire_backoff(myflag, epoch + sig_l % K);
                        asm volatile("bar.sync %0, 64;" :: "r"(1 + mq) : "memory");
#pragma unroll
                        for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                const int lrow = g + 8 * half;
                                const int rr = m + lrow;
                                const int idh = __shfl_sync(0xffffffffu, sig_l, lrow);
                                float2 a[4];
#pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    a[c] = make_float2(acc[nh][c].d[2 * half], acc[nh][c].d[2 * half + 1]);
                                {
                                    const float2 t0 = (q & 2) ? a[0] : a[2];
                                    const float2 t1 = (q & 2) ? a[1] : a[3];
                                    const float2 s0 = make_float2(__shfl_xor_sync(qmask, t0.x, 2, 4),
                                                                  __shfl_xor_sync(qmask, t0.y, 2, 4));
                                    const float2 s1 = make_float2(__shfl_xor_sync(qmask, t1.x, 2, 4),
                                                                  __shfl_xor_sync(qmask, t1.y, 2, 4));
                                    if (!(q & 2)) { a[2] = s0; a[3] = s1; } else { a[0] = s0; a[1] = s1; }
                                }
                                {
                                    const float2 u0 = (q & 1) ? a[0] : a[1];
                                    const float2 u1 = (q & 1) ? a[2] : a[3];
                                    const float2 r0 = make_float2(__shfl_xor_sync(qmask, u0.x, 1, 4),
                                                                  __shfl_xor_sync(qmask, u0.y, 1, 4));
                                    const float2 r1 = make_float2(__shfl_xor_sync(qmask, u1.x, 1, 4),
                                                                  __shfl_xor_sync(qmask, u1.y, 1, 4));
                                    if (!(q & 1)) { a[1] = r0; a[3] = r1; } else { a[0] = r0; a[2] = r1; }
                                }
                                if (rr < cnt) {
                                    const int token = idh / K, ord = idh % K;
                                    const int coloff = nh * 64 + n + 8 * q;
                                    if constexpr (TmpMode == 0) {
                                        float* ptr = tmp + ((size_t)slice * rows + token) * 128 + coloff;
                                        if (ord) {
                                            float4 p0 = read4(ptr, kh);
                                            float4 p1 = read4(ptr + 4, kh);
                                            a[0].x += p0.x; a[0].y += p0.y; a[1].x += p0.z; a[1].y += p0.w;
                                            a[2].x += p1.x; a[2].y += p1.y; a[3].x += p1.z; a[3].y += p1.w;
                                        }
                                        if (ord == K - 1) {
                                            if (shared) {
                                                float4 z0 = read4(shared + (size_t)token * H + col + coloff, ch);
                                                float4 z1 = read4(shared + (size_t)token * H + col + coloff + 4, ch);
                                                a[0].x += z0.x; a[0].y += z0.y; a[1].x += z0.z; a[1].y += z0.w;
                                                a[2].x += z1.x; a[2].y += z1.y; a[3].x += z1.z; a[3].y += z1.w;
                                            }
                                            struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                            Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                       __floats2bfloat162_rn(a[1].x, a[1].y)};
                                            Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                       __floats2bfloat162_rn(a[3].x, a[3].y)};
                                            uint4 bits;
                                            memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                            const size_t pos = w2_scatter_bf16_index(
                                                rmap, token, bands, b, loc_pad, width, start + slice * 128 + coloff);
                                            st_hint_u4_w72(mr + pos, bits, ch);
                                        } else {
                                            write4(ptr, make_float4(a[0].x, a[0].y, a[1].x, a[1].y));
                                            write4(ptr + 4, make_float4(a[2].x, a[2].y, a[3].x, a[3].y));
                                        }
                                    } else {
                                        __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(tmpb) +
                                                             ((size_t)slice * rows + token) * 128 + coloff;
                                        if (ord) {
                                            uint4 raw = ld_hint_u4_w72(ptr, kh);
                                            __nv_bfloat162 p0, p1, p2, p3;
                                            memcpy(&p0, &raw.x, 4); memcpy(&p1, &raw.y, 4);
                                            memcpy(&p2, &raw.z, 4); memcpy(&p3, &raw.w, 4);
                                            float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                                            float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
                                            a[0].x += f0.x; a[0].y += f0.y; a[1].x += f1.x; a[1].y += f1.y;
                                            a[2].x += f2.x; a[2].y += f2.y; a[3].x += f3.x; a[3].y += f3.y;
                                        }
                                        if (ord == K - 1) {
                                            if (shared) {
                                                float4 z0 = read4(shared + (size_t)token * H + col + coloff, ch);
                                                float4 z1 = read4(shared + (size_t)token * H + col + coloff + 4, ch);
                                                a[0].x += z0.x; a[0].y += z0.y; a[1].x += z0.z; a[1].y += z0.w;
                                                a[2].x += z1.x; a[2].y += z1.y; a[3].x += z1.z; a[3].y += z1.w;
                                            }
                                            struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                            Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                       __floats2bfloat162_rn(a[1].x, a[1].y)};
                                            Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                       __floats2bfloat162_rn(a[3].x, a[3].y)};
                                            uint4 bits;
                                            memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                            const size_t pos = w2_scatter_bf16_index(
                                                rmap, token, bands, b, loc_pad, width, start + slice * 128 + coloff);
                                            st_hint_u4_w72(mr + pos, bits, ch);
                                        } else {
                                            struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                            Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                       __floats2bfloat162_rn(a[1].x, a[1].y)};
                                            Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                       __floats2bfloat162_rn(a[3].x, a[3].y)};
                                            uint4 bits;
                                            memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                            st_hint_u4_w72(ptr, bits, kh);
                                        }
                                    }
                                }
                            }
                        }
                        asm volatile("bar.sync %0, 64;" :: "r"(1 + mq) : "memory");
                        if (cq == 0 && l < 16 && row_l < cnt) {
                            if (sig_l % K != K - 1) {
                                release(myflag, epoch + sig_l % K + 1);
                            } else if constexpr (TmpMode == 0) {
                                byte* dp = tmpb + ((size_t)slice * rows + (sig_l / K)) * 512u;
                                asm volatile("discard.global.L2 [%0],128;" :: "l"(dp) : "memory");
                                asm volatile("discard.global.L2 [%0],128;" :: "l"(dp + 128) : "memory");
                                asm volatile("discard.global.L2 [%0],128;" :: "l"(dp + 256) : "memory");
                                asm volatile("discard.global.L2 [%0],128;" :: "l"(dp + 384) : "memory");
                            } else {
                                byte* dp = tmpb + ((size_t)slice * rows + (sig_l / K)) * 256u;
                                asm volatile("discard.global.L2 [%0],128;" :: "l"(dp) : "memory");
                                asm volatile("discard.global.L2 [%0],128;" :: "l"(dp + 128) : "memory");
                            }
                        }
                    }
                }
            }
            grid.sync();
        }
        if (!blockIdx.x && !t) {
            if (ready_value) sequence = *ready_value;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(ready + b), "r"(sequence) : "memory");
        }
    }
}

// Wave 72-r13 (K4b + v4.bf16x2): Warp-Specialized Expert-Resident W2 (544 threads =
// 16 consumer warps + 1 dedicated TMA producer warp, 95,232 B SMEM).
// Keeps W2[e, slice] (73.7 KiB) 100% SMEM-resident across ALL tiles of expert e (guaranteed
// 1.00x W2 DRAM reads on GB10 24 MiB L2!), uses native SWIZZLE_128B w4 ldmatrix, and emits
// K6's 16B v4.bf16x2 hardware atomic + per-owner coalesced MR scatter.
struct W2ExpTask { int e, begin, count; };
constexpr int WS16_W_BYTES    = 4 * 128 * 128 + 64 * 128; // 73,728 B
constexpr int WS16_Y_STAGE    = 64 * 128;                 //  8,192 B
constexpr int WS16_SW_BYTES   = 128 * 18;                 //  2,304 B
constexpr int WS16_SY_STAGE   = 64 * 2 * 2;               //    256 B
constexpr int WS16_SMEM_BYTES = WS16_W_BYTES + 2 * WS16_Y_STAGE + 2 * WS16_SW_BYTES + 2 * WS16_SY_STAGE;
static_assert(WS16_SMEM_BYTES == 95232);

template <int bands>
__global__ __launch_bounds__(544, 1) void w2_ws_expert_16w(
    const __grid_constant__ CUtensorMap y,
    const __grid_constant__ CUtensorMap w,
    const __grid_constant__ CUtensorMap tail,
    const byte* __restrict__ ys, const byte* __restrict__ ws,
    const Tile* tiles, const int* nt_dev, const int* pair, int rows,
    const float* __restrict__ shared,
    float* tmp, __nv_bfloat16* __restrict__ mr,
    u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad, int group, int max_exp_chunk) {
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 w_full[5], w_empty[5], y_full[2], y_empty[2];
    __shared__ int claim;

    const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
    const int mq = warp >> 2, cq = warp & 3;
    const int m = mq * 16, n = cq * 32;
    const int nt = *nt_dev;
    constexpr int width = H / bands;

    byte* const y_ring = data + WS16_W_BYTES;
    uint16_t* const sw_mem = reinterpret_cast<uint16_t*>(y_ring + 2 * WS16_Y_STAGE);
    uint16_t* const sy_mem = sw_mem + 2 * (128 * 9);
    const u32 base = sm(data);
    const u64 kh = keep_hint(), ch = cold(), sh = stream_hint();

    byte* const tmpb = reinterpret_cast<byte*>(tmp);
    const size_t part_bytes = (size_t)group * (size_t)rows * 128u * sizeof(__nv_bfloat16);
    int* counters = reinterpret_cast<int*>(tmpb + part_bytes);
    int* num_exp_ptr = counters + (H / 128);
    W2ExpTask* exp_tasks = reinterpret_cast<W2ExpTask*>(num_exp_ptr + 4);

    {
        const size_t n4 = part_bytes >> 4;
        uint4* z = reinterpret_cast<uint4*>(tmpb);
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (size_t i = (size_t)blockIdx.x * 544u + t; i < n4; i += (size_t)gridDim.x * 544u)
            st_hint_u4_w72(z + i, zero4, kh);
    }
    if (!blockIdx.x && t < H / 128) counters[t] = 0;

    if (!blockIdx.x && !t) {
        int ne = 0;
        int cur_e = -1, cur_begin = 0, cur_cnt = 0;
        for (int i = 0; i < nt; ++i) {
            const Tile ti = tiles[i];
            if (ti.count <= 0) continue;
            if (ti.e == cur_e && cur_cnt + ti.count <= max_exp_chunk) {
                cur_cnt += ti.count;
            } else {
                if (cur_cnt > 0) exp_tasks[ne++] = {cur_e, cur_begin, cur_cnt};
                cur_e = ti.e; cur_begin = ti.begin; cur_cnt = ti.count;
            }
        }
        if (cur_cnt > 0) exp_tasks[ne++] = {cur_e, cur_begin, cur_cnt};
        for (int i = 1; i < ne; ++i) {
            W2ExpTask key = exp_tasks[i];
            int j = i - 1;
            while (j >= 0 && exp_tasks[j].count < key.count) {
                exp_tasks[j + 1] = exp_tasks[j];
                --j;
            }
            exp_tasks[j + 1] = key;
        }
        *num_exp_ptr = ne;
    }

    if (!t) {
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            init(sm(&w_full[k]), 1);
            init(sm(&w_empty[k]), 512);
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            init(sm(&y_full[s]), 33);
            init(sm(&y_empty[s]), 512);
        }
        publish();
    }
    grid.sync();

    const int num_exp = *num_exp_ptr;
    const uint16_t* const ys16 = reinterpret_cast<const uint16_t*>(ys);
    __nv_bfloat16* const tmp_bf16 = reinterpret_cast<__nv_bfloat16*>(tmpb);

    int w_iter = 0, y_iter = 0;

#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += group * 128) {
            const int slices = min(group, (width - start) / 128);
            const int chunk_cols = slices * 128;
            for (;;) {
                if (!t) claim = atomicAdd(counters + (b * width + start) / 128, 1);
                __syncthreads();
                const int task_idx = claim;
                __syncthreads();
                if (task_idx >= num_exp) break;

                const W2ExpTask et = exp_tasks[task_idx];
                const int e = et.e, e_begin = et.begin, e_cnt = et.count;

                if (warp == 16) {
#pragma unroll 1
                    for (int slice = 0; slice < slices; ++slice) {
                        const int col = b * width + start + 128 * slice;
                        const u64 y_hint = (slice + 1 < slices) ? sh : ch;
                        if (elect_one()) {
#pragma unroll
                            for (int k = 0; k < 5; ++k) {
                                if (w_iter >= 1) wait(sm(&w_empty[k]), (w_iter - 1) & 1);
                                const u32 wfb = sm(&w_full[k]);
                                if (k == 0) {
                                    expect(wfb, 128 * 64 + WS16_SW_BYTES);
                                    tma(base, w, 0, col, e * 4, wfb, ch);
                                    const u32 sw_dst = sm(sw_mem + (w_iter & 1) * (128 * 9));
                                    const byte* sw_src = ws + ((size_t)e * H + col) * 18;
                                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                                 "[%0], [%1], %2, [%3];" ::
                                                 "r"(sw_dst), "l"(sw_src), "r"(WS16_SW_BYTES), "r"(wfb) : "memory");
                                } else if (k < 4) {
                                    expect(wfb, 128 * 64);
                                    tma(base + k * 16384, w, 0, col, e * 4 + k, wfb, ch);
                                } else {
                                    expect(wfb, 64 * 64);
                                    tma(base + 65536, tail, 0, col >> 1, e, wfb, ch);
                                }
                            }
                        }
                        ++w_iter;

#pragma unroll 1
                        for (int off = 0; off < e_cnt; off += 64) {
                            const int first = e_begin + off;
                            const int cnt64 = min(64, e_cnt - off);
                            const int pcs = (cnt64 > 32) ? 2 : 1;
#pragma unroll
                            for (int k = 0; k < 5; ++k) {
                                const int s = y_iter & 1;
                                if (y_iter >= 2) wait(sm(&y_empty[s]), ((y_iter - 2) >> 1) & 1);
                                const u32 yfb = sm(&y_full[s]);
                                const u32 ydst = base + WS16_W_BYTES + s * WS16_Y_STAGE;
                                if (elect_one()) {
                                    expect(yfb, pcs * 32 * 128);
                                    tma(ydst, y, 128 * k, first, 0, yfb, y_hint);
                                    if (pcs == 2) tma(ydst + 4096, y, 128 * k, first + 32, 0, yfb, y_hint);
                                }
                                uint16_t* sy_s = sy_mem + s * 128;
                                if (k < 4) {
                                    for (int i = l; i < cnt64 * 2; i += 32) {
                                        const int rr = i >> 1, pp = i & 1;
                                        sy_s[i] = ys16[(size_t)(first + rr) * 9 + 2 * k + pp];
                                    }
                                } else {
                                    for (int rr = l; rr < cnt64; rr += 32)
                                        sy_s[rr * 2] = ys16[(size_t)(first + rr) * 9 + 8];
                                }
                                arrive(yfb);
                                ++y_iter;
                            }
                        }
                    }
                } else {
                    const unsigned qmask = 15u << (l & 28);
#pragma unroll 1
                    for (int slice = 0; slice < slices; ++slice) {
                        const uint16_t* const sw_cur = sw_mem + (w_iter & 1) * (128 * 9);
                        const int w_phase = w_iter & 1;
#pragma unroll 1
                        for (int off = 0; off < e_cnt; off += 64) {
                            const int first = e_begin + off;
                            const int cnt64 = min(64, e_cnt - off);
                            const bool is_first = (off == 0);
                            const bool is_last  = (off + 64 >= e_cnt);
                            Acc acc[4] = {};

#pragma unroll
                            for (int k = 0; k < 5; ++k) {
                                const int s = y_iter & 1;
                                const int y_phase = (y_iter >> 1) & 1;
                                const u32 ybuf = base + WS16_W_BYTES + s * WS16_Y_STAGE;
                                const u32 wbuf = base + k * 16384;
                                const uint16_t* const sy_s = sy_mem + s * 128;

                                wait(sm(&y_full[s]), y_phase);
                                if (is_first) wait(sm(&w_full[k]), w_phase);

                                if (m < cnt64) {
                                    const int nj = (k == 4) ? 2 : 4;
                                    int sr = m + g + (q & 1) * 8;
                                    if (sr >= cnt64) sr = cnt64 - 1;
#pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        if (j >= nj) break;
                                        const int aoff = (m + (l & 15)) * 128 + ((2 * j + (l >> 4)) ^ (l & 7)) * 16;
                                        const uint4 a = x4(ybuf + aoff);
                                        const int si = 2 * k + (j >> 1);
                                        const u32 sa = sy_s[sr * 2 + (j >> 1)];
#pragma unroll
                                        for (int c = 0; c < 4; c += 2) {
                                            const int row = n + c * 8 + (l & 7) + (l >> 4) * 8;
                                            const int wr = (k == 4) ? (row >> 1) : row;
                                            const int seg = 2 * j + ((l >> 3) & 1) + ((k == 4) ? (row & 1) * 4 : 0);
                                            const uint4 v = w4(wbuf + wr * 128 + (seg ^ (wr & 7)) * 16);
                                            const int sb = (n + c * 8 + g) * 9 + si;
                                            if (j == nj - 1 && c == 2) {
                                                arrive(sm(&y_empty[s]));
                                                if (is_last) arrive(sm(&w_empty[k]));
                                            }
                                            mma(acc[c],     a, v.x, v.y, sa, sw_cur[sb],      j & 1);
                                            mma(acc[c + 1], a, v.z, v.w, sa, sw_cur[sb + 72], j & 1);
                                        }
                                    }
                                } else {
                                    arrive(sm(&y_empty[s]));
                                    if (is_last) arrive(sm(&w_empty[k]));
                                }
                                ++y_iter;
                            }
                            // K6 4-instr 4x4 quad-transpose + 16B v4.bf16x2 hardware atomic
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                const int rr = m + g + 8 * half;
                                u32 p[4];
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    __nv_bfloat162 vv = __floats2bfloat162_rn(
                                        acc[c].d[2 * half + 0], acc[c].d[2 * half + 1]);
                                    memcpy(&p[c], &vv, 4);
                                }
                                {
                                    u32 t0 = (q & 2) ? p[0] : p[2];
                                    u32 t1 = (q & 2) ? p[1] : p[3];
                                    u32 s0 = __shfl_xor_sync(qmask, t0, 2, 4);
                                    u32 s1 = __shfl_xor_sync(qmask, t1, 2, 4);
                                    if (!(q & 2)) { p[2] = s0; p[3] = s1; } else { p[0] = s0; p[1] = s1; }
                                }
                                {
                                    u32 u0 = (q & 1) ? p[0] : p[1];
                                    u32 u1 = (q & 1) ? p[2] : p[3];
                                    u32 r0 = __shfl_xor_sync(qmask, u0, 1, 4);
                                    u32 r1 = __shfl_xor_sync(qmask, u1, 1, 4);
                                    if (!(q & 1)) { p[1] = r0; p[3] = r1; } else { p[0] = r0; p[2] = r1; }
                                }
                                if (rr < cnt64) {
                                    const int token = pair[first + rr] / K;
                                    __nv_bfloat16* dst = tmp_bf16 + (size_t)token * (size_t)chunk_cols +
                                                         (size_t)slice * 128u + n + 8 * q;
                                    red_add_bf16x8(dst, make_uint4(p[0], p[1], p[2], p[3]), kh);
                                }
                            }
                        }
                        ++w_iter;
                    }
                }
            }
            __threadfence();
            grid.sync();
            const int vecs_per_row = chunk_cols >> 3;
            const size_t total_v = (size_t)rows * (size_t)vecs_per_row;
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            for (size_t idx = (size_t)blockIdx.x * 544u + t; idx < total_v; idx += (size_t)gridDim.x * 544u) {
                const size_t rord = idx / (size_t)vecs_per_row;
                const int vcol = int(idx - rord * (size_t)vecs_per_row);
                const int lcol = vcol << 3;
                int token;
                size_t pos;
                if (rmap.balanced) {
                    const int owner = int(rord / (size_t)loc_pad);
                    const int lrow  = int(rord - (size_t)owner * (size_t)loc_pad);
                    token = (lrow << 2) + owner;
                    pos = ((size_t)(owner * bands + b) * (size_t)loc_pad + (size_t)lrow) * (size_t)width +
                          (size_t)(start + lcol);
                } else {
                    token = int(rord);
                    pos = w2_scatter_bf16_index(rmap, token, bands, b, loc_pad, width, start + lcol);
                }
                __nv_bfloat16* tptr = tmp_bf16 + (size_t)token * (size_t)chunk_cols + lcol;
                uint4 raw = ld_hint_u4_w72(tptr, kh);
                if (shared) raw = add_shared_bf16x8(raw, shared, token, b * width + start + lcol, ch);
                st_hint_u4_w72(mr + pos, raw, ch);
                st_hint_u4_w72(tptr, zero4, kh);
            }
            __threadfence();
            grid.sync();
        }
        if (!blockIdx.x && !t) {
            if (ready_value) sequence = *ready_value;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(ready + b), "r"(sequence) : "memory");
        }
    }
}

// Fast 0-ULP ordered W2: computes directly from MMA fragments with
// per-(token, 32-col warp group, lane-q) acquire/release flags. Removes the
// 64KB shared redistribution and vectorizes the FP32 partial RMW.
template <int bands, int group, bool FlatOut = false>
__global__ __launch_bounds__(512, 1) void w2_direct(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap w,
    const __grid_constant__ CUtensorMap tail, const byte* __restrict__ ys, const byte* __restrict__ ws,
    const Tile* tiles, int nt_host, const int* nt_dev, const int* pair, int rows, const float* __restrict__ shared, float* tmp,
    __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad) {
    const int nt = nt_dev ? *nt_dev : nt_host;
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[2];
    constexpr int Step = 256 * 128;
    auto scales = reinterpret_cast<uint16_t*>(data + 2 * Step);
    int t = threadIdx.x, warp = t / 32, l = t & 31, q = l & 3, g = l / 4;
    int m = warp / 4 * 32, n = warp % 4 * 32;
    const u32 base = sm(data), bar = sm(bars);
    // Scratch: [rows][group*128] FP32 partials, then flags
    // [group*16 colgroups][rows], then racy-free claim counters per 128-col slice.
    int* flags = reinterpret_cast<int*>(tmp + group * rows * 128);
    int* counters = flags + rows * group * 16;
    for (int a = blockIdx.x * 512 + t; a < rows * group * 16; a += gridDim.x * 512) flags[a] = 0;
    if (!blockIdx.x && t < H / 128) counters[t] = 0;
    __shared__ int tk;
    if (!t) {
        init(bar, 1);
        init(bar + 8, 1);
        publish();
    }
    grid.sync();
    const int width = H / bands;
    int iter = 0;
#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += group * 128) {
            const int slices = min(group, (width - start) / 128);
            const int chunk_cols = slices * 128;
            const int epoch = (b * H + start) * K;
            for (;;) {
                if (!t) tk = atomicAdd(counters + (b * width + start) / 128, 1);
                __syncthreads();
                int task = tk;
                if (task >= nt * slices) break;
                const Tile tile = tiles[task / slices];
                int slice = task % slices, col = b * width + start + slice * 128;
                int first = tile.begin, cnt = tile.count;
                auto stage = [&](int k) {
                    int s = (iter + k) & 1;
                    if (!t) {
                        u32 dst = base + s * Step, fb = bar + 8 * s;
                        expect(fb, (k == 4 ? 64 : 128) * 64 + ((cnt + 31) / 32) * 32 * 128);
                        tma(dst, y, 128 * k, first, 0, fb, cold());
#pragma unroll
                        for (int u = 32; u < 128; u += 32)
                            if (u < cnt) tma(dst + u * 128, y, 128 * k, first + u, 0, fb, cold());
                        if (k == 4)
                            tma(dst + 128 * 128, tail, 0, col / 2, tile.e, fb, cold());
                        else
                            tma(dst + 128 * 128, w, 0, col, tile.e * 4 + k, fb, cold());
                    }
                };
                stage(0);
                stage(1);
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    int a = t + i * 512;
                    if (a < cnt * 9) scales[a] = reinterpret_cast<const uint16_t*>(ys)[first * 9 + a];
                }
                if (t < 144)
                    reinterpret_cast<uint4*>(scales + 128 * 9)[t] =
                        reinterpret_cast<const uint4*>(ws + (tile.e * H + col) * 18)[t];
                Acc acc[2][4] = {};
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 5; ++k) {
                    int s = (iter + k) & 1;
                    u32 buf = base + s * Step;
                    wait(bar + 8 * s, ((iter + k) / 2) & 1);
                    if (m < cnt) {
#pragma unroll
                        for (int j = 0; j < (k == 4 ? 2 : 4); ++j) {
                            uint4 a[2];
                            int off = (m + (l & 15)) * 128 + ((2 * j + l / 16) ^ (l & 7)) * 16;
#pragma unroll
                            for (int r = 0; r < 2; ++r) a[r] = x4(buf + off + r * 16 * 128);
#pragma unroll
                            for (int c = 0; c < 4; c += 2) {
                                int row = n + c * 8 + (l & 7) + (l / 16) * 8;
                                int wr = k == 4 ? row / 2 : row;
                                int seg = 2 * j + ((l / 8) & 1) + (k == 4 ? (row & 1) * 4 : 0);
                                uint4 v = w4(buf + 128 * 128 + wr * 128 + (seg ^ (wr & 7)) * 16);
                                int si = 2 * k + j / 2;
                                int sb = (128 + n + c * 8 + g) * 9 + si;
#pragma unroll
                                for (int r = 0; r < 2; ++r) {
                                    u32 sa = scales[(m + 16 * r + g + (q & 1) * 8) * 9 + si];
                                    mma(acc[r][c], a[r], v.x, v.y, sa, scales[sb], j & 1);
                                    mma(acc[r][c + 1], a[r], v.z, v.w, sa, scales[sb + 72], j & 1);
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (k < 3) stage(k + 2);
                }
                iter += 5;
                // Direct ordered epilogue: each lane owns its column pair(s)
                // for 8 columns (c=0..3) of each row, so per-lane q flags
                // enforce expert order without any cross-lane synchronization.
                const int nidx = n >> 5;
                const int flag_base = ((slice * 4 + nidx) * 4 + q) * rows;
                const int tmp_col = slice * 128 + n + 2 * q;
                const int col_row = b * width + start + slice * 128 + n + 2 * q;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        int row = m + 16 * r + g + 8 * half;
                        if (row < cnt) {
                            int id = pair[first + row];
                            int token = id / K, ord = id % K;
                            int* flag = flags + flag_base + token;
                            if (ord) acquire(flag, epoch + ord);
                            float* tp = tmp + (size_t)token * chunk_cols + tmp_col;
                            if (ord != K - 1) {
                                if (!ord) {
#pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        float2 v = {acc[r][c].d[2 * half], acc[r][c].d[2 * half + 1]};
                                        *reinterpret_cast<float2*>(tp + c * 8) = v;
                                    }
                                } else {
#pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        float2 p = *reinterpret_cast<const float2*>(tp + c * 8);
                                        float2 v = {p.x + acc[r][c].d[2 * half], p.y + acc[r][c].d[2 * half + 1]};
                                        *reinterpret_cast<float2*>(tp + c * 8) = v;
                                    }
                                }
                                release(flag, epoch + ord + 1);
                            } else {
                                const float* sp = shared ? shared + (size_t)token * H + col_row : nullptr;
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    float2 p = ord ? *reinterpret_cast<const float2*>(tp + c * 8)
                                                   : make_float2(0.f, 0.f);
                                    float v0 = p.x + acc[r][c].d[2 * half];
                                    float v1 = p.y + acc[r][c].d[2 * half + 1];
                                    if (sp) {
                                        float2 z = *reinterpret_cast<const float2*>(sp + c * 8);
                                        v0 += z.x; v1 += z.y;
                                    }
                                    struct alignas(4) P2 { __nv_bfloat162 v; };
                                    P2 pv = {__floats2bfloat162_rn(v0, v1)};
                                    u32 bits;
                                    memcpy(&bits, &pv, sizeof(bits));
                                    int gcol = col_row + c * 8;
                                    if constexpr (FlatOut) {
                                        asm volatile("st.global.L2::cache_hint.u32 [%0],%1,%2;" ::"l"(
                                                         mr + (size_t)token * H + gcol),
                                                     "r"(bits), "l"(cold())
                                                     : "memory");
                                    } else {
                                        int pos = int(w2_scatter_bf16_index(
                                            rmap, token, bands, b, loc_pad, width,
                                            start + slice * 128 + n + c * 8 + 2 * q));
                                        asm volatile("st.global.L2::cache_hint.u32 [%0],%1,%2;" ::"l"(mr + pos),
                                                     "r"(bits), "l"(cold())
                                                     : "memory");
                                    }
                                }
                            }
                        }
                    }
                }
                publish();
                __syncthreads();
            }
            grid.sync();
        }
        if constexpr (!FlatOut) {
            if (!blockIdx.x && !t) {
                if (ready_value) sequence = *ready_value;
                __threadfence_system();
                asm volatile("st.release.sys.global.u32 [%0],%1;" ::"l"(ready + b), "r"(sequence) : "memory");
            }
        }
    }
}
// Lock-free W2 with fire-and-forget FP32 vector reductions into an
// L2-resident chunk band buffer, then a vectorized BF16 cast + zero pass.
// Numerically equivalent to the ordered kernel (FP32 sum of the six
// expert partials + optional shared addend, one final BF16 round).
template <int bands, int group, bool FlatOut = false>
__global__ __launch_bounds__(512, 1) void w2_atomic(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap w,
    const __grid_constant__ CUtensorMap tail, const byte* __restrict__ ys, const byte* __restrict__ ws,
    const Tile* tiles, int nt_host, const int* nt_dev, const int* pair, int rows, const float* __restrict__ shared, float* tmp,
    __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad) {
    const int nt = nt_dev ? *nt_dev : nt_host;
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[2];
    constexpr int Step = 256 * 128;
    auto scales = reinterpret_cast<uint16_t*>(data + 2 * Step);
    int t = threadIdx.x, warp = t / 32, l = t & 31, q = l & 3, g = l / 4;
    int m = warp / 4 * 32, n = warp % 4 * 32;
    const u32 base = sm(data), bar = sm(bars);
    // Scratch layout: [rows][group*128] FP32 partials, then one claim
    // counter per 128-column slice of H. Counters are initialized once.
    int* counters = reinterpret_cast<int*>(tmp + group * rows * 128);
    {
        float4* z = reinterpret_cast<float4*>(tmp);
        const int n4 = (group * rows * 128) / 4;
        for (int i = blockIdx.x * 512 + t; i < n4; i += gridDim.x * 512)
            z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (!blockIdx.x && t < H / 128) counters[t] = 0;
    __shared__ int tk;
    if (!t) {
        init(bar, 1);
        init(bar + 8, 1);
        publish();
    }
    grid.sync();
    const int width = H / bands;
    int iter = 0;
#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += group * 128) {
            const int slices = min(group, (width - start) / 128);
            const int chunk_cols = slices * 128;
            for (;;) {
                if (!t) tk = atomicAdd(counters + (b * width + start) / 128, 1);
                __syncthreads();
                int task = tk;
                if (task >= nt * slices) break;
                const Tile tile = tiles[task / slices];
                int slice = task % slices, col = b * width + start + slice * 128;
                int first = tile.begin, cnt = tile.count;
                auto stage = [&](int k) {
                    int s = (iter + k) & 1;
                    if (!t) {
                        u32 dst = base + s * Step, fb = bar + 8 * s;
                        expect(fb, (k == 4 ? 64 : 128) * 64 + ((cnt + 31) / 32) * 32 * 128);
                        tma(dst, y, 128 * k, first, 0, fb, cold());
#pragma unroll
                        for (int u = 32; u < 128; u += 32)
                            if (u < cnt) tma(dst + u * 128, y, 128 * k, first + u, 0, fb, cold());
                        if (k == 4)
                            tma(dst + 128 * 128, tail, 0, col / 2, tile.e, fb, cold());
                        else
                            tma(dst + 128 * 128, w, 0, col, tile.e * 4 + k, fb, cold());
                    }
                };
                stage(0);
                stage(1);
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    int a = t + i * 512;
                    if (a < cnt * 9) scales[a] = reinterpret_cast<const uint16_t*>(ys)[first * 9 + a];
                }
                if (t < 144)
                    reinterpret_cast<uint4*>(scales + 128 * 9)[t] =
                        reinterpret_cast<const uint4*>(ws + (tile.e * H + col) * 18)[t];
                Acc acc[2][4] = {};
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 5; ++k) {
                    int s = (iter + k) & 1;
                    u32 buf = base + s * Step;
                    wait(bar + 8 * s, ((iter + k) / 2) & 1);
                    if (m < cnt) {
#pragma unroll
                        for (int j = 0; j < (k == 4 ? 2 : 4); ++j) {
                            uint4 a[2];
                            int off = (m + (l & 15)) * 128 + ((2 * j + l / 16) ^ (l & 7)) * 16;
#pragma unroll
                            for (int r = 0; r < 2; ++r) a[r] = x4(buf + off + r * 16 * 128);
#pragma unroll
                            for (int c = 0; c < 4; c += 2) {
                                int row = n + c * 8 + (l & 7) + (l / 16) * 8;
                                int wr = k == 4 ? row / 2 : row;
                                int seg = 2 * j + ((l / 8) & 1) + (k == 4 ? (row & 1) * 4 : 0);
                                uint4 v = w4(buf + 128 * 128 + wr * 128 + (seg ^ (wr & 7)) * 16);
                                int si = 2 * k + j / 2;
                                int sb = (128 + n + c * 8 + g) * 9 + si;
#pragma unroll
                                for (int r = 0; r < 2; ++r) {
                                    u32 sa = scales[(m + 16 * r + g + (q & 1) * 8) * 9 + si];
                                    mma(acc[r][c], a[r], v.x, v.y, sa, scales[sb], j & 1);
                                    mma(acc[r][c + 1], a[r], v.z, v.w, sa, scales[sb + 72], j & 1);
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (k < 3) stage(k + 2);
                }
                iter += 5;
                // Fire-and-forget FP32 vector reduction directly from the
                // MMA fragments into the L2-resident chunk buffer.
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            int row = m + 16 * r + g + 8 * half;
                            if (row < cnt) {
                                int token = pair[first + row] / K;
                                float* ptr = tmp + (size_t)token * chunk_cols + slice * 128 + n + c * 8 + 2 * q;
                                float v0 = acc[r][c].d[2 * half + 0];
                                float v1 = acc[r][c].d[2 * half + 1];
                                red_add2(ptr, v0, v1);
                            }
                        }
                    }
                }
                publish();
                __syncthreads();
            }
            // Join all reductions, then cast FP32 -> BF16 (+shared) and
            // clear the band buffer for the next chunk.
            __threadfence();
            grid.sync();
            const int chunk_band = b * width + start;
            const int cols4 = chunk_cols >> 2;
            const int total4 = rows * cols4;
            for (int i = blockIdx.x * 512 + t; i < total4; i += gridDim.x * 512) {
                float4 a = read4(tmp + (size_t)i * 4, keep_hint());
                int token = i / cols4, c4 = i - token * cols4;
                int local_col = c4 << 2;
                int col = chunk_band + local_col;
                if (shared) {
                    float4 z = read4(shared + (size_t)token * H + col, cold());
                    a.x += z.x; a.y += z.y; a.z += z.z; a.w += z.w;
                }
                struct alignas(8) Pack { __nv_bfloat162 x, y; };
                Pack vv = {__floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w)};
                u64 bits;
                memcpy(&bits, &vv, sizeof(bits));
                if constexpr (FlatOut) {
                    asm volatile("st.global.L2::cache_hint.u64 [%0],%1,%2;" ::"l"(
                                     mr + (size_t)token * H + col),
                                 "l"(bits), "l"(cold())
                                 : "memory");
                } else {
                    int pos = int(w2_scatter_bf16_index(
                        rmap, token, bands, b, loc_pad, width, start + local_col));
                    asm volatile("st.global.L2::cache_hint.u64 [%0],%1,%2;" ::"l"(mr + pos), "l"(bits),
                                 "l"(cold())
                                 : "memory");
                }
                write4(tmp + (size_t)i * 4, make_float4(0.f, 0.f, 0.f, 0.f));
            }
            __threadfence();
            grid.sync();
        }
        if constexpr (!FlatOut) {
            if (!blockIdx.x && !t) {
                if (ready_value) sequence = *ready_value;
                __threadfence_system();
                asm volatile("st.release.sys.global.u32 [%0],%1;" ::"l"(ready + b), "r"(sequence) : "memory");
            }
        }
    }
}
// At 8K use 4+4+2 slices per 1280-column band or 3+2 per 640.
// The workspace calculation covers the wider of the two choices.
inline const void* down_kernel(int bands, int group) {
    if (group == 1) return bands == 4 ? (const void*)w2<4, 1> : (const void*)w2<8, 1>;
    if (group == 4) return bands == 4 ? (const void*)w2<4, 4> : (const void*)w2<8, 3>;
    return bands == 4 ? (const void*)w2<4, 2> : (const void*)w2<8, 2>;
}
inline const void* down_kernel_flat(int bands, int group) {
    if (group == 1) return bands == 4 ? (const void*)w2<4, 1, true> : (const void*)w2<8, 1, true>;
    if (group == 4) return bands == 4 ? (const void*)w2<4, 4, true> : (const void*)w2<8, 3, true>;
    return bands == 4 ? (const void*)w2<4, 2, true> : (const void*)w2<8, 2, true>;
}
inline const void* down_kernel_direct(int bands, int group) {
    if (group == 4) return bands == 4 ? (const void*)w2_direct<4, 4> : (const void*)w2_direct<8, 3>;
    if (group == 1) return bands == 4 ? (const void*)w2_direct<4, 1> : (const void*)w2_direct<8, 1>;
    return bands == 4 ? (const void*)w2_direct<4, 2> : (const void*)w2_direct<8, 2>;
}
inline const void* down_kernel_direct_flat(int bands, int group) {
    if (group == 4) return bands == 4 ? (const void*)w2_direct<4, 4, true> : (const void*)w2_direct<8, 3, true>;
    if (group == 1) return bands == 4 ? (const void*)w2_direct<4, 1, true> : (const void*)w2_direct<8, 1, true>;
    return bands == 4 ? (const void*)w2_direct<4, 2, true> : (const void*)w2_direct<8, 2, true>;
}
inline const void* down_kernel_atomic(int bands, int group) {
    if (group == 1) return bands == 4 ? (const void*)w2_atomic<4, 1> : (const void*)w2_atomic<8, 1>;
    if (group == 4) return bands == 4 ? (const void*)w2_atomic<4, 4> : (const void*)w2_atomic<8, 3>;
    return bands == 4 ? (const void*)w2_atomic<4, 2> : (const void*)w2_atomic<8, 2>;
}
inline const void* down_kernel_atomic_flat(int bands, int group) {
    if (group == 1) return bands == 4 ? (const void*)w2_atomic<4, 1, true> : (const void*)w2_atomic<8, 1, true>;
    if (group == 4) return bands == 4 ? (const void*)w2_atomic<4, 4, true> : (const void*)w2_atomic<8, 3, true>;
    return bands == 4 ? (const void*)w2_atomic<4, 2, true> : (const void*)w2_atomic<8, 2, true>;
}
} // namespace detail
// Default to the ordered path (also used for checkpoint_prefill).
inline int w2_mode_default() {
    const char* v = std::getenv("DSV41_V2_W2_ATOMIC");
    if (v && v[0] == '1' && !v[1]) return 1;
    if (v && v[0] == '2' && !v[1]) return 2;
    return 0;
}
// The RDMA band and the L2 scratch width are independent. Reuse the
// same uninitialized workspace for every chunk within the launch.
inline int slices_w2(int m) {
    return m <= 8192 ? 4 : (m <= 16384 ? 2 : 1);
}
inline size_t scratch_bytes_one(int m) {
    return m > 0 ? (size_t(slices_w2(m)) * m * (128 + 16) + H / 128) * sizeof(u32) : 0;
}
inline size_t scratch_bytes(int m) {
    if (m <= 0) return 0;
    size_t b = scratch_bytes_one(m);
    if (m > 16384) b = std::max(b, scratch_bytes_one(16384));
    if (m > 8192)  b = std::max(b, scratch_bytes_one(8192));
    return b;
}
// Wave 72: DSV41_V2_W2_TILE_Y modes:
//   0: legacy w2 / w2_atomic / w2_direct
//   1: legacy 64-row w2_tile_y
//   2..5: W72 128-row Resident-Y N_TILE=64 (2=FP32, 3=BF16, 4=FP32+RsFp8, 5=BF16+RsFp8)
//   6..9: W72 Stage B 128-row Resident-Y N_TILE=128 K_STAGE=64 (6=FP32_EXACT, 7=BF16, 8=BFP16_15B, 9=ATOMIC_FP32)
inline int tile_y_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_V2_W2_TILE_Y");
        if (!v || !v[0]) return 0;
        int m = std::atoi(v);
        return (m >= 0 && m <= 11) ? m : 0;
    }();
    return mode;
}
// Wave 73: Hardware-LDSM w4 upgrade for TILE_Y=6/7:
//   0 (default): certified w2_tile_y_128 (512 threads, software FP4 unpack)
//   1: fixed 16-warp w2_tile_y_128_w4_16w (512 threads, 128-reg budget, STACK:0, hardware w4 LDSM)
//   2: legacy 17-warp w2_tile_y_128_ws (544 threads)
inline int w73_w2_hw_w4_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_W2_HW_W4");
        int m = (v && *v) ? std::atoi(v) : 0;
        return (m >= 0 && m <= 2) ? m : 0;
    }();
    return mode;
}
// Wave 73-r25/r29: L2 eviction policy on W2 weight TMA loads in w2_tile_y_128:
//   0 (default): stream_hint (0.125 evict_first = 87.5% normal L2)
//   1: last_exp ? cold() : stream_hint()
//   2: cold() (evict_first 1.0) on all W2 loads so 601 MB weights never evict 20 MiB tmp from GB10's 24 MiB L2
//   3: last_exp ? cold() : half_cold() (0.5 evict_first on non-last sibling tiles, 1.0 on last_exp)
inline int w73_w2_cold_w_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_W2_COLD_W");
        int m = (v && *v) ? std::atoi(v) : 0;
        return (m >= 0 && m <= 3) ? m : 0;
    }();
    return mode;
}
// Wave 73-r29: TY=7 (TmpMode==1) 0-BIT exact mr store mode:
//   0 (default): direct st_hint_u4_w72(mr + pos, bits, cold()) on ord == K - 1
//   1: write-through st.global.wt.v4.u32 on ord == K - 1 (zero L2 write-allocate / RFO on mapped C2C mr)
//   2: store ord == K - 1 in L2-hot tmp, then 100% coalesced 512B warp-burst WT linear drain tmp -> mr + L2 discard
inline int w73_w2_mr_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_W2_MR_MODE");
        int m = (v && *v) ? std::atoi(v) : 0;
        return (m >= 0 && m <= 2) ? m : 0;
    }();
    return mode;
}
// Wave 73-r37: 0-BIT exact optimized TY=7 W2 kernel (4-op FP4 unpack + hoisted scales +
// inter-tile TMA prefetch + 32-SHFL + 4x MLP L2 loads + compile-time HasShared).
inline int w73_w2_fast_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_W2_FAST");
        int m = (v && *v) ? std::atoi(v) : 0;
        return m > 0 ? 1 : 0;
    }();
    return mode;
}
// Zero leaves the original kernel, maps and allocation unchanged.
inline int tile_y_group_env() {
    static const int env = [] {
        const int mode = tile_y_mode();
        if (mode <= 0) return 0;
        const char* g = std::getenv("DSV41_V2_W2_G");
        const int n = (g && g[0]) ? std::atoi(g) : 0;
        if (mode == 1)
            return (n == 1 || n == 2 || n == 4 || n == 5 || n == 8 || n == 10) ? n : 0;
        if (mode >= 6)
            return (n == 1 || n == 2 || n == 3 || n == 4 || n == 5 || n == 8 || n == 10) ? n : 0;
        return (n == 1 || n == 2 || n == 3 || n == 4 || n == 5 || n == 8 || n == 10 || n == 20) ? n : 0;
    }();
    return env;
}
inline int tile_y_group_for_m(int m) {
    const int mode = tile_y_mode();
    if (mode <= 0) return 0;
    const int env = tile_y_group_env();
    if (env > 0) return env;
    if (m <= 0) m = 16384;
    static const size_t l2 = [] {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev) == cudaSuccess && v > 0)
            return size_t(v);
        return size_t(24) * 1024u * 1024u;
    }();
    const size_t budget = l2 * 7u / 8u;
    const bool small_l2 = l2 <= (size_t(32) * 1024u * 1024u);
    if (mode == 1) {
        for (int g : {10, 8, 5, 4, 2, 1}) {
            if (small_l2 && g > 4) continue;
            if (size_t(g) * size_t(m) * 128u * 4u <= budget) return g;
        }
        return 1;
    }
    if (mode >= 6) {
        const size_t eb = (mode == 6 || mode == 9) ? 4u : 2u;
        const int cap_g = small_l2 ? ((eb == 4u) ? 2 : 5) : 10;
        for (int g : {10, 8, 5, 4, 3, 2, 1}) {
            if (g > cap_g) continue;
            if (size_t(g) * size_t(m) * 128u * eb <= budget) return g;
        }
        return 1;
    }
    const size_t eb = (mode == 3 || mode == 5) ? 2u : 4u;
    const int cap_g = small_l2 ? ((eb == 2u) ? 10 : 5) : 20;
    for (int g : {20, 10, 8, 5, 4, 3, 2, 1}) {
        if (g > cap_g) continue;
        if (size_t(g) * size_t(m) * 64u * eb <= budget) return g;
    }
    return 1;
}
inline int tile_y_group() {
    static const int group = tile_y_group_for_m(16384);
    return group;
}
inline size_t tile_y_scratch_bytes(int m, int group) {
    const int mode = tile_y_mode();
    if (mode >= 6) {
        const size_t part = size_t(group) * size_t(m) * 128u * ((mode == 6 || mode == 9) ? 4u : 2u);
        const size_t expb = (mode == 8) ? ((size_t(group) * size_t(m) * 4u + 15u) & ~size_t(15u)) : 0u;
        const size_t extra = (mode == 11) ? 65536u : 0u;
        return part + expb + (size_t(group) * size_t(m) + size_t(H / 128)) * sizeof(u32) + extra;
    }
    if (mode >= 2) {
        const bool bf16 = (mode == 3 || mode == 5);
        const size_t part = size_t(group) * size_t(m) * 64u * (bf16 ? 2u : 4u);
        return part + (size_t(group) * size_t(m) + size_t(H / 64)) * sizeof(u32);
    }
    return (size_t(group) * m * 129 + H / 128) * sizeof(u32);
}
inline size_t tile_y_max_scratch_bytes(int cap) {
    if (cap <= 0 || tile_y_mode() <= 0) return 0;
    size_t best = tile_y_scratch_bytes(cap, tile_y_group_for_m(cap));
    for (int probe : {24576, 20480, 16384, 8192}) {
        if (probe < cap)
            best = std::max(best, tile_y_scratch_bytes(probe, tile_y_group_for_m(probe)));
    }
    return best;
}
// Pin the W2 FP32 chunk scratch in persisting L2 ONLY during W2 so streaming
// Y/W TMA traffic cannot evict live token partials, while leaving sp64_attn,
// cuBLASLt FP8, mHC, and W13 with full normal L2 caching.
inline size_t w2_persist_bytes(int m) {
    const int mode = tile_y_mode();
    const int grp = tile_y_group_for_m(m);
    if (mode >= 6) return (size_t)grp * (size_t)m * 128u * ((mode == 6 || mode == 9) ? 4u : 2u);
    if (mode >= 2) {
        const bool bf16 = (mode == 3 || mode == 5);
        return (size_t)grp * (size_t)m * 64u * (bf16 ? 2u : 4u);
    }
    if (mode == 1) return (size_t)grp * (size_t)m * 128u * sizeof(float);
    return (size_t)slices_w2(m) * (size_t)m * 128u * sizeof(float);
}
inline size_t w2_persist_l2_limit(int m) {
    const char* en = std::getenv("DSV41_V2_W2_L2");
    // W6 joint-loop tuning: enabled by default with an 8 MiB cap. Reserving
    // the full 16 MiB persisting L2 regressed sp64_attn +290 ms/21L, while
    // 8 MiB improves joint 4-layer time. DSV41_V2_W2_L2=0 disables.
    if (en && en[0] == '0' && !en[1]) return 0;
    if (m <= 0) return 0;
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
    if (prop.persistingL2CacheMaxSize <= 0 || prop.accessPolicyMaxWindowSize <= 0) return 0;
    size_t bytes = w2_persist_bytes(m);
    size_t maxw = (size_t)prop.accessPolicyMaxWindowSize;
    size_t maxp = (size_t)prop.persistingL2CacheMaxSize;
    // Wave 21: an explicit DSV41_V2_W2_L2_MIB override caps against the
    // hardware persistingL2CacheMaxSize, NOT the 8 MiB default. When unset,
    // keep the exact 8 MiB default (or maxp if smaller).
    const size_t kDefaultCap = size_t(8) * 1024u * 1024u;
    size_t cap = maxp < kDefaultCap ? maxp : kDefaultCap;
    if (const char* mib = std::getenv("DSV41_V2_W2_L2_MIB"); mib && mib[0]) {
        int v = std::atoi(mib);
        if (v <= 0) return 0;
        size_t c = (size_t)v * 1024u * 1024u;
        cap = c < maxp ? c : maxp;
    }
    size_t win = bytes < maxw ? bytes : maxw;
    return win < cap ? win : cap;
}
inline cudaError_t reserve_w2_persist_l2(int m, size_t* out_lim = nullptr) {
    size_t lim = w2_persist_l2_limit(m);
    if (out_lim) *out_lim = lim;
    if (!lim) return cudaSuccess;
    return cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, lim);
}
inline cudaError_t enable_w2_persist_l2(float* tmp, int m, size_t lim, cudaStream_t stream = 0) {
    if (!tmp || m <= 0 || !lim) return cudaSuccess;
    static const size_t maxw = [] {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess)
            return size_t(0);
        return prop.accessPolicyMaxWindowSize > 0 ? size_t(prop.accessPolicyMaxWindowSize) : size_t(0);
    }();
    if (!maxw) return cudaSuccess;
    size_t bytes = w2_persist_bytes(m);
    size_t win = bytes < maxw ? bytes : maxw;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = tmp;
    attr.accessPolicyWindow.num_bytes = win;
    attr.accessPolicyWindow.hitRatio = win > lim ? float(double(lim) / double(win)) : 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}
inline cudaError_t disable_w2_persist_l2(cudaStream_t stream = 0) {
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}
inline cudaError_t set_w2_persist_l2(float* tmp, int m, cudaStream_t stream = 0) {
    size_t lim = 0;
    cudaError_t e = reserve_w2_persist_l2(m, &lim);
    if (e != cudaSuccess || !lim) return e;
    return enable_w2_persist_l2(tmp, m, lim, stream);
}
inline cudaError_t clear_w2_persist_l2(cudaStream_t stream = 0) {
    (void)disable_w2_persist_l2(stream);
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
    return cudaSuccess;
}
// y is W13 output, w is pack_w2 output. Rebuild when m or either
// address changes. No padding is needed after the last W2 row.
inline cudaError_t prepare_w2(W2Maps& d, const byte* y, const byte* w, int m, bool tile_y = false) {
    d.rows = 0;
    if (!y || !w || m <= 0 || m > 32768 || m % TP) return cudaErrorInvalidValue;
    auto err = detail::map(d.y, y, I, m * K, 1, 128, 32, false, true);
    if (err != cudaSuccess) return err;
    err = detail::map(d.w, w, 64, H, E * 4, 128, 128, true, true);
    if (err != cudaSuccess) return err;
    err = detail::map(d.tail, w + size_t(E) * H * 256, 64, H / 2, E, 128, 64, true, true);
    if (err != cudaSuccess) return err;
    if (tile_y_mode() >= 6) {
        err = detail::map_swz(d.y_tail, y, I, m * K, 1, 64, 32, false, CU_TENSOR_MAP_SWIZZLE_64B);
        if (err != cudaSuccess) return err;
        err = detail::map_swz(d.w_u8, w, 64, H, E * 4, 64, 128, false, CU_TENSOR_MAP_SWIZZLE_64B);
        if (err != cudaSuccess) return err;
        err = detail::map_swz(d.tail_u8, w + size_t(E) * H * 256, 64, H / 2, E, 64, 64, false, CU_TENSOR_MAP_SWIZZLE_64B);
        if (err != cudaSuccess) return err;
        err = detail::map(d.w64, w, 64, H, E * 4, 128, 64, true, true);
        if (err != cudaSuccess) return err;
        err = detail::map(d.tail64, w + size_t(E) * H * 256, 64, H / 2, E, 128, 32, true, true);
        if (err != cudaSuccess) return err;
    } else if (tile_y_mode() >= 2) {
        err = detail::map(d.w64, w, 64, H, E * 4, 128, 64, true, true);
        if (err != cudaSuccess) return err;
        err = detail::map(d.tail64, w + size_t(E) * H * 256, 64, H / 2, E, 128, 32, true, true);
        if (err != cudaSuccess) return err;
    }
    for (int bands = 4; bands <= 8; bands *= 2) {
        if (tile_y) {
            const int tmode = tile_y_mode();
            if (tmode == 11) {
                const void* k = bands == 4 ? (const void*)detail::w2_ws_expert_16w<4>
                                           : (const void*)detail::w2_ws_expert_16w<8>;
                err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::WS16_SMEM_BYTES);
                if (err != cudaSuccess) return err;
            } else if (tmode >= 6) {
                const void* k = nullptr;
                if (tmode == 6) k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 0> : (const void*)detail::w2_tile_y_128<8, 0>;
                else if (tmode == 7) k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 1> : (const void*)detail::w2_tile_y_128<8, 1>;
                else if (tmode == 9) k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 3> : (const void*)detail::w2_tile_y_128<8, 3>;
                else if (tmode == 10) k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 4> : (const void*)detail::w2_tile_y_128<8, 4>;
                else k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 2> : (const void*)detail::w2_tile_y_128<8, 2>;
                err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                if (err != cudaSuccess) return err;
                if (tmode == 7) {
                    const void* km1 = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 1, 1>
                                                 : (const void*)detail::w2_tile_y_128<8, 1, 1>;
                    const void* km2 = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 1, 2>
                                                 : (const void*)detail::w2_tile_y_128<8, 1, 2>;
                    err = cudaFuncSetAttribute(km1, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                    if (err != cudaSuccess) return err;
                    err = cudaFuncSetAttribute(km2, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                    if (err != cudaSuccess) return err;
                }
                if (tmode == 7 && w73_w2_fast_mode() > 0) {
                    const void* kf0 = bands == 4 ? (const void*)detail::w2_tile_y_128_fast<4, false>
                                                 : (const void*)detail::w2_tile_y_128_fast<8, false>;
                    const void* kf1 = bands == 4 ? (const void*)detail::w2_tile_y_128_fast<4, true>
                                                 : (const void*)detail::w2_tile_y_128_fast<8, true>;
                    err = cudaFuncSetAttribute(kf0, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                    if (err != cudaSuccess) return err;
                    err = cudaFuncSetAttribute(kf1, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                    if (err != cudaSuccess) return err;
                }
                if (tmode == 6 || tmode == 7) {
                    const void* kw4 = (tmode == 6)
                        ? (bands == 4 ? (const void*)detail::w2_tile_y_128_w4_16w<4, 0> : (const void*)detail::w2_tile_y_128_w4_16w<8, 0>)
                        : (bands == 4 ? (const void*)detail::w2_tile_y_128_w4_16w<4, 1> : (const void*)detail::w2_tile_y_128_w4_16w<8, 1>);
                    err = cudaFuncSetAttribute(kw4, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                    if (err != cudaSuccess) return err;
                    const void* kws = (tmode == 6)
                        ? (bands == 4 ? (const void*)detail::w2_tile_y_128_ws<4, 0> : (const void*)detail::w2_tile_y_128_ws<8, 0>)
                        : (bands == 4 ? (const void*)detail::w2_tile_y_128_ws<4, 1> : (const void*)detail::w2_tile_y_128_ws<8, 1>);
                    err = cudaFuncSetAttribute(kws, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                    if (err != cudaSuccess) return err;
                }
            } else if (tmode >= 2) {
                const void* k = nullptr;
                if (tmode == 2) k = bands == 4 ? (const void*)detail::w2_tile_y_fp8_w72<4, false, false> : (const void*)detail::w2_tile_y_fp8_w72<8, false, false>;
                else if (tmode == 3) k = bands == 4 ? (const void*)detail::w2_tile_y_fp8_w72<4, true, false> : (const void*)detail::w2_tile_y_fp8_w72<8, true, false>;
                else if (tmode == 4) k = bands == 4 ? (const void*)detail::w2_tile_y_fp8_w72<4, false, true> : (const void*)detail::w2_tile_y_fp8_w72<8, false, true>;
                else k = bands == 4 ? (const void*)detail::w2_tile_y_fp8_w72<4, true, true> : (const void*)detail::w2_tile_y_fp8_w72<8, true, true>;
                err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileYW72Bytes);
                if (err != cudaSuccess) return err;
            } else {
                const void* k = bands == 4 ? (const void*)detail::w2_tile_y<4> : (const void*)detail::w2_tile_y<8>;
                err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileYBytes);
                if (err != cudaSuccess) return err;
            }
        }
        const int grp = slices_w2(m);
        const void* ks[] = {
            detail::down_kernel(bands, grp), detail::down_kernel_flat(bands, grp),
            detail::down_kernel_direct(bands, grp), detail::down_kernel_direct_flat(bands, grp),
            detail::down_kernel_atomic(bands, grp), detail::down_kernel_atomic_flat(bands, grp)};
        for (const void* k : ks) {
            err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::DownBytes);
            if (err != cudaSuccess) return err;
        }
    }
    if (tile_y) {
        const int tmode = tile_y_mode();
        if (tmode >= 6 && tmode <= 10) {
            const void* k10 = nullptr;
            if (tmode == 6) k10 = (const void*)detail::w2_tile_y_128<10, 0>;
            else if (tmode == 7) k10 = (const void*)detail::w2_tile_y_128<10, 1>;
            else if (tmode == 9) k10 = (const void*)detail::w2_tile_y_128<10, 3>;
            else if (tmode == 10) k10 = (const void*)detail::w2_tile_y_128<10, 4>;
            else k10 = (const void*)detail::w2_tile_y_128<10, 2>;
            err = cudaFuncSetAttribute(k10, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
            if (err != cudaSuccess) return err;
            if (tmode == 7) {
                err = cudaFuncSetAttribute((const void*)detail::w2_tile_y_128<10, 1, 1>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                if (err != cudaSuccess) return err;
                err = cudaFuncSetAttribute((const void*)detail::w2_tile_y_128<10, 1, 2>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                if (err != cudaSuccess) return err;
            }
            if (tmode == 7 && w73_w2_fast_mode() > 0) {
                err = cudaFuncSetAttribute((const void*)detail::w2_tile_y_128_fast<10, false>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                if (err != cudaSuccess) return err;
                err = cudaFuncSetAttribute((const void*)detail::w2_tile_y_128_fast<10, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileY128Bytes);
                if (err != cudaSuccess) return err;
            }
        }
    }
    d.rows = m;
    return err;
}
// One cooperative launch on 48 SMs. Provide disjoint buffers:
//   ys[m*K,18], ws[E,H,18], pair[m*K], shared[m,H] (FP32),
//   tmp from cudaMalloc(scratch_bytes(m)), mr[4,bands,m/4,H/bands]
//   (BF16), and ready[bands] (u32). mr and ready may be mapped host memory.
// Token i maps to owner i%4 and local row i/4. Reuse a TX arena only
// after its previous transmission completes. Use a fresh nonzero sequence
// distinct from the previous flags, or pass Module 4's device ready_value
// with sequence=0. The poller must acquire-load the aligned ready words.
inline cudaError_t launch_v2_directmr_w2(const W2Maps& d, const byte* ys, const byte* ws, const Tile* tiles,
                                         int nt, const int* pair, int m, const float* shared, float* tmp,
                                         __nv_bfloat16* mr, u32* ready, u32 sequence, int bands = 4,
                                         cudaStream_t stream = 0, const u32* ready_value = nullptr,
                                         int atomic_mode = -1,
                                         const aldrise_dsv41::V2RankMap* rmap_in = nullptr,
                                         int loc_pad_in = 0) {
    if (m <= 0 || m != d.rows || (bands != 4 && bands != 8) || nt < (m * K + 127) / 128 || nt > m * K ||
        !ys || !ws || !tiles || !pair || !tmp || !mr || !ready || (!sequence && !ready_value) ||
        (reinterpret_cast<uintptr_t>(tmp) & 127) || (reinterpret_cast<uintptr_t>(mr) & 7) ||
        (reinterpret_cast<uintptr_t>(ready) & 3))
        return cudaErrorInvalidValue;
    int group = slices_w2(m);
    const int* nt_dev = nullptr;
    aldrise_dsv41::V2RankMap rmap = rmap_in ? *rmap_in : aldrise_dsv41::V2RankMap::balanced_map();
    int loc_pad = loc_pad_in > 0 ? loc_pad_in : m / 4;
    void* args[] = {const_cast<CUtensorMap*>(&d.y),
                    const_cast<CUtensorMap*>(&d.w),
                    const_cast<CUtensorMap*>(&d.tail),
                    &ys,
                    &ws,
                    &tiles,
                    &nt,
                    &nt_dev,
                    &pair,
                    &m,
                    &shared,
                    &tmp,
                    &mr,
                    &ready,
                    &sequence,
                    &ready_value,
                    &rmap,
                    &loc_pad};
    const int mode = atomic_mode < 0 ? w2_mode_default() : atomic_mode;
    const void* kern = mode == 1 ? detail::down_kernel_atomic(bands, group)
                      : mode == 2 ? detail::down_kernel_direct(bands, group)
                                  : detail::down_kernel(bands, group);
    return cudaLaunchCooperativeKernel(kern, 48, 512, args, detail::DownBytes, stream);
}
// D2 prefill: nt read on device; no host readback / stream synchronize.
inline cudaError_t launch_v2_directmr_w2_dev(const W2Maps& d, const byte* ys, const byte* ws, const Tile* tiles,
                                             const int* nt_dev, const int* pair, int m, const float* shared, float* tmp,
                                             __nv_bfloat16* mr, u32* ready, u32 sequence, int bands = 4,
                                             cudaStream_t stream = 0, const u32* ready_value = nullptr,
                                             int atomic_mode = -1,
                                             const aldrise_dsv41::V2RankMap* rmap_in = nullptr,
                                             int loc_pad_in = 0,
                                             const byte* tile_y = nullptr, int tile_group = 0,
                                             const int* tile_offsets = nullptr,
                                             bool mr_linear_ok = false) {
    if (m <= 0 || m != d.rows || (bands != 4 && bands != 8 && bands != 10) || !nt_dev ||
        !ys || !ws || !tiles || !pair || !tmp || !mr || !ready || (!sequence && !ready_value) ||
        (reinterpret_cast<uintptr_t>(tmp) & 127) || (reinterpret_cast<uintptr_t>(mr) & 7) ||
        (reinterpret_cast<uintptr_t>(ready) & 3))
        return cudaErrorInvalidValue;
    int group = slices_w2(m);
    int nt_host = 0;
    aldrise_dsv41::V2RankMap rmap = rmap_in ? *rmap_in : aldrise_dsv41::V2RankMap::balanced_map();
    int loc_pad = loc_pad_in > 0 ? loc_pad_in : m / 4;
    // tile_y is the same base as d.y. Prepare with tile_y=true and
    // provide tile_y_scratch_bytes(m,tile_group) when opting in.
    if (tile_group) {
        const int tmode = tile_y_mode();
        if (tmode == 11) {
            if (bands == 10 || !tile_y || tile_group < 1 || tile_group > 10 ||
                (reinterpret_cast<uintptr_t>(ws) & 15))
                return cudaErrorInvalidValue;
            tile_group = std::min(tile_group, H / (128 * bands));
            static const int exp_chunk_cfg = [] {
                const char* v = std::getenv("DSV41_V2_W2_EXP_CHUNK");
                int c = (v && *v) ? std::atoi(v) : 99999;
                return c < 64 ? 64 : c;
            }();
            int max_exp_chunk = exp_chunk_cfg;
            void* wsargs[] = {const_cast<CUtensorMap*>(&d.y), const_cast<CUtensorMap*>(&d.w),
                              const_cast<CUtensorMap*>(&d.tail),
                              &ys, &ws, &tiles, &nt_dev, &pair,
                              &m, &shared, &tmp, &mr, &ready, &sequence, &ready_value, &rmap,
                              &loc_pad, &tile_group, &max_exp_chunk};
            const void* k = bands == 4 ? (const void*)detail::w2_ws_expert_16w<4>
                                       : (const void*)detail::w2_ws_expert_16w<8>;
            return cudaLaunchCooperativeKernel(k, 48, 544, wsargs, detail::WS16_SMEM_BYTES, stream);
        }
        if (tmode >= 6) {
            if (!tile_y || tile_group < 1 || tile_group > 10 ||
                (reinterpret_cast<uintptr_t>(ws) & 15))
                return cudaErrorInvalidValue;
            tile_group = std::min(tile_group, H / (128 * bands));
            const int hw_w4_mode = w73_w2_hw_w4_mode();
            if ((tmode == 6 || tmode == 7) && hw_w4_mode > 0 && bands != 10) {
                void* ws128[] = {const_cast<CUtensorMap*>(&d.y), const_cast<CUtensorMap*>(&d.y_tail),
                                 const_cast<CUtensorMap*>(&d.w64), const_cast<CUtensorMap*>(&d.tail64),
                                 &ys, &ws, &tiles, &nt_dev, &pair,
                                 &m, &shared, &tmp, &mr, &ready, &sequence, &ready_value, &rmap,
                                 &loc_pad, &tile_group};
                if (hw_w4_mode == 1) {
                    const void* kw4 = (tmode == 6)
                        ? (bands == 4 ? (const void*)detail::w2_tile_y_128_w4_16w<4, 0> : (const void*)detail::w2_tile_y_128_w4_16w<8, 0>)
                        : (bands == 4 ? (const void*)detail::w2_tile_y_128_w4_16w<4, 1> : (const void*)detail::w2_tile_y_128_w4_16w<8, 1>);
                    return cudaLaunchCooperativeKernel(kw4, 48, 512, ws128, detail::TileY128Bytes, stream);
                }
                const void* kws = (tmode == 6)
                    ? (bands == 4 ? (const void*)detail::w2_tile_y_128_ws<4, 0> : (const void*)detail::w2_tile_y_128_ws<8, 0>)
                    : (bands == 4 ? (const void*)detail::w2_tile_y_128_ws<4, 1> : (const void*)detail::w2_tile_y_128_ws<8, 1>);
                return cudaLaunchCooperativeKernel(kws, 48, 544, ws128, detail::TileY128Bytes, stream);
            }
            int cold_w = w73_w2_cold_w_mode();
            void* resident[] = {const_cast<CUtensorMap*>(&d.y), const_cast<CUtensorMap*>(&d.y_tail),
                                const_cast<CUtensorMap*>(&d.w_u8), const_cast<CUtensorMap*>(&d.tail_u8),
                                &ys, &ws, &tiles, &nt_dev, &pair,
                                &m, &shared, &tmp, &mr, &ready, &sequence, &ready_value, &rmap,
                                &loc_pad, &tile_group, &tile_offsets, &cold_w};
            const void* k = nullptr;
            if (tmode == 6) k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 0> : (bands == 10 ? (const void*)detail::w2_tile_y_128<10, 0> : (const void*)detail::w2_tile_y_128<8, 0>);
            else if (tmode == 7 && w73_w2_fast_mode() > 0 && w73_w2_mr_mode() == 0 && tile_offsets == nullptr) {
                void* fast_args[] = {const_cast<CUtensorMap*>(&d.y), const_cast<CUtensorMap*>(&d.y_tail),
                                     const_cast<CUtensorMap*>(&d.w_u8), const_cast<CUtensorMap*>(&d.tail_u8),
                                     &ys, &ws, &tiles, &nt_dev, &pair,
                                     &m, &shared, &tmp, &mr, &ready, &sequence, &ready_value, &rmap,
                                     &loc_pad, &tile_group, &cold_w};
                const void* kf = nullptr;
                if (shared == nullptr) {
                    kf = bands == 4 ? (const void*)detail::w2_tile_y_128_fast<4, false>
                       : (bands == 10 ? (const void*)detail::w2_tile_y_128_fast<10, false>
                                      : (const void*)detail::w2_tile_y_128_fast<8, false>);
                } else {
                    kf = bands == 4 ? (const void*)detail::w2_tile_y_128_fast<4, true>
                       : (bands == 10 ? (const void*)detail::w2_tile_y_128_fast<10, true>
                                      : (const void*)detail::w2_tile_y_128_fast<8, true>);
                }
                return cudaLaunchCooperativeKernel(kf, 48, 512, fast_args, detail::TileY128Bytes, stream);
            }
            else if (tmode == 7) {
                const int mrm = w73_w2_mr_mode();
                const int use_mrm = (mrm == 2 && mr_linear_ok && shared == nullptr && rmap.balanced && m == 4 * loc_pad)
                                        ? 2
                                        : (mrm >= 1 ? 1 : 0);
                if (use_mrm == 2)
                    k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 1, 2> : (bands == 10 ? (const void*)detail::w2_tile_y_128<10, 1, 2> : (const void*)detail::w2_tile_y_128<8, 1, 2>);
                else if (use_mrm == 1)
                    k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 1, 1> : (bands == 10 ? (const void*)detail::w2_tile_y_128<10, 1, 1> : (const void*)detail::w2_tile_y_128<8, 1, 1>);
                else
                    k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 1, 0> : (bands == 10 ? (const void*)detail::w2_tile_y_128<10, 1, 0> : (const void*)detail::w2_tile_y_128<8, 1, 0>);
            }
            else if (tmode == 9) k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 3> : (bands == 10 ? (const void*)detail::w2_tile_y_128<10, 3> : (const void*)detail::w2_tile_y_128<8, 3>);
            else if (tmode == 10) k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 4> : (bands == 10 ? (const void*)detail::w2_tile_y_128<10, 4> : (const void*)detail::w2_tile_y_128<8, 4>);
            else k = bands == 4 ? (const void*)detail::w2_tile_y_128<4, 2> : (bands == 10 ? (const void*)detail::w2_tile_y_128<10, 2> : (const void*)detail::w2_tile_y_128<8, 2>);
            return cudaLaunchCooperativeKernel(k, 48, 512, resident, detail::TileY128Bytes, stream);
        }
        if (bands == 10) return cudaErrorInvalidValue;
        if (tmode >= 2) {
            if (!tile_y || tile_group < 1 || tile_group > 20 ||
                ((reinterpret_cast<uintptr_t>(tile_y) | reinterpret_cast<uintptr_t>(ws)) & 15))
                return cudaErrorInvalidValue;
            tile_group = std::min(tile_group, H / (64 * bands));
            void* resident[] = {const_cast<CUtensorMap*>(&d.y), const_cast<CUtensorMap*>(&d.w64),
                                const_cast<CUtensorMap*>(&d.tail64), &ys, &ws, &tiles, &nt_dev, &pair,
                                &m, &shared, &tmp, &mr, &ready, &sequence, &ready_value, &rmap,
                                &loc_pad, &tile_y, &tile_group};
            const void* k = nullptr;
            if (tmode == 2) k = bands == 4 ? (const void*)detail::w2_tile_y_fp8_w72<4, false, false> : (const void*)detail::w2_tile_y_fp8_w72<8, false, false>;
            else if (tmode == 3) k = bands == 4 ? (const void*)detail::w2_tile_y_fp8_w72<4, true, false> : (const void*)detail::w2_tile_y_fp8_w72<8, true, false>;
            else if (tmode == 4) k = bands == 4 ? (const void*)detail::w2_tile_y_fp8_w72<4, false, true> : (const void*)detail::w2_tile_y_fp8_w72<8, false, true>;
            else k = bands == 4 ? (const void*)detail::w2_tile_y_fp8_w72<4, true, true> : (const void*)detail::w2_tile_y_fp8_w72<8, true, true>;
            return cudaLaunchCooperativeKernel(k, 48, 512, resident, detail::TileYW72Bytes, stream);
        }
        if (!tile_y || tile_group < 1 || tile_group > 10 ||
            ((reinterpret_cast<uintptr_t>(tile_y) | reinterpret_cast<uintptr_t>(ws)) & 15))
            return cudaErrorInvalidValue;
        tile_group = std::min(tile_group, H / (128 * bands));
        void* resident[] = {const_cast<CUtensorMap*>(&d.y), const_cast<CUtensorMap*>(&d.w),
                            const_cast<CUtensorMap*>(&d.tail), &ys, &ws, &tiles, &nt_dev, &pair,
                            &m, &shared, &tmp, &mr, &ready, &sequence, &ready_value, &rmap,
                            &loc_pad, &tile_y, &tile_group};
        const void* k = bands == 4 ? (const void*)detail::w2_tile_y<4> : (const void*)detail::w2_tile_y<8>;
        return cudaLaunchCooperativeKernel(k, 48, 512, resident, detail::TileYBytes, stream);
    }
    if (bands == 10) return cudaErrorInvalidValue;
    void* args[] = {const_cast<CUtensorMap*>(&d.y),
                    const_cast<CUtensorMap*>(&d.w),
                    const_cast<CUtensorMap*>(&d.tail),
                    &ys,
                    &ws,
                    &tiles,
                    &nt_host,
                    &nt_dev,
                    &pair,
                    &m,
                    &shared,
                    &tmp,
                    &mr,
                    &ready,
                    &sequence,
                    &ready_value,
                    &rmap,
                    &loc_pad};
    const int mode = atomic_mode < 0 ? w2_mode_default() : atomic_mode;
    const void* kern = mode == 1 ? detail::down_kernel_atomic(bands, group)
                      : mode == 2 ? detail::down_kernel_direct(bands, group)
                                  : detail::down_kernel(bands, group);
    return cudaLaunchCooperativeKernel(kern, 48, 512, args, detail::DownBytes, stream);
}
// Decode flat-output variant: local BF16 [m, H] (no cyclic band scatter,
// no ready flag). Same cooperative 48-CTA grid and device nt.
inline cudaError_t launch_v2_flat_w2_dev(const W2Maps& d, const byte* ys, const byte* ws, const Tile* tiles,
                                         const int* nt_dev, const int* pair, int m, const float* shared, float* tmp,
                                         __nv_bfloat16* out, int bands = 4, cudaStream_t stream = 0,
                                         int atomic_mode = -1,
                                         const aldrise_dsv41::V2RankMap* rmap_in = nullptr,
                                         int loc_pad_in = 0) {
    if (m <= 0 || m != d.rows || (bands != 4 && bands != 8) || !nt_dev ||
        !ys || !ws || !tiles || !pair || !tmp || !out ||
        (reinterpret_cast<uintptr_t>(tmp) & 127))
        return cudaErrorInvalidValue;
    int group = slices_w2(m);
    int nt_host = 0;
    u32* ready = nullptr;
    u32 sequence = 0;
    const u32* ready_value = nullptr;
    aldrise_dsv41::V2RankMap rmap = rmap_in ? *rmap_in : aldrise_dsv41::V2RankMap::balanced_map();
    int loc_pad = loc_pad_in > 0 ? loc_pad_in : m / 4;
    void* args[] = {const_cast<CUtensorMap*>(&d.y),
                    const_cast<CUtensorMap*>(&d.w),
                    const_cast<CUtensorMap*>(&d.tail),
                    &ys,
                    &ws,
                    &tiles,
                    &nt_host,
                    &nt_dev,
                    &pair,
                    &m,
                    &shared,
                    &tmp,
                    &out,
                    &ready,
                    &sequence,
                    &ready_value,
                    &rmap,
                    &loc_pad};
    const int mode = atomic_mode < 0 ? w2_mode_default() : atomic_mode;
    const void* kern = mode == 1 ? detail::down_kernel_atomic_flat(bands, group)
                      : mode == 2 ? detail::down_kernel_direct_flat(bands, group)
                                  : detail::down_kernel_flat(bands, group);
    return cudaLaunchCooperativeKernel(kern, 48, 512, args, detail::DownBytes, stream);
}
#undef V2_MOE_D
} // namespace v2_moe
