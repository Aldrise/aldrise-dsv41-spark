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
inline cudaError_t map(CUtensorMap& tm, const byte* ptr, int width, int rows, int experts, int bw, int bh,
                       bool fp4, bool swizzle) {
    cuuint64_t dim[] = {unsigned(fp4 ? width * 2 : width), unsigned(rows), unsigned(experts)};
    cuuint64_t stride[] = {unsigned(width), size_t(width) * rows};
    cuuint32_t box[] = {unsigned(bw), unsigned(bh), 1}, elem[] = {1, 1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &tm, fp4 ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_UINT8, 3,
        const_cast<byte*>(ptr), dim, stride, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}
#define V2_MOE_D __device__ __forceinline__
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
#pragma unroll
    for (int j = 0; j < 4; ++j) reinterpret_cast<uint16_t*>(y)[j * 4 + q] = fp8(a[j][0] * mul, a[j][1] * mul);
    if (!q) *ys = byte(s);
}

template <int M, int N, int D> struct Up {
    static constexpr int P = M, C = M / 32 * (N / 32), T = C * 32 + P;
    static constexpr int step = (M + 2 * N) * 128, bytes = D * step + (M + 2 * N) * 32;
};
template <int M, int N, int D>
__global__ __launch_bounds__(Up<M, N, D>::T,
                             1) void w13(const __grid_constant__ CUtensorMap w1,
                                         const __grid_constant__ CUtensorMap w3,
                                         const __grid_constant__ CUtensorMap s1,
                                         const __grid_constant__ CUtensorMap s3, const byte* __restrict__ x,
                                         const byte* __restrict__ xs, const Tile* tiles, const int* token,
                                         const float* rw, byte* __restrict__ y, byte* __restrict__ ys,
                                         const int* nt_dev, int ldx, int ldxs) {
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
            init(empty + 8 * i, C);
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
            int u = t - C * 32;
            int row = token[p + min(u, cnt - 1)];
            int src[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int a = u + i * M;
                src[i] = token[p + min(a / 8, cnt - 1)] * ldx + (a % 8) * 16;
            }
#pragma unroll 1
            for (int k = 0; k < H / 128; ++k) {
                int slot = k % D;
                u32 fb = full + slot * 8, dst = base + slot * Step;
                u32 sc = base + D * Step + ((k / 4) & 1) * S;
                if (k >= D) wait(empty + slot * 8, ((k / D) - 1) & 1);
                if (!u) {
                    // Transaction accounting counts packed bytes read by TMA.
                    expect(fb, 2 * N * 64 + ((k & 3) ? 0 : 2 * N * 16));
                    tma(dst + W, w1, 0, col, tile.e * 40 + k, fb, stream_hint());
                    tma(dst + W + N * 128, w3, 0, col, tile.e * 40 + k, fb, stream_hint());
                    if (!(k & 3)) {
                        tma(sc + M * 16, s1, 0, col, tile.e * 10 + k / 4, fb, stream_hint());
                        tma(sc + (M + N) * 16, s3, 0, col, tile.e * 10 + k / 4, fb, stream_hint());
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int a = u + i * M;
                    if (a < cnt * 8) cp16(dst + (a ^ ((a / 8) & 7)) * 16, x + size_t(src[i]) + k * 128);
                }
                if (!(k & 3)) cp16(sc + u * 16, xs + size_t(row) * ldxs + k * 4);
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
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                mma(acc[r][j], a[r], v.x, v.y, as[r], bs[j], b);
                                mma(acc[r][j + 1], a[r], v.z, v.w, as[r], bs[j + 1], b);
                            }
                        }
                    }
                }
                __syncwarp();
                if (!lane) arrive(empty + 8 * slot);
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
} // namespace detail

// The GB10 configuration has 12 consumer and 4 producer warps.
// The TMA issuer is lane zero of the first producer warp.
constexpr int Rows13 = 128, Cols13 = 96, Depth13 = 2;
struct W13Maps {
    CUtensorMap w1, w3, s1, s3;
};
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
    return cudaFuncSetAttribute(w13<Rows13, Cols13, Depth13>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                Up<Rows13, Cols13, Depth13>::bytes);
}
// x[m,H], xs[m,H/32], token and weight [m*K]. Outputs y[m*K,I] and
// ys[m*K,I/32] are dense. Each W2 TMA load swizzles Y for ldmatrix.x4.
inline cudaError_t launch_v2_tma_w13(const W13Maps& d, const byte* x, const byte* xs, const Tile* tiles,
                                     int nt, const int* token, const float* weight, byte* y, byte* ys,
                                     cudaStream_t stream = 0) {
    if (nt <= 0 || !tiles || !x || !xs || !token || !weight || !y || !ys) return cudaErrorInvalidValue;
    using U = detail::Up<Rows13, Cols13, Depth13>;
    detail::w13<Rows13, Cols13, Depth13><<<nt*(I / Cols13), U::T, U::bytes, stream>>>(
        d.w1, d.w3, d.s1, d.s3, x, xs, tiles, token, weight, y, ys, nullptr, H, H / 32);
    return cudaGetLastError();
}
// D2 prefill: persistent 48-CTA grid, nt read on device, optional packed
// activation rows (ldx=5328, xs=fp8_full+5120, ldxs=5328) to skip unpack.
inline cudaError_t launch_v2_tma_w13_dev(const W13Maps& d, const byte* x, const byte* xs, const Tile* tiles,
                                         const int* nt_dev, const int* token, const float* weight, byte* y, byte* ys,
                                         int ldx, int ldxs, int blocks = 48, cudaStream_t stream = 0) {
    if (!nt_dev || blocks <= 0 || !tiles || !x || !xs || !token || !weight || !y || !ys) return cudaErrorInvalidValue;
    using U = detail::Up<Rows13, Cols13, Depth13>;
    detail::w13<Rows13, Cols13, Depth13><<<blocks, U::T, U::bytes, stream>>>(
        d.w1, d.w3, d.s1, d.s3, x, xs, tiles, token, weight, y, ys, nt_dev, ldx, ldxs);
    return cudaGetLastError();
}
constexpr int Rows2 = 128;
struct W2Maps {
    CUtensorMap y, w, tail;
    int rows = 0;
};
namespace detail {
V2_MOE_D u64 cold() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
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
    return m <= 8192 ? 4 : 2;
}
inline size_t scratch_bytes(int m) {
    return m > 0 ? (size_t(slices_w2(m)) * m * (128 + 16) + H / 128) * sizeof(u32) : 0;
}
// Zero leaves the original kernel, maps and allocation unchanged.
inline int tile_y_group() {
    static const int group = [] {
        const char* v = std::getenv("DSV41_V2_W2_TILE_Y");
        if (!v || v[0] != '1' || v[1]) return 0;
        const char* g = std::getenv("DSV41_V2_W2_G");
        const int n = g ? std::atoi(g) : 0;
        return n == 1 || n == 2 || n == 5 || n == 8 || n == 10 ? n : 4;
    }();
    return group;
}
inline size_t tile_y_scratch_bytes(int m, int group) {
    return (size_t(group) * m * 129 + H / 128) * sizeof(u32);
}
// Pin the W2 FP32 chunk scratch in persisting L2 ONLY during W2 so streaming
// Y/W TMA traffic cannot evict live token partials, while leaving sp64_attn,
// cuBLASLt FP8, mHC, and W13 with full normal L2 caching.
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
    size_t bytes = (size_t)slices_w2(m) * (size_t)m * 128 * sizeof(float);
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
    size_t bytes = (size_t)slices_w2(m) * (size_t)m * 128 * sizeof(float);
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
    if (!y || !w || m <= 0 || m > 16384 || m % TP) return cudaErrorInvalidValue;
    auto err = detail::map(d.y, y, I, m * K, 1, 128, 32, false, true);
    if (err != cudaSuccess) return err;
    err = detail::map(d.w, w, 64, H, E * 4, 128, 128, true, true);
    if (err != cudaSuccess) return err;
    err = detail::map(d.tail, w + size_t(E) * H * 256, 64, H / 2, E, 128, 64, true, true);
    if (err != cudaSuccess) return err;
    for (int bands = 4; bands <= 8; bands *= 2) {
        if (tile_y) {
            const void* k = bands == 4 ? (const void*)detail::w2_tile_y<4> : (const void*)detail::w2_tile_y<8>;
            err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, detail::TileYBytes);
            if (err != cudaSuccess) return err;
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
                                             const byte* tile_y = nullptr, int tile_group = 0) {
    if (m <= 0 || m != d.rows || (bands != 4 && bands != 8) || !nt_dev ||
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
