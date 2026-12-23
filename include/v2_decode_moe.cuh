#pragma once
// One TP=4 rank. CUDA 13, -std=c++17 -arch=sm_121a -lcuda.
// Input and intermediate are block-32 E4M3 + UE8M0. Weights are native
// E2M1, low nibble first. Prefill and decode share the Module 1 weights.
#include "v2_tma_moe.cuh"
#include "v2_pdl.cuh"
#include "v2_direct_tx.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <cmath>
#include <cstdlib>

namespace v2_moe {
namespace decode {

using u8 = uint8_t;
using bf16 = __nv_bfloat16;
constexpr int TopK = K, MaxM = 128, MaxPairs = TopK * MaxM;
constexpr int R13 = 2 * I, N13 = H / 32, N2 = I / 32;
constexpr int W13Bytes = R13 * H / 2, W2Bytes = H * I / 2;
// The router emits TopK distinct expert IDs for each token. Store the
// (token, coefficient) rows in expert order. Each GPU plan is mutable
// between graph replays. The input/output pointers and M stay fixed.
struct Group {
    int expert, begin, count, reserved;
};
// Spark 4 measured: 5..8-row single-tile path is bit-exact but SLOWER on
// correlated M=5..14 (gate_up loses SM parallelism; the 4-row split re-read
// hits L2). Default keeps the 4-row split; compile with
// -DDSV41_DEC_MAX_TILE_ROWS=8 to select the wide-tile path.
#ifndef DSV41_DEC_MAX_TILE_ROWS
#define DSV41_DEC_MAX_TILE_ROWS 8
#endif
constexpr int MaxTileRows = DSV41_DEC_MAX_TILE_ROWS;
static_assert(MaxTileRows == 4 || MaxTileRows == 8, "decode tile width");
__host__ __device__ inline int tile_rows(int rem, int max_tile_rows = 4) {
    if (rem <= max_tile_rows) return rem;
    if (rem <= 2 * max_tile_rows) return (rem + 1) / 2;
    return max_tile_rows;
}
struct Plan {
    // tile_count is the device work count: one tile per active expert,
    // with additional tiles only for groups of more than eight rows.
    int active, tile_count;
    int token[MaxPairs];
    float route[MaxPairs];
    int order[MaxPairs];
    Group groups[MaxPairs];
    int max_tile_rows;

    __host__ __device__ int tiles() const { return tile_count; }
    __host__ __device__ int tile_width() const {
        return max_tile_rows > 0 ? max_tile_rows : 4;
    }

    // Single-writer helpers for constructing a plan from sorted routes.
    // Zero-initialize first. Fill token[] and route[] in the same order.
    // The router can also write this POD directly without the helpers.
    __host__ __device__ bool append(int expert, int begin, int count) {
        if (expert < 0 || expert >= E || count < 1 || count > MaxPairs || begin < 0 ||
            begin > MaxPairs - count)
            return false;
        if (tiles()) {
            Group prev = groups[tiles() - 1];
            if (expert <= prev.expert || begin != prev.begin + prev.count) return false;
        } else if (begin)
            return false;
        int at = tiles();
        // Up to eight rows share one expert weight stream. Larger groups are
        // balanced across two tiles so paired W2 work can reuse K blocks.
        const int mt = tile_width();
        while (count > 0) {
            int rows = tile_rows(count, mt);
            groups[at++] = {expert, begin, rows, 0};
            begin += rows;
            count -= rows;
        }
        ++active;
        tile_count = at;
        return true;
    }
    // W13 runs split experts first with their tiles adjacent to reuse
    // weights in L2, then heavy single tiles. W2 stays in expert order.
    __host__ __device__ bool finish(int m) {
        if (m < 1 || m > MaxM || !tiles()) return false;
        Group last = groups[tiles() - 1];
        if (last.begin + last.count != m * TopK) return false;
        int pos = 0;
        for (int size = MaxTileRows + 1; size >= 1; --size)
            for (int j = 0; j < tiles(); j++) {
                bool split = (j && groups[j].expert == groups[j - 1].expert) ||
                             (j + 1 < tiles() && groups[j].expert == groups[j + 1].expert);
                if ((split ? MaxTileRows + 1 : groups[j].count) == size) order[pos++] = j;
            }
        return true;
    }
};
struct ScaleTable {
    const u8 *data;
    int stride; // bytes per expert, including headers
};
struct Params {
    // Borrow Module 1's allocations as-is. No weight workspace or copy.
    const u8 *w1_packed, *w3_packed; // each [E,H/128,I,64]
    const u8 *w2_packed;             // [E,4,H,64] then [E,H/2,64]
    ScaleTable z13, z2;              // gate then up per expert, down separately
    const Plan *plan;
    const u8 *x, *xs;    // [M,H], [M,H/32]
    u8 *y, *ys;          // scratch [6*M,I] (2-byte aligned), [6*M,I/32]
    const float *shared; // [M,H], nullable
    bf16 *out;           // [M,H]
    int m;
    // Wave 16-B: 0 disables the new L2 prefetch / PDL paths (bit-identical
    // to the previous kernel schedule). Host launchers fill these from env.
    int pf_dist;
    int pdl;
    aldrise_dsv41::DecodeDirectTx dtx{};
    aldrise_dsv41::DecodeBandTx btx{};
};

// One header per row, mode in [31:30], minimum in [29:22]. The
// remaining bits hold a word offset or inline data. Delta bit planes
// have one bit per K block. W2 needs just 4/6/8 bytes per packed row.
template <int N> struct Codec {
    static_assert(N == N2 || N == N13);
    static constexpr int rows = N == N2 ? H : R13;
    static constexpr int fixed = rows * (N == N2 ? 8 : 4);
    static constexpr int cap = fixed + rows * ((N + 3) & ~3);
    __host__ __device__ static int bytes(int mode) {
        if (mode == 3) return 4 + ((N + 3) & ~3);
        return 4 + (N == N2 ? mode * 2 : (mode + 1) * 20);
    }
    __device__ static void encode(u8 *z, int r, const u8 *src, int *next, int *hist) {
        unsigned lo = 255, hi = 0;
        for (int k = 0; k < N; k++) {
            lo = min(lo, unsigned(src[k]));
            hi = max(hi, unsigned(src[k]));
        }
        unsigned d = hi - lo, mode = d <= 1 ? 0 : d <= 3 ? 1 : d <= 7 ? 2 : 3;
        if (hist) atomicAdd(hist + mode, 1);
        u32 header = (mode << 30) | (lo << 22);
        if (mode == 3) {
            int off = atomicAdd(next, (N + 3) / 4);
            header |= off;
            for (int j = 0; j < N; j++) z[fixed + off * 4 + j] = src[j];
        } else if constexpr (N == N2) {
            u32 a = 0, b = 0, c = 0;
#pragma unroll
            for (int k = 0; k < N2; k++) {
                unsigned v = src[k] - lo;
                a |= (v & 1) << k;
                b |= ((v >> 1) & 1) << k;
                c |= (v >> 2) << k;
            }
            header |= a | ((b & 3) << 18) | ((c & 3) << 20);
            if (mode >= 1) reinterpret_cast<uint16_t *>(z + 4 * rows)[r] = b >> 2;
            if (mode == 2) reinterpret_cast<uint16_t *>(z + 6 * rows)[r] = c >> 2;
        } else {
            int off = atomicAdd(next, 5 * (mode + 1));
            header |= off;
            u32 *p = reinterpret_cast<u32 *>(z + fixed) + off;
            for (int j = 0; j < 5; j++) {
                u32 a = 0, b = 0, c = 0;
#pragma unroll
                for (int k = 0; k < 32; k++) {
                    unsigned v = src[j * 32 + k] - lo;
                    a |= (v & 1) << k;
                    b |= ((v >> 1) & 1) << k;
                    c |= (v >> 2) << k;
                }
                p[j] = a;
                if (mode >= 1) p[5 + j] = b;
                if (mode == 2) p[10 + j] = c;
            }
        }
        reinterpret_cast<u32 *>(z)[r] = header;
    }
    const u8 *z;
    u32 head;
    int r;
    u32 a, b, c;
    __device__ Codec(const u8 *arena, int row)
        : z(arena), head(reinterpret_cast<const u32 *>(arena)[row]), r(row), a(0), b(0), c(0) {}
    __device__ __forceinline__ const u32 *payload() const {
        return reinterpret_cast<const u32 *>(z + fixed) + (head & 0x3fffff);
    }
    // Load once per 32 K blocks, then consume from registers.
    __device__ __forceinline__ void load(int chunk) {
        u32 mode = head >> 30;
        if constexpr (N == N2) {
            a = head;
            if (mode == 1 || mode == 2)
                b = ((head >> 18) & 3) | (u32(reinterpret_cast<const uint16_t *>(z + 4 * rows)[r]) << 2);
            if (mode == 2)
                c = ((head >> 20) & 3) | (u32(reinterpret_cast<const uint16_t *>(z + 6 * rows)[r]) << 2);
        } else {
            const u32 *p = payload() + chunk;
            a = p[0];
            if (mode == 1 || mode == 2) b = p[5];
            if (mode == 2) c = p[10];
        }
    }
    __device__ __forceinline__ u32 get(int k) const {
        if ((head >> 30) == 3) return reinterpret_cast<const u8 *>(payload())[k];
        u32 i = k & 31;
        return ((head >> 22) & 255) + ((a >> i) & 1) + 2 * ((b >> i) & 1) + 4 * ((c >> i) & 1);
    }
};
using C13 = Codec<N13>;
using C2 = Codec<N2>;

// Scale-only setup. Source rows match the raw inputs of Module 1:
// [E,I,N13] for gate and up separately or [E,H,N2] for down.
// C13 stores both matrices' records in the original gate,up order.
template <int N> static __global__ void pack_scales(const u8 *src, const u8 *up, u8 *dst,
                                                     int *next, int *hist) {
    using C = Codec<N>;
    int r = blockIdx.x * blockDim.x + threadIdx.x, e = blockIdx.y;
    if (r >= C::rows) return;
    const u8 *row;
    if constexpr (N == N13)
        row = (r < I ? src : up) + (e * I + r % I) * N;
    else
        row = src + (e * H + r) * N;
    C::encode(dst + size_t(e) * C::cap, r, row, next + e, hist);
}
// Temporary arena is E*C::cap bytes. next[E] counts payload words
// beyond the fixed region. Keep only fixed + 4*max(next) bytes per
// expert after encoding, using cudaMemcpy2D from pitch C::cap.
template <int N>
inline cudaError_t prepare_scales(u8 *arena, const u8 *src, const u8 *up, int *next, int *hist,
                                  cudaStream_t s) {
    using C = Codec<N>;
    if (!arena || !src || !next || (N == N13 && !up)) return cudaErrorInvalidValue;
    cudaError_t err = cudaMemsetAsync(next, 0, sizeof(int) * E, s);
    if (err != cudaSuccess) return err;
    if (hist && (err = cudaMemsetAsync(hist, 0, 4 * sizeof(int), s)) != cudaSuccess) return err;
    pack_scales<N><<<dim3((C::rows + 127) / 128, E), 128, 0, s>>>(src, up, arena, next, hist);
    return cudaGetLastError();
}

struct Vec {
    u32 a[8];
};
__device__ __forceinline__ Vec stream_weight(const void *p) {
    Vec v;
    asm("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.a[0]), "=r"(v.a[1]), "=r"(v.a[2]), "=r"(v.a[3]), "=r"(v.a[4]), "=r"(v.a[5]),
          "=r"(v.a[6]), "=r"(v.a[7])
        : "l"(p));
    return v;
}
__device__ __forceinline__ Vec stream_weight_256b_ef(const void *p) {
    Vec v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.a[0]), "=r"(v.a[1]), "=r"(v.a[2]), "=r"(v.a[3]), "=r"(v.a[4]), "=r"(v.a[5]),
          "=r"(v.a[6]), "=r"(v.a[7])
        : "l"(p));
    return v;
}
__device__ __forceinline__ Vec stream_weight_256b_norm(const void *p) {
    Vec v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.a[0]), "=r"(v.a[1]), "=r"(v.a[2]), "=r"(v.a[3]), "=r"(v.a[4]), "=r"(v.a[5]),
          "=r"(v.a[6]), "=r"(v.a[7])
        : "l"(p));
    return v;
}
__device__ __forceinline__ float scale(unsigned e) {
    u32 v = e << 23;
    asm("{ .reg .pred t; setp.eq.u32 t,%1,0; selp.u32 %0,0x00400000,%0,t; "
        "setp.eq.u32 t,%1,255; selp.u32 %0,0x7fc00000,%0,t; }"
        : "+r"(v)
        : "r"(e));
    return __uint_as_float(v);
}
__device__ __forceinline__ float activation(const u8 *p, const u8 *s) {
    u32 v;
    asm("{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
        "ld.global.nc.L2::cache_hint.u8 %0,[%1],pol; }"
        : "=r"(v)
        : "l"(p));
    return __half2float(__nv_cvt_fp8_to_halfraw((u8)v, __NV_E4M3)) * scale(*s);
}
__device__ __forceinline__ float2 activation_pair(const u8 *p, const u8 *s) {
    uint16_t v;
    asm("{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
        "ld.global.nc.L2::cache_hint.u16 %0,[%1],pol; }"
        : "=h"(v)
        : "l"(p));
    float2 a = __half22float2(__nv_cvt_fp8x2_to_halfraw2(v, __NV_E4M3));
    float factor = scale(*s);
    return {a.x * factor, a.y * factor};
}
__device__ __forceinline__ float round_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void quant(float g, float u, float route, u8 *y, u8 *ys, int lane) {
    g = fminf(round_bf(g), 10.f);
    u = fmaxf(-10.f, fminf(round_bf(u), 10.f));
    float v = round_bf((g / (1.f + expf(-g))) * u * route);
    float a = fabsf(v);
#pragma unroll
    for (int d = 16; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, d));
    u32 b = __float_as_uint(fmaxf(a, 1.e-4f) * (1.f / 448.f));
    unsigned e = min(254u, (b + 0x7fffff) >> 23);
    if (lane == 0) *ys = e;
    y[lane] = __nv_cvt_float_to_fp8(v / scale(e), __NV_SATFINITE, __NV_E4M3);
}

// Even lanes own the lower channels, odd lanes the upper channels.
// Use this permutation both for scale lookup and for the final stores.
template <int Half> __device__ __forceinline__ int channel(int lane) {
    return (lane >> 1) + (lane & 1) * Half;
}

// Each lane accumulates a complete column in increasing K order.
// Only the weight loads are split across pairs of lanes.
// L2Mode: 0 = original evict_first.v8, 1 = L1::no_allocate.L2::256B.evict_first.v8,
//         2 = L2::256B with normal retention on split experts (retain_l2) and evict_first otherwise.
template <int T, bool First, bool SharedAct = true, int L2Mode = 0>
__device__ __forceinline__ void project(const Params &p, int e, int col, int start, float (&g)[T],
                                        int count = T, bool retain_l2 = false) {
    constexpr int N = First ? N13 : N2;
    using C = Codec<N>;
    int lane = threadIdx.x % 32;
    ScaleTable table = First ? p.z13 : p.z2;
    const u8 *z = table.data + e * table.stride;
    int l = First ? lane : lane % 16;
    constexpr int Half = First ? 16 : 8;
    int ch = channel<Half>(l);
    C sg(z, col + ch);
    constexpr int R = First ? I : H;
    const u8 *base = First ? (col < I ? p.w1_packed : p.w3_packed) : p.w2_packed;
    const u8 *ptr = base + (e * (N / 4) * R + (First ? col % I : col)) * 64;
    // k counts groups of 32 weights. Each pair reads one 64-byte row
    // from the lower channels, then another with lane order reversed.
    // Each load spans 1 KiB per W13 warp or 512 B per W2 half-warp.
    auto fetch = [&](int k) {
        const int sector = (k & 2) ? 2 * Half + (l ^ 1) : l;
        const bool tail = !First && k == (I / 128) * 4;
        const u8* addr = tail
            ? base + E * (I / 128) * H * 64 + (e * H + col + ch) * 32
            : ptr + (k / 4) * R * 64 + sector * 32;
        Vec out;
        if constexpr (L2Mode == 0) out = stream_weight(addr);
        else if constexpr (L2Mode == 1) out = stream_weight_256b_ef(addr);
        else out = retain_l2 ? stream_weight_256b_norm(addr) : stream_weight_256b_ef(addr);
        if (p.pf_dist > 0) {
            const int ka = k + p.pf_dist;
            if (ka < N && (l & 3) == 0) {
                const bool tail_a = !First && ka == (I / 128) * 4;
                const int sector_a = (ka & 2) ? 2 * Half + (l ^ 1) : l;
                const u8* pa = tail_a
                    ? base + E * (I / 128) * H * 64 + (e * H + col + ch) * 32
                    : ptr + (ka / 4) * R * 64 + sector_a * 32;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(pa));
            }
        }
        return out;
    };
    // Unequal half-warps reuse a valid input for inactive positions.
    // stage2 masks these positions before adding to any output.
    int xrow[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        xrow[t] = First ? p.plan->token[start + t] : start + (t < count ? t : 0);
        g[t] = 0;
    }
    // Prefetch one K128 block of weights and D K64 activation vectors.
    // A W2 half-warp loads two neighboring FP8 values per lane.
    constexpr int D = First ? 2 : 1;
    Vec weights[2];
    float act[T][2 * D], act1[T][2 * D];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        weights[k] = fetch(2 * k);
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
#pragma unroll
        for (int k = 0; k < 2 * D; k++) {
            int j = xrow[t] * N + k;
            if constexpr (First) {
                act[t][k] = activation(p.x + j * 32 + l, p.xs + j);
            } else {
                float2 pair = activation_pair(p.y + j * 32 + l * 2, p.ys + j);
                act[t][k] = pair.x;
                act1[t][k] = pair.y;
            }
        }
    }
    sg.load(0);

#pragma unroll(First && (T == 1 || T == 3) ? 2 : 1)
    for (int k = 0; k < N; k += 2) {
        if constexpr (First) {
            if (k && !(k & 31)) {
                sg.load(k / 32);
            }
        }
        // For two channels A,B the even lane holds A.lo,B.hi
        // and the odd lane A.hi,B.lo. Exchange the high halves
        // and retain them for the next iteration (k + 2).
        Vec v = weights[0];
        if (!(k & 2)) {
            if (k + 2 < N) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    u32 a = v.a[i], b = weights[1].a[i];
                    v.a[i] = (lane & 1) ? b : a;
                    weights[1].a[i] = __shfl_xor_sync(~0u, (lane & 1) ? a : b, 1);
                }
            }
        } else {
            v = weights[1];
        }
        if (k + 4 < N) {
            if (k & 2) weights[1] = fetch(k + 4);
            else weights[0] = fetch(k + 4);
        }
#pragma unroll
        for (int b = 0; b < 2; b++) {
            float gs = scale(sg.get(k + b));
            float a[T], a1[T];
#pragma unroll
            for (int t = 0; t < T; t++) {
                a[t] = act[t][0];
#pragma unroll
                for (int i = 0; i < 2 * D - 1; i++) act[t][i] = act[t][i + 1];
                if constexpr (!First) {
                    a1[t] = act1[t][0];
#pragma unroll
                    for (int i = 0; i < 2 * D - 1; i++) act1[t][i] = act1[t][i + 1];
                }
                if (k + 2 * D < N) {
                    int j = xrow[t] * N + k + b + 2 * D;
                    if constexpr (First) {
                        act[t][2 * D - 1] = activation(p.x + j * 32 + l, p.xs + j);
                    } else {
                        float2 pair = activation_pair(p.y + j * 32 + l * 2, p.ys + j);
                        act[t][2 * D - 1] = pair.x;
                        act1[t][2 * D - 1] = pair.y;
                    }
                }
            }
            // For three routed rows, a shared-memory broadcast of
            // four floats amortizes the two warp synchronizations.
            // The two warps (or W2 half-warps) have separate rows.
            constexpr bool Broadcast = (T >= 3 && T <= 8) && SharedAct;
            __shared__ __align__(16) float tile[2][T][32];
            int group = First ? threadIdx.x / 32 : threadIdx.x / 16;
            if constexpr (Broadcast) {
                __syncwarp();
#pragma unroll
                for (int t = 0; t < T; t++) {
                    if constexpr (First) tile[group][t][l] = a[t];
                    else reinterpret_cast<float2 *>(tile[group][t])[l] = {a[t], a1[t]};
                }
                __syncwarp();
            }
#pragma unroll
            for (int j = 0; j < 16; j++) {
                float2 w1 = __half22float2(
                    __nv_cvt_fp4x2_to_halfraw2(u8(v.a[b * 4 + j / 4] >> (8 * (j % 4))), __NV_E2M1));

#pragma unroll
                for (int t = 0; t < T; t++) {
                    float lo, hi;
                    if constexpr (Broadcast) {
                        float4 four = reinterpret_cast<float4 *>(tile[group][t])[j / 2];
                        lo = j & 1 ? four.z : four.x;
                        hi = j & 1 ? four.w : four.y;
                    } else {
                        lo = __shfl_sync(~0u, a[t], First ? 2 * j : j, First ? 32 : 16);
                        hi = __shfl_sync(~0u, First ? a[t] : a1[t], First ? 2 * j + 1 : j, First ? 32 : 16);
                    }
                    g[t] = __fmaf_rn(w1.x * gs, lo, g[t]);
                    g[t] = __fmaf_rn(w1.y * gs, hi, g[t]);
                }
            }
        }
    }
}

template <int T, bool SharedAct = true, int L2Mode = 0>
__device__ __forceinline__ void stage1(const Params &p, int e, int block, int start, bool retain_l2 = false) {
    float g[T];
    // Warp 0 owns the gate, warp 1 the up projection. Only the
    // completed up values cross warps, with one rendezvous per CTA.
    __shared__ float up[T][32];
    project<T, true, SharedAct, L2Mode>(p, e, block * 32 + (threadIdx.x / 32) * I, start, g, T, retain_l2);
    if (threadIdx.x >= 32) {
#pragma unroll
        for (int t = 0; t < T; t++) up[t][threadIdx.x % 32] = g[t];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int j = 0; j < T; j++) {
            int q = (start + j) * N2 + block;
            quant(g[j], up[j][threadIdx.x], p.plan->route[start + j], p.y + q * 32, p.ys + q,
                  channel<16>(threadIdx.x));
        }
    }
}
// engine_tp3 supplies the guaranteed limit from the device plan builder.
// Generic callers retain the full switch, including externally built plans.
template<int Limit = 8>
static __global__ void gate_up(Params p) {
    if (p.pdl) aldrise_dsv41::pdl::trigger();
    int id = blockIdx.x / N2, b = blockIdx.x % N2;
    if (id >= p.plan->tiles()) return;
    Group a = p.plan->groups[p.plan->order[id]];
    switch (a.count) {
#if DSV41_DEC_MAX_TILE_ROWS >= 8
    case 8: if constexpr (Limit >= 8) stage1<8>(p, a.expert, b, a.begin); break;
#endif
    case 7: if constexpr (Limit >= 7) stage1<7>(p, a.expert, b, a.begin); break;
    case 6: if constexpr (Limit >= 6) stage1<6>(p, a.expert, b, a.begin); break;
    case 5: if constexpr (Limit >= 5) stage1<5>(p, a.expert, b, a.begin); break;
    case 4:
        stage1<4>(p, a.expert, b, a.begin);
        break;
    case 3:
        // Shared activation broadcasts favor sustained multi-row work.
        // For sparse routing, keep the occasional long tile in registers.
        if (p.plan->tiles() * 2 < p.m * TopK)
            stage1<3>(p, a.expert, b, a.begin);
        else
            stage1<3, false>(p, a.expert, b, a.begin);
        break;
    case 2:
        stage1<2>(p, a.expert, b, a.begin);
        break;
    case 1:
        stage1<1>(p, a.expert, b, a.begin);
        break;
    }
}
// The lower half warp owns 16 columns. The upper half evaluates the
// next tile for the same columns. Finish all adds from A before B.
template <int T, int M>
__device__ __forceinline__ void stage2(const Params &p, int col, Group a, Group b, float (&sum)[M]) {
    Group cur = (threadIdx.x < 16 ? a : b);
    float g[T];
    project<T, false>(p, cur.expert, col, cur.begin, g, cur.count);
#pragma unroll
    for (int t = 0; t < T; t++) {
        int tok = t < a.count ? p.plan->token[a.begin + t] : -1;
#pragma unroll
        for (int j = 0; j < M; j++)
            if (j == tok) sum[j] = __fadd_rn(sum[j], g[t]);
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        int tok = t < b.count ? p.plan->token[b.begin + t] : -1;
        float v = __shfl_down_sync(~0u, g[t], 16);
#pragma unroll
        for (int j = 0; j < M; j++)
            if (j == tok) sum[j] = __fadd_rn(sum[j], v);
    }
}
template <int M, int Limit = 8> static __global__ void down(Params p) {
    if (p.pdl) aldrise_dsv41::pdl::trigger();
    int col = blockIdx.x * 16, h = col + channel<8>(threadIdx.x);
    // Wave 65-B: for M>=16, accumulating in __shared__ s_sum[M][16] replaces the
    // O(M) predicated register compare chain (CONSTANT[2] 24KB->36B) and saves
    // -122.7 us/layer (-4.91 ms/40L) at M=64 with STACK=0 and 0 bit diffs!
    constexpr bool UseSmemAcc = (M >= 16);
    __shared__ __align__(16) float s_sum[UseSmemAcc ? M : 1][16];
    float sum[UseSmemAcc ? 1 : M] = {};
    if constexpr (UseSmemAcc) {
        if (threadIdx.x < 16) {
            #pragma unroll 4
            for (int t = 0; t < M; ++t) s_sum[t][threadIdx.x] = 0.f;
        }
        __syncwarp();
    }
    // Wave 16-B: while gate_up finishes, prefetch the first tile pair's W2
    // weight rows into L2 (plan was produced before gate_up started).
    if (p.pdl && p.plan->tiles() > 0) {
        const int lane = threadIdx.x & 31, l = lane % 16;
        const int ch = channel<8>(l);
        const int ntiles = p.plan->tiles();
        // threadIdx.x < 16 owns tile id+0, >=16 owns tile id+1 for pair 0.
        const int grp = threadIdx.x < 16 ? 0 : 1;
        if (grp < ntiles && (l & 3) == 0) {
            const Group cur = p.plan->groups[grp];
            const int e = cur.expert;
            const u8* base = p.w2_packed;
            const u8* ptr = base + (e * (N2 / 4) * H + col) * 64;
            for (int k = 0; k < N2; k += 4) {
                const u8* pa = ptr + (k / 4) * H * 64 + l * 32;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(pa));
                const u8* pb = ptr + (k / 4) * H * 64 + (16 + (l ^ 1)) * 32;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(pb));
            }
            constexpr int Full = I / 128;
            const u8* pt = base + E * Full * H * 64 + (e * H + col + ch) * 32;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pt));
        }
        aldrise_dsv41::pdl::wait();
    }
    auto step_smem = [&](auto T_tag, Group a, Group b) {
        constexpr int T = decltype(T_tag)::value;
        Group cur = (threadIdx.x < 16 ? a : b);
        float g[T];
        project<T, false>(p, cur.expert, col, cur.begin, g, cur.count);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = __shfl_down_sync(~0u, g[t], 16);
            if (threadIdx.x < 16) {
                if (t < a.count) {
                    int tok = p.plan->token[a.begin + t];
                    s_sum[tok][threadIdx.x] = __fadd_rn(s_sum[tok][threadIdx.x], g[t]);
                }
                if (t < b.count) {
                    int tok = p.plan->token[b.begin + t];
                    s_sum[tok][threadIdx.x] = __fadd_rn(s_sum[tok][threadIdx.x], v);
                }
            }
        }
    };
    for (int id = 0; id < p.plan->tiles(); id += 2) {
        Group a = p.plan->groups[id];
        Group b = id + 1 < p.plan->tiles() ? p.plan->groups[id + 1] : Group{a.expert, a.begin, 0, 0};
        if constexpr (UseSmemAcc) {
            switch (max(a.count, b.count)) {
#if DSV41_DEC_MAX_TILE_ROWS >= 8
            case 8: if constexpr (Limit >= 8) step_smem(std::integral_constant<int, 8>{}, a, b); break;
#endif
            case 7: if constexpr (Limit >= 7) step_smem(std::integral_constant<int, 7>{}, a, b); break;
            case 6: if constexpr (Limit >= 6) step_smem(std::integral_constant<int, 6>{}, a, b); break;
            case 5: if constexpr (Limit >= 5) step_smem(std::integral_constant<int, 5>{}, a, b); break;
            case 4: step_smem(std::integral_constant<int, 4>{}, a, b); break;
            case 3: step_smem(std::integral_constant<int, 3>{}, a, b); break;
            case 2: step_smem(std::integral_constant<int, 2>{}, a, b); break;
            case 1: step_smem(std::integral_constant<int, 1>{}, a, b); break;
            }
        } else {
            switch (max(a.count, b.count)) {
#if DSV41_DEC_MAX_TILE_ROWS >= 8
            case 8: if constexpr (Limit >= 8) stage2<8>(p, col, a, b, sum); break;
#endif
            case 7: if constexpr (Limit >= 7) stage2<7>(p, col, a, b, sum); break;
            case 6: if constexpr (Limit >= 6) stage2<6>(p, col, a, b, sum); break;
            case 5: if constexpr (Limit >= 5) stage2<5>(p, col, a, b, sum); break;
            case 4: stage2<4>(p, col, a, b, sum); break;
            case 3: stage2<3>(p, col, a, b, sum); break;
            case 2: stage2<2>(p, col, a, b, sum); break;
            case 1: stage2<1>(p, col, a, b, sum); break;
            }
        }
    }
    if (threadIdx.x >= 16) return;
    if constexpr (UseSmemAcc) {
        for (int t = 0; t < p.m; ++t) {
            int idx = t * H + h;
            p.out[idx] = __float2bfloat16_rn(__fadd_rn(s_sum[t][threadIdx.x], p.shared ? p.shared[idx] : 0.f));
        }
    } else {
#pragma unroll
        for (int t = 0; t < M; t++)
            if (t < p.m) {
                int idx = t * H + h;
                p.out[idx] = __float2bfloat16_rn(__fadd_rn(sum[t], p.shared ? p.shared[idx] : 0.f));
            }
    }
}

// Input and output may not alias. On one rank shared is added after
// all routed terms. The output is rounded once to BF16. No allocation,
// host count read, stream synchronization or workspace reset is needed.
// W11-A: split launch entry points so the shared expert can run on a
// side stream concurrently with route/plan/gate_up, and down can wait for
// both gate_up (stream order) and the shared expert (event) without
// changing a single arithmetic operation.
// Wave 16-B: DSV41_DEC_MOE_PF=<n> overrides the L2 prefetch distance
// (0 disables; unset = 8 for M<=4 verify widths, 0 for wide M>4).
inline int decode_moe_pf_env() {
    static const int v = []() {
        const char* e = std::getenv("DSV41_DEC_MOE_PF");
        if (e && e[0] >= '0' && e[0] <= '9') return std::atoi(e);
        return -1;
    }();
    return v;
}
inline int decode_moe_pf_for_m(int m) {
    const int v = decode_moe_pf_env();
    if (v >= 0) return v;
    // W32 measured 702.3 -> 682.8 us at M=6, but regressions at M=7,8.
    // Keep the existing global override and stock M=1..4 policy.
    static const bool pf6 = [] {
        const char* e = std::getenv("DSV41_W48_PF6");
        return e && e[0] == '1' && !e[1];
    }();
    return m <= 1 ? 0 : (m <= 4 || (m == 6 && pf6) ? 2 : 0);
}
// PDL in gate_up->down is opt-in (DSV41_DEC_MOE_PDL=1 or DSV41_PDL=1):
// it was bit-exact but neutral/slightly negative on RTX PRO 6000 A/B.
inline bool decode_moe_pdl_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("DSV41_DEC_MOE_PDL");
        if (e && e[0]) return std::atoi(e) != 0;
        const char* g = std::getenv("DSV41_PDL");
        return g && g[0] == '1' && !g[1];
    }();
    return v;
}

// Wave 53-A: DSV41_W53_B1_MOE=1 enables compact zero-tail gate_up (pf=2 for
// M=1..7, keeping L2::evict_last on activations & evict_first.v8.u32 on
// weights) and SMEM WPC=3 down (320 x 3 = 960 warps = 20 warps/SM exact).
inline bool w53_b1_moe_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W53_B1_MOE");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}

template <int Limit = 4, bool Adaptive = false, int L2Mode = 0>
static __global__ void gate_up_w53_compact(Params p) {
    if (p.pdl) aldrise_dsv41::pdl::trigger();
    const int ntiles = p.plan->tiles();
    const int total = ntiles * N2;
    int blocks = gridDim.x;
    if constexpr (Adaptive) {
        // A 144-block grid needs a third pass for 17 experts. Choose the
        // smaller padded work count on device so the graph can reuse its
        // fixed grid across route changes. Ties retain the W53 schedule.
        blocks = ((total + 143) / 144) * 3 <= ((total + 191) / 192) * 4 ? 144 : 192;
        if (int(blockIdx.x) >= blocks) return;
    }
    for (int idx = blockIdx.x; idx < total; idx += blocks) {
        const int id = idx / N2, b = idx - id * N2;
        const Group a = p.plan->groups[p.plan->order[id]];
        switch (a.count) {
#if DSV41_DEC_MAX_TILE_ROWS >= 8
        case 8: if constexpr (Limit >= 8) stage1<8>(p, a.expert, b, a.begin); break;
#endif
        case 7: if constexpr (Limit >= 7) stage1<7>(p, a.expert, b, a.begin); break;
        case 6: if constexpr (Limit >= 6) stage1<6>(p, a.expert, b, a.begin); break;
        case 5: if constexpr (Limit >= 5) stage1<5>(p, a.expert, b, a.begin); break;
        case 4: stage1<4, true, L2Mode>(p, a.expert, b, a.begin); break;
        case 3:
            if (ntiles * 2 < p.m * TopK) stage1<3, true, L2Mode>(p, a.expert, b, a.begin);
            else stage1<3, false, L2Mode>(p, a.expert, b, a.begin);
            break;
        case 2: stage1<2, true, L2Mode>(p, a.expert, b, a.begin); break;
        case 1: stage1<1, true, L2Mode>(p, a.expert, b, a.begin); break;
        }
        if (idx + blocks < total) __syncthreads();
    }
}

// WPC=3 warps/CTA on H/16=320 CTAs -> 960 warps (20.0 warps/SM on 48-SM GB10).
// Accumulates in dynamic SMEM s_sum[WPC][M][16] (0 register sum[M], 0 spills).
template <int WPC, int Limit = 4>
static __global__ void down_w53_smem(Params p) {
    extern __shared__ float smem_sum[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 16;
    const int h = col + channel<8>(lane);
    const int M = p.m;
    float* my_sum = smem_sum + warp * M * 16;
    if (lane < 16) {
        for (int t = 0; t < M; ++t) my_sum[t * 16 + lane] = 0.f;
    }
    __syncwarp();
    const int ntiles = p.plan->tiles();
    auto step_pair = [&](Group a, Group b, auto T_tag) {
        constexpr int T = decltype(T_tag)::value;
        Group cur = (lane < 16 ? a : b);
        float g[T];
        project<T, false, (WPC == 1)>(p, cur.expert, col, cur.begin, g, cur.count);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = __shfl_down_sync(~0u, g[t], 16);
            if (lane < 16) {
                if (t < a.count) {
                    int tok = p.plan->token[a.begin + t];
                    my_sum[tok * 16 + lane] = __fadd_rn(my_sum[tok * 16 + lane], g[t]);
                }
                if (t < b.count) {
                    int tok = p.plan->token[b.begin + t];
                    my_sum[tok * 16 + lane] = __fadd_rn(my_sum[tok * 16 + lane], v);
                }
            }
        }
    };
    for (int id = warp * 2; id < ntiles; id += WPC * 2) {
        Group a = p.plan->groups[id];
        Group b = (id + 1 < ntiles) ? p.plan->groups[id + 1] : Group{a.expert, a.begin, 0, 0};
        switch (max(a.count, b.count)) {
#if DSV41_DEC_MAX_TILE_ROWS >= 8
        case 8: if constexpr (Limit >= 8) step_pair(a, b, std::integral_constant<int, 8>{}); break;
#endif
        case 7: if constexpr (Limit >= 7) step_pair(a, b, std::integral_constant<int, 7>{}); break;
        case 6: if constexpr (Limit >= 6) step_pair(a, b, std::integral_constant<int, 6>{}); break;
        case 5: if constexpr (Limit >= 5) step_pair(a, b, std::integral_constant<int, 5>{}); break;
        case 4: step_pair(a, b, std::integral_constant<int, 4>{}); break;
        case 3: step_pair(a, b, std::integral_constant<int, 3>{}); break;
        case 2: step_pair(a, b, std::integral_constant<int, 2>{}); break;
        case 1: step_pair(a, b, std::integral_constant<int, 1>{}); break;
        }
    }
    if constexpr (WPC > 1) __syncthreads();
    if (warp != 0 || lane >= 16) return;
    for (int t = 0; t < M; ++t) {
        float acc = smem_sum[t * 16 + lane];
#pragma unroll
        for (int w = 1; w < WPC; ++w)
            acc = __fadd_rn(acc, smem_sum[w * M * 16 + t * 16 + lane]);
        int idx = t * H + h;
        p.out[idx] = __float2bfloat16_rn(__fadd_rn(acc, p.shared ? p.shared[idx] : 0.f));
    }
}

inline bool w55_moe_b1_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W55_MOE_B1");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// One lane owns two adjacent BF16s. A half warp spans the block-32 scale.
static __global__ void quantize_b1(const bf16* __restrict__ x, u8* __restrict__ xf,
                                   u8* __restrict__ xs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float2 v = __bfloat1622float2(((const __nv_bfloat162*)x)[i]);
    float a = fmaxf(fabsf(v.x), fabsf(v.y));
    #pragma unroll
    for (int d=8; d; d>>=1) a = fmaxf(a, __shfl_xor_sync(~0u,a,d,16));
    const u32 bits = __float_as_uint(fmaxf(a, 1.e-4f) * (1.f/448.f));
    const u32 e = min(254u, (bits + 0x7fffffu) >> 23);
    const float inv = 1.f / __uint_as_float(e << 23);
    v.x = fminf(fmaxf(v.x * inv,-448.f),448.f);
    v.y = fminf(fmaxf(v.y * inv,-448.f),448.f);
    ((uint16_t*)xf)[i] = __nv_cvt_float2_to_fp8x2(v,__NV_SATFINITE,__NV_E4M3);
    if (!(i & 15)) xs[i/16] = e;
}
inline bool w58_moe_m511_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W58_MOE_M511");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// Wave 58: self-resetting persistent dynamic work-queue gate_up for M=5..16 (Limit=4).
// Eliminates static-grid wave quantization and heterogeneous count=1..4 load imbalance
// while preserving exact order[] L2 locality, L1::no_allocate.L2::256B streaming, pf=2,
// 0 byte diffs, and 0 register spills. Uses zero-atomic direct path when total <= gridDim.x.
static __device__ int g_w58_gu_ctr[2] = {0, 0};

template <int Limit = 4>
static __global__ void gate_up_w58_dynq(Params p) {
    const int ntiles = p.plan->tiles();
    const int total = ntiles * N2;
    if (total == 0) return;
    auto run_task = [&](int idx) {
        const int id = idx / N2, b = idx - id * N2;
        const Group a = p.plan->groups[p.plan->order[id]];
        switch (a.count) {
        case 4: stage1<4, true, 1>(p, a.expert, b, a.begin); break;
        case 3:
            if (ntiles * 2 < p.m * TopK) stage1<3, true, 1>(p, a.expert, b, a.begin);
            else stage1<3, false, 1>(p, a.expert, b, a.begin);
            break;
        case 2: stage1<2, true, 1>(p, a.expert, b, a.begin); break;
        case 1: stage1<1, true, 1>(p, a.expert, b, a.begin); break;
        }
    };
    if (total <= int(gridDim.x)) {
        if (int(blockIdx.x) < total) run_task(int(blockIdx.x));
        return;
    }
    __shared__ int s_idx;
    while (true) {
        if (threadIdx.x == 0) s_idx = atomicAdd(&g_w58_gu_ctr[0], 1);
        __syncthreads();
        const int idx = s_idx;
        if (idx >= total) break;
        run_task(idx);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&g_w58_gu_ctr[1], 1) == int(gridDim.x) - 1) {
            atomicExch(&g_w58_gu_ctr[0], 0);
            atomicExch(&g_w58_gu_ctr[1], 0);
        }
    }
}

// Wave 58: exact expert-order single-warp down with L1::no_allocate.L2::256B,
// split-expert L2 retention, and pf=2 (0 byte diffs vs canonical down<M,4>, 0 spills).
template <int M, int Limit = 4>
static __global__ void down_w58_single(Params p) {
    int col = blockIdx.x * 16, h = col + channel<8>(threadIdx.x);
    float sum[M] = {};
    const int ntiles = p.plan->tiles();
    for (int id = 0; id < ntiles; id += 2) {
        const Group a = p.plan->groups[id];
        const Group b = (id + 1 < ntiles) ? p.plan->groups[id + 1] : Group{a.expert, a.begin, 0, 0};
        const bool retain = (threadIdx.x < 16)
            ? (id + 1 < ntiles && b.expert == a.expert)
            : (id + 2 < ntiles && p.plan->groups[id + 2].expert == b.expert);
        auto step2 = [&](auto tag) {
            constexpr int T = decltype(tag)::value;
            const Group cur = (threadIdx.x < 16 ? a : b);
            float g[T];
            project<T, false, true, 2>(p, cur.expert, col, cur.begin, g, cur.count, retain);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const int tok = t < a.count ? p.plan->token[a.begin + t] : -1;
#pragma unroll
                for (int j = 0; j < M; j++)
                    if (j == tok) sum[j] = __fadd_rn(sum[j], g[t]);
            }
#pragma unroll
            for (int t = 0; t < T; t++) {
                const int tok = t < b.count ? p.plan->token[b.begin + t] : -1;
                const float v = __shfl_down_sync(~0u, g[t], 16);
#pragma unroll
                for (int j = 0; j < M; j++)
                    if (j == tok) sum[j] = __fadd_rn(sum[j], v);
            }
        };
        switch (max(a.count, b.count)) {
        case 4: step2(std::integral_constant<int, 4>{}); break;
        case 3: step2(std::integral_constant<int, 3>{}); break;
        case 2: step2(std::integral_constant<int, 2>{}); break;
        case 1: step2(std::integral_constant<int, 1>{}); break;
        }
    }
    if (threadIdx.x >= 16) return;
#pragma unroll
    for (int t = 0; t < M; t++)
        if (t < p.m) {
            const int idx = t * H + h;
            p.out[idx] = __float2bfloat16_rn(__fadd_rn(sum[t], p.shared ? p.shared[idx] : 0.f));
        }
}

// Wave 66: 0-ULP single-warp SMEM accumulator down (M=4..16, Limit=4).
// Replaces register float sum[M] + O(M) predicated compare chain (CONSTANT[2]:
// 492..1932 B) with __shared__ float s_sum[M][16] (CONSTANT[2]: 12 B, 576 B @ M=9),
// preserving exact a-then-b __fadd_rn order (0 diffs vs down_w58_single/down<M,4>),
// STACK:0, LOCAL:0, zero __syncthreads(), and single-wave 320-CTA residency on GB10.
template <int M, int Limit = 4, int L2Mode = 2>
static __global__ __launch_bounds__(32, 1)
void down_w58_smem(Params p) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 16;
    const int h = col + channel<8>(lane);
    __shared__ __align__(16) float s_sum[M][16];
    if (lane < 16) {
#pragma unroll
        for (int t = 0; t < M; ++t) s_sum[t][lane] = 0.f;
    }
    __syncwarp();
    const int ntiles = p.plan->tiles();
    for (int id = 0; id < ntiles; id += 2) {
        const Group a = p.plan->groups[id];
        const Group b = (id + 1 < ntiles) ? p.plan->groups[id + 1] : Group{a.expert, a.begin, 0, 0};
        const bool retain = (lane < 16)
            ? (id + 1 < ntiles && b.expert == a.expert)
            : (id + 2 < ntiles && p.plan->groups[id + 2].expert == b.expert);
        auto step2 = [&](auto tag) {
            constexpr int T = decltype(tag)::value;
            const Group cur = (lane < 16 ? a : b);
            float g[T];
            project<T, false, true, L2Mode>(p, cur.expert, col, cur.begin, g, cur.count, retain);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (lane < 16 && t < a.count) {
                    const int tok = p.plan->token[a.begin + t];
                    s_sum[tok][lane] = __fadd_rn(s_sum[tok][lane], g[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = __shfl_down_sync(~0u, g[t], 16);
                if (lane < 16 && t < b.count) {
                    const int tok = p.plan->token[b.begin + t];
                    s_sum[tok][lane] = __fadd_rn(s_sum[tok][lane], v);
                }
            }
        };
        switch (max(a.count, b.count)) {
        case 4: step2(std::integral_constant<int, 4>{}); break;
        case 3: step2(std::integral_constant<int, 3>{}); break;
        case 2: step2(std::integral_constant<int, 2>{}); break;
        case 1: step2(std::integral_constant<int, 1>{}); break;
        }
    }
    if (lane >= 16) return;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        if (t < p.m) {
            const int idx = t * H + h;
            p.out[idx] = __float2bfloat16_rn(__fadd_rn(s_sum[t][lane], p.shared ? p.shared[idx] : 0.f));
        }
    }
}

template<class Workspace>
inline cudaError_t quantize_decode(Workspace& ws, const bf16* x, u8* q, u8* scales,
                                   int m, int k, cudaStream_t s) {
    const int max_m = w58_moe_m511_enabled() ? 16 : 7;
    if (m < 1 || m > max_m || k != H || !(w55_moe_b1_enabled() || w58_moe_m511_enabled()) ||
        !x || !q || !scales || (uintptr_t(x) & 3) || (uintptr_t(q) & 1))
        return ws.quantize_act(x, q, scales, m, k, s);
    static_assert(H % 256 == 0);
    quantize_b1<<<m * (H / 256),128,0,s>>>(x, q, scales);
    return cudaGetLastError();
}

inline int w56_moe_m8_mode() {
    static const int v = [] {
        const char* e = std::getenv("DSV41_W56_MOE_M8");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return v;
}

inline bool w63_cold_dynq_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W63_COLD_DYNQ");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}

inline bool w66_mx_moe_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W66_MX_MOE");
        if (e && *e) return std::atoi(e) != 0;
        return true;
    }();
    return on;
}

inline int w66_mx_moe_min_m() {
    static const int v = []() {
        const char* e = std::getenv("DSV41_W66_MX_MOE_MIN_M");
        return (e && *e) ? std::atoi(e) : 5;
    }();
    return v;
}

namespace w66_mx {
using u32 = uint32_t;
__device__ __forceinline__ u32 expand_e2m1x4(u32 x) {
    const u32 mag = __byte_perm(0x3c383000u, 0x4c484440u, x & 0x7777u);
    const u32 signs = __byte_perm(0x80008000u, 0x80008000u, x >> 3);
    return mag | signs;
}
__device__ __forceinline__ void mma_bs(
        float& d0, float& d1, float& d2, float& d3,
        u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1,
        u32 sa, u32 sb, int byte_id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
        "%14, {%15,%16}, %17, {%18,%19};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sa), "h"((uint16_t)byte_id), "h"((uint16_t)0),
          "r"(sb), "h"((uint16_t)byte_id), "h"((uint16_t)0));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sa; (void)sb; (void)byte_id;
#endif
}
__device__ __forceinline__ void ld_v8_ef_256(const void* p, u32 v[8]) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]),"=r"(v[4]),"=r"(v[5]),"=r"(v[6]),"=r"(v[7]) : "l"(p));
}
__device__ __forceinline__ void ld_v4_cs(const void* p, u32 v[4]) {
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]) : "l"(p));
}
__device__ __forceinline__ void ld_v4_256(const void* p, u32 v[4]) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]) : "l"(p));
}
__device__ __forceinline__ void pf_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}
__device__ __forceinline__ uint16_t ld_u16(const u8* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}
__device__ __forceinline__ float bf_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float swiglu_route(float g, float u, float route) {
    g = fminf(bf_round(g), 10.f);
    u = fmaxf(-10.f, fminf(bf_round(u), 10.f));
    return bf_round((g / (1.f + expf(-g))) * u * route);
}
__device__ __forceinline__ void unpack_w_k32(const u32 w[8], int g, int t, int b,
                                             u32& a0, u32& a1, u32& a2, u32& a3) {
    const int src_lo = (g << 2) | (b & 2);
    const int src_hi = src_lo | 1;
    const u32 r_lo_0 = __shfl_sync(0xffffffffu, (b & 1) ? w[4] : w[0], src_lo);
    const u32 r_lo_1 = __shfl_sync(0xffffffffu, (b & 1) ? w[5] : w[1], src_lo);
    const u32 r_lo_2 = __shfl_sync(0xffffffffu, (b & 1) ? w[6] : w[2], src_lo);
    const u32 r_lo_3 = __shfl_sync(0xffffffffu, (b & 1) ? w[7] : w[3], src_lo);
    const u32 r_hi_0 = __shfl_sync(0xffffffffu, (b & 1) ? w[4] : w[0], src_hi);
    const u32 r_hi_1 = __shfl_sync(0xffffffffu, (b & 1) ? w[5] : w[1], src_hi);
    const u32 r_hi_2 = __shfl_sync(0xffffffffu, (b & 1) ? w[6] : w[2], src_hi);
    const u32 r_hi_3 = __shfl_sync(0xffffffffu, (b & 1) ? w[7] : w[3], src_hi);
    const u32 sel0 = (t & 2) ? r_lo_1 : r_lo_0;
    const u32 sel2 = (t & 2) ? r_lo_3 : r_lo_2;
    const u32 sel1 = (t & 2) ? r_hi_1 : r_hi_0;
    const u32 sel3 = (t & 2) ? r_hi_3 : r_hi_2;
    const int sh = (t & 1) << 4;
    a0 = expand_e2m1x4(sel0 >> sh);
    a1 = expand_e2m1x4(sel1 >> sh);
    a2 = expand_e2m1x4(sel2 >> sh);
    a3 = expand_e2m1x4(sel3 >> sh);
}
__device__ __forceinline__ void unpack_w_tail(const u32 w[4], int g, int t, int b,
                                              u32& a0, u32& a1, u32& a2, u32& a3) {
    const int src_lo = (g << 2) | (b << 1);
    const int src_hi = src_lo | 1;
    const u32 r_lo_0 = __shfl_sync(0xffffffffu, w[0], src_lo);
    const u32 r_lo_1 = __shfl_sync(0xffffffffu, w[1], src_lo);
    const u32 r_lo_2 = __shfl_sync(0xffffffffu, w[2], src_lo);
    const u32 r_lo_3 = __shfl_sync(0xffffffffu, w[3], src_lo);
    const u32 r_hi_0 = __shfl_sync(0xffffffffu, w[0], src_hi);
    const u32 r_hi_1 = __shfl_sync(0xffffffffu, w[1], src_hi);
    const u32 r_hi_2 = __shfl_sync(0xffffffffu, w[2], src_hi);
    const u32 r_hi_3 = __shfl_sync(0xffffffffu, w[3], src_hi);
    const u32 sel0 = (t & 2) ? r_lo_1 : r_lo_0;
    const u32 sel2 = (t & 2) ? r_lo_3 : r_lo_2;
    const u32 sel1 = (t & 2) ? r_hi_1 : r_hi_0;
    const u32 sel3 = (t & 2) ? r_hi_3 : r_hi_2;
    const int sh = (t & 1) << 4;
    a0 = expand_e2m1x4(sel0 >> sh);
    a1 = expand_e2m1x4(sel1 >> sh);
    a2 = expand_e2m1x4(sel2 >> sh);
    a3 = expand_e2m1x4(sel3 >> sh);
}
} // namespace w66_mx

template <int SK = 5>
static __global__ __launch_bounds__(SK * 2 * 32)
void gu_w66_mx_32c(Params p) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int is_up = (warp >= SK) ? 1 : 0;
    const int sk = warp - is_up * SK;
    const int g = lane >> 2, t = lane & 3;
    const int ntiles = p.plan->tiles();
    const int total = ntiles * N2;
    if (total == 0) return;
    __shared__ float s_part[2][SK][8][32];
    const u8* w_base = is_up ? p.w3_packed : p.w1_packed;
    for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
        const int id = idx / N2, blk = idx - id * N2;
        const int n0 = blk * 32;
        const Group gr = p.plan->groups[p.plan->order[id]];
        const int e = gr.expert, beg = gr.begin, cnt = gr.count;
        const u8* z13e = p.z13.data + (size_t)e * p.z13.stride;
        const int tok = p.plan->token[beg + (g < cnt ? g : 0)];
        const u8* xp_row = p.x + (size_t)tok * H;
        const u8* xsp_row = p.xs + (size_t)tok * N13;

        const int w_row0 = n0 + g + (t & 1) * 8;
        const int w_row1 = w_row0 + 16;
        const int w_byte = (t >> 1) * 32;
        Codec<N13> cg0(z13e, is_up * I + w_row0);
        Codec<N13> cg1(z13e, is_up * I + w_row1);
        constexpr int KB_TOT = H / 128;
        constexpr int KB_PER_W = KB_TOT / SK;
        const int kb_beg = sk * KB_PER_W;

        float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
        float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;
        int cur_chunk = -1;
        for (int kb = kb_beg; kb < kb_beg + KB_PER_W; ++kb) {
            const int ch = kb >> 3;
            if (ch != cur_chunk) { cur_chunk = ch; cg0.load(ch); cg1.load(ch); }
            const int k0 = kb * 4;
            const u32 sa0 = (u32)cg0.get(k0) | ((u32)cg0.get(k0+1)<<8) | ((u32)cg0.get(k0+2)<<16) | ((u32)cg0.get(k0+3)<<24);
            const u32 sa1 = (u32)cg1.get(k0) | ((u32)cg1.get(k0+1)<<8) | ((u32)cg1.get(k0+2)<<16) | ((u32)cg1.get(k0+3)<<24);
            const u32 sb = *reinterpret_cast<const u32*>(xsp_row + k0);
            const size_t base_k = ((size_t)e * KB_TOT + kb) * I * 64 + w_byte;
            u32 w0[8], w1[8];
            w66_mx::ld_v8_ef_256(w_base + base_k + (size_t)w_row0 * 64, w0);
            w66_mx::ld_v8_ef_256(w_base + base_k + (size_t)w_row1 * 64, w1);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const u8* xb = xp_row + kb * 128 + b * 32 + t * 4;
                const u32 b0 = __ldg(reinterpret_cast<const u32*>(xb));
                const u32 b1 = __ldg(reinterpret_cast<const u32*>(xb + 16));
                u32 a0, a1, a2, a3;
                w66_mx::unpack_w_k32(w0, g, t, b, a0, a1, a2, a3);
                w66_mx::mma_bs(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1, sa0, sb, b);
                w66_mx::unpack_w_k32(w1, g, t, b, a0, a1, a2, a3);
                w66_mx::mma_bs(d10, d11, d12, d13, a0, a1, a2, a3, b0, b1, sa1, sb, b);
            }
        }
        if (cnt > 2 * t) {
            s_part[is_up][sk][2*t][g] = d00;    s_part[is_up][sk][2*t][g+8] = d02;
            s_part[is_up][sk][2*t][g+16] = d10; s_part[is_up][sk][2*t][g+24] = d12;
        }
        if (cnt > 2 * t + 1) {
            s_part[is_up][sk][2*t+1][g] = d01;    s_part[is_up][sk][2*t+1][g+8] = d03;
            s_part[is_up][sk][2*t+1][g+16] = d11; s_part[is_up][sk][2*t+1][g+24] = d13;
        }
        __syncthreads();
        if (warp == 0) {
            for (int r = 0; r < cnt; ++r) {
                float gv = 0.f, uv = 0.f;
                #pragma unroll
                for (int s = 0; s < SK; ++s) { gv += s_part[0][s][r][lane]; uv += s_part[1][s][r][lane]; }
                const float val = w66_mx::swiglu_route(gv, uv, p.plan->route[beg + r]);
                float mag = fabsf(val);
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, d));
                const u32 bits = __float_as_uint(fmaxf(mag, 1.e-4f) * (1.f / 448.f));
                const unsigned ex = min(254u, (bits + 0x7fffffu) >> 23);
                p.y[(beg + r) * I + n0 + lane] = __nv_cvt_float_to_fp8(val / scale(ex), __NV_SATFINITE, __NV_E4M3);
                if (!lane) p.ys[(beg + r) * N2 + blk] = u8(ex);
            }
        }
        if (idx + gridDim.x < total) __syncthreads();
    }
}

template <int WPC = 2, int M_MAX = 8, bool DirectTx = false>
static __global__ __launch_bounds__(WPC * 32)
void dn_w66_mx_reg(Params p) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * 16;
    const int ntiles = p.plan->tiles();
    const int w_row = n0 + g + (t & 1) * 8;
    const int w_byte = (t >> 1) * 32;
    const size_t tail_off = size_t(E) * (I / 128) * H * 64;
    __shared__ float s_sum[WPC][M_MAX][16];
    if (lane < 16) {
        #pragma unroll
        for (int r = 0; r < M_MAX; ++r) s_sum[warp][r][lane] = 0.f;
    }
    __syncwarp();
    for (int id = warp; id < ntiles; id += WPC) {
        const Group gr = p.plan->groups[id];
        const int e = gr.expert, beg = gr.begin, cnt = gr.count;
        if (cnt <= 0) continue;
        const u8* z2e = p.z2.data + (size_t)e * p.z2.stride;
        Codec<N2> cg(z2e, w_row); cg.load(0);
        const int slot = beg + (g < cnt ? g : 0);
        const u8* yp = p.y + (size_t)slot * I;
        const u8* ysp = p.ys + (size_t)slot * N2;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k0 = kb * 4;
            const u32 sa = (u32)cg.get(k0) | ((u32)cg.get(k0+1)<<8) | ((u32)cg.get(k0+2)<<16) | ((u32)cg.get(k0+3)<<24);
            const u32 sb = u32(w66_mx::ld_u16(ysp + k0)) | (u32(w66_mx::ld_u16(ysp + k0 + 2)) << 16);
            const size_t woff = ((size_t)e * 4 + kb) * H * 64 + (size_t)w_row * 64 + w_byte;
            u32 w[8]; w66_mx::ld_v8_ef_256(p.w2_packed + woff, w);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const u8* yb = yp + kb * 128 + b * 32 + t * 4;
                const u32 b0 = __ldg(reinterpret_cast<const u32*>(yb));
                const u32 b1 = __ldg(reinterpret_cast<const u32*>(yb + 16));
                u32 a0, a1, a2, a3;
                w66_mx::unpack_w_k32(w, g, t, b, a0, a1, a2, a3);
                w66_mx::mma_bs(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb, b);
            }
        }
        {
            const u32 sa = (u32)cg.get(16) | ((u32)cg.get(17)<<8);
            const u32 sb = u32(w66_mx::ld_u16(ysp + 16));
            u32 wt[4];
            w66_mx::ld_v4_cs(p.w2_packed + tail_off + (size_t)e * H * 32 + (size_t)w_row * 32 + (t >> 1) * 16, wt);
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const u8* yb = yp + 512 + b * 32 + t * 4;
                const u32 b0 = __ldg(reinterpret_cast<const u32*>(yb));
                const u32 b1 = __ldg(reinterpret_cast<const u32*>(yb + 16));
                u32 a0, a1, a2, a3;
                w66_mx::unpack_w_tail(wt, g, t, b, a0, a1, a2, a3);
                w66_mx::mma_bs(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb, b);
            }
        }
        if (2 * t < cnt) {
            const int tok = p.plan->token[beg + 2 * t];
            s_sum[warp][tok][g] += d0; s_sum[warp][tok][g + 8] += d2;
        }
        if (2 * t + 1 < cnt) {
            const int tok = p.plan->token[beg + 2 * t + 1];
            s_sum[warp][tok][g] += d1; s_sum[warp][tok][g + 8] += d3;
        }
    }
    if constexpr (WPC > 1) __syncthreads();
    if (warp != 0) return;
    if constexpr (DirectTx) {
        uint32_t dtx_seq = 0u;
        if (lane == 0) dtx_seq = aldrise_dsv41::dtx_next_seq(p.dtx);
        dtx_seq = __shfl_sync(0xffffffffu, dtx_seq, 0);
        bf16* tx_dst = aldrise_dsv41::dtx_tx_for_seq(p.dtx, dtx_seq);
        if (lane < 16) {
            for (int r = 0; r < p.m; ++r) {
                float acc = 0.f;
                #pragma unroll
                for (int w = 0; w < WPC; ++w) acc += s_sum[w][r][lane];
                const int idx = r * H + n0 + lane;
                const bf16 val = __float2bfloat16_rn(__fadd_rn(acc, p.shared ? p.shared[idx] : 0.f));
                aldrise_dsv41::dtx_store_bf16_cs(tx_dst + idx, val);
            }
        }
        __syncwarp();
        if (lane == 0) aldrise_dsv41::dtx_last_cta_doorbell(p.dtx, dtx_seq);
        return;
    }
    if (lane >= 16) return;
    for (int r = 0; r < p.m; ++r) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < WPC; ++w) acc += s_sum[w][r][lane];
        const int idx = r * H + n0 + lane;
        p.out[idx] = __float2bfloat16_rn(__fadd_rn(acc, p.shared ? p.shared[idx] : 0.f));
    }
}

// Wave 73-r25: Software-pipelined MXFP4 x MXFP8 TC MoE down (W2) for M=1..16.
// Overlaps kb=0 W2 load with Codec<N2> scale load, software-pipelines kb=0..3
// weight fetches behind 4x mma_bs, streams tail via L2::256B, and (for WPC>=4)
// prefetches kb=1..3 + tail + next expert (id+WPC) into L2 (64 regs, 0 spills,
// 8 CTAs/SM -> 1 wave on 48-SM GB10; +38%..+62% over WPC=2, 0-ULP BF16 exact).
template <int WPC = 4, int M_MAX = 8, bool DirectTx = false, bool L2Pf = (WPC >= 4)>
static __global__ __launch_bounds__(WPC * 32)
void dn_w73_mx_pipe(Params p) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * 16;
    const int ntiles = p.plan->tiles();
    const int w_row = n0 + g + (t & 1) * 8;
    const int w_byte = (t >> 1) * 32;
    const size_t tail_off = size_t(E) * (I / 128) * H * 64;
    __shared__ float s_sum[WPC][M_MAX][16];
    if (lane < 16) {
        #pragma unroll
        for (int r = 0; r < M_MAX; ++r) s_sum[warp][r][lane] = 0.f;
    }
    __syncwarp();
    for (int id = warp; id < ntiles; id += WPC) {
        const Group gr = p.plan->groups[id];
        const int e = gr.expert, beg = gr.begin, cnt = gr.count;
        if (cnt <= 0) continue;
        const size_t e_base = (size_t)e * 4 * H * 64 + (size_t)w_row * 64 + w_byte;
        u32 w_cur[8];
        w66_mx::ld_v8_ef_256(p.w2_packed + e_base, w_cur);
        if constexpr (L2Pf) {
            if ((lane & 3) == 0) {
                w66_mx::pf_l2(p.w2_packed + e_base + (size_t)H * 64);
                w66_mx::pf_l2(p.w2_packed + e_base + (size_t)2 * H * 64);
                w66_mx::pf_l2(p.w2_packed + e_base + (size_t)3 * H * 64);
                w66_mx::pf_l2(p.w2_packed + tail_off + (size_t)e * H * 32 + (size_t)w_row * 32);
            }
        }
        const u8* z2e = p.z2.data + (size_t)e * p.z2.stride;
        Codec<N2> cg(z2e, w_row); cg.load(0);
        const int slot = beg + (g < cnt ? g : 0);
        const u8* yp = p.y + (size_t)slot * I;
        const u8* ysp = p.ys + (size_t)slot * N2;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        if constexpr (L2Pf) {
            if (id + WPC < ntiles && (lane & 3) == 0) {
                const Group gr_nxt = p.plan->groups[id + WPC];
                if (gr_nxt.count > 0) {
                    const int e_nxt = gr_nxt.expert;
                    const u8* z2n = p.z2.data + (size_t)e_nxt * p.z2.stride;
                    w66_mx::pf_l2(z2n + (size_t)w_row * 4);
                    w66_mx::pf_l2(z2n + 4 * H + (size_t)w_row * 2);
                    w66_mx::pf_l2(p.w2_packed + (size_t)e_nxt * 4 * H * 64 + (size_t)w_row * 64);
                }
            }
        }
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k0 = kb * 4;
            const u32 sa = (u32)cg.get(k0) | ((u32)cg.get(k0+1)<<8) | ((u32)cg.get(k0+2)<<16) | ((u32)cg.get(k0+3)<<24);
            const u32 sb = u32(w66_mx::ld_u16(ysp + k0)) | (u32(w66_mx::ld_u16(ysp + k0 + 2)) << 16);
            u32 w_nxt[8];
            if (kb < 3) w66_mx::ld_v8_ef_256(p.w2_packed + e_base + (size_t)(kb + 1) * H * 64, w_nxt);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const u8* yb = yp + kb * 128 + b * 32 + t * 4;
                const u32 b0 = __ldg(reinterpret_cast<const u32*>(yb));
                const u32 b1 = __ldg(reinterpret_cast<const u32*>(yb + 16));
                u32 a0, a1, a2, a3;
                w66_mx::unpack_w_k32(w_cur, g, t, b, a0, a1, a2, a3);
                w66_mx::mma_bs(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb, b);
            }
            if (kb < 3) {
                #pragma unroll
                for (int q = 0; q < 8; ++q) w_cur[q] = w_nxt[q];
            }
        }
        {
            const u32 sa = (u32)cg.get(16) | ((u32)cg.get(17)<<8);
            const u32 sb = u32(w66_mx::ld_u16(ysp + 16));
            u32 wt[4];
            w66_mx::ld_v4_256(p.w2_packed + tail_off + (size_t)e * H * 32 + (size_t)w_row * 32 + (t >> 1) * 16, wt);
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const u8* yb = yp + 512 + b * 32 + t * 4;
                const u32 b0 = __ldg(reinterpret_cast<const u32*>(yb));
                const u32 b1 = __ldg(reinterpret_cast<const u32*>(yb + 16));
                u32 a0, a1, a2, a3;
                w66_mx::unpack_w_tail(wt, g, t, b, a0, a1, a2, a3);
                w66_mx::mma_bs(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb, b);
            }
        }
        if (2 * t < cnt) {
            const int tok = p.plan->token[beg + 2 * t];
            s_sum[warp][tok][g] += d0; s_sum[warp][tok][g + 8] += d2;
        }
        if (2 * t + 1 < cnt) {
            const int tok = p.plan->token[beg + 2 * t + 1];
            s_sum[warp][tok][g] += d1; s_sum[warp][tok][g + 8] += d3;
        }
    }
    if constexpr (WPC > 1) __syncthreads();
    if (warp != 0) return;
    if constexpr (DirectTx) {
        uint32_t dtx_seq = 0u;
        if (lane == 0) dtx_seq = aldrise_dsv41::dtx_next_seq(p.dtx);
        dtx_seq = __shfl_sync(0xffffffffu, dtx_seq, 0);
        bf16* tx_dst = aldrise_dsv41::dtx_tx_for_seq(p.dtx, dtx_seq);
        if (lane < 16) {
            for (int r = 0; r < p.m; ++r) {
                float acc = 0.f;
                #pragma unroll
                for (int w = 0; w < WPC; ++w) acc += s_sum[w][r][lane];
                const int idx = r * H + n0 + lane;
                const bf16 val = __float2bfloat16_rn(__fadd_rn(acc, p.shared ? p.shared[idx] : 0.f));
                aldrise_dsv41::dtx_store_bf16_cs(tx_dst + idx, val);
            }
        }
        __syncwarp();
        if (lane == 0) aldrise_dsv41::dtx_last_cta_doorbell(p.dtx, dtx_seq);
        return;
    }
    if (lane >= 16) return;
    for (int r = 0; r < p.m; ++r) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < WPC; ++w) acc += s_sum[w][r][lane];
        const int idx = r * H + n0 + lane;
        p.out[idx] = __float2bfloat16_rn(__fadd_rn(acc, p.shared ? p.shared[idx] : 0.f));
    }
}

// Wave 73-r38 (Cut 1A): Persistent Band-Ordered L2-Copy-and-Fence MXFP4xMXFP8 down (M=4..16).
// Writes normal GPU DRAM p.out (ZERO Direct-TX C2C stalls during MoE compute!) and uses
// GPU-scope __threadfence() + atomicAdd(band_cnt[band], 1). ONLY the single Last CTA of
// each 1280-col band copies M*1280 BF16 from L2 p.out -> tx_for(seq) and issues ONE
// __threadfence_system() + band_ready[band] = tok (4 C2C fences/L vs 160 in Direct-TX).
// 100% formally PTX-sound, 0-ULP BF16 exact, 0 register spills.
template <int WPC = 4, int M_MAX = 16, bool L2Pf = (WPC >= 4), bool OwnerLayout = false>
static __global__ __launch_bounds__(WPC * 32)
void dn_w73_mx_pipe_bandov(Params p) {
    constexpr int TOTAL_TILES = H / 16;       // 320
    constexpr int TILES_PER_BAND = 1280 / 16; // 80
    constexpr int NT = WPC * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int ntiles = p.plan->tiles();
    const size_t tail_off = size_t(E) * (I / 128) * H * 64;

    __shared__ float s_sum[WPC][M_MAX][16];
    __shared__ uint32_t s_tile;
    __shared__ int s_last_band;

    #pragma unroll 1
    for (;;) {
        if (tid == 0) s_tile = atomicAdd(p.btx.band_cnt + 4, 1u);
        __syncthreads();
        if (s_tile >= uint32_t(TOTAL_TILES)) break;

        if (lane < 16) {
            #pragma unroll
            for (int r = 0; r < M_MAX; ++r) s_sum[warp][r][lane] = 0.f;
        }
        __syncwarp();

        {
            const int n0 = int(s_tile) * 16;
            const int w_row = n0 + g + (t & 1) * 8;
            const int w_byte = (t >> 1) * 32;
            for (int id = warp; id < ntiles; id += WPC) {
                const Group gr = p.plan->groups[id];
                const int e = gr.expert, beg = gr.begin, cnt = gr.count;
                if (cnt <= 0) continue;
                const size_t e_base = (size_t)e * 4 * H * 64 + (size_t)w_row * 64 + w_byte;
                u32 w_cur[8];
                w66_mx::ld_v8_ef_256(p.w2_packed + e_base, w_cur);
                if constexpr (L2Pf) {
                    if ((lane & 3) == 0) {
                        w66_mx::pf_l2(p.w2_packed + e_base + (size_t)H * 64);
                        w66_mx::pf_l2(p.w2_packed + e_base + (size_t)2 * H * 64);
                        w66_mx::pf_l2(p.w2_packed + e_base + (size_t)3 * H * 64);
                        w66_mx::pf_l2(p.w2_packed + tail_off + (size_t)e * H * 32 + (size_t)w_row * 32);
                    }
                }
                const u8* z2e = p.z2.data + (size_t)e * p.z2.stride;
                Codec<N2> cg(z2e, w_row); cg.load(0);
                const int slot = beg + (g < cnt ? g : 0);
                const u8* yp = p.y + (size_t)slot * I;
                const u8* ysp = p.ys + (size_t)slot * N2;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                if constexpr (L2Pf) {
                    if (id + WPC < ntiles && (lane & 3) == 0) {
                        const Group gr_nxt = p.plan->groups[id + WPC];
                        if (gr_nxt.count > 0) {
                            const int e_nxt = gr_nxt.expert;
                            const u8* z2n = p.z2.data + (size_t)e_nxt * p.z2.stride;
                            w66_mx::pf_l2(z2n + (size_t)w_row * 4);
                            w66_mx::pf_l2(z2n + 4 * H + (size_t)w_row * 2);
                            w66_mx::pf_l2(p.w2_packed + (size_t)e_nxt * 4 * H * 64 + (size_t)w_row * 64);
                        }
                    }
                }
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const int k0 = kb * 4;
                    const u32 sa = (u32)cg.get(k0) | ((u32)cg.get(k0+1)<<8) | ((u32)cg.get(k0+2)<<16) | ((u32)cg.get(k0+3)<<24);
                    const u32 sb = u32(w66_mx::ld_u16(ysp + k0)) | (u32(w66_mx::ld_u16(ysp + k0 + 2)) << 16);
                    u32 w_nxt[8];
                    if (kb < 3) w66_mx::ld_v8_ef_256(p.w2_packed + e_base + (size_t)(kb + 1) * H * 64, w_nxt);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const u8* yb = yp + kb * 128 + b * 32 + t * 4;
                        const u32 b0 = __ldg(reinterpret_cast<const u32*>(yb));
                        const u32 b1 = __ldg(reinterpret_cast<const u32*>(yb + 16));
                        u32 a0, a1, a2, a3;
                        w66_mx::unpack_w_k32(w_cur, g, t, b, a0, a1, a2, a3);
                        w66_mx::mma_bs(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb, b);
                    }
                    if (kb < 3) {
                        #pragma unroll
                        for (int q = 0; q < 8; ++q) w_cur[q] = w_nxt[q];
                    }
                }
                {
                    const u32 sa = (u32)cg.get(16) | ((u32)cg.get(17)<<8);
                    const u32 sb = u32(w66_mx::ld_u16(ysp + 16));
                    u32 wt[4];
                    w66_mx::ld_v4_256(p.w2_packed + tail_off + (size_t)e * H * 32 + (size_t)w_row * 32 + (t >> 1) * 16, wt);
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const u8* yb = yp + 512 + b * 32 + t * 4;
                        const u32 b0 = __ldg(reinterpret_cast<const u32*>(yb));
                        const u32 b1 = __ldg(reinterpret_cast<const u32*>(yb + 16));
                        u32 a0, a1, a2, a3;
                        w66_mx::unpack_w_tail(wt, g, t, b, a0, a1, a2, a3);
                        w66_mx::mma_bs(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb, b);
                    }
                }
                if (2 * t < cnt) {
                    const int tok = p.plan->token[beg + 2 * t];
                    s_sum[warp][tok][g] += d0; s_sum[warp][tok][g + 8] += d2;
                }
                if (2 * t + 1 < cnt) {
                    const int tok = p.plan->token[beg + 2 * t + 1];
                    s_sum[warp][tok][g] += d1; s_sum[warp][tok][g + 8] += d3;
                }
            }
        }
        __syncthreads();

        if (warp == 0 && lane < 16) {
            const int n0 = int(s_tile) * 16;
            for (int r = 0; r < p.m; ++r) {
                float acc = 0.f;
                #pragma unroll
                for (int w = 0; w < WPC; ++w) acc += s_sum[w][r][lane];
                const int idx = r * H + n0 + lane;
                p.out[idx] = __float2bfloat16_rn(__fadd_rn(acc, p.shared ? p.shared[idx] : 0.f));
            }
        }
        __syncthreads();

        const int band = int(s_tile) / TILES_PER_BAND;
        if (tid == 0) {
            __threadfence();
            u32 prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(p.btx.band_cnt + band) : "memory");
            s_last_band = (prev + 1u == u32(TILES_PER_BAND)) ? 1 : 0;
        }
        __syncthreads();

        if (s_last_band) {
            const u32 seq = aldrise_dsv41::btx_seq(p.btx);
            bf16* tx_s = aldrise_dsv41::btx_tx_for_seq(p.btx, seq);
            constexpr u32 vecs_per_row = 1280u / 8u;
            const u32 total_vecs = u32(p.m) * vecs_per_row;
            const uint4* src_base = reinterpret_cast<const uint4*>(p.out + band * 1280);
            if constexpr (OwnerLayout) {
                // Wave 73-r42 Banded Owner-AG (M=8,12,16): write [owner_r][band][lr][1280]
                // for remote owners only (self shard is read directly from p.out in decode_owner).
                // Hoisted 4-rank loop + constant divisor 160 + 32-bit offsets -> 0 register spills!
                const u32 rows_per_rank = u32(p.m) >> 2;
                const u32 shard_vecs = rows_per_rank * vecs_per_row;
                const u32 stride_u4 = rows_per_rank * (H / 8u);
                uint4* tx_u4 = reinterpret_cast<uint4*>(tx_s);
                const int my_rank = p.btx.rank;
                for (u32 owner_r = 0u; owner_r < 4u; ++owner_r) {
                    if (int(owner_r) == my_rank) continue;
                    uint4* dst = tx_u4 + owner_r * stride_u4 + u32(band) * shard_vecs;
                    const u32 gr0 = owner_r * rows_per_rank;
                    for (u32 v = tid; v < shard_vecs; v += NT) {
                        const u32 lr = v / vecs_per_row;
                        const u32 cb = v - lr * vecs_per_row;
                        __stcs(dst + v, __ldcg(src_base + (gr0 + lr) * (H / 8u) + cb));
                    }
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(tx_s) + u32(band) * total_vecs;
                for (u32 v = tid; v < total_vecs; v += NT) {
                    const u32 r = v / vecs_per_row;
                    const u32 c = v - r * vecs_per_row;
                    __stcs(dst + v, __ldcg(src_base + r * (H / 8u) + c));
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                const u32 tok_v = seq ? seq : 1u;
                asm volatile("st.release.sys.global.u32 [%0], %1;"
                             :: "l"(p.btx.band_ready + band), "r"(tok_v) : "memory");
            }
            __syncthreads();
        }
    }
}

inline cudaError_t launch_v2_decode_moe_gate_up(Params p, cudaStream_t stream = nullptr, bool limit4 = false) {
    if (p.m < 1 || p.m > MaxM) return cudaErrorInvalidValue;
    // Wave 67-A: Zero-SMEM MXFP4 x MXFP8 TC MoE for GB10 M=5..16 (0 byte diffs, wins pool=48 & pool=384).
    if (w66_mx_moe_enabled() && limit4 && !decode_moe_pdl_enabled() &&
        p.m >= w66_mx_moe_min_m() && p.m <= 16 &&
        !(uintptr_t(p.x) & 3u) && !(uintptr_t(p.xs) & 3u)) {
        gu_w66_mx_32c<5><<<192, 320, 0, stream>>>(p);
        return cudaGetLastError();
    }
    if (w58_moe_m511_enabled() && p.m >= 5 && (p.m <= 12 || w63_cold_dynq_enabled()) &&
        limit4 && !decode_moe_pdl_enabled()) {
        if (p.pf_dist <= 0) {
            const int pf_ov = decode_moe_pf_env();
            p.pf_dist = pf_ov >= 0 ? pf_ov : 2;
        }
        p.pdl = 0;
        const int g = (p.m <= 6) ? 192 : ((p.m == 7) ? 240 : 288);
        gate_up_w58_dynq<4><<<g, 64, 0, stream>>>(p);
        return cudaGetLastError();
    }
    if (w53_b1_moe_enabled() && p.m <= 8 && limit4) {
        const bool m8_fast = (p.m == 8 && w56_moe_m8_mode() >= 1);
        if (p.pf_dist <= 0) {
            const int pf_ov = decode_moe_pf_env();
            p.pf_dist = pf_ov >= 0 ? pf_ov : ((p.m <= 7 || m8_fast) ? 2 : 0);
        }
        p.pdl = 0;
        // Keep the r3 grid, math, prefetch distance and activation policy.
        static const bool test_gu_256 = [] {
            const char* v = std::getenv("DSV41_TEST_GU_256");
            return v && v[0] == '1' && !v[1];
        }();
        if (test_gu_256 && p.m >= 2 && p.m <= 4) {
            if (p.m >= 3 && w55_moe_b1_enabled())
                gate_up_w53_compact<4, true, 1><<<192, 64, 0, stream>>>(p);
            else
                gate_up_w53_compact<4, false, 1><<<144, 64, 0, stream>>>(p);
            return cudaGetLastError();
        }
        if (p.m == 8 && !m8_fast) {
            gate_up<4><<<p.m * TopK * N2, 64, 0, stream>>>(p);
        } else if ((p.m == 3 || p.m == 4) && w55_moe_b1_enabled()) {
            gate_up_w53_compact<4, true><<<192, 64, 0, stream>>>(p);
        } else {
            const int g = (p.m == 1) ? 240 : ((p.m == 5 || p.m == 6 || p.m == 8) ? 192 : 144);
            gate_up_w53_compact<4><<<g, 64, 0, stream>>>(p);
        }
        return cudaGetLastError();
    }
    if (p.pf_dist <= 0) p.pf_dist = decode_moe_pf_for_m(p.m);
    p.pdl = decode_moe_pdl_enabled() ? 1 : 0;
    if (limit4) gate_up<4><<<p.m * TopK * N2, 64, 0, stream>>>(p);
    else gate_up<><<<p.m * TopK * N2, 64, 0, stream>>>(p);
    return cudaGetLastError();
}

template <int M>
inline cudaError_t launch_v2_decode_moe_down_cfg(Params p, cudaStream_t stream, bool limit4 = false) {
    if constexpr (M <= 16) {
        if (limit4 && !p.pdl) {
            down<M, 4><<<H / 16, 32, 0, stream>>>(p);
            return cudaGetLastError();
        }
    }
    if (!p.pdl)
        down<M><<<H / 16, 32, 0, stream>>>(p);
    else {
        cudaError_t e = aldrise_dsv41::pdl::launch(dim3(H / 16), dim3(32), 0, stream, down<M>, p);
        if (e != cudaSuccess) return e;
    }
    return cudaGetLastError();
}

inline cudaError_t launch_v2_decode_moe_down(Params p, cudaStream_t stream = nullptr, bool limit4 = false) {
    if (p.m < 1 || p.m > MaxM) return cudaErrorInvalidValue;
    // Wave 67-A / Wave 73-r15 / Wave 73-r25: Zero-SMEM MXFP4 x MXFP8 TC MoE down
    // with software-pipelined W2 loads + L2 prefetch (dn_w73_mx_pipe) and WPC=4 across M=1..16
    // (plus optional Parity-Known Direct-TX + Last-CTA Doorbell via p.dtx).
    // Controls:
    //   DSV41_W73_MX_DN_WPC4: 1 (default) = WPC=4 for M=1..16; 9 = WPC=4 for M=9..16 only; 0 = WPC=2 all.
    //   DSV41_W73_MX_DN_PIPE: 1 (default) = pipe2+L2pf for M=1..8, stock for M=9..16; 2 = pipe2+L2pf all M=1..16; 0 = stock all.
    if (w66_mx_moe_enabled() && limit4 && !decode_moe_pdl_enabled() &&
        p.m >= w66_mx_moe_min_m() && p.m <= 16 &&
        !(uintptr_t(p.y) & 3u) && !(uintptr_t(p.ys) & 1u)) {
        static const int mx_dn_wpc4_mode = []() {
            const char* e = std::getenv("DSV41_W73_MX_DN_WPC4");
            if (!e || !*e) return 1;
            return std::atoi(e);
        }();
        static const int mx_dn_pipe_mode = []() {
            const char* e = std::getenv("DSV41_W73_MX_DN_PIPE");
            if (!e || !*e) return 1;
            return std::atoi(e);
        }();
        const bool use_wpc4 = (mx_dn_wpc4_mode == 9) ? (p.m > 8) : (mx_dn_wpc4_mode != 0);
        const bool use_pipe = (mx_dn_pipe_mode >= 2) || (mx_dn_pipe_mode == 1 && p.m <= 8);
        if (p.btx.active()) {
            const int g_bov = (p.btx.mode == 5u || p.btx.mode == 9u) ? 144 : 96;
            const bool owner_lay = (p.btx.mode >= 8u);
            if (p.m <= 8) {
                if (owner_lay) {
                    if (use_wpc4) dn_w73_mx_pipe_bandov<4, 8, true,  true><<<g_bov, 128, 0, stream>>>(p);
                    else          dn_w73_mx_pipe_bandov<2, 8, false, true><<<g_bov, 64,  0, stream>>>(p);
                } else {
                    if (use_wpc4) dn_w73_mx_pipe_bandov<4, 8, true,  false><<<g_bov, 128, 0, stream>>>(p);
                    else          dn_w73_mx_pipe_bandov<2, 8, false, false><<<g_bov, 64,  0, stream>>>(p);
                }
            } else {
                if (owner_lay) {
                    if (use_wpc4) dn_w73_mx_pipe_bandov<4, 16, true,  true><<<g_bov, 128, 0, stream>>>(p);
                    else          dn_w73_mx_pipe_bandov<2, 16, false, true><<<g_bov, 64,  0, stream>>>(p);
                } else {
                    if (use_wpc4) dn_w73_mx_pipe_bandov<4, 16, true,  false><<<g_bov, 128, 0, stream>>>(p);
                    else          dn_w73_mx_pipe_bandov<2, 16, false, false><<<g_bov, 64,  0, stream>>>(p);
                }
            }
            return cudaGetLastError();
        }
        if (p.dtx.active()) {
            if (p.m <= 8) {
                if (use_wpc4) {
                    if (use_pipe) dn_w73_mx_pipe<4, 8, true, true><<<H / 16, 128, 0, stream>>>(p);
                    else          dn_w66_mx_reg<4, 8, true><<<H / 16, 128, 0, stream>>>(p);
                } else {
                    if (use_pipe) dn_w73_mx_pipe<2, 8, true, false><<<H / 16, 64, 0, stream>>>(p);
                    else          dn_w66_mx_reg<2, 8, true><<<H / 16, 64, 0, stream>>>(p);
                }
            } else {
                if (use_wpc4) {
                    if (use_pipe) dn_w73_mx_pipe<4, 16, true, true><<<H / 16, 128, 0, stream>>>(p);
                    else          dn_w66_mx_reg<4, 16, true><<<H / 16, 128, 0, stream>>>(p);
                } else {
                    if (use_pipe) dn_w73_mx_pipe<2, 16, true, false><<<H / 16, 64, 0, stream>>>(p);
                    else          dn_w66_mx_reg<2, 16, true><<<H / 16, 64, 0, stream>>>(p);
                }
            }
        } else {
            if (p.m <= 8) {
                if (use_wpc4) {
                    if (use_pipe) dn_w73_mx_pipe<4, 8, false, true><<<H / 16, 128, 0, stream>>>(p);
                    else          dn_w66_mx_reg<4, 8, false><<<H / 16, 128, 0, stream>>>(p);
                } else {
                    if (use_pipe) dn_w73_mx_pipe<2, 8, false, false><<<H / 16, 64, 0, stream>>>(p);
                    else          dn_w66_mx_reg<2, 8, false><<<H / 16, 64, 0, stream>>>(p);
                }
            } else {
                if (use_wpc4) {
                    if (use_pipe) dn_w73_mx_pipe<4, 16, false, true><<<H / 16, 128, 0, stream>>>(p);
                    else          dn_w66_mx_reg<4, 16, false><<<H / 16, 128, 0, stream>>>(p);
                } else {
                    if (use_pipe) dn_w73_mx_pipe<2, 16, false, false><<<H / 16, 64, 0, stream>>>(p);
                    else          dn_w66_mx_reg<2, 16, false><<<H / 16, 64, 0, stream>>>(p);
                }
            }
        }
        return cudaGetLastError();
    }
    if (w58_moe_m511_enabled() && p.m >= 5 && p.m <= 16 && limit4 && !decode_moe_pdl_enabled()) {
        if (p.pf_dist <= 0) {
            const int pf_ov = decode_moe_pf_env();
            p.pf_dist = pf_ov >= 0 ? pf_ov : 2;
        }
        p.pdl = 0;
        switch (p.m) {
        case 4:  down_w58_smem<4, 4, 2><<<H / 16, 32, 0, stream>>>(p); break;
        case 5:  down_w58_smem<5, 4, 2><<<H / 16, 32, 0, stream>>>(p); break;
        case 6:  down_w58_smem<6, 4, 2><<<H / 16, 32, 0, stream>>>(p); break;
        case 7:  down_w58_smem<7, 4, 2><<<H / 16, 32, 0, stream>>>(p); break;
        case 8:  down_w58_smem<8, 4, 2><<<H / 16, 32, 0, stream>>>(p); break;
        case 9:  down_w58_smem<9, 4, 2><<<H / 16, 32, 0, stream>>>(p); break;
        case 10: down_w58_smem<10, 4, 2><<<H / 16, 32, 0, stream>>>(p); break;
        case 11: down_w58_smem<11, 4, 2><<<H / 16, 32, 0, stream>>>(p); break;
        case 12: down_w58_smem<12, 4, 2><<<H / 16, 32, 0, stream>>>(p); break;
        default: down_w58_smem<16, 4, 2><<<H / 16, 32, 0, stream>>>(p); break;
        }
        return cudaGetLastError();
    }
    const bool m8_smem = (p.m == 8 && w56_moe_m8_mode() >= 2);
    if (w53_b1_moe_enabled() && (p.m <= 7 || m8_smem) && limit4 && !decode_moe_pdl_enabled()) {
        p.pf_dist = 0;
        p.pdl = 0;
        const size_t smem = size_t(3) * p.m * 16 * sizeof(float);
        down_w53_smem<3, 4><<<H / 16, 96, smem, stream>>>(p);
        return cudaGetLastError();
    }
    if (p.pf_dist <= 0) p.pf_dist = decode_moe_pf_for_m(p.m);
    p.pdl = decode_moe_pdl_enabled() ? 1 : 0;
    // Wave 22-B: exact-width template dispatch keeps the same per-token FP32
    // add order while removing inactive M slots from every inner loop.
    if (p.m <= 8) {
        switch (p.m) {
        case 1: return launch_v2_decode_moe_down_cfg<1>(p, stream, limit4);
        case 2: return launch_v2_decode_moe_down_cfg<2>(p, stream, limit4);
        case 3: return launch_v2_decode_moe_down_cfg<3>(p, stream, limit4);
        case 4: return launch_v2_decode_moe_down_cfg<4>(p, stream, limit4);
        case 5: return launch_v2_decode_moe_down_cfg<5>(p, stream, limit4);
        case 6: return launch_v2_decode_moe_down_cfg<6>(p, stream, limit4);
        case 7: return launch_v2_decode_moe_down_cfg<7>(p, stream, limit4);
        default: return launch_v2_decode_moe_down_cfg<8>(p, stream, limit4);
        }
    }
    if (p.m <= 16) return launch_v2_decode_moe_down_cfg<16>(p, stream, limit4);
    if (p.m <= 24) return launch_v2_decode_moe_down_cfg<24>(p, stream);
    if (p.m <= 32) return launch_v2_decode_moe_down_cfg<32>(p, stream);
    if (p.m <= 48) return launch_v2_decode_moe_down_cfg<48>(p, stream);
    if (p.m <= 64) return launch_v2_decode_moe_down_cfg<64>(p, stream);
    if (p.m <= 96) return launch_v2_decode_moe_down_cfg<96>(p, stream);
    return launch_v2_decode_moe_down_cfg<128>(p, stream);
}

inline cudaError_t launch_v2_decode_moe(Params p, cudaStream_t stream = nullptr) {
    auto err = launch_v2_decode_moe_gate_up(p, stream);
    if (err != cudaSuccess) return err;
    return launch_v2_decode_moe_down(p, stream);
}
} // namespace decode
} // namespace v2_moe

namespace v2_decode_moe = v2_moe::decode;

namespace v2_moe::decode {
// Small scalar plan. The engine supplies its Route48 type and legacy builder.
// At most 96 pairs, hence prefix sums of independent 7-bit fields cannot carry.
template<class Route>
static __global__ void build_small_plan(Plan* __restrict__ plan,
                                        const Route* __restrict__ routes, int m) {
    constexpr unsigned mask = 0xffffffffu;
    constexpr int warps = E / 32;
    static_assert(E == 384 && TopK == 6);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ int cursor[E];
    __shared__ unsigned totals[warps], classes[warps];
    if (tid < E) cursor[tid] = 0;
    const int row = tid / TopK, j = tid % TopK;
    const int e = row < m ? routes[row].ids[j] : -1;
    const float weight = row < m ? routes[row].w[j] : 0.f;
    __syncthreads();
    if (unsigned(e) < E) atomicAdd(cursor + e, 1);
    __syncthreads();

    // Process all experts concurrently. A tile belongs to one of five
    // consecutive runs: split, four, three, two, one. The last run needs
    // no counter because the tile index includes every preceding class.
    const unsigned c = tid < E ? cursor[tid] : 0;
    const unsigned n = (c + 3) / 4;
    const unsigned sizes = c + (n << 7) + (unsigned(c != 0) << 14);
    const unsigned cls = c > 4 ? n : c >= 2 ? 1u << (7 * (5 - c)) : 0;
    unsigned ps = sizes, pc = cls;
    #pragma unroll
    for (int off = 1; off < 32; off *= 2) {
        const unsigned a = __shfl_up_sync(mask, ps, off);
        const unsigned b = __shfl_up_sync(mask, pc, off);
        if (lane >= off) { ps += a; pc += b; }
    }
    if (tid < E && lane == 31) {
        totals[warp] = ps;
        classes[warp] = pc;
    }
    __syncthreads();
    const unsigned a = lane < warps ? totals[lane] : 0;
    const unsigned b = lane < warps ? classes[lane] : 0;
    const unsigned all = __reduce_add_sync(mask, a);
    const unsigned hist = __reduce_add_sync(mask, b);
    ps += __reduce_add_sync(mask, lane < warp ? a : 0) - sizes;
    pc += __reduce_add_sync(mask, lane < warp ? b : 0) - cls;
    if (!tid) {
        plan->active = all >> 14;
        plan->tile_count = (all >> 7) & 127;
        plan->max_tile_rows = 4;
    }
    if (c) {
        int pos = ps & 127, tile = (ps >> 7) & 127;
        cursor[tid] = pos;
        const int key = c > 4 ? 0 : 5 - c;
        int rank = key == 4 ? tile : 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int prior = (pc >> (7*k)) & 127;
            if (key == 4) rank -= prior;
            if (key == k) rank += prior;
            if (key > k) rank += (hist >> (7*k)) & 127;
        }
        for (int rem = c; rem > 0; ++tile) {
            const int len = tile_rows(rem, 4);
            plan->groups[tile] = {tid, pos, len, 0};
            plan->order[rank++] = tile;
            pos += len;
            rem -= len;
        }
    }
    __syncthreads();
    if (unsigned(e) < E) {
        const int slot = atomicAdd(cursor + e, 1);
        plan->token[slot] = row;
        plan->route[slot] = weight;
    }
}

// With <=30 routes, each of 4 warps can rank eight targets in registers.
// The low 9 bits of each key are the expert id, ties use lane order.
template<class Route>
static __global__ void build_w55_plan(Plan* __restrict__ plan,
                                     const Route* __restrict__ routes, int m) {
    static_assert(TopK == 6 && E == 384);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = lane / TopK, j = lane % TopK;
    if (warp * 8 >= m * TopK) return;
    const unsigned id = row < m ? routes[row].ids[j] : E;
    const float weight = row < m ? routes[row].w[j] : 0.f;
    const unsigned e = min(id, unsigned(E));
    const unsigned same = __match_any_sync(~0u, e);
    const int count = __popc(same);
    const unsigned prev = same & ((1u << lane) - 1);
    const bool leader = e < E && !prev;
    const unsigned leaders = __ballot_sync(~0u, leader);
    const unsigned extra = __ballot_sync(~0u, leader && count > 4);
    // A five-row expert contributes two adjacent tiles before any singleton.
    const unsigned key = (32 - count) * 512 + e;
    unsigned before = 0, ahead = 0;
    #pragma unroll
    for (int b=0; b<8; ++b) {
        const unsigned target = __shfl_sync(~0u, key, warp*8+b);
        const unsigned rows = __ballot_sync(~0u, e < (target & 511u));
        const unsigned tiles = __ballot_sync(~0u, key < target);
        if ((lane & 7) == b) { before = rows; ahead = tiles; }
    }
    if (!threadIdx.x) {
        plan->active = __popc(leaders);
        plan->tile_count = __popc(leaders) + __popc(extra);
        plan->max_tile_rows = 4;
    }
    if ((lane >> 3) != warp || e == E) return;
    const int pos = __popc(before);
    const int slot = pos + __popc(prev);
    plan->token[slot] = row;
    plan->route[slot] = weight;
    if (leader) {
        const int tile = __popc(before & leaders) + __popc(before & extra);
        const int rank = __popc(ahead & leaders) + __popc(ahead & extra);
        const int len = tile_rows(count, 4);
        plan->groups[tile] = {int(e), pos, len, 0};
        plan->order[rank] = tile;
        if (len < count) {
            plan->groups[tile+1] = {int(e), pos+len, count-len, 0};
            plan->order[rank+1] = tile+1;
        }
    }
}

template<class Route>
inline auto plan_builder(int m, void (*legacy)(Plan*, const Route*, int)) {
    static const bool enabled = [] {
        const char* v = std::getenv("DSV41_W54_PLAN_FAST");
        return v && v[0] == '1' && !v[1];
    }();
    if (m >= 1 && m <= 5 && w55_moe_b1_enabled()) return build_w55_plan<Route>;
    if (!enabled || m < 1 || m > 16) return legacy;
    // At 33+ pairs two warps can claim slots in a different order.
    // W53 interleaves the two tiles in each pair and reduces across
    // three warps. Preserve its original slot assignment at M=6,7.
    // The regular down kernel always visits whole tiles in expert order.
    if ((m == 6 || m == 7) && w53_b1_moe_enabled() && !decode_moe_pdl_enabled())
        return legacy;
    return build_small_plan<Route>;
}
} // namespace v2_moe::decode
