#pragma once
// ALDRISE DSV41 V2 — Wave 72 Strict 100% Lossless (0-ULP, MXFP8-only) mHC + P3 + RankLane Tile Sort
//
// ZERO FP4 ACTIVATIONS (PF_MOE_FP4=0, 0.0000 NLL delta):
//   1. mhc_post_and_next_collapse_fp8_direct_kernel (QuantMode == 6):
//      - Post-sublayer mHC expansion (h_old -> h_new, streaming CS store),
//        exact BF16 collapse + single-barrier RMSNorm -> out_next_x,
//        in-register MXFP8 (e4m3 + ue8m0) quantization, and SMEM-staged
//        16-byte coalesced uint4 direct emission into 5,328 B fp8_ag rows
//        ([0..5119] E4M3, [5120..5279] UE8M0, [5280..5327] Route48).
//      - Eliminates the 43.5 MB/L k_pack_fp8_route DRAM roundtrip.
//   2. k_patch_route_fp8:
//      - 196 KB/L route-trailer-only patch (+ padding row zeroing) replacing
//        k_pack_fp8_route once QuantMode == 6 / mega_mhc emits bytes [0..5279].
//   3. mega_mhc_post_coeffs_fp8_direct_kernel (Single-Pass mega_mhc + QuantMode == 6):
//      - Fuses ALL FOUR stages in ONE pass over the 167.8 MB 4-stream residual h:
//        (a) post-expansion h_old -> h_new (streaming CS store + SMEM stage),
//        (b) in-SMEM 24-row hc_dots + split-4 RMS + exact Warp-Sinkhorn
//            (kills the entire 167.8 MB DRAM re-read of h_new in mhc_compute_coeffs!),
//        (c) L2-pinned BF16 collapse + exact 20-warp RMSNorm -> out_next_x,
//        (d) zero-extra-SMEM 16-byte coalesced 5,328 B packed MXFP8 emission
//            straight into ring.tx_mr() / v2.fp8_local (reusing dead s_w SMEM)
//            + optional dense out_fp8 / out_scale for shared_full.
//      - Works on arbitrary slices [b, b + vr) so 2-slice P3 overlap and mega_mhc
//        compose cleanly with zero extra DRAM traffic!
//   4. sort_tiles_desc_by_count (RankLane heaviest-first W13 tile sort):
//      - 100% deterministic stable descending-count sort for W13 (full 128-row
//        tiles stay contiguously grouped by ascending expert ID for G=6 L2 reuse;
//        <=384 partial tiles follow in descending count order to kill tail waves).
//      - Keeps W2 strictly on the ascending-expert tile list (0 deadlock risk).

#include "v2_tma_moe.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <vector>
#include <algorithm>

namespace aldrise_dsv41::w72_mhc {

constexpr int kMhc = 4;
constexpr int kDim = 5120;
constexpr int kStream = kMhc * kDim; // 20480
constexpr int kMix = (2 + kMhc) * kMhc; // 24
constexpr int kFp8PackRow = 5328;            // 5120 E4M3 + 160 UE8M0 + 48 Route48
constexpr int kFp8PackScaleOff = 5120;
constexpr int kFp8PackRouteOff = 5280;
constexpr int kFp8PackDataBytes = 5280;      // 330 x uint4

// Self-contained bit-exact mHC math helpers (avoids duplicate __global__ definitions
// from mhc_kernels_impl.cuh when included alongside kernels_nsa_mhc.o).
__device__ __forceinline__ float collapsed_bf16(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}
__device__ __forceinline__ float hc_sum4(float p0, float p1, float p2, float p3,
                                        float x0, float x1, float x2, float x3) {
    const float a = __fmul_rn(p0, x0), b = __fmul_rn(p1, x1);
    const float c = __fmul_rn(p2, x2), d = __fmul_rn(p3, x3);
    return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
}
__device__ __forceinline__ float hc_post_value(float p, float x,
                                               float c0, float c1, float c2, float c3,
                                               float r0, float r1, float r2, float r3) {
    const float subtotal = hc_sum4(c0, c1, c2, c3, r0, r1, r2, r3);
    return __fadd_rn(__fmul_rn(p, x), subtotal);
}
template<int D>
__device__ __forceinline__ float hc_inv_rms(float sq) {
    return rsqrtf(__fadd_rn(__fmul_rn(sq, 1.f / float(D)), 1e-20f));
}
extern "C" __device__ float __nv_expf(float);
__device__ __forceinline__ float hc_sigmoid(float x) {
    return __fdiv_rn(1.f, 1.f + __nv_expf(-x));
}
__device__ __forceinline__ void mhc_store_scales4(uint8_t* dst, uint32_t ue, int tid) {
    const int lane = tid & 31;
    const int base = lane & 16;
    const uint32_t u0 = __shfl_sync(0xffffffffu, ue, base + 0);
    const uint32_t u1 = __shfl_sync(0xffffffffu, ue, base + 4);
    const uint32_t u2 = __shfl_sync(0xffffffffu, ue, base + 8);
    const uint32_t u3 = __shfl_sync(0xffffffffu, ue, base + 12);
    if ((lane & 15) == 0) {
        const uint32_t w = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        *reinterpret_cast<uint32_t*>(dst + (tid >> 5) * 8 + (lane >> 4) * 4) = w;
    }
}
template<int Stride>
__device__ __forceinline__ float hc_sum_axis(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2 * Stride));
    return __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, Stride));
}
__device__ __forceinline__ uint8_t mhc_ue8m0_ceil(float amax, float inv_max_val) {
    float s = fmaxf(amax, 1e-30f) * inv_max_val;
    uint32_t bits = __float_as_uint(s);
    int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (exp_u < 0) exp_u = 0;
    if (exp_u > 254) exp_u = 254;
    return static_cast<uint8_t>(exp_u);
}
__device__ __forceinline__ float mhc_ue8m0_to_float(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(e) << 23);
}

static_assert(kFp8PackRow == kDim + (kDim / 32) + 48);
static_assert((kFp8PackRow & 15) == 0);
static_assert((kFp8PackScaleOff & 15) == 0);
static_assert((kFp8PackRouteOff & 15) == 0);

// ---------------- Low-level L2 cache-hint load/store helpers ----------------
__device__ __forceinline__ unsigned long long l2_keep_hint() {
    unsigned long long p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ unsigned long long l2_cold_hint() {
    unsigned long long p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void st_cs_f4(void* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void st_keep_u4(void* p, uint4 v, unsigned long long kh) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(kh) : "memory");
}
__device__ __forceinline__ void st_keep_f4(void* p, float4 v, unsigned long long kh) {
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(kh) : "memory");
}
__device__ __forceinline__ uint4 ld_keep_u4(const void* p, unsigned long long kh) {
    uint4 r;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(kh) : "memory");
    return r;
}
__device__ __forceinline__ void st_cold_u4(void* p, uint4 v, unsigned long long ch) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ch) : "memory");
}

// ============================================================================
// 1. QuantMode == 6: mhc_post_and_next_collapse_fp8_direct_kernel
//    Strict 0-ULP MXFP8 direct 5,328 B row emission (640 threads, 1 row/CTA).
//    SMEM: 5,360 B static (<= 101,376 B, full occupancy).
// ============================================================================
struct DirectFp8CollapseSmem {
    float sh[20];
    alignas(16) uint8_t pack[kFp8PackDataBytes]; // 5,280 B (5120 E4M3 + 160 UE8M0)
};
static_assert(sizeof(DirectFp8CollapseSmem) == 5360);
static_assert(sizeof(DirectFp8CollapseSmem) <= 101376);

static inline int w73_mhca_opt_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_MHCA_OPT");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    return mode;
}

template <bool WriteDenseFp8 = true, bool StreamOutH = true, bool StreamDenseFp8 = false, bool DiscardX = false>
__global__ __launch_bounds__(640)
void mhc_post_and_next_collapse_fp8_direct_kernel(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ residual,
        const float* __restrict__ post,
        const float* __restrict__ comb,
        __nv_bfloat16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix,
        const __nv_bfloat16* __restrict__ next_rms_weight,
        __nv_bfloat16* __restrict__ out_next_x,
        __nv_bfloat16* __restrict__ opt_tap_15360,
        int opt_tap_slot,
        int M,
        const __nv_bfloat16* __restrict__ addend,
        uint8_t* __restrict__ out_pack_5328,
        int pack_dst_row_off,
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale,
        int use_l2ef = 0,
        uint8_t* __restrict__ out_full_5328 = nullptr,
        int full_rank = 0,
        int full_row_base = 0) {
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    __shared__ DirectFp8CollapseSmem sm;

    const int d0 = tid << 3;
    const __nv_bfloat16* xb = x + (size_t)m * kDim;
    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];
    const float np0 = next_pre_mix[(size_t)m * kMhc + 0];
    const float np1 = next_pre_mix[(size_t)m * kMhc + 1];
    const float np2 = next_pre_mix[(size_t)m * kMhc + 2];
    const float np3 = next_pre_mix[(size_t)m * kMhc + 3];
    __nv_bfloat16* tb = (opt_tap_15360 && opt_tap_slot >= 0)
        ? (opt_tap_15360 + (size_t)m * 15360 + (size_t)opt_tap_slot * kDim)
        : nullptr;

    const float4 xv  = __ldg(reinterpret_cast<const float4*>(xb + d0));
    const float4 av  = addend ? __ldg(reinterpret_cast<const float4*>(addend + (size_t)m * kDim + d0))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r0v, r1v, r2v, r3v;
    uint64_t ef_pol = 0ull;
    const bool do_l2ef_load = (use_l2ef != 0) && (M >= 64);
    const bool do_l2ef_store = (use_l2ef == 1) && (M >= 256);
    if (do_l2ef_load) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_pol));
        auto ld_ef = [&](const void* p) -> float4 {
            uint4 u;
            asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p), "l"(ef_pol));
            return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                               __uint_as_float(u.z), __uint_as_float(u.w));
        };
        r0v = ld_ef(rb + 0 * kDim + d0);
        r1v = ld_ef(rb + 1 * kDim + d0);
        r2v = ld_ef(rb + 2 * kDim + d0);
        r3v = ld_ef(rb + 3 * kDim + d0);
    } else {
        r0v = __ldg(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
        r1v = __ldg(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
        r2v = __ldg(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
        r3v = __ldg(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));
    }
    const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

    float4 o0v, o1v, o2v, o3v, tapv;
    __nv_bfloat162* o02  = reinterpret_cast<__nv_bfloat162*>(&o0v);
    __nv_bfloat162* o12  = reinterpret_cast<__nv_bfloat162*>(&o1v);
    __nv_bfloat162* o22  = reinterpret_cast<__nv_bfloat162*>(&o2v);
    __nv_bfloat162* o32  = reinterpret_cast<__nv_bfloat162*>(&o3v);
    __nv_bfloat162* tap2 = reinterpret_cast<__nv_bfloat162*>(&tapv);

    float y[8];
    float sum_sq = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float2 xf = __bfloat1622float2(x2[q]);
        if (addend) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
        const float2 f0 = __bfloat1622float2(r02[q]);
        const float2 f1 = __bfloat1622float2(r12[q]);
        const float2 f2 = __bfloat1622float2(r22[q]);
        const float2 f3 = __bfloat1622float2(r32[q]);

        const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
            hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
            hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
            hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
            hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));

        o02[q] = b_h0;
        o12[q] = b_h1;
        o22[q] = b_h2;
        o32[q] = b_h3;

        const float2 g0 = __bfloat1622float2(b_h0);
        const float2 g1 = __bfloat1622float2(b_h1);
        const float2 g2 = __bfloat1622float2(b_h2);
        const float2 g3 = __bfloat1622float2(b_h3);
        if (tb) {
            tap2[q] = __floats2bfloat162_rn(0.25f * (g0.x + g1.x + g2.x + g3.x),
                                            0.25f * (g0.y + g1.y + g2.y + g3.y));
        }
        const float vx = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x));
        const float vy = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
        y[2 * q + 0] = vx;
        y[2 * q + 1] = vy;
        sum_sq += vx * vx + vy * vy;
    }

    if constexpr (StreamOutH) {
        st_cs_f4(ob + 0 * kDim + d0, o0v);
        st_cs_f4(ob + 1 * kDim + d0, o1v);
        st_cs_f4(ob + 2 * kDim + d0, o2v);
        st_cs_f4(ob + 3 * kDim + d0, o3v);
    } else if (do_l2ef_store) {
        auto st_ef = [&](void* p, const float4& f) {
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(p), "r"(__float_as_uint(f.x)), "r"(__float_as_uint(f.y)),
                            "r"(__float_as_uint(f.z)), "r"(__float_as_uint(f.w)),
                            "l"(ef_pol) : "memory");
        };
        st_ef(ob + 0 * kDim + d0, o0v);
        st_ef(ob + 1 * kDim + d0, o1v);
        st_ef(ob + 2 * kDim + d0, o2v);
        st_ef(ob + 3 * kDim + d0, o3v);
    } else {
        *reinterpret_cast<float4*>(ob + 0 * kDim + d0) = o0v;
        *reinterpret_cast<float4*>(ob + 1 * kDim + d0) = o1v;
        *reinterpret_cast<float4*>(ob + 2 * kDim + d0) = o2v;
        *reinterpret_cast<float4*>(ob + 3 * kDim + d0) = o3v;
    }
    if (tb) *reinterpret_cast<float4*>(tb + d0) = tapv;

    if constexpr (DiscardX) {
        if ((reinterpret_cast<uintptr_t>(x) & 127u) == 0u) {
            __syncwarp();
            if ((tid & 7) == 0) {
                const void* xp = xb + d0;
                asm volatile("discard.global.L2 [%0],128;" :: "l"(xp) : "memory");
            }
        }
    }

    // Single-barrier FastW51 RMSNorm reduction (overlapped rms_weight load).
    float scale = 1.f;
    float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (next_rms_weight) {
        wv = __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
        float v = sum_sq;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sm.sh[tid >> 5] = v;
        __syncthreads();
        const int lane = tid & 31;
        float t = (lane < 20) ? sm.sh[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        t = __shfl_sync(0xffffffffu, t, 0);
        scale = hc_inv_rms<kDim>(t);
    }

    float4 nxv;
    __nv_bfloat162* nxb = reinterpret_cast<__nv_bfloat162*>(&nxv);
    if (next_rms_weight) {
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 wf = __bfloat1622float2(wb[q]);
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale * wf.x,
                                           y[2 * q + 1] * scale * wf.y);
        }
    } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale,
                                           y[2 * q + 1] * scale);
        }
    }
    if (out_next_x) {
        st_keep_f4(out_next_x + (size_t)m * kDim + d0, nxv, l2_keep_hint());
    }

    // Strict 0-ULP MXFP8 (e4m3 + ue8m0) quantization in registers.
    float v[8];
    float mag = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(nxb[q]);
        v[2 * q + 0] = f.x;
        v[2 * q + 1] = f.y;
        mag = fmaxf(mag, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int off = 1; off <= 2; off <<= 1)
        mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, off));
    const uint8_t ue = mhc_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
    const float inv_s = 1.f / mhc_ue8m0_to_float(ue);

    uint16_t qq[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 z = make_float2(fminf(fmaxf(v[2 * j] * inv_s, -448.f), 448.f),
                                     fminf(fmaxf(v[2 * j + 1] * inv_s, -448.f), 448.f));
        qq[j] = __nv_cvt_float2_to_fp8x2(z, __NV_SATFINITE, __NV_E4M3);
    }
    const uint2 qpair = make_uint2(uint32_t(qq[0]) | (uint32_t(qq[1]) << 16),
                                   uint32_t(qq[2]) | (uint32_t(qq[3]) << 16));

    if constexpr (WriteDenseFp8 && !StreamDenseFp8) {
        if (out_fp8 && out_scale) {
            *reinterpret_cast<uint2*>(out_fp8 + (size_t)m * kDim + d0) = qpair;
            mhc_store_scales4(out_scale + (size_t)m * (kDim / 32), (uint32_t)ue, tid);
        }
    }

    // Stage into SMEM and flush 330 x 16B coalesced uint4 stores straight to
    // ring.tx_mr() / v2.fp8_local (optimal for host-mapped C2C & device HBM).
    if (out_pack_5328) {
        reinterpret_cast<uint2*>(sm.pack)[tid] = qpair;
        if ((tid & 3) == 0) sm.pack[kFp8PackScaleOff + (tid >> 2)] = ue;
        __syncthreads();
        if (tid < kFp8PackDataBytes / 16) {
            uint4* dst16 = reinterpret_cast<uint4*>(
                out_pack_5328 + (size_t)(m + pack_dst_row_off) * kFp8PackRow);
            const uint4* src16 = reinterpret_cast<const uint4*>(sm.pack);
            const uint4 v16 = src16[tid];
            st_cs_u4(dst16 + tid, v16);
            if (out_full_5328) {
                const size_t g_row = (size_t)(full_row_base + m) * 4u + (size_t)full_rank;
                uint4* full16 = reinterpret_cast<uint4*>(out_full_5328 + g_row * kFp8PackRow);
                st_cs_u4(full16 + tid, v16);
            }
            if constexpr (WriteDenseFp8 && StreamDenseFp8) {
                if (out_fp8 && out_scale) {
                    if (tid < kDim / 16) {
                        uint4* fp8_16 = reinterpret_cast<uint4*>(out_fp8 + (size_t)m * kDim);
                        st_cs_u4(fp8_16 + tid, v16);
                    } else {
                        uint4* sc_16 = reinterpret_cast<uint4*>(out_scale + (size_t)m * (kDim / 32));
                        st_cs_u4(sc_16 + (tid - kDim / 16), v16);
                    }
                }
            }
        }
    } else if constexpr (WriteDenseFp8 && StreamDenseFp8) {
        if (out_fp8 && out_scale) {
            *reinterpret_cast<uint2*>(out_fp8 + (size_t)m * kDim + d0) = qpair;
            mhc_store_scales4(out_scale + (size_t)m * (kDim / 32), (uint32_t)ue, tid);
        }
    }
}

template <bool DiscardX>
inline cudaError_t launch_mhc_post_fp8_direct_impl(
        const __nv_bfloat16* x,
        const __nv_bfloat16* residual,
        const float* post,
        const float* comb,
        __nv_bfloat16* out_h,
        const float* next_pre_mix,
        const __nv_bfloat16* next_rms_weight,
        __nv_bfloat16* out_next_x,
        __nv_bfloat16* opt_tap_15360,
        int opt_tap_slot,
        int M,
        cudaStream_t s,
        const __nv_bfloat16* addend,
        uint8_t* out_pack_5328,
        int pack_dst_row_off,
        uint8_t* out_fp8,
        uint8_t* out_scale,
        bool stream_out_h,
        bool mhca_opt,
        int use_l2ef,
        uint8_t* out_full_5328,
        int full_rank,
        int full_row_base) {
    if (out_fp8 && out_scale) {
        if (mhca_opt && out_pack_5328) {
            if (stream_out_h) {
                mhc_post_and_next_collapse_fp8_direct_kernel<true, true, true, DiscardX><<<M, 640, 0, s>>>(
                    x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
                    out_next_x, opt_tap_15360, opt_tap_slot, M, addend,
                    out_pack_5328, pack_dst_row_off, out_fp8, out_scale, use_l2ef,
                    out_full_5328, full_rank, full_row_base);
            } else {
                mhc_post_and_next_collapse_fp8_direct_kernel<true, false, true, DiscardX><<<M, 640, 0, s>>>(
                    x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
                    out_next_x, opt_tap_15360, opt_tap_slot, M, addend,
                    out_pack_5328, pack_dst_row_off, out_fp8, out_scale, use_l2ef,
                    out_full_5328, full_rank, full_row_base);
            }
        } else if (stream_out_h) {
            mhc_post_and_next_collapse_fp8_direct_kernel<true, true, false, DiscardX><<<M, 640, 0, s>>>(
                x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
                out_next_x, opt_tap_15360, opt_tap_slot, M, addend,
                out_pack_5328, pack_dst_row_off, out_fp8, out_scale, use_l2ef,
                out_full_5328, full_rank, full_row_base);
        } else {
            mhc_post_and_next_collapse_fp8_direct_kernel<true, false, false, DiscardX><<<M, 640, 0, s>>>(
                x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
                out_next_x, opt_tap_15360, opt_tap_slot, M, addend,
                out_pack_5328, pack_dst_row_off, out_fp8, out_scale, use_l2ef,
                out_full_5328, full_rank, full_row_base);
        }
    } else {
        if (stream_out_h) {
            mhc_post_and_next_collapse_fp8_direct_kernel<false, true, false, DiscardX><<<M, 640, 0, s>>>(
                x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
                out_next_x, opt_tap_15360, opt_tap_slot, M, addend,
                out_pack_5328, pack_dst_row_off, nullptr, nullptr, use_l2ef,
                out_full_5328, full_rank, full_row_base);
        } else {
            mhc_post_and_next_collapse_fp8_direct_kernel<false, false, false, DiscardX><<<M, 640, 0, s>>>(
                x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
                out_next_x, opt_tap_15360, opt_tap_slot, M, addend,
                out_pack_5328, pack_dst_row_off, nullptr, nullptr, use_l2ef,
                out_full_5328, full_rank, full_row_base);
        }
    }
    return cudaGetLastError();
}

inline cudaError_t launch_mhc_post_and_next_collapse_fp8_direct(
        const __nv_bfloat16* x,
        const __nv_bfloat16* residual,
        const float* post,
        const float* comb,
        __nv_bfloat16* out_h,
        const float* next_pre_mix,
        const __nv_bfloat16* next_rms_weight,
        __nv_bfloat16* out_next_x,
        __nv_bfloat16* opt_tap_15360,
        int opt_tap_slot,
        int M,
        cudaStream_t s,
        const __nv_bfloat16* addend,
        uint8_t* out_pack_5328,
        int pack_dst_row_off = 0,
        uint8_t* out_fp8 = nullptr,
        uint8_t* out_scale = nullptr,
        bool stream_out_h = true,
        uint8_t* out_full_5328 = nullptr,
        int full_rank = 0,
        int full_row_base = 0) {
    if (M <= 0) return cudaSuccess;
    static const int use_l2ef_env = [] {
        const char* v = std::getenv("DSV41_W72_MHC_L2EF");
        return (v && v[0] == '1' && !v[1]) ? 1 : 0;
    }();
    // Wave 73 (r27/r40): DSV41_W73_MHCA_OPT>=1 enables L2::evict_first on single-use h_a
    // reads (168 MB/L) AND 16B st.global.cs.v4.u32 on v2.qfp8/v2.qsc; >=4 also issues
    // discard.global.L2 on dead dirty attn_out (881 MB/21L writeback eliminated).
    const int mhca_mode = w73_mhca_opt_mode();
    const bool mhca_opt = (mhca_mode >= 1);
    const int use_l2ef = (mhca_opt || !stream_out_h) ? 2 : use_l2ef_env;
    const bool discard_x = (mhca_mode >= 4) && (addend == nullptr) && (opt_tap_15360 == nullptr) && (M >= 64);
    if (discard_x) {
        return launch_mhc_post_fp8_direct_impl<true>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight, out_next_x,
            opt_tap_15360, opt_tap_slot, M, s, addend, out_pack_5328, pack_dst_row_off,
            out_fp8, out_scale, stream_out_h, mhca_opt, use_l2ef,
            out_full_5328, full_rank, full_row_base);
    }
    return launch_mhc_post_fp8_direct_impl<false>(
        x, residual, post, comb, out_h, next_pre_mix, next_rms_weight, out_next_x,
        opt_tap_15360, opt_tap_slot, M, s, addend, out_pack_5328, pack_dst_row_off,
        out_fp8, out_scale, stream_out_h, mhca_opt, use_l2ef,
        out_full_5328, full_rank, full_row_base);
}

// ============================================================================
// 2. k_patch_route_fp8: 196 KB/L route-trailer-only patch for 5,328 B rows.
//    Writes only bytes [5280..5327] (3 x uint4) for valid rows and zeroes
//    padding rows [local_valid, local_pad). Drop-in replacement for
//    k_pack_fp8_route once QuantMode == 6 / mega_mhc emits bytes [0..5279].
// ============================================================================
__global__ __launch_bounds__(256)
void k_patch_route_fp8(uint8_t* __restrict__ dst_5328,
                       const uint8_t* __restrict__ routes_in,
                       int local_valid,
                       int local_pad,
                       int src_row_off,
                       int dst_row_off) {
    const int r = blockIdx.x;
    if (r >= local_pad) return;
    uint8_t* row = dst_5328 + (size_t)(r + dst_row_off) * kFp8PackRow;
    const int tid = threadIdx.x;
    if (r >= local_valid) {
        uint4* o = reinterpret_cast<uint4*>(row);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < kFp8PackRow / 16; i += blockDim.x) st_cs_u4(o + i, z);
        return;
    }
    if (tid < 3) {
        const uint4* src = reinterpret_cast<const uint4*>(
            routes_in + (size_t)(r + src_row_off) * 48);
        uint4* dst = reinterpret_cast<uint4*>(row + kFp8PackRouteOff);
        st_cs_u4(dst + tid, src[tid]);
    }
}

inline cudaError_t launch_patch_route_fp8(uint8_t* dst_5328,
                                          const uint8_t* routes_in,
                                          int local_valid,
                                          int local_pad,
                                          int src_row_off = 0,
                                          int dst_row_off = 0,
                                          cudaStream_t s = 0) {
    if (!dst_5328 || !routes_in || local_pad < 0 || local_valid < 0 || local_valid > local_pad)
        return cudaErrorInvalidValue;
    if (local_pad == 0) return cudaSuccess;
    k_patch_route_fp8<<<local_pad, 256, 0, s>>>(
        dst_5328, routes_in, local_valid, local_pad, src_row_off, dst_row_off);
    return cudaGetLastError();
}

// Wave 73: Band-pipelined route patch + direct local fp8_full/routes_full/counts +
// L2 discard of dead x_l (prevents 41.9 MB/L dirty x_l writeback to LPDDR5X).
__global__ __launch_bounds__(128)
void k_patch_route_fp8_band(uint8_t* __restrict__ dst_5328,
                            const uint8_t* __restrict__ routes_in,
                            int local_valid,
                            int local_pad,
                            int src_row_off,
                            int dst_row_off,
                            uint8_t* __restrict__ full_5328,
                            uint8_t* __restrict__ routes_full,
                            int32_t* __restrict__ counts,
                            int rank,
                            int total_valid_rows,
                            __nv_bfloat16* __restrict__ discard_x_l) {
    const int r = blockIdx.x;
    if (r >= local_pad) return;
    const int tid = threadIdx.x;
    uint8_t* row = dst_5328 + (size_t)(r + dst_row_off) * kFp8PackRow;
    const size_t g_row = (size_t)(r + dst_row_off) * 4u + (size_t)rank;
    if (r >= local_valid) {
        uint4* o = reinterpret_cast<uint4*>(row);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < kFp8PackRow / 16; i += blockDim.x) st_cs_u4(o + i, z);
        if (full_5328) {
            uint4* fo = reinterpret_cast<uint4*>(full_5328 + g_row * kFp8PackRow);
            for (int i = tid; i < kFp8PackRow / 16; i += blockDim.x) st_cs_u4(fo + i, z);
        }
        return;
    }
    if (tid < 3) {
        const uint4* src = reinterpret_cast<const uint4*>(
            routes_in + (size_t)(r + src_row_off) * 48);
        const uint4 val = src[tid];
        st_cs_u4(reinterpret_cast<uint4*>(row + kFp8PackRouteOff) + tid, val);
        if (full_5328) {
            st_cs_u4(reinterpret_cast<uint4*>(full_5328 + g_row * kFp8PackRow + kFp8PackRouteOff) + tid, val);
        }
        if (routes_full && counts && (int)g_row < total_valid_rows) {
            reinterpret_cast<uint4*>(routes_full + g_row * 48u)[tid] = val;
            if (tid == 0) {
                const int e0 = static_cast<int>(val.x);
                const int e1 = static_cast<int>(val.y);
                const int e2 = static_cast<int>(val.z);
                const int e3 = static_cast<int>(val.w);
                if (e0 >= 0 && e0 < 384) atomicAdd(counts + e0, 1);
                if (e1 >= 0 && e1 < 384) atomicAdd(counts + e1, 1);
                if (e2 >= 0 && e2 < 384) atomicAdd(counts + e2, 1);
                if (e3 >= 0 && e3 < 384) atomicAdd(counts + e3, 1);
            } else if (tid == 1) {
                const int e4 = static_cast<int>(val.x);
                const int e5 = static_cast<int>(val.y);
                if (e4 >= 0 && e4 < 384) atomicAdd(counts + e4, 1);
                if (e5 >= 0 && e5 < 384) atomicAdd(counts + e5, 1);
            }
        }
    }
    // Discard dead 10 KiB (80 x 128 B) BF16 x_l row from L2 right after route_sp finishes.
    if (discard_x_l && tid < 80) {
        const void* xp = discard_x_l + (size_t)r * kDim + (size_t)tid * 64u;
        asm volatile("discard.global.L2 [%0],128;" :: "l"(xp) : "memory");
    }
}

inline cudaError_t launch_patch_route_fp8_band(uint8_t* dst_5328,
                                               const uint8_t* routes_in,
                                               int local_valid,
                                               int local_pad,
                                               int src_row_off,
                                               int dst_row_off,
                                               uint8_t* full_5328,
                                               uint8_t* routes_full,
                                               int32_t* counts,
                                               int rank,
                                               int total_valid_rows,
                                               __nv_bfloat16* discard_x_l,
                                               cudaStream_t s = 0) {
    if (!dst_5328 || !routes_in || local_pad < 0 || local_valid < 0 || local_valid > local_pad)
        return cudaErrorInvalidValue;
    if (local_pad == 0) return cudaSuccess;
    k_patch_route_fp8_band<<<local_pad, 128, 0, s>>>(
        dst_5328, routes_in, local_valid, local_pad, src_row_off, dst_row_off,
        full_5328, routes_full, counts, rank, total_valid_rows, discard_x_l);
    return cudaGetLastError();
}

// ============================================================================
// 3. Single-Pass mega_mhc + QuantMode == 6:
//    mega_mhc_post_coeffs_fp8_direct_kernel (512 threads, RT=16 rows/CTA)
//    - Eliminates BOTH the 167.8 MB h_new re-read in mhc_compute_coeffs AND
//      the 43.5 MB k_pack_fp8_route roundtrip in a single 0-ULP pass!
//    - Reuses dead s_w SMEM during epilogue -> 0 B extra SMEM, 100% coalesced
//      16-byte uint4 stores straight into 5,328 B fp8_ag rows!
// ============================================================================
constexpr int kMegaRT = 16;
constexpr int kMegaWPitch = 260; // floats; 256 + 4 pad (16-byte aligned)
constexpr int kMegaOPitch = 264; // bf16; 256 + 8 pad (bank-conflict-free)
constexpr int kMegaWBytes   = 2 * 24 * kMegaWPitch * int(sizeof(float));             // 49,920 B
constexpr int kMegaOutBytes = 4 * kMegaRT * kMegaOPitch * int(sizeof(__nv_bfloat16)); // 33,792 B
constexpr int kMegaWsBytes  = kMegaRT * 20 * int(sizeof(float));                      //  1,280 B
constexpr int kMegaMixBytes = 4 * kMegaRT * 24 * int(sizeof(float));                  //  6,144 B
constexpr int kMegaRmsBytes = 4 * kMegaRT * int(sizeof(float));                       //    256 B
constexpr int kMegaSmemBytes = kMegaWBytes + kMegaOutBytes + kMegaWsBytes +
                               kMegaMixBytes + kMegaRmsBytes;                         // 91,392 B

// Epilogue staging reuses dead s_w (49,920 B): 16 warps x (256 B E4M3 + 160 B UE8M0) = 6,656 B.
constexpr int kMegaEpiFp8Bytes = kMegaRT * 256; // 4,096 B
constexpr int kMegaEpiScBytes  = kMegaRT * 160; // 2,560 B

struct alignas(16) MegaMhcSmem {
    union {
        float w[2 * 24 * kMegaWPitch]; // 49,920 B
        struct {
            alignas(16) uint8_t epi_fp8[kMegaRT][256]; // 4,096 B
            alignas(16) uint8_t epi_sc[kMegaRT][160];  // 2,560 B
        } epi;
    };
    __nv_bfloat16 out[4 * kMegaRT * kMegaOPitch]; // 33,792 B
    float ws[kMegaRT * 20];                       //  1,280 B
    float mix[4 * kMegaRT * 24];                  //  6,144 B
    float rms[4 * kMegaRT];                       //    256 B
};
static_assert(sizeof(MegaMhcSmem) == kMegaSmemBytes);
static_assert(sizeof(MegaMhcSmem) == 91392);
static_assert(sizeof(MegaMhcSmem) <= 101376);
static_assert(kMegaEpiFp8Bytes + kMegaEpiScBytes <= kMegaWBytes);

template <bool WritePack5328 = true, bool WriteDenseFp8 = true, bool StreamOutH = true>
__global__ __launch_bounds__(512, 1)
void mega_mhc_post_coeffs_fp8_direct_kernel(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ residual,
        const float* __restrict__ post,
        const float* __restrict__ comb,
        __nv_bfloat16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix,
        const __nv_bfloat16* __restrict__ next_rms_weight,
        __nv_bfloat16* __restrict__ out_next_x,
        __nv_bfloat16* __restrict__ opt_tap_15360,
        int opt_tap_slot,
        const float* __restrict__ next_hc_fn,
        const float* __restrict__ next_hc_scale,
        const float* __restrict__ next_hc_base,
        float* __restrict__ out_next_pre,
        float* __restrict__ out_next_post,
        float* __restrict__ out_next_comb,
        int M,
        const __nv_bfloat16* __restrict__ addend,
        uint8_t* __restrict__ out_pack_5328,
        int pack_dst_row_off,
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale,
        int use_l2ef = 0) {
    constexpr int RT = kMegaRT;
    constexpr int kWPitch = kMegaWPitch;
    constexpr int kOPitch = kMegaOPitch;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    MegaMhcSmem* sm = reinterpret_cast<MegaMhcSmem*>(smem_raw);
    float* s_w = sm->w;
    __nv_bfloat16* s_out = sm->out;
    float* s_ws = sm->ws;
    float* s_mix = sm->mix;
    float* s_rms = sm->rms;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * RT;
    const int m = m0 + warp;
    const unsigned long long kh = l2_keep_hint();

    float pm0 = 0.f, pm1 = 0.f, pm2 = 0.f, pm3 = 0.f;
    float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
    float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
    float c20 = 0.f, c21 = 0.f, c22 = 0.f, c23 = 0.f;
    float c30 = 0.f, c31 = 0.f, c32 = 0.f, c33 = 0.f;
    float np0 = 0.f, np1 = 0.f, np2 = 0.f, np3 = 0.f;
    if (m < M) {
        const float* pm = post + (size_t)m * kMhc;
        const float* cb = comb + (size_t)m * 16;
        pm0 = pm[0]; pm1 = pm[1]; pm2 = pm[2]; pm3 = pm[3];
        c00 = cb[0]; c01 = cb[4]; c02 = cb[8];  c03 = cb[12];
        c10 = cb[1]; c11 = cb[5]; c12 = cb[9];  c13 = cb[13];
        c20 = cb[2]; c21 = cb[6]; c22 = cb[10]; c23 = cb[14];
        c30 = cb[3]; c31 = cb[7]; c32 = cb[11]; c33 = cb[15];
        np0 = next_pre_mix[(size_t)m * kMhc + 0];
        np1 = next_pre_mix[(size_t)m * kMhc + 1];
        np2 = next_pre_mix[(size_t)m * kMhc + 2];
        np3 = next_pre_mix[(size_t)m * kMhc + 3];
    }
    const __nv_bfloat16* xb = x + (size_t)m * kDim;
    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    __nv_bfloat16* tb = (opt_tap_15360 && opt_tap_slot >= 0)
        ? (opt_tap_15360 + (size_t)m * 15360 + (size_t)opt_tap_slot * kDim)
        : nullptr;
    const __nv_bfloat16* ab = addend ? (addend + (size_t)m * kDim) : nullptr;

    // Scalarized accumulators -> 0 B local stack under #pragma unroll 1.
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float sq0 = 0.f, sq1 = 0.f, sq2 = 0.f, sq3 = 0.f;
    const int clocal = lane * 8; // 0, 8, ..., 248 (matches sub*128 + l8*8)
    const int pj = tid >> 4;
    const int prl = tid & 15;
    const int rid = tid - 384;
    const int rms_rl = rid >> 3;
    const int rms_l8 = rid & 7;

    #pragma unroll 1
    for (int p = 0; p < 20; ++p) {
        // Prefetch stream 0 projection weights for this 256-col chunk.
        {
            float* w0base = s_w;
            for (int i = tid; i < 24 * 64; i += 512) {
                const int j = i >> 6;
                const int kf = i & 63;
                const float* src = next_hc_fn + (size_t)j * kStream + p * 256 + kf * 4;
                float* dst = w0base + j * kWPitch + kf * 4;
                const unsigned sdst = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sdst), "l"(src) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        const int col = p * 256 + clocal;
        uint4 r0v = make_uint4(0u, 0u, 0u, 0u), r1v = r0v, r2v = r0v, r3v = r0v;
        uint4 xv = r0v, av = r0v;
        if (m < M) {
            xv = __ldg(reinterpret_cast<const uint4*>(xb + col));
            if (ab) av = __ldg(reinterpret_cast<const uint4*>(ab + col));
            r0v = __ldg(reinterpret_cast<const uint4*>(rb + 0 * kDim + col));
            r1v = __ldg(reinterpret_cast<const uint4*>(rb + 1 * kDim + col));
            r2v = __ldg(reinterpret_cast<const uint4*>(rb + 2 * kDim + col));
            r3v = __ldg(reinterpret_cast<const uint4*>(rb + 3 * kDim + col));
        }
        const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
        const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
        const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
        const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

        uint4 o0v, o1v, o2v, o3v, tapv, yv;
        __nv_bfloat162* o02  = reinterpret_cast<__nv_bfloat162*>(&o0v);
        __nv_bfloat162* o12  = reinterpret_cast<__nv_bfloat162*>(&o1v);
        __nv_bfloat162* o22  = reinterpret_cast<__nv_bfloat162*>(&o2v);
        __nv_bfloat162* o32  = reinterpret_cast<__nv_bfloat162*>(&o3v);
        __nv_bfloat162* tap2 = reinterpret_cast<__nv_bfloat162*>(&tapv);
        __nv_bfloat162* y2   = reinterpret_cast<__nv_bfloat162*>(&yv);
        float pair_sq = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 xf = __bfloat1622float2(x2[q]);
            if (ab) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
            const float2 f0 = __bfloat1622float2(r02[q]);
            const float2 f1 = __bfloat1622float2(r12[q]);
            const float2 f2 = __bfloat1622float2(r22[q]);
            const float2 f3 = __bfloat1622float2(r32[q]);
            const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
                hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
                hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
                hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
                hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));
            o02[q] = b_h0; o12[q] = b_h1; o22[q] = b_h2; o32[q] = b_h3;
            const float2 g0 = __bfloat1622float2(b_h0);
            const float2 g1 = __bfloat1622float2(b_h1);
            const float2 g2 = __bfloat1622float2(b_h2);
            const float2 g3 = __bfloat1622float2(b_h3);
            if (tb) {
                tap2[q] = __floats2bfloat162_rn(0.25f * (g0.x + g1.x + g2.x + g3.x),
                                                0.25f * (g0.y + g1.y + g2.y + g3.y));
            }
            const float vx = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x));
            const float vy = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
            y2[q] = __floats2bfloat162_rn(vx, vy);
            pair_sq += vx * vx + vy * vy;
        }
        if (m < M) {
            if constexpr (StreamOutH) {
                st_cs_u4(ob + 0 * kDim + col, o0v);
                st_cs_u4(ob + 1 * kDim + col, o1v);
                st_cs_u4(ob + 2 * kDim + col, o2v);
                st_cs_u4(ob + 3 * kDim + col, o3v);
            } else {
                *reinterpret_cast<uint4*>(ob + 0 * kDim + col) = o0v;
                *reinterpret_cast<uint4*>(ob + 1 * kDim + col) = o1v;
                *reinterpret_cast<uint4*>(ob + 2 * kDim + col) = o2v;
                *reinterpret_cast<uint4*>(ob + 3 * kDim + col) = o3v;
            }
            // Pin collapsed BF16 y in L2 (48 SMs x 16 rows = 7.86 MiB << 24 MiB L2)
            // so the epilogue reads it back at L2 bandwidth with zero DRAM miss.
            st_keep_u4(out_next_x + (size_t)m * kDim + col, yv, kh);
            if (tb) *reinterpret_cast<uint4*>(tb + col) = tapv;
            *reinterpret_cast<uint4*>(s_out + (size_t)(0 * RT + warp) * kOPitch + clocal) = o0v;
            *reinterpret_cast<uint4*>(s_out + (size_t)(1 * RT + warp) * kOPitch + clocal) = o1v;
            *reinterpret_cast<uint4*>(s_out + (size_t)(2 * RT + warp) * kOPitch + clocal) = o2v;
            *reinterpret_cast<uint4*>(s_out + (size_t)(3 * RT + warp) * kOPitch + clocal) = o3v;
        }
        {
            float v = pair_sq;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) s_ws[warp * 20 + p] = v;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        // In-SMEM 24-row hc_dots + split-4 RMS over s_out (exact bit-order match
        // to mhc_mixes_fused_kernel<16> & mhc_post_and_next_coeffs_kernel).
        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const float* wcur = s_w + (c & 1) * (24 * kWPitch);
            if (c < 3) {
                const int cnext = c + 1;
                float* wnext = s_w + ((cnext & 1) * 24 * kWPitch);
                for (int i = tid; i < 24 * 64; i += 512) {
                    const int j = i >> 6;
                    const int kf = i & 63;
                    const float* src = next_hc_fn + (size_t)j * kStream +
                                       (size_t)cnext * kDim + p * 256 + kf * 4;
                    float* dst = wnext + j * kWPitch + kf * 4;
                    const unsigned sdst = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sdst), "l"(src) : "memory");
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            if (tid < 384) {
                if (m0 + prl < M) {
                    float a_cur = (c == 0) ? acc0 : (c == 1) ? acc1 : (c == 2) ? acc2 : acc3;
                    const uint4* sp = reinterpret_cast<const uint4*>(
                        s_out + (size_t)(c * RT + prl) * kOPitch);
                    const float* wrow = wcur + pj * kWPitch;
                    #pragma unroll 4
                    for (int k8 = 0; k8 < 32; ++k8) {
                        uint4 hv = sp[k8];
                        const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&hv);
                        float4 w0 = *reinterpret_cast<const float4*>(wrow + k8 * 8);
                        float4 w1 = *reinterpret_cast<const float4*>(wrow + k8 * 8 + 4);
                        float a[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const float2 hf = __bfloat1622float2(hh[u]);
                            a_cur = fmaf(hf.x, a[2 * u], a_cur);
                            a_cur = fmaf(hf.y, a[2 * u + 1], a_cur);
                        }
                    }
                    if (c == 0) acc0 = a_cur;
                    else if (c == 1) acc1 = a_cur;
                    else if (c == 2) acc2 = a_cur;
                    else acc3 = a_cur;
                }
            } else if (m0 + rms_rl < M) {
                float s_cur = (c == 0) ? sq0 : (c == 1) ? sq1 : (c == 2) ? sq2 : sq3;
                #pragma unroll
                for (int sub2 = 0; sub2 < 2; ++sub2) {
                    const uint4* sp = reinterpret_cast<const uint4*>(
                        s_out + (size_t)(c * RT + rms_rl) * kOPitch + sub2 * 128);
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint4 hv = sp[u * 8 + rms_l8];
                        const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&hv);
                        float l = 0.f;
                        #pragma unroll
                        for (int uu = 0; uu < 4; ++uu) {
                            const float2 f = __bfloat1622float2(hh[uu]);
                            l += f.x * f.x + f.y * f.y;
                        }
                        s_cur += l;
                    }
                }
                if (c == 0) sq0 = s_cur;
                else if (c == 1) sq1 = s_cur;
                else if (c == 2) sq2 = s_cur;
                else sq3 = s_cur;
            }
            if (c < 3) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
            }
        }
        __syncthreads();
    }

    if (tid < 384) {
        if (m0 + prl < M) {
            s_mix[(0 * RT + prl) * 24 + pj] = acc0;
            s_mix[(1 * RT + prl) * 24 + pj] = acc1;
            s_mix[(2 * RT + prl) * 24 + pj] = acc2;
            s_mix[(3 * RT + prl) * 24 + pj] = acc3;
        }
    } else {
        const float sqs[4] = {sq0, sq1, sq2, sq3};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float r = sqs[c];
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
            if (rms_l8 == 0 && m0 + rms_rl < M) s_rms[c * RT + rms_rl] = r;
        }
    }
    __syncthreads();
    if (m >= M) return;

    // 1) Exact 20-warp RMSNorm scale (identical to mhc_post_and_next_collapse_kernel).
    float scale = 1.f;
    if (next_rms_weight) {
        float t = (lane < 20) ? s_ws[warp * 20 + lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        scale = hc_inv_rms<kDim>(__shfl_sync(0xffffffffu, t, 0));
    }

    // 2) Exact Warp-Sinkhorn (split_k=4, 20 iters, identical to hc_sinkhorn_warp).
    {
        float v = 0.f, r = 0.f;
        if (lane == 0) {
            float sqsum = 0.f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) sqsum = __fadd_rn(sqsum, s_rms[c * RT + warp]);
            r = hc_inv_rms<kStream>(sqsum);
        }
        r = __shfl_sync(0xffffffffu, r, 0);
        if (lane < kMix) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) v = __fadd_rn(v, s_mix[(c * RT + warp) * 24 + lane]);
            v = __fmul_rn(v, r);
        }
        constexpr float eps = 1e-6f;
        const int idx = 8 + (lane & 15);
        const float matrix = __shfl_sync(0xffffffffu, v, idx);
        if (lane < kMhc) {
            const float a = __fmaf_rn(v, next_hc_scale[0], next_hc_base[lane]);
            out_next_pre[(size_t)m * kMhc + lane] = __fadd_rn(hc_sigmoid(a), eps);
        } else if (lane < 2 * kMhc) {
            const float p = __fmaf_rn(v, next_hc_scale[1], next_hc_base[lane]);
            out_next_post[(size_t)m * kMhc + lane - kMhc] = __fmul_rn(2.f, hc_sigmoid(p));
        }
        float c = __fmaf_rn(matrix, next_hc_scale[2], next_hc_base[idx]);
        float hi = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 2));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, 1));
        c = __nv_expf(__fsub_rn(c, hi));
        c = __fadd_rn(__fdiv_rn(c, hc_sum_axis<1>(c)), eps);
        c = __fdiv_rn(c, __fadd_rn(hc_sum_axis<4>(c), eps));
        #pragma unroll 1
        for (int it = 1; it < 20; ++it) {
            c = __fdiv_rn(c, __fadd_rn(hc_sum_axis<1>(c), eps));
            c = __fdiv_rn(c, __fadd_rn(hc_sum_axis<4>(c), eps));
        }
        if (lane < 16) out_next_comb[(size_t)m * 16 + lane] = c;
    }

    // 3) Finish RMSNorm in place on out_next_x (L2-resident) + strict 0-ULP
    //    MXFP8 (e4m3 + ue8m0) direct 5,328 B packed emission via dead s_w SMEM!
    //    Zero FP4 activations; 100% 16-byte coalesced uint4 stores to tx_mr / fp8_local.
    uint8_t* w_fp8 = sm->epi.epi_fp8[warp];
    uint8_t* w_sc  = sm->epi.epi_sc[warp];
    uint8_t* pack_row = (WritePack5328 && out_pack_5328)
        ? (out_pack_5328 + (size_t)(m + pack_dst_row_off) * kFp8PackRow)
        : nullptr;
    __syncwarp();
    #pragma unroll 1
    for (int it = 0; it < 20; ++it) {
        const int i = it * 32 + lane;
        const uint4 yb = ld_keep_u4(out_next_x + (size_t)m * kDim + i * 8, kh);
        uint4 ov = yb;
        if (next_rms_weight) {
            const uint4 wb = __ldg(reinterpret_cast<const uint4*>(next_rms_weight + i * 8));
            const __nv_bfloat162* yh = reinterpret_cast<const __nv_bfloat162*>(&yb);
            const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wb);
            __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 yf = __bfloat1622float2(yh[q]);
                const float2 wf = __bfloat1622float2(wh[q]);
                oh[q] = __floats2bfloat162_rn(yf.x * scale * wf.x, yf.y * scale * wf.y);
            }
            st_keep_u4(out_next_x + (size_t)m * kDim + i * 8, ov, kh);
        }
        if constexpr (WritePack5328 || WriteDenseFp8) {
            float v[8];
            float mag = 0.f;
            const __nv_bfloat162* fh = reinterpret_cast<const __nv_bfloat162*>(&ov);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(fh[q]);
                v[2 * q + 0] = f.x;
                v[2 * q + 1] = f.y;
                mag = fmaxf(mag, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            #pragma unroll
            for (int off = 1; off <= 2; off <<= 1)
                mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, off));
            const uint8_t ue = mhc_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
            const float inv_s = 1.f / mhc_ue8m0_to_float(ue);
            uint16_t qq[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 z = make_float2(fminf(fmaxf(v[2 * j] * inv_s, -448.f), 448.f),
                                             fminf(fmaxf(v[2 * j + 1] * inv_s, -448.f), 448.f));
                qq[j] = __nv_cvt_float2_to_fp8x2(z, __NV_SATFINITE, __NV_E4M3);
            }
            const uint2 qpair = make_uint2(uint32_t(qq[0]) | (uint32_t(qq[1]) << 16),
                                           uint32_t(qq[2]) | (uint32_t(qq[3]) << 16));
            if constexpr (WriteDenseFp8) {
                if (out_fp8 && out_scale) {
                    *reinterpret_cast<uint2*>(out_fp8 + (size_t)m * kDim + i * 8) = qpair;
                    // Pack 4 scales per half-warp into one aligned uint32_t store.
                    const int base = lane & 16;
                    const uint32_t u0 = __shfl_sync(0xffffffffu, (uint32_t)ue, base + 0);
                    const uint32_t u1 = __shfl_sync(0xffffffffu, (uint32_t)ue, base + 4);
                    const uint32_t u2 = __shfl_sync(0xffffffffu, (uint32_t)ue, base + 8);
                    const uint32_t u3 = __shfl_sync(0xffffffffu, (uint32_t)ue, base + 12);
                    if ((lane & 15) == 0) {
                        const uint32_t w4 = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
                        *reinterpret_cast<uint32_t*>(
                            out_scale + (size_t)m * (kDim / 32) + it * 8 + (lane >> 4) * 4) = w4;
                    }
                }
            }
            if constexpr (WritePack5328) {
                if (pack_row) {
                    reinterpret_cast<uint2*>(w_fp8)[lane] = qpair;
                    if ((lane & 3) == 0) w_sc[it * 8 + (lane >> 2)] = ue;
                    __syncwarp();
                    if (lane < 16) {
                        const uint4 v16 = reinterpret_cast<const uint4*>(w_fp8)[lane];
                        st_cs_u4(reinterpret_cast<uint4*>(pack_row + it * 256) + lane, v16);
                    }
                    __syncwarp();
                }
            }
        }
    }
    if constexpr (WritePack5328) {
        if (pack_row) {
            __syncwarp();
            if (lane < 10) {
                const uint4 s16 = reinterpret_cast<const uint4*>(w_sc)[lane];
                st_cs_u4(reinterpret_cast<uint4*>(pack_row + kFp8PackScaleOff) + lane, s16);
            }
        }
    }
}

inline cudaError_t launch_mega_mhc_post_coeffs_fp8_direct(
        const __nv_bfloat16* x,
        const __nv_bfloat16* residual,
        const float* post,
        const float* comb,
        __nv_bfloat16* out_h,
        const float* next_pre_mix,
        const __nv_bfloat16* next_rms_weight,
        __nv_bfloat16* out_next_x,
        __nv_bfloat16* opt_tap_15360,
        int opt_tap_slot,
        const float* next_hc_fn,
        const float* next_hc_scale,
        const float* next_hc_base,
        float* out_next_pre,
        float* out_next_post,
        float* out_next_comb,
        int M,
        cudaStream_t s,
        const __nv_bfloat16* addend = nullptr,
        uint8_t* out_pack_5328 = nullptr,
        int pack_dst_row_off = 0,
        uint8_t* out_fp8 = nullptr,
        uint8_t* out_scale = nullptr) {
    if (M <= 0) return cudaSuccess;
    const int blocks = (M + kMegaRT - 1) / kMegaRT;
    const bool do_pack = (out_pack_5328 != nullptr);
    const bool do_dense = (out_fp8 != nullptr && out_scale != nullptr);
    if (do_pack && do_dense) {
        static bool attr_tt = false;
        if (!attr_tt) {
            cudaError_t e = cudaFuncSetAttribute(
                mega_mhc_post_coeffs_fp8_direct_kernel<true, true, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kMegaSmemBytes);
            if (e != cudaSuccess) return e;
            attr_tt = true;
        }
        mega_mhc_post_coeffs_fp8_direct_kernel<true, true, true><<<blocks, 512, kMegaSmemBytes, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight, out_next_x,
            opt_tap_15360, opt_tap_slot, next_hc_fn, next_hc_scale, next_hc_base,
            out_next_pre, out_next_post, out_next_comb, M, addend,
            out_pack_5328, pack_dst_row_off, out_fp8, out_scale);
    } else if (do_pack) {
        static bool attr_tf = false;
        if (!attr_tf) {
            cudaError_t e = cudaFuncSetAttribute(
                mega_mhc_post_coeffs_fp8_direct_kernel<true, false, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kMegaSmemBytes);
            if (e != cudaSuccess) return e;
            attr_tf = true;
        }
        mega_mhc_post_coeffs_fp8_direct_kernel<true, false, true><<<blocks, 512, kMegaSmemBytes, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight, out_next_x,
            opt_tap_15360, opt_tap_slot, next_hc_fn, next_hc_scale, next_hc_base,
            out_next_pre, out_next_post, out_next_comb, M, addend,
            out_pack_5328, pack_dst_row_off, nullptr, nullptr);
    } else if (do_dense) {
        static bool attr_ft = false;
        if (!attr_ft) {
            cudaError_t e = cudaFuncSetAttribute(
                mega_mhc_post_coeffs_fp8_direct_kernel<false, true, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kMegaSmemBytes);
            if (e != cudaSuccess) return e;
            attr_ft = true;
        }
        mega_mhc_post_coeffs_fp8_direct_kernel<false, true, true><<<blocks, 512, kMegaSmemBytes, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight, out_next_x,
            opt_tap_15360, opt_tap_slot, next_hc_fn, next_hc_scale, next_hc_base,
            out_next_pre, out_next_post, out_next_comb, M, addend,
            nullptr, 0, out_fp8, out_scale);
    } else {
        static bool attr_ff = false;
        if (!attr_ff) {
            cudaError_t e = cudaFuncSetAttribute(
                mega_mhc_post_coeffs_fp8_direct_kernel<false, false, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kMegaSmemBytes);
            if (e != cudaSuccess) return e;
            attr_ff = true;
        }
        mega_mhc_post_coeffs_fp8_direct_kernel<false, false, true><<<blocks, 512, kMegaSmemBytes, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight, out_next_x,
            opt_tap_15360, opt_tap_slot, next_hc_fn, next_hc_scale, next_hc_base,
            out_next_pre, out_next_post, out_next_comb, M, addend,
            nullptr, 0, nullptr, nullptr);
    }
    return cudaGetLastError();
}

// ============================================================================
// 4. RankLane Heaviest-First Tile Sort for W13 (100% Lossless, 0-ULP, 0-Deadlock)
//    - Sorts tiles_in[0..nt) stably by descending tile.count:
//        * All full 128-row tiles come first in their exact ascending-expert
//          order (preserving W13's G=6 same-expert L2 weight reuse!).
//        * All partial tiles (count in 1..127; at most E=384 tiles from
//          k_prefix_tiles) follow in strictly descending count order (stable
//          tie-break by input index), eliminating tail 128-row straggler waves.
//    - IMPORTANT W2 INVARIANCE: Pass tiles_w13_sorted ONLY to W13 (disjoint
//      outputs, zero inter-tile deps). Keep W2 on the original ascending-expert
//      `tiles` list so ordered acquire/release flags can never deadlock!
// ============================================================================
constexpr int kRankLaneMaxPartialFast = 512;

struct SortTilesSmem {
    int scan_full[2][512];
    int scan_part[2][512];
    v2_moe::Tile partial[kRankLaneMaxPartialFast];
    int hist[129];
    int pos[129];
};
static_assert(sizeof(SortTilesSmem) == 15368);
static_assert(sizeof(SortTilesSmem) <= 49152);

__global__ __launch_bounds__(512, 1)
void k_sort_tiles_desc_by_count(const v2_moe::Tile* __restrict__ tiles_in,
                                v2_moe::Tile* __restrict__ tiles_out,
                                const int* __restrict__ nt_dev) {
    const int tid = threadIdx.x;
    const int nt = *nt_dev;
    if (nt <= 0) return;

    __shared__ SortTilesSmem sm;
    if (tid < 129) {
        sm.hist[tid] = 0;
        sm.pos[tid] = 0;
    }
    __syncthreads();

    // Fast path: count partial tiles (<= 384 for E=384 experts from k_prefix_tiles).
    int full_base = 0;
    int part_base = 0;
    bool overflow_partial = false;

    for (int base = 0; base < nt; base += 512) {
        const int idx = base + tid;
        const bool valid = idx < nt;
        v2_moe::Tile tl = valid ? tiles_in[idx] : v2_moe::Tile{0, 0, 0};
        const int is_full = (valid && tl.count >= 128) ? 1 : 0;
        const int is_part = (valid && tl.count > 0 && tl.count < 128) ? 1 : 0;

        sm.scan_full[0][tid] = is_full;
        sm.scan_part[0][tid] = is_part;
        __syncthreads();

        int cur = 0, nxt = 1;
        #pragma unroll
        for (int off = 1; off < 512; off <<= 1) {
            const int af = (tid >= off) ? sm.scan_full[cur][tid - off] : 0;
            const int ap = (tid >= off) ? sm.scan_part[cur][tid - off] : 0;
            __syncthreads();
            sm.scan_full[nxt][tid] = sm.scan_full[cur][tid] + af;
            sm.scan_part[nxt][tid] = sm.scan_part[cur][tid] + ap;
            __syncthreads();
            const int tmp = cur; cur = nxt; nxt = tmp;
        }
        const int excl_f = (tid > 0) ? sm.scan_full[cur][tid - 1] : 0;
        const int excl_p = (tid > 0) ? sm.scan_part[cur][tid - 1] : 0;
        const int chunk_f = sm.scan_full[cur][511];
        const int chunk_p = sm.scan_part[cur][511];

        if (part_base + chunk_p > kRankLaneMaxPartialFast) {
            overflow_partial = true;
        } else {
            if (is_full) tiles_out[full_base + excl_f] = tl;
            if (is_part) sm.partial[part_base + excl_p] = tl;
        }
        full_base += chunk_f;
        part_base += chunk_p;
        __syncthreads();
    }

    if (!overflow_partial) {
        // Stable descending rank sort of <= 512 partial tiles in O(part_base) SMEM reads.
        if (tid < part_base) {
            const v2_moe::Tile mine = sm.partial[tid];
            const int mc = mine.count;
            int rank = 0;
            for (int j = 0; j < part_base; ++j) {
                const int oc = sm.partial[j].count;
                if (oc > mc || (oc == mc && j < tid)) ++rank;
            }
            tiles_out[full_base + rank] = mine;
        }
        return;
    }

    // General fallback for arbitrary synthetic inputs with > 512 partial tiles:
    // exact 129-bucket descending stable counting sort.
    for (int i = tid; i < nt; i += 512) {
        int c = tiles_in[i].count;
        if (c < 0) c = 0;
        if (c > 128) c = 128;
        atomicAdd(&sm.hist[c], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int c = 128; c >= 0; --c) {
            sm.pos[c] = acc;
            acc += sm.hist[c];
        }
        for (int i = 0; i < nt; ++i) {
            const v2_moe::Tile tl = tiles_in[i];
            int c = tl.count;
            if (c < 0) c = 0;
            if (c > 128) c = 128;
            tiles_out[sm.pos[c]++] = tl;
        }
    }
}

inline cudaError_t launch_sort_tiles_desc_by_count(const v2_moe::Tile* tiles_in,
                                                   v2_moe::Tile* tiles_out,
                                                   const int* nt_dev,
                                                   cudaStream_t s = 0) {
    if (!tiles_in || !tiles_out || !nt_dev) return cudaErrorInvalidValue;
    k_sort_tiles_desc_by_count<<<1, 512, 0, s>>>(tiles_in, tiles_out, nt_dev);
    return cudaGetLastError();
}

// Pure host reference matching k_sort_tiles_desc_by_count bit-for-bit.
inline void sort_tiles_desc_by_count_host(const std::vector<v2_moe::Tile>& in,
                                          std::vector<v2_moe::Tile>& out) {
    out = in;
    std::stable_sort(out.begin(), out.end(),
                     [](const v2_moe::Tile& a, const v2_moe::Tile& b) {
                         return a.count > b.count;
                     });
}

} // namespace aldrise_dsv41::w72_mhc
