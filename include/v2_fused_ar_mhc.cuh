#pragma once
// Wave 65-A: Fused AllReduce-Finalize + mHC-Post + Next-Collapse + RMSNorm
// Target: 4x NVIDIA DGX Spark GB10 (sm_121a), H = 5120, kMhc = 4.
//
// Eliminates the global-DRAM round-trip through attn_allred / ffn_allred and
// removes 80 kernel launches (graph nodes) per decode step while keeping:
//   - 0-ULP bit-exact 4-rank canonical BF16 reduction (((r0 + r1) + r2) + r3)
//     via explicit non-FTZ add.rn.f32 (identical to v2_lean_rdma.cuh::sum8_local)
//   - 0-ULP bit-exact mHC post-expand, optional DSpark tap (L37-39), next-collapse,
//     20-warp RMSNorm reduction tree, and optional block-32 MXFP8 pre-quantization
//     (identical to mhc_kernels_impl.cuh::mhc_post_and_next_collapse_kernel)
//   - 0 LOCAL / 0 STACK register spills on sm_121a
//   - 100% CUDA-Graph capturability (zero host synchronization)

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace dsv41_v2::fused_ar_mhc {

constexpr int kH = 5120;
constexpr int kMhc = 4;
constexpr int kStream = kH * kMhc; // 20480
constexpr int kVecCols = kH / 8;   // 640 uint4 (8 BF16) per row

// ---------------------------------------------------------------------------
// Bit-exact device math helpers (independent of --use_fast_math)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float add_rn_noftz(float x, float y) {
    float z;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(z) : "f"(x), "f"(y));
    return z;
}

__device__ __forceinline__ uint4 sum8_values_exact(uint4 a, uint4 b, uint4 c, uint4 d) {
    const uint32_t av[4] = {a.x, a.y, a.z, a.w};
    const uint32_t bv[4] = {b.x, b.y, b.z, b.w};
    const uint32_t cv[4] = {c.x, c.y, c.z, c.w};
    const uint32_t dv[4] = {d.x, d.y, d.z, d.w};
    uint32_t ov[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float p0 = __uint_as_float((av[q] & 0xffffu) << 16);
        const float q0 = __uint_as_float((bv[q] & 0xffffu) << 16);
        const float r0 = __uint_as_float((cv[q] & 0xffffu) << 16);
        const float s0 = __uint_as_float((dv[q] & 0xffffu) << 16);
        const float t0 = add_rn_noftz(add_rn_noftz(add_rn_noftz(p0, q0), r0), s0);

        const float p1 = __uint_as_float(av[q] & 0xffff0000u);
        const float q1 = __uint_as_float(bv[q] & 0xffff0000u);
        const float r1 = __uint_as_float(cv[q] & 0xffff0000u);
        const float s1 = __uint_as_float(dv[q] & 0xffff0000u);
        const float t1 = add_rn_noftz(add_rn_noftz(add_rn_noftz(p1, q1), r1), s1);

        const __nv_bfloat162 pk = __floats2bfloat162_rn(t0, t1);
        ov[q] = *reinterpret_cast<const uint32_t*>(&pk);
    }
    return make_uint4(ov[0], ov[1], ov[2], ov[3]);
}

// Read the 3 remote peer shards from mapped RX bank via __ldcv (bypass L1 for
// NIC-written lines) and combine with CUDA-owned local vector in canonical rank order.
__device__ __forceinline__ uint4 sum8_local_exact(
        const uint4* __restrict__ rx_u4, uint32_t stride_u4, int rank,
        uint32_t vec_idx, uint4 self) {
    const uint4* base = rx_u4 + vec_idx;
    const uint4 a = __ldcv(base + size_t(rank == 0) * stride_u4);
    const uint4 b = __ldcv(base + size_t(1 + (rank <= 1)) * stride_u4);
    const uint4 c = __ldcv(base + size_t(2 + (rank <= 2)) * stride_u4);
    return sum8_values_exact(
        rank == 0 ? self : a,
        rank == 1 ? self : (rank == 0 ? a : b),
        rank == 2 ? self : (rank == 3 ? c : b),
        rank == 3 ? self : c);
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

__device__ __forceinline__ uint8_t ue8m0_ceil(float amax, float inv_max_val) {
    const float s = fmaxf(amax, 1e-30f) * inv_max_val;
    const uint32_t bits = __float_as_uint(s);
    int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (exp_u < 0) exp_u = 0;
    if (exp_u > 254) exp_u = 254;
    return static_cast<uint8_t>(exp_u);
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(e) << 23);
}

__device__ __forceinline__ void store_scales4(uint8_t* dst, uint32_t ue, int tid) {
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

__device__ __forceinline__ void store_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t load_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store_gpu_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t load_gpu_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// ---------------------------------------------------------------------------
// Core per-8-column compute helper:
// Given already-reduced BF16 vector `xv` (8 BF16 elements at row m, col d0),
// computes mHC post-expand -> stores out_h[0..3] (+ optional DSpark tap),
// computes next-collapse BF16 vector `y2[0..3]` (lossless 4-reg packed storage),
// and returns partial sum-of-squares for those 8 elements.
// ---------------------------------------------------------------------------
template<bool DoCollapse, bool HasTap, bool HasAddend>
__device__ __forceinline__ float mhc_post_collapse_8(
        uint4 xv,
        const __nv_bfloat16* __restrict__ rb,
        __nv_bfloat16* __restrict__ ob,
        __nv_bfloat16* __restrict__ tb,
        const __nv_bfloat16* __restrict__ ab,
        int d0,
        float pm0, float pm1, float pm2, float pm3,
        float c00, float c01, float c02, float c03,
        float c10, float c11, float c12, float c13,
        float c20, float c21, float c22, float c23,
        float c30, float c31, float c32, float c33,
        float np0, float np1, float np2, float np3,
        __nv_bfloat162 (&y2_out)[4]) {
    const uint4 r0v = __ldg(reinterpret_cast<const uint4*>(rb + 0 * kH + d0));
    const uint4 r1v = __ldg(reinterpret_cast<const uint4*>(rb + 1 * kH + d0));
    const uint4 r2v = __ldg(reinterpret_cast<const uint4*>(rb + 2 * kH + d0));
    const uint4 r3v = __ldg(reinterpret_cast<const uint4*>(rb + 3 * kH + d0));
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (HasAddend) {
        av = __ldg(reinterpret_cast<const uint4*>(ab + d0));
    }

    const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

    uint4 o0v, o1v, o2v, o3v, tapv;
    __nv_bfloat162* o02  = reinterpret_cast<__nv_bfloat162*>(&o0v);
    __nv_bfloat162* o12  = reinterpret_cast<__nv_bfloat162*>(&o1v);
    __nv_bfloat162* o22  = reinterpret_cast<__nv_bfloat162*>(&o2v);
    __nv_bfloat162* o32  = reinterpret_cast<__nv_bfloat162*>(&o3v);
    __nv_bfloat162* tap2 = reinterpret_cast<__nv_bfloat162*>(&tapv);

    float sum_sq = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float2 xf = __bfloat1622float2(x2[q]);
        if constexpr (HasAddend) {
            const float2 af = __bfloat1622float2(a2[q]);
            xf.x += af.x;
            xf.y += af.y;
        }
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

        if constexpr (HasTap || DoCollapse) {
            const float2 g0 = __bfloat1622float2(b_h0);
            const float2 g1 = __bfloat1622float2(b_h1);
            const float2 g2 = __bfloat1622float2(b_h2);
            const float2 g3 = __bfloat1622float2(b_h3);
            if constexpr (HasTap) {
                tap2[q] = __floats2bfloat162_rn(0.25f * (g0.x + g1.x + g2.x + g3.x),
                                                0.25f * (g0.y + g1.y + g2.y + g3.y));
            }
            if constexpr (DoCollapse) {
                // collapsed_bf16 rounds to BF16 boundary; storing as bf16x2 is
                // 100% lossless (0 ULP) and cuts live register footprint in half!
                const __nv_bfloat162 yb = __floats2bfloat162_rn(
                    hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x),
                    hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
                y2_out[q] = yb;
                const float2 yf = __bfloat1622float2(yb);
                sum_sq += yf.x * yf.x + yf.y * yf.y;
            }
        }
    }

    *reinterpret_cast<uint4*>(ob + 0 * kH + d0) = o0v;
    *reinterpret_cast<uint4*>(ob + 1 * kH + d0) = o1v;
    *reinterpret_cast<uint4*>(ob + 2 * kH + d0) = o2v;
    *reinterpret_cast<uint4*>(ob + 3 * kH + d0) = o3v;
    if constexpr (HasTap) {
        *reinterpret_cast<uint4*>(tb + d0) = tapv;
    }
    return sum_sq;
}

template<int QuantMode>
__device__ __forceinline__ void mhc_rmsnorm_emit_8(
        const __nv_bfloat162 (&y2)[4],
        float scale,
        const __nv_bfloat16* __restrict__ next_rms_weight,
        const uint4* wv_pre_opt,
        __nv_bfloat16* __restrict__ out_next_x,
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale,
        int m, int d0, int tid, int scale_off) {
    uint4 nxv;
    __nv_bfloat162* nxb = reinterpret_cast<__nv_bfloat162*>(&nxv);
    if (next_rms_weight) {
        const uint4 wv = wv_pre_opt
            ? *wv_pre_opt
            : __ldg(reinterpret_cast<const uint4*>(next_rms_weight + d0));
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 yf = __bfloat1622float2(y2[q]);
            const float2 wf = __bfloat1622float2(wb[q]);
            nxb[q] = __floats2bfloat162_rn(yf.x * scale * wf.x, yf.y * scale * wf.y);
        }
    } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 yf = __bfloat1622float2(y2[q]);
            nxb[q] = __floats2bfloat162_rn(yf.x * scale, yf.y * scale);
        }
    }
    *reinterpret_cast<uint4*>(out_next_x + (size_t)m * kH + d0) = nxv;

    if constexpr (QuantMode == 1) {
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
        const uint8_t ue = ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
        const float inv_s = 1.f / ue8m0_to_float(ue);
        store_scales4(out_scale + (size_t)m * (kH / 32) + scale_off, (uint32_t)ue, tid);
        uint16_t qq[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 z = make_float2(fminf(fmaxf(v[2 * j] * inv_s, -448.f), 448.f),
                                         fminf(fmaxf(v[2 * j + 1] * inv_s, -448.f), 448.f));
            qq[j] = __nv_cvt_float2_to_fp8x2(z, __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(out_fp8 + (size_t)m * kH + d0) = make_uint2(
            uint32_t(qq[0]) | (uint32_t(qq[1]) << 16),
            uint32_t(qq[2]) | (uint32_t(qq[3]) << 16));
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused AR-Finalize + mHC-Post + Next-Collapse + RMSNorm (1 CTA/row)
//   - InputMode == 0: 4-rank BF16 sum from local (__ldcg) + rx_bank[4][M*H] (__ldcv)
//   - InputMode == 1: W52 Owner-AG direct pull from ag_bank[M*H] (__ldcv)
//   - NT == 640 (20 warps, 1 iter/thread) OR NT == 320 (10 warps, 2 iters/thread)
//     Both preserve the EXACT 20-warp reduction tree -> 0-ULP bit-exact!
// ---------------------------------------------------------------------------
template<int NT = 640, int InputMode = 0, bool DoCollapse = true, bool HasTap = false,
         int QuantMode = 0, bool HasAddend = false>
__global__ __launch_bounds__(NT)
void fused_ar_mhc_rmsnorm_kernel(
        const __nv_bfloat16* __restrict__ local_in,
        const __nv_bfloat16* __restrict__ rx_bank, // [4][M*H] for Mode 0; [M*H] ag for Mode 1
        int rank,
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
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale) {
    static_assert(NT == 640 || NT == 320, "NT must be 640 or 320");
    constexpr int ITERS = kVecCols / NT; // 1 for 640, 2 for 320
    constexpr int NW = NT / 32;          // 20 for 640, 10 for 320
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];
    float np0 = 0.f, np1 = 0.f, np2 = 0.f, np3 = 0.f;
    if constexpr (DoCollapse) {
        np0 = next_pre_mix[(size_t)m * kMhc + 0];
        np1 = next_pre_mix[(size_t)m * kMhc + 1];
        np2 = next_pre_mix[(size_t)m * kMhc + 2];
        np3 = next_pre_mix[(size_t)m * kMhc + 3];
    }

    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    __nv_bfloat16* tb = nullptr;
    if constexpr (HasTap) {
        tb = opt_tap_15360 + (size_t)m * 15360 + (size_t)opt_tap_slot * kH;
    }
    const __nv_bfloat16* ab = HasAddend ? (addend + (size_t)m * kH) : nullptr;

    const uint4* loc_u4 = reinterpret_cast<const uint4*>(local_in);
    const uint4* rx_u4  = reinterpret_cast<const uint4*>(rx_bank);
    const uint32_t stride_u4 = uint32_t(M) * kVecCols;
    const uint32_t row_vec0  = uint32_t(m) * kVecCols;

    __shared__ float sh[20];
    __nv_bfloat162 y2[ITERS][4];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int col_v = it * NT + tid;
        const int d0 = col_v << 3;
        const uint32_t vec_idx = row_vec0 + uint32_t(col_v);
        uint4 xv;
        if constexpr (InputMode == 0) {
            const uint4 self = __ldcg(loc_u4 + vec_idx);
            xv = sum8_local_exact(rx_u4, stride_u4, rank, vec_idx, self);
        } else {
            xv = __ldcv(rx_u4 + vec_idx);
        }
        const float sq = mhc_post_collapse_8<DoCollapse, HasTap, HasAddend>(
            xv, rb, ob, tb, ab, d0,
            pm0, pm1, pm2, pm3,
            c00, c01, c02, c03, c10, c11, c12, c13,
            c20, c21, c22, c23, c30, c31, c32, c33,
            np0, np1, np2, np3,
            y2[it]);
        if constexpr (DoCollapse) {
            if (next_rms_weight) {
                float v = sq;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) sh[it * NW + warp] = v;
            }
        }
    }

    if constexpr (!DoCollapse) return;

    float scale = 1.f;
    uint4 wv_pre0 = make_uint4(0u, 0u, 0u, 0u);
    if (next_rms_weight) {
        // Overlap first rms_weight load with the single block reduction barrier.
        wv_pre0 = __ldg(reinterpret_cast<const uint4*>(next_rms_weight + (tid << 3)));
        __syncthreads();
        float t = (lane < 20) ? sh[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            t += __shfl_down_sync(0xffffffffu, t, off);
        scale = hc_inv_rms<kH>(__shfl_sync(0xffffffffu, t, 0));
    }

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int col_v = it * NT + tid;
        const int d0 = col_v << 3;
        mhc_rmsnorm_emit_8<QuantMode>(
            y2[it], scale, next_rms_weight,
            (it == 0 && next_rms_weight) ? &wv_pre0 : nullptr,
            out_next_x, out_fp8, out_scale,
            m, d0, tid, (it * NT) >> 2);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Multi-CTA-per-row SplitC=4 variant for ultra-low M (M=1..4)
//   - Grid: M * 4 CTAs, Block: 160 threads (5 warps/CTA -> 4*5 = 20 warps/row)
//   - Parallelizes RX __ldcv + residual loads & out_h stores across 4*M SMs!
//   - Preserves the EXACT 20-warp reduction tree -> 0-ULP bit-exact!
//   - 100% CUDA-Graph safe via 2-phase atomic arrival/depart reset per row.
// ---------------------------------------------------------------------------
struct SplitScratch {
    float*    sq_buf;  // [max_M * 20] floats
    uint32_t* arr_cnt; // [max_M] uint32 zero-initialized once at startup
    uint32_t* dep_cnt; // [max_M] uint32 zero-initialized once at startup
};

template<int SPLIT_C = 4, int InputMode = 0, bool DoCollapse = true, bool HasTap = false,
         int QuantMode = 0, bool HasAddend = false>
__global__ __launch_bounds__(kVecCols / SPLIT_C, 4)
void fused_ar_mhc_rmsnorm_split_kernel(
        const __nv_bfloat16* __restrict__ local_in,
        const __nv_bfloat16* __restrict__ rx_bank,
        int rank,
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
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale,
        SplitScratch scratch) {
    static_assert(SPLIT_C == 4 || SPLIT_C == 5 || SPLIT_C == 10, "SPLIT_C must divide 20 warps");
    constexpr int NT = kVecCols / SPLIT_C; // 160 (SC=4), 128 (SC=5), 64 (SC=10)
    constexpr int NW = NT / 32;            // 5 (SC=4), 4 (SC=5), 2 (SC=10)
    const int m = blockIdx.x / SPLIT_C;
    const int c = blockIdx.x - m * SPLIT_C;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_v = c * NT + tid;
    const int d0 = col_v << 3;

    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];
    float np0 = 0.f, np1 = 0.f, np2 = 0.f, np3 = 0.f;
    if constexpr (DoCollapse) {
        np0 = next_pre_mix[(size_t)m * kMhc + 0];
        np1 = next_pre_mix[(size_t)m * kMhc + 1];
        np2 = next_pre_mix[(size_t)m * kMhc + 2];
        np3 = next_pre_mix[(size_t)m * kMhc + 3];
    }

    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    __nv_bfloat16* tb = nullptr;
    if constexpr (HasTap) {
        tb = opt_tap_15360 + (size_t)m * 15360 + (size_t)opt_tap_slot * kH;
    }
    const __nv_bfloat16* ab = HasAddend ? (addend + (size_t)m * kH) : nullptr;

    const uint4* loc_u4 = reinterpret_cast<const uint4*>(local_in);
    const uint4* rx_u4  = reinterpret_cast<const uint4*>(rx_bank);
    const uint32_t stride_u4 = uint32_t(M) * kVecCols;
    const uint32_t vec_idx = uint32_t(m) * kVecCols + uint32_t(col_v);

    uint4 xv;
    if constexpr (InputMode == 0) {
        const uint4 self = __ldcg(loc_u4 + vec_idx);
        xv = sum8_local_exact(rx_u4, stride_u4, rank, vec_idx, self);
    } else {
        xv = __ldcv(rx_u4 + vec_idx);
    }

    __nv_bfloat162 y2[4];
    const float sq = mhc_post_collapse_8<DoCollapse, HasTap, HasAddend>(
        xv, rb, ob, tb, ab, d0,
        pm0, pm1, pm2, pm3,
        c00, c01, c02, c03, c10, c11, c12, c13,
        c20, c21, c22, c23, c30, c31, c32, c33,
        np0, np1, np2, np3,
        y2);

    if constexpr (!DoCollapse) return;

    float scale = 1.f;
    uint4 wv_pre = make_uint4(0u, 0u, 0u, 0u);
    if (next_rms_weight) {
        wv_pre = __ldg(reinterpret_cast<const uint4*>(next_rms_weight + d0));
        float v = sq;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) {
            scratch.sq_buf[m * 20 + c * NW + warp] = v;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(&scratch.arr_cnt[m], 1u);
            while (load_gpu_u32(&scratch.arr_cnt[m]) < uint32_t(SPLIT_C)) {}
        }
        __syncthreads();
        float t = 0.f;
        if (lane < 20) {
            // Bypass L1 so all 4 CTAs observe fresh L2 partials from peers.
            asm volatile("ld.global.cg.f32 %0, [%1];"
                         : "=f"(t) : "l"(scratch.sq_buf + m * 20 + lane));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            t += __shfl_down_sync(0xffffffffu, t, off);
        scale = hc_inv_rms<kH>(__shfl_sync(0xffffffffu, t, 0));
        __syncthreads();
        if (tid == 0) {
            if (atomicAdd(&scratch.dep_cnt[m], 1u) == uint32_t(SPLIT_C - 1)) {
                store_gpu_u32(&scratch.dep_cnt[m], 0u);
                store_gpu_u32(&scratch.arr_cnt[m], 0u);
            }
        }
    }

    mhc_rmsnorm_emit_8<QuantMode>(
        y2, scale, next_rms_weight,
        next_rms_weight ? &wv_pre : nullptr,
        out_next_x, out_fp8, out_scale,
        m, d0, tid, (c * NT) >> 2);
}

// ---------------------------------------------------------------------------
// Kernel 3: Ring-Integrated Fused Wait + AR-Finalize + mHC + RMSNorm
// Drop-in replacement for (small_decode_wait_sum + mhc_post_and_next_collapse)
// OR (post-kick wait + mhc_post_and_next_collapse) inside v2_lean_rdma.cuh.
//
// ControlLayout matches dsv41_v2::detail::Control fields at exact offsets:
//   - seq_ptr:             &ctrl->seq
//   - completion_ptr:      &ctrl->decode_received (B1!PipeFence) or &ctrl->done
//   - final_done_ptr:      &ctrl->done (if WaitSendFence)
//   - error_ptr:           &ctrl->error
//   - tx_base, bank_bytes: View::rx(seq) = tx_base + bank_bytes * (1 + (seq & 1))
//   - dflag:               2x uint32 device flags (dflag[0] status, dflag[1] expected seq)
// ---------------------------------------------------------------------------
struct RingWaitDesc {
    uint32_t* ctrl_seq;
    uint32_t* ctrl_completion;
    uint32_t* ctrl_done;
    uint32_t* ctrl_error;
    uint8_t*  tx_base;
    uint32_t  bank_bytes;
    uint32_t* dflag;
    int       rank;
    uint32_t* ctrl_band_done = nullptr;
    uint8_t*  tx_s0 = nullptr;
    uint8_t*  tx_s1 = nullptr;
};

template<int NT = 640, bool DoCollapse = true, bool HasTap = false,
         int QuantMode = 0, bool WaitSendFence = false, bool OwnerAg = false,
         bool Banded = false>
__global__ __launch_bounds__(NT, NT == 320 ? 2 : 1)
void fused_ring_wait_ar_mhc_rmsnorm_kernel(
        RingWaitDesc desc,
        const __nv_bfloat16* __restrict__ local_in,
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
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale) {
    static_assert(NT == 640 || NT == 320);
    static_assert(!Banded || (NT == 640 && !OwnerAg && !WaitSendFence),
                  "Banded 1-CTA/row RedAsync requires NT==640, !OwnerAg, !WaitSendFence");
    constexpr int ITERS = kVecCols / NT;
    constexpr int NW = NT / 32;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    __shared__ uint32_t sh_seq;
    __shared__ int sh_ok;
    if constexpr (Banded) {
        if (tid == 0) {
            sh_seq = load_gpu_u32(desc.dflag + 1);
            sh_ok = 1;
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            if (m == 0) {
                const uint32_t seq = desc.dflag
                    ? load_gpu_u32(desc.dflag + 1)
                    : load_sys_u32(desc.ctrl_seq);
                bool ok = true;
                if constexpr (OwnerAg) {
                    if (desc.dflag && load_gpu_u32(desc.dflag) != 1u) ok = false;
                }
                if (ok) {
                    unsigned long long t0, now;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
                    for (uint32_t i = 1; load_sys_u32(desc.ctrl_completion) != seq; ++i) {
                        if (!(i & 1023u)) {
                            if (load_sys_u32(desc.ctrl_error)) { ok = false; break; }
                            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                            if (now - t0 > 30000000000ull) {
                                store_sys_u32(desc.ctrl_error, 2u);
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if (M > 1 && desc.dflag) {
                    if constexpr (OwnerAg) store_gpu_u32(desc.dflag, ok ? 2u : 3u);
                    else                   store_gpu_u32(desc.dflag, ok ? 1u : 2u);
                }
                sh_seq = seq;
                sh_ok = ok ? 1 : 0;
            } else {
                const uint32_t want = load_gpu_u32(desc.dflag + 1);
                uint32_t got = 0u;
                if constexpr (OwnerAg) {
                    while ((got = load_gpu_u32(desc.dflag)) < 2u) {}
                    sh_ok = (got == 2u) ? 1 : 0;
                } else {
                    while ((got = load_gpu_u32(desc.dflag)) == 0u) {}
                    sh_ok = (got == 1u) ? 1 : 0;
                }
                sh_seq = want;
            }
        }
        __syncthreads();
        if (!sh_ok) return;
    }

    const uint32_t seq = sh_seq;
    const uint4* rx_u4 = reinterpret_cast<const uint4*>(
        desc.tx_base + size_t(desc.bank_bytes) * (1u + (seq & 1u)));
    const uint4* ag_u4 = rx_u4 + size_t(M) * kVecCols;
    const uint4* loc_u4 = (Banded || !local_in)
        ? reinterpret_cast<const uint4*>((seq & 1u) ? desc.tx_s1 : desc.tx_s0)
        : reinterpret_cast<const uint4*>(local_in);
    const uint32_t stride_u4 = uint32_t(M) * kVecCols;
    const uint32_t row_vec0 = uint32_t(m) * kVecCols;

    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];
    float np0 = 0.f, np1 = 0.f, np2 = 0.f, np3 = 0.f;
    if constexpr (DoCollapse) {
        np0 = next_pre_mix[(size_t)m * kMhc + 0];
        np1 = next_pre_mix[(size_t)m * kMhc + 1];
        np2 = next_pre_mix[(size_t)m * kMhc + 2];
        np3 = next_pre_mix[(size_t)m * kMhc + 3];
    }

    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    __nv_bfloat16* tb = HasTap ? (opt_tap_15360 + (size_t)m * 15360 + (size_t)opt_tap_slot * kH) : nullptr;

    __shared__ float sh[20];
    __nv_bfloat162 y2[ITERS][4];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int ok_band = 1;
    if constexpr (Banded) {
        // 20 warps = 4 bands x 5 warps/band (160 uint4 = 1280 BF16 cols/band).
        // Each band waits independently so Bands 0..2 complete 4-rank BF16 sum +
        // mHC-Post + out_h write while Band 3 finishes its ~25 us RoCE flight.
        // First resident CTA's w_in_b==0 warp per band claims dflag[2+b] (0->3)
        // via atomicCAS to poll ctrl_band_done[b] over C2C (100% deadlock-free
        // for any M=1..64 and any SM count / block scheduling order!).
        const int b = warp / 5;
        const int w_in_b = warp - b * 5;
        int ok_l = 1;
        if (lane == 0) {
            uint32_t got = load_gpu_u32(desc.dflag + 2 + b);
            if (got == 1u || got == 2u) {
                ok_l = (got == 1u) ? 1 : 0;
            } else if (w_in_b == 0 && got == 0u &&
                       atomicCAS(desc.dflag + 2 + b, 0u, 3u) == 0u) {
                bool ok = true;
                unsigned long long t0, now;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
                for (uint32_t i = 1; int32_t(load_sys_u32(desc.ctrl_band_done + b) - seq) < 0; ++i) {
                    if (!(i & 1023u)) {
                        if (load_sys_u32(desc.ctrl_error)) { ok = false; break; }
                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                        if (now - t0 > 30000000000ull) {
                            store_sys_u32(desc.ctrl_error, 2u);
                            ok = false;
                            break;
                        }
                    }
                }
                store_gpu_u32(desc.dflag + 2 + b, ok ? 1u : 2u);
                ok_l = ok ? 1 : 0;
            } else {
                while ((got = load_gpu_u32(desc.dflag + 2 + b)) == 0u || got == 3u) {}
                ok_l = (got == 1u) ? 1 : 0;
            }
        }
        ok_band = __shfl_sync(0xffffffffu, ok_l, 0);
        if (!ok_band && lane == 0) {
            sh_ok = 0;
            if constexpr (DoCollapse) sh[warp] = 0.f;
        }
    }

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        if constexpr (Banded) {
            if (!ok_band) continue;
        }
        const int col_v = it * NT + tid;
        const int d0 = col_v << 3;
        const uint32_t vec_idx = Banded
            ? (uint32_t(col_v / 160) * uint32_t(M) * 160u + uint32_t(m) * 160u + uint32_t(col_v % 160))
            : (row_vec0 + uint32_t(col_v));
        uint4 xv;
        if constexpr (OwnerAg) {
            xv = __ldcv(ag_u4 + vec_idx);
        } else {
            const uint4 self = __ldcg(loc_u4 + vec_idx);
            xv = sum8_local_exact(rx_u4, stride_u4, desc.rank, vec_idx, self);
        }
        const float sq = mhc_post_collapse_8<DoCollapse, HasTap, false>(
            xv, rb, ob, tb, nullptr, d0,
            pm0, pm1, pm2, pm3,
            c00, c01, c02, c03, c10, c11, c12, c13,
            c20, c21, c22, c23, c30, c31, c32, c33,
            np0, np1, np2, np3,
            y2[it]);
        if constexpr (DoCollapse) {
            if (next_rms_weight) {
                float v = sq;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) sh[it * NW + warp] = v;
            }
        }
    }

    if constexpr (DoCollapse) {
        float scale = 1.f;
        uint4 wv_pre0 = make_uint4(0u, 0u, 0u, 0u);
        if (next_rms_weight) {
            wv_pre0 = __ldg(reinterpret_cast<const uint4*>(next_rms_weight + (tid << 3)));
            __syncthreads();
            if constexpr (Banded) {
                if (!sh_ok) return;
            }
            float t = (lane < 20) ? sh[lane] : 0.f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                t += __shfl_down_sync(0xffffffffu, t, off);
            scale = hc_inv_rms<kH>(__shfl_sync(0xffffffffu, t, 0));
        } else if constexpr (Banded) {
            if (!ok_band) return;
        }
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int col_v = it * NT + tid;
            const int d0 = col_v << 3;
            mhc_rmsnorm_emit_8<QuantMode>(
                y2[it], scale, next_rms_weight,
                (it == 0 && next_rms_weight) ? &wv_pre0 : nullptr,
                out_next_x, out_fp8, out_scale,
                m, d0, tid, (it * NT) >> 2);
        }
    }

    if constexpr (WaitSendFence) {
        if (m == 0 && tid == 0) {
            const uint32_t wait_seq = sh_seq;
            while (load_sys_u32(desc.ctrl_done) != wait_seq) {
                if (load_sys_u32(desc.ctrl_error)) break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host launch dispatchers
// ---------------------------------------------------------------------------
template<int NT = 640, int InputMode = 0>
inline cudaError_t launch_fused_ar_mhc_rmsnorm(
        const __nv_bfloat16* local_in,
        const __nv_bfloat16* rx_bank,
        int rank,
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
        const __nv_bfloat16* addend = nullptr,
        uint8_t* out_fp8 = nullptr,
        uint8_t* out_scale = nullptr) {
    if (M <= 0) return cudaSuccess;
    const bool do_collapse = (out_next_x != nullptr && next_pre_mix != nullptr);
    const bool has_tap = (opt_tap_15360 != nullptr && opt_tap_slot >= 0);
    const bool has_fp8 = (out_fp8 != nullptr && out_scale != nullptr);
    const bool has_add = (addend != nullptr);

    #define DISPATCH_FUSED(DC, HT, QM, HA) \
        fused_ar_mhc_rmsnorm_kernel<NT, InputMode, DC, HT, QM, HA><<<M, NT, 0, s>>>( \
            local_in, rx_bank, rank, residual, post, comb, out_h, \
            next_pre_mix, next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot, \
            M, addend, out_fp8, out_scale)

    if (!do_collapse) {
        if (has_add) DISPATCH_FUSED(false, false, 0, true);
        else         DISPATCH_FUSED(false, false, 0, false);
    } else if (has_add) {
        if (has_tap) {
            if (has_fp8) DISPATCH_FUSED(true, true, 1, true);
            else         DISPATCH_FUSED(true, true, 0, true);
        } else {
            if (has_fp8) DISPATCH_FUSED(true, false, 1, true);
            else         DISPATCH_FUSED(true, false, 0, true);
        }
    } else {
        if (has_tap) {
            if (has_fp8) DISPATCH_FUSED(true, true, 1, false);
            else         DISPATCH_FUSED(true, true, 0, false);
        } else {
            if (has_fp8) DISPATCH_FUSED(true, false, 1, false);
            else         DISPATCH_FUSED(true, false, 0, false);
        }
    }
    #undef DISPATCH_FUSED
    return cudaGetLastError();
}

template<int SPLIT_C = 4, int InputMode = 0>
inline cudaError_t launch_fused_ar_mhc_rmsnorm_split(
        const __nv_bfloat16* local_in,
        const __nv_bfloat16* rx_bank,
        int rank,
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
        SplitScratch scratch,
        const __nv_bfloat16* addend = nullptr,
        uint8_t* out_fp8 = nullptr,
        uint8_t* out_scale = nullptr) {
    if (M <= 0) return cudaSuccess;
    constexpr int NT = kVecCols / SPLIT_C;
    const bool has_tap = (opt_tap_15360 != nullptr && opt_tap_slot >= 0);
    const bool has_fp8 = (out_fp8 != nullptr && out_scale != nullptr);
    if (has_tap) {
        if (has_fp8)
            fused_ar_mhc_rmsnorm_split_kernel<SPLIT_C, InputMode, true, true, 1, false><<<M * SPLIT_C, NT, 0, s>>>(
                local_in, rx_bank, rank, residual, post, comb, out_h,
                next_pre_mix, next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot,
                M, addend, out_fp8, out_scale, scratch);
        else
            fused_ar_mhc_rmsnorm_split_kernel<SPLIT_C, InputMode, true, true, 0, false><<<M * SPLIT_C, NT, 0, s>>>(
                local_in, rx_bank, rank, residual, post, comb, out_h,
                next_pre_mix, next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot,
                M, addend, out_fp8, out_scale, scratch);
    } else {
        if (has_fp8)
            fused_ar_mhc_rmsnorm_split_kernel<SPLIT_C, InputMode, true, false, 1, false><<<M * SPLIT_C, NT, 0, s>>>(
                local_in, rx_bank, rank, residual, post, comb, out_h,
                next_pre_mix, next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot,
                M, addend, out_fp8, out_scale, scratch);
        else
            fused_ar_mhc_rmsnorm_split_kernel<SPLIT_C, InputMode, true, false, 0, false><<<M * SPLIT_C, NT, 0, s>>>(
                local_in, rx_bank, rank, residual, post, comb, out_h,
                next_pre_mix, next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot,
                M, addend, out_fp8, out_scale, scratch);
    }
    return cudaGetLastError();
}

// Recommended adaptive dispatcher (100% 0-ULP bit-exact across all M=1..64)
template<int InputMode = 0>
inline cudaError_t launch_fused_ar_mhc_rmsnorm_auto(
        const __nv_bfloat16* local_in,
        const __nv_bfloat16* rx_bank,
        int rank,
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
        const SplitScratch* scratch = nullptr,
        const __nv_bfloat16* addend = nullptr,
        uint8_t* out_fp8 = nullptr,
        uint8_t* out_scale = nullptr) {
    if (M <= 0) return cudaSuccess;
    const bool do_collapse = (out_next_x != nullptr && next_pre_mix != nullptr);
    if (do_collapse && !addend && scratch && scratch->sq_buf && M <= 9) {
        if (M <= 8)
            return launch_fused_ar_mhc_rmsnorm_split<5, InputMode>(
                local_in, rx_bank, rank, residual, post, comb, out_h,
                next_pre_mix, next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot,
                M, s, *scratch, addend, out_fp8, out_scale);
        return launch_fused_ar_mhc_rmsnorm_split<4, InputMode>(
            local_in, rx_bank, rank, residual, post, comb, out_h,
            next_pre_mix, next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot,
            M, s, *scratch, addend, out_fp8, out_scale);
    }
    if (M > 32)
        return launch_fused_ar_mhc_rmsnorm<320, InputMode>(
            local_in, rx_bank, rank, residual, post, comb, out_h,
            next_pre_mix, next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot,
            M, s, addend, out_fp8, out_scale);
    return launch_fused_ar_mhc_rmsnorm<640, InputMode>(
        local_in, rx_bank, rank, residual, post, comb, out_h,
        next_pre_mix, next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot,
        M, s, addend, out_fp8, out_scale);
}

} // namespace dsv41_v2::fused_ar_mhc
