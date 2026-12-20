#pragma once
// W10-A Deliverable 1: DSpark-only MXFP4 (E2M1 + UE8M0 block-32) drafter.
// Target verifier layers 0..39 and lm_head_tp stay 100% untouched FP8/BF16.
// Only MTP layers 40..42 and the drafter-only Markov head convert to MXFP4
// when the loader environment variable DSV41_DRAFT_FP4=1 is set.
//
// This header is self-contained for CUDA translation units (dspark_drafter.cu,
// kernels_mxfp4_moe.cu, tests).  Host-only code compiled without __CUDACC__
// still sees Mxfp4Block32Mat and the public launcher declarations.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <cmath>

namespace aldrise_dsv41 {
#ifndef ALDRISE_MXFP4_BLOCK32_MAT_DEFINED
#define ALDRISE_MXFP4_BLOCK32_MAT_DEFINED
struct Mxfp4Block32Mat {
    const uint8_t* weight = nullptr; // [rows, cols/2] packed E2M1 (lo nibble = even K)
    const uint8_t* scale  = nullptr; // [rows, cols/32] UE8M0 per-row block-32
    int rows = 0;
    int cols = 0;
    bool valid() const { return weight && scale && rows > 0 && cols > 0 && (cols % 32) == 0; }
};
#endif
namespace mxfp4_draft {
using Mxfp4Block32Mat = ::aldrise_dsv41::Mxfp4Block32Mat;

#if defined(__CUDACC__)

__device__ __forceinline__ float mx_ue8m0_to_float(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(e) << 23);
}

// Branchless hot-loop UE8M0 decode (converter clamps exponents to 0..254).
__device__ __forceinline__ float mx_ue8m0_to_float_hot(uint8_t e) {
    uint32_t b = uint32_t(e) << 23;
    if (e == 0u) b = 0x00400000u;
    return __uint_as_float(b);
}

__device__ __forceinline__ uint8_t mx_ue8m0_ceil(float amax, float inv_max) {
    float s = fmaxf(amax, 1e-30f) * inv_max;
    uint32_t bits = __float_as_uint(s);
    int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (exp_u < 0) exp_u = 0;
    if (exp_u > 254) exp_u = 254;
    return static_cast<uint8_t>(exp_u);
}

__device__ __forceinline__ uint8_t mx_e2m1_code(float v) {
    float av = fabsf(v);
    int m = av < 0.25f ? 0 : av < 0.75f ? 1 : av < 1.25f ? 2 : av < 1.75f ? 3
          : av < 2.5f ? 4 : av < 3.5f ? 5 : av < 5.0f ? 6 : 7;
    int sign = (__float_as_uint(v) >> 31) ? 8 : 0;
    return static_cast<uint8_t>(sign | m);
}

__device__ __forceinline__ float mx_e2m1_to_float(uint8_t c) {
    const float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float v = lut[c & 7];
    return (c & 8) ? -v : v;
}

// Hardware E2M1x2 -> FP16x2 conversion (sm_120a/sm_121a cvt.rn.f16x2.e2m1x2).
// Decodes one uint32 (8 nibbles, low nibble = element 0) into 8 FP32 weights.
__device__ __forceinline__ void mx_decode8_f32(uint32_t word, float* out8) {
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t byte = static_cast<uint8_t>((word >> (8 * b)) & 0xffu);
        const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(
            static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1);
        const __half2 h = *reinterpret_cast<const __half2*>(&hr);
        const float2 f = __half22float2(h);
        out8[2 * b] = f.x;
        out8[2 * b + 1] = f.y;
    }
}

__device__ __forceinline__ float mx_e2m1_err(float val, float ns, uint8_t* code_out) {
    const uint8_t c = mx_e2m1_code(val / ns);
    const float dq = mx_e2m1_to_float(c) * ns;
    *code_out = c;
    return (val - dq) * (val - dq);
}

// Load-time converter: FP8 E4M3 [N,K] + UE8M0 block-32x32 scales
// -> E2M1 nibbles [N,K/2] + UE8M0 block-32 per-row scales [N,K/32].
// One warp per (row, K32 block); chooses exp(ceil(log2(amax/6))) vs exp-1 by block MSE.
static __global__ void k_fp8_to_mxfp4(const uint8_t* __restrict__ fp8,
                               const uint8_t* __restrict__ sc,
                               uint8_t* __restrict__ packed,
                               uint8_t* __restrict__ mxs,
                               int N, int K) {
    const int kb = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (row >= N || kb >= (K / 32)) return;
    const int k = kb * 32 + lane;
    const int sc_cols = K / 32;
    const uint8_t orig_e = sc[(size_t)(row / 32) * sc_cols + kb];
    const float orig_s = mx_ue8m0_to_float(orig_e);
    const __half h = __nv_cvt_fp8_to_halfraw(fp8[(size_t)row * K + k], __NV_E4M3);
    const float val = __half2float(h) * orig_s;
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const uint8_t e_hi = mx_ue8m0_ceil(amax, 1.f / 6.f);
    const uint8_t e_lo = e_hi > 0 ? static_cast<uint8_t>(e_hi - 1) : 0;
    const float s_hi = mx_ue8m0_to_float(e_hi), s_lo = mx_ue8m0_to_float(e_lo);
    uint8_t c_hi, c_lo;
    float err_hi = mx_e2m1_err(val, s_hi, &c_hi);
    float err_lo = mx_e2m1_err(val, s_lo, &c_lo);
    #pragma unroll
    for (int off = 16; off; off >>= 1) {
        err_hi += __shfl_xor_sync(0xffffffffu, err_hi, off);
        err_lo += __shfl_xor_sync(0xffffffffu, err_lo, off);
    }
    const bool use_lo = e_hi > 0 && err_lo < err_hi;
    const uint8_t new_e = use_lo ? e_lo : e_hi;
    const uint8_t code = use_lo ? c_lo : c_hi;
    const uint8_t code_hi = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, code, 1));
    if ((lane & 1) == 0) {
        const int j = lane >> 1;
        packed[(size_t)row * (K / 2) + kb * 16 + j] =
            static_cast<uint8_t>(code | (code_hi << 4));
    }
    if (lane == 0) mxs[(size_t)row * (K / 32) + kb] = new_e;
}

// Load-time converter for the BF16 drafter-only Markov head (same optimizer).
static __global__ void k_bf16_to_mxfp4(const __nv_bfloat16* __restrict__ src,
                                uint8_t* __restrict__ packed,
                                uint8_t* __restrict__ mxs,
                                int N, int K) {
    const int kb = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (row >= N || kb >= (K / 32)) return;
    const int k = kb * 32 + lane;
    const float val = __bfloat162float(src[(size_t)row * K + k]);
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const uint8_t e_hi = mx_ue8m0_ceil(amax, 1.f / 6.f);
    const uint8_t e_lo = e_hi > 0 ? static_cast<uint8_t>(e_hi - 1) : 0;
    const float s_hi = mx_ue8m0_to_float(e_hi), s_lo = mx_ue8m0_to_float(e_lo);
    uint8_t c_hi, c_lo;
    float err_hi = mx_e2m1_err(val, s_hi, &c_hi);
    float err_lo = mx_e2m1_err(val, s_lo, &c_lo);
    #pragma unroll
    for (int off = 16; off; off >>= 1) {
        err_hi += __shfl_xor_sync(0xffffffffu, err_hi, off);
        err_lo += __shfl_xor_sync(0xffffffffu, err_lo, off);
    }
    const bool use_lo = e_hi > 0 && err_lo < err_hi;
    const uint8_t new_e = use_lo ? e_lo : e_hi;
    const uint8_t code = use_lo ? c_lo : c_hi;
    const uint8_t code_hi = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, code, 1));
    if ((lane & 1) == 0) {
        const int j = lane >> 1;
        packed[(size_t)row * (K / 2) + kb * 16 + j] =
            static_cast<uint8_t>(code | (code_hi << 4));
    }
    if (lane == 0) mxs[(size_t)row * (K / 32) + kb] = new_e;
}

inline cudaError_t launch_fp8_to_mxfp4(const uint8_t* fp8, const uint8_t* sc,
                                       uint8_t* packed, uint8_t* mxs,
                                       int N, int K, cudaStream_t s) {
    if (!fp8 || !sc || !packed || !mxs || N <= 0 || K <= 0 || (K % 32) != 0)
        return cudaErrorInvalidValue;
    k_fp8_to_mxfp4<<<dim3(K / 32, N), 32, 0, s>>>(fp8, sc, packed, mxs, N, K);
    return cudaGetLastError();
}

inline cudaError_t launch_bf16_to_mxfp4(const __nv_bfloat16* src,
                                        uint8_t* packed, uint8_t* mxs,
                                        int N, int K, cudaStream_t s) {
    if (!src || !packed || !mxs || N <= 0 || K <= 0 || (K % 32) != 0)
        return cudaErrorInvalidValue;
    k_bf16_to_mxfp4<<<dim3(K / 32, N), 32, 0, s>>>(src, packed, mxs, N, K);
    return cudaGetLastError();
}

// High-bandwidth decode GEMV, M = 1..14 (supports up to 16).
// One CTA = 16 warps = 16 output rows; x is staged in 32-block (1024-col)
// chunks in padded shared (34 bf16/block, conflict-free for 32 lanes).
// Weight stream: 16 B E2M1 nibbles + 1 B UE8M0 scale per 32 elements.
// INPUT_MODE 0: x is BF16 [M, x_pitch] (optionally grouped per-CTA column offset).
// INPUT_MODE 1: x is FP32 shared-expert gate_up [M, 2*K]; SwiGLU + BF16 round on load.
template <typename OutT, int INPUT_MODE, bool GROUPED>
static __global__ void k_mxfp4_gemv(const __nv_bfloat16* __restrict__ x,
                             const float* __restrict__ gate_up,
                             const uint8_t* __restrict__ w,
                             const uint8_t* __restrict__ sc,
                             OutT* __restrict__ out,
                             int M, int N, int K, int groups, int group_rows) {
    constexpr int WARPS = 16;
    constexpr int CB_MAX = 32; // K32 blocks per chunk = 1024 cols
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int e = blockIdx.x * WARPS + warp;
    const int nb = K >> 5;
    int g = 0;
    if constexpr (GROUPED) {
        g = (blockIdx.x * WARPS) / group_rows;
        if (g >= groups) return;
    }
    const size_t x_pitch = (size_t)K * (GROUPED ? groups : 1);
    const size_t x_col = (size_t)(GROUPED ? g * K : 0);
    // FP16 staging + packed half2 FMA (sm_120a cvt.rn.f16x2.e2m1x2).
    // Each K32 block dot is accumulated in half2, then scaled and summed into
    // FP32 across blocks: ~2x fewer ALU instructions and identical byte traffic.
    extern __shared__ __align__(16) __half sxh[];
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.f;

    for (int c0 = 0; c0 < nb; c0 += CB_MAX) {
        const int cb = (nb - c0 < CB_MAX) ? (nb - c0) : CB_MAX;
        const int total_u4 = M * cb * 4;
        for (int i = tid; i < total_u4; i += blockDim.x) {
            const int m = i / (cb * 4);
            const int rem = i - m * (cb * 4);
            const int b = rem >> 2;
            const int q = rem & 3;
            const int k = (c0 + b) * 32 + q * 8;
            alignas(16) uint32_t hv2[4];
            if constexpr (INPUT_MODE == 0) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                    x + (size_t)m * x_pitch + x_col + k));
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(b2[j]);
                    const __half2 h = __floats2half2_rn(f.x, f.y);
                    hv2[j] = *reinterpret_cast<const uint32_t*>(&h);
                }
            } else {
                const float* gp = gate_up + (size_t)m * (2 * K) + k;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float yy[2];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int col = 2 * j + u;
                        const float gv = __bfloat162float(__float2bfloat16_rn(gp[col]));
                        const float uv = __bfloat162float(__float2bfloat16_rn(gp[K + col]));
                        const float gg = fminf(gv, 10.0f);
                        const float uu = fminf(fmaxf(uv, -10.0f), 10.0f);
                        const float y = (gg / (1.0f + expf(-gg))) * uu;
                        yy[u] = __bfloat162float(__float2bfloat16_rn(y));
                    }
                    const __half2 h = __floats2half2_rn(yy[0], yy[1]);
                    hv2[j] = *reinterpret_cast<const uint32_t*>(&h);
                }
            }
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                sxh + ((size_t)m * cb + b) * 34 + q * 8);
            #pragma unroll
            for (int z = 0; z < 4; ++z) dst[z] = hv2[z];
        }
        __syncthreads();
        if (e < N) {
            for (int bl = lane; bl < cb; bl += 32) {
                const int bglob = c0 + bl;
                if (bglob >= nb) break;
                const float s = mx_ue8m0_to_float_hot(__ldg(sc + (size_t)e * nb + bglob));
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
                    w + (size_t)e * (K / 2) + bglob * 16));
                const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                __half2 wf2[16];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t by = static_cast<uint8_t>((ww[q] >> (8 * b)) & 0xffu);
                        const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(
                            static_cast<__nv_fp4x2_storage_t>(by), __NV_E2M1);
                        wf2[q * 4 + b] = *reinterpret_cast<const __half2*>(&hr);
                    }
                }
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    if (m >= M) break;
                    const __half2* xp = reinterpret_cast<const __half2*>(
                        sxh + ((size_t)m * cb + bl) * 34);
                    __half2 a2 = __float2half2_rn(0.f);
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) a2 = __hfma2(wf2[t], xp[t], a2);
                    const float2 af = __half22float2(a2);
                    acc[m] += (af.x + af.y) * s;
                }
            }
        }
        __syncthreads();
    }
    if (e >= N) return;
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) {
            if constexpr (sizeof(OutT) == sizeof(__nv_bfloat16))
                out[(size_t)m * N + e] = __float2bfloat16_rn(v);
            else
                out[(size_t)m * N + e] = v;
        }
    }
}

inline bool mxfp4_gemv_ok(const Mxfp4Block32Mat& w, const void* x, const void* y,
                          int M, int K) {
    return w.valid() && x && y && M >= 1 && M <= 16 && K > 0 &&
           (K % 32) == 0 && w.cols == K;
}

inline cudaError_t gemm_bf16_out(const __nv_bfloat16* x, const Mxfp4Block32Mat& w,
                                 __nv_bfloat16* y, int M, cudaStream_t s) {
    const int K = w.cols;
    if (!mxfp4_gemv_ok(w, x, y, M, K)) return cudaErrorInvalidValue;
    const int cb_max = (K / 32 < 32) ? (K / 32) : 32;
    const size_t smem = (size_t)M * cb_max * 34 * sizeof(__nv_bfloat16);
    k_mxfp4_gemv<__nv_bfloat16, 0, false><<<(w.rows + 15) / 16, 512, smem, s>>>(
        x, nullptr, w.weight, w.scale, y, M, w.rows, K, 1, w.rows);
    return cudaGetLastError();
}

inline cudaError_t gemm_f32_out(const __nv_bfloat16* x, const Mxfp4Block32Mat& w,
                                float* y, int M, cudaStream_t s) {
    const int K = w.cols;
    if (!mxfp4_gemv_ok(w, x, y, M, K)) return cudaErrorInvalidValue;
    const int cb_max = (K / 32 < 32) ? (K / 32) : 32;
    const size_t smem = (size_t)M * cb_max * 34 * sizeof(__nv_bfloat16);
    k_mxfp4_gemv<float, 0, false><<<(w.rows + 15) / 16, 512, smem, s>>>(
        x, nullptr, w.weight, w.scale, y, M, w.rows, K, 1, w.rows);
    return cudaGetLastError();
}

inline cudaError_t grouped_woa_bf16_out(const __nv_bfloat16* x, const Mxfp4Block32Mat& w,
                                        __nv_bfloat16* y, int M, int g_local, cudaStream_t s) {
    const int K = w.cols;
    if (!mxfp4_gemv_ok(w, x, y, M, K) || g_local <= 0 || w.rows != g_local * 1024)
        return cudaErrorInvalidValue;
    const int cb_max = (K / 32 < 32) ? (K / 32) : 32;
    const size_t smem = (size_t)M * cb_max * 34 * sizeof(__nv_bfloat16);
    k_mxfp4_gemv<__nv_bfloat16, 0, true><<<(w.rows + 15) / 16, 512, smem, s>>>(
        x, nullptr, w.weight, w.scale, y, M, w.rows, K, g_local, 1024);
    return cudaGetLastError();
}

// Fused shared_w2: gate_up [M, 2*inter_tp] FP32 from shared_w13 MXFP4 GEMV,
// SwiGLU + BF16 round materialized on the fly into shared staging.
inline cudaError_t gemm_swiglu_f32_out(const float* gate_up, const Mxfp4Block32Mat& w,
                                       float* y, int M, int inter_tp, cudaStream_t s) {
    const int K = w.cols;
    if (!mxfp4_gemv_ok(w, gate_up, y, M, K) || inter_tp != K)
        return cudaErrorInvalidValue;
    const int cb_max = (K / 32 < 32) ? (K / 32) : 32;
    const size_t smem = (size_t)M * cb_max * 34 * sizeof(__nv_bfloat16);
    k_mxfp4_gemv<float, 1, false><<<(w.rows + 15) / 16, 512, smem, s>>>(
        nullptr, gate_up, w.weight, w.scale, y, M, w.rows, K, 1, w.rows);
    return cudaGetLastError();
}

#endif // __CUDACC__

} // namespace mxfp4_draft
} // namespace aldrise_dsv41
