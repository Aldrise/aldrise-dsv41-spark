#pragma once
// ALDRISE DSV41 V2 — Wave 43A Part 2 (W43A2-L2HEAD)
// L2-resident 0-ULP exact lm_head screening for DSV41 TP=4 (V_shard=32384, H=5120).
//
// Exact certificate (all device arithmetic uses explicit RN/RU intrinsics):
//   Store U (r x K FP32, rows ~ orthonormal), P16 SoA (r x V FP16), R16 SoA
//   (S x V FP16, residual segment L2 norms rounded UP), and per-row scalars
//   {Pnorm1, Pnorm, DefectNorm, Wnorm} (critically rounded UP).
//   For hidden x: u = U x, xperp = x - U^T u, xseg[s] >= ||xperp_s||_2.
//   For each vocab row v:
//     yhat = P_v . u  (FP32 RN dot)
//     ub   = yhat + sum_s R16[v,s]*xseg[s] + Pnorm1*E_u + Pnorm*(eps_dot*unorm)
//            + DefectNorm*unorm + Wnorm*(eps_mma*xnorm) + slack   (all RU)
//   with R16[v,s] >= ||(w_v - p_v U)_s||_2 and DefectNorm >= ||(w_v - p_v U) U^T||
//   and Wnorm >= ||w_v||_2. Thus ub >= exact BF16 MMA logit w_v . x for all v.
//   Pass 1 writes ub keys (all rows, L2 resident) and seeds top-1 by yhat.
//   Exact MMA evaluation (bit-identical accumulation order to the stock
//   bf16_head_mma_top1_kernel) on seed rows produces threshold tau; Pass 2
//   collects {v : ub[v] >= tau} U {seed} and exact-evaluates ONLY those rows.
//   Worst case (ambiguous bound) falls back to full exhaustive exact row scan
//   in the same fixed grid, so CUDA-graph capture needs no host sync.
//
// Startup (init): randomized subspace iteration with cuBLAS (FP16 GEMMs,
//   FP64 Gram/CholeskyQR2 + Jacobi eigen), residual norms computed against the
//   actual loaded BF16 weights in FP32 with rigorous outward error margins.

#include "dsv41_aldrise.cuh"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <type_traits>

namespace aldrise_dsv41 {
namespace w43lm {

using BF = __nv_bfloat16;
static_assert(sizeof(::aldrise_dsv41::Top1Pair) == 16 &&
              offsetof(::aldrise_dsv41::Top1Pair, logit) == 0 &&
              offsetof(::aldrise_dsv41::Top1Pair, token_id) == 4,
              "L2LmHead Top1Pair ABI must match aldrise_dsv41::Top1Pair");

constexpr int LM_K = HIDDEN_DIM;          // 5120
constexpr int LM_MAX_M = 64;
constexpr int LM_MAX_SEGS = 32;
constexpr int LM_MAX_RANK = 128;
constexpr int LM_SEED_TILES = (LM_MAX_M + 15) / 16;

// ---------------------------------------------------------------------------
// Small device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned f32_ord(float f) {
    const unsigned v = __float_as_uint(f);
    return (v & 0x80000000u) ? ~v : (v ^ 0x80000000u);
}
__device__ __forceinline__ unsigned ub_key(float f) {
    if (isnan(f)) return 0xffffffffu;
    if (isinf(f)) return f > 0.f ? 0xffffffffu : 0u;
    return f32_ord(f);
}
__device__ __forceinline__ __half half_ru(float f) {
    if (!(f > 0.f)) return __float2half_rn(f);
    __half h = __float2half_rn(f);
    if (__half2float(h) < f) {
        unsigned short u = __half_as_ushort(h);
        u = (unsigned short)(u + 1u);
        h = __ushort_as_half(u);
    }
    return h;
}
__device__ __forceinline__ float up_margin(float v) {
    v = __fadd_ru(v, __fmul_ru(v, 0x1p-14f));
    return __fadd_ru(v, 0x1p-30f);
}

// ---------------------------------------------------------------------------
// Init kernels
// ---------------------------------------------------------------------------
__global__ void k_bf16_to_f16(__half* dst, const BF* src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(__bfloat162float(src[i]));
}
__global__ void k_f32_to_f16(__half* dst, const float* src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}
__global__ void k_f32_to_f64(double* dst, const float* src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (double)src[i];
}
__global__ void k_f64_to_f32(float* dst, const double* src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (float)src[i];
}
__global__ void k_fill_rand_f32(float* dst, size_t n, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t x = (uint32_t)i * 2654435761u ^ seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        float u = (float)(x >> 8) * (1.f / 16777216.f);
        dst[i] = 2.f * u - 1.f;
    }
}
__global__ void k_transpose_f32(float* dst, const float* src, int rows, int cols) {
    // src[rows, cols] row-major -> dst[cols, rows]
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && c < cols) dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
}
__global__ void k_transpose_f64(double* dst, const double* src, int rows, int cols) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && c < cols) dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
}

// P_f32 (V x r row-major) + P16 SoA + eP bound.
// Also mag_j bound accumulation for the projection rounding norm.
template <int R>
__global__ __launch_bounds__(256)
void k_project_W_U(float* Pf, __half* P16soa, float* eP,
                   const BF* W, const float* U, int rows) {
    constexpr int TILE_V = 16;
    constexpr int KT = 64;
    __shared__ float sW[TILE_V][KT];
    __shared__ float sU[R][KT];
    __shared__ double ep2[TILE_V];
    const int tid = threadIdx.x;
    if (tid < TILE_V) ep2[tid] = 0.0;
    __syncthreads();
    const int v0 = blockIdx.x * TILE_V;
    constexpr int NPAIR = TILE_V * R;
    constexpr int MAXPP = (NPAIR + 255) / 256;
    float acc[MAXPP], mag[MAXPP];
#pragma unroll
    for (int i = 0; i < MAXPP; ++i) { acc[i] = 0.f; mag[i] = 0.f; }
    for (int kt = 0; kt < LM_K / KT; ++kt) {
        for (int idx = tid; idx < R * KT; idx += 256) {
            int j = idx / KT, kk = idx - j * KT;
            sU[j][kk] = U[(size_t)j * LM_K + kt * KT + kk];
        }
        for (int idx = tid; idx < TILE_V * KT; idx += 256) {
            int vv = idx / KT, kk = idx - vv * KT;
            int v = v0 + vv;
            sW[vv][kk] = (v < rows) ? __bfloat162float(W[(size_t)v * LM_K + kt * KT + kk]) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int pi = 0; pi < MAXPP; ++pi) {
            int p = tid + pi * 256;
            if (p < NPAIR) {
                int vv = p / R, j = p - vv * R;
                float a = acc[pi], m = mag[pi];
#pragma unroll 8
                for (int kk = 0; kk < KT; ++kk) {
                    float w = sW[vv][kk];
                    float u = sU[j][kk];
                    a = __fmaf_rn(w, u, a);
                    m = __fmaf_ru(fabsf(w), fabsf(u), m);
                }
                acc[pi] = a; mag[pi] = m;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int pi = 0; pi < MAXPP; ++pi) {
        int p = tid + pi * 256;
        if (p < NPAIR) {
            int vv = p / R, j = p - vv * R;
            int v = v0 + vv;
            if (v < rows) {
                float a = acc[pi];
                Pf[(size_t)v * R + j] = a;
                P16soa[(size_t)j * rows + v] = __float2half_rn(a);
                double m = (double)mag[pi];
                atomicAdd(&ep2[vv], m * m);
            }
        }
    }
    __syncthreads();
    if (tid < TILE_V) {
        int v = v0 + tid;
        if (v < rows) {
            double s = ep2[tid];
            double e = 4.883e-4 * sqrt(s);  // eps_P = 2^-11, gamma_5120 bound
            e = e * 1.01 + 1e-30;
            eP[v] = (float)e;
        }
    }
}

template <int R>
__global__ void k_p16_norms(const __half* P16soa, float* Pnorm, float* Pnorm1, int rows) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= rows) return;
    float s1 = 0.f, s2 = 0.f;
#pragma unroll 4
    for (int j = 0; j < R; ++j) {
        float p = fabsf(__half2float(P16soa[(size_t)j * rows + v]));
        s1 = __fadd_ru(s1, p);
        s2 = __fadd_ru(s2, __fmul_ru(p, p));
    }
    Pnorm1[v] = up_margin(s1);
    Pnorm[v] = up_margin(__fsqrt_ru(s2));
}

// Residual segment norms stored as FP16, rounded UP. Layout R16 SoA [s][v].
template <int R>
__global__ __launch_bounds__(256)
void k_residual_norms(__half* R16, const BF* W, const __half* P16soa, const float* U,
                      int rows, int S) {
    constexpr int TILE_V = 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __half ps[TILE_V][R];
    __shared__ float us[R][32];
    const int v0 = blockIdx.x * TILE_V;
    // Load P block (rows x R) into shared: P16 SoA j-major, v contiguous.
    for (int idx = tid; idx < TILE_V * R; idx += 256) {
        int j = idx / TILE_V, vv = idx - j * TILE_V;
        int v = v0 + vv;
        ps[vv][j] = (v < rows) ? P16soa[(size_t)j * rows + v] : __float2half_rn(0.f);
    }
    const int seglen = LM_K / S;
    const int ktiles_per_seg = seglen / 32;
    float seg_acc[4] = {0.f, 0.f, 0.f, 0.f};
    int cur_seg = 0;
    for (int kt = 0; kt < LM_K / 32; ++kt) {
        int seg = kt / ktiles_per_seg;
        if (seg != cur_seg) {
            // flush cur_seg
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                int vv = warp * 4 + rr;
                int v = v0 + vv;
                float a = seg_acc[rr];
#pragma unroll
                for (int off = 16; off; off >>= 1)
                    a = __fadd_ru(a, __shfl_xor_sync(0xffffffffu, a, off));
                if (lane == 0 && v < rows) {
                    float rn = __fsqrt_ru(a);
                    rn = up_margin(rn);
                    R16[(size_t)cur_seg * rows + v] = half_ru(rn);
                }
                seg_acc[rr] = 0.f;
            }
            cur_seg = seg;
        }
        // load U tile
        for (int idx = tid; idx < R * 32; idx += 256) {
            int j = idx / 32, kk = idx - j * 32;
            us[j][kk] = U[(size_t)j * LM_K + kt * 32 + kk];
        }
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int vv = warp * 4 + rr;
            int v = v0 + vv;
            float q = 0.f, mag = 0.f;
#pragma unroll 4
            for (int j = 0; j < R; ++j) {
                float p = __half2float(ps[vv][j]);
                float u = us[j][lane];
                q = __fmaf_rn(p, u, q);
                mag = __fmaf_ru(fabsf(p), fabsf(u), mag);
            }
            float w = (v < rows) ? __bfloat162float(W[(size_t)v * LM_K + kt * 32 + lane]) : 0.f;
            float rk = __fsub_rn(w, q);
            float err = __fadd_ru(__fmul_ru(0x1p-15f, mag),
                                  __fmul_ru(0x1p-23f, __fadd_ru(fabsf(w), mag)));
            float val = __fadd_ru(fabsf(rk), err);
            seg_acc[rr] = __fadd_ru(seg_acc[rr], __fmul_ru(val, val));
        }
        __syncthreads();
    }
    // final flush cur_seg
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        int vv = warp * 4 + rr;
        int v = v0 + vv;
        float a = seg_acc[rr];
#pragma unroll
        for (int off = 16; off; off >>= 1)
            a = __fadd_ru(a, __shfl_xor_sync(0xffffffffu, a, off));
        if (lane == 0 && v < rows) {
            float rn = up_margin(__fsqrt_ru(a));
            R16[(size_t)cur_seg * rows + v] = half_ru(rn);
        }
    }
}

__global__ void k_p16_to_double_rows(double* Pd, const __half* P16soa, int rows, int R) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * R;
    if (i >= n) return;
    int v = (int)(i / R), j = (int)(i - (size_t)v * R);
    Pd[i] = (double)__half2float(P16soa[(size_t)j * rows + v]);
}

__global__ void k_defect_row_norm(float* DefNorm, const double* Def, const float* Pf,
                                  const float* eP, int rows, int R) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= rows) return;
    double s = 0.0;
    const double* d = Def + (size_t)v * R;
    const float* p = Pf + (size_t)v * R;
    for (int j = 0; j < R; ++j) {
        double dv = d[j] - (double)p[j];
        s += dv * dv;
    }
    double val = sqrt(s) + (double)eP[v];
    float f = (float)val;
    if ((double)f < val) f = __uint_as_float(__float_as_uint(f) + 1u);
    f = __fadd_ru(f, __fmul_ru(f, 0x1p-20f));
    f = __fadd_ru(f, 0x1p-30f);
    DefNorm[v] = f;
}

__global__ void k_finalize_rowscal(float4* rowScal, const float* Pnorm, const float* Pnorm1,
                                   const float* DefNorm, const __half* R16, int rows, int S,
                                   float g_bound) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= rows) return;
    float s2 = 0.f;
    for (int s = 0; s < S; ++s) {
        float r = __half2float(R16[(size_t)s * rows + v]);
        s2 = __fadd_ru(s2, __fmul_ru(r, r));
    }
    float rn = up_margin(__fsqrt_ru(s2));
    float pn = Pnorm[v];
    // ||U||_2 <= sqrt(1+g) <= 1+g for small g
    float wnorm = __fmaf_ru(pn, 1.0f + g_bound, rn);
    rowScal[v] = make_float4(Pnorm1[v], pn, DefNorm[v], wnorm);
}

__global__ void k_gram_from_rows_d(double* G, const double* X, int nrows, int Kdim) {
    int i = blockIdx.y, j = blockIdx.x;
    if (i >= nrows || j >= nrows) return;
    double s = 0.0;
    const double* xi = X + (size_t)i * Kdim;
    const double* xj = X + (size_t)j * Kdim;
    for (int k = threadIdx.x; k < Kdim; k += blockDim.x) s += xi[k] * xj[k];
    __shared__ double buf[128];
    buf[threadIdx.x] = s;
    __syncthreads();
    for (int off = 64; off; off >>= 1) {
        if (threadIdx.x < off) buf[threadIdx.x] += buf[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) G[(size_t)i * nrows + j] = buf[0];
}

// ---------------------------------------------------------------------------
// Host helpers for init (GEMM + Cholesky + Jacobi)
// ---------------------------------------------------------------------------
static cudaError_t lm_gemm_nn_hf(cublasHandle_t h, float* C, const __half* A, const __half* B,
                                 int m, int n, int k) {
    const float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
        B, CUDA_R_16F, n, A, CUDA_R_16F, k, &beta, C, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}
static cudaError_t lm_gemm_tn_hf(cublasHandle_t h, float* C, const __half* A, const __half* B,
                                 int m, int n, int k) {
    // C[m,n] = A^T[m,k] B[k,n], A row-major [k,m], B row-major [k,n]
    const float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, &alpha,
        B, CUDA_R_16F, n, A, CUDA_R_16F, m, &beta, C, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}
static cudaError_t lm_gemm_nn_ff(cublasHandle_t h, float* C, const float* A, const float* B,
                                 int m, int n, int k) {
    const float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
        B, CUDA_R_32F, n, A, CUDA_R_32F, k, &beta, C, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}
static cudaError_t lm_gemm_tn_dd(cublasHandle_t h, double* C, const double* A, const double* B,
                                 int m, int n, int k) {
    const double alpha = 1.0, beta = 0.0;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, &alpha,
        B, CUDA_R_64F, n, A, CUDA_R_64F, m, &beta, C, CUDA_R_64F, n,
        CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}
static cudaError_t lm_gemm_nn_dd(cublasHandle_t h, double* C, const double* A, const double* B,
                                 int m, int n, int k) {
    const double alpha = 1.0, beta = 0.0;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
        B, CUDA_R_64F, n, A, CUDA_R_64F, k, &beta, C, CUDA_R_64F, n,
        CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

// G = L L^T (lower Cholesky). Returns Rinv = (L^T)^{-1} (upper triangular).
static int lm_chol_inv(const std::vector<double>& G, int p, std::vector<double>& Rinv) {
    std::vector<double> L((size_t)p * p, 0.0);
    double maxdiag = 0.0;
    for (int i = 0; i < p; ++i) maxdiag = std::max(maxdiag, fabs(G[(size_t)i * p + i]));
    if (!(maxdiag > 0.0) || !std::isfinite(maxdiag)) return -1;
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = G[(size_t)i * p + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t)i * p + k] * L[(size_t)j * p + k];
            if (i == j) {
                if (!(s > maxdiag * 1e-14)) s = maxdiag * 1e-14;
                L[(size_t)i * p + i] = std::sqrt(s);
            } else {
                L[(size_t)i * p + j] = s / L[(size_t)j * p + j];
            }
        }
    }
    Rinv.assign((size_t)p * p, 0.0);
    for (int i = p - 1; i >= 0; --i) {
        double rii = L[(size_t)i * p + i];
        Rinv[(size_t)i * p + i] = 1.0 / rii;
        for (int j = i + 1; j < p; ++j) {
            double s = 0.0;
            for (int k = i + 1; k <= j; ++k) s += L[(size_t)k * p + i] * Rinv[(size_t)k * p + j];
            Rinv[(size_t)i * p + j] = -s / rii;
        }
    }
    return 0;
}

// Cyclic Jacobi symmetric eigen-decomposition. A row-major p x p; V columns eigenvectors.
static void lm_jacobi(int p, std::vector<double> A, std::vector<double>& V, std::vector<double>& w) {
    V.assign((size_t)p * p, 0.0);
    for (int i = 0; i < p; ++i) V[(size_t)i * p + i] = 1.0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (int i = 0; i < p; ++i) {
            diag += A[(size_t)i * p + i] * A[(size_t)i * p + i];
            for (int j = i + 1; j < p; ++j) off += A[(size_t)i * p + j] * A[(size_t)i * p + j];
        }
        if (off <= 1e-30 * (diag + 1e-300)) break;
        for (int pp = 0; pp < p - 1; ++pp) {
            for (int qq = pp + 1; qq < p; ++qq) {
                double apq = A[(size_t)pp * p + qq];
                if (fabs(apq) < 1e-300) continue;
                double app = A[(size_t)pp * p + pp], aqq = A[(size_t)qq * p + qq];
                double theta = (aqq - app) / (2.0 * apq);
                double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < p; ++k) {
                    double akp = A[(size_t)k * p + pp], akq = A[(size_t)k * p + qq];
                    A[(size_t)k * p + pp] = c * akp - s * akq;
                    A[(size_t)k * p + qq] = s * akp + c * akq;
                }
                for (int k = 0; k < p; ++k) {
                    double apk = A[(size_t)pp * p + k], aqk = A[(size_t)qq * p + k];
                    A[(size_t)pp * p + k] = c * apk - s * aqk;
                    A[(size_t)qq * p + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < p; ++k) {
                    double vkp = V[(size_t)k * p + pp], vkq = V[(size_t)k * p + qq];
                    V[(size_t)k * p + pp] = c * vkp - s * vkq;
                    V[(size_t)k * p + qq] = s * vkp + c * vkq;
                }
            }
        }
    }
    w.resize(p);
    for (int i = 0; i < p; ++i) w[i] = A[(size_t)i * p + i];
}

// ---------------------------------------------------------------------------
// Inference kernels
// ---------------------------------------------------------------------------
constexpr float LM_EPS_U = 0x1p-15f;
constexpr float LM_EPS_DOT = 0x1p-15f;
constexpr float LM_EPS_MMA = 0x1p-11f;

template <int R>
__global__ __launch_bounds__(128)
void k_u_proj(float* u, float* eu, const float* U, const BF* x, int m_tot) {
    const int m = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.y * 4 + warp;
    if (m >= m_tot || j >= R) return;
    float s = 0.f, mag = 0.f;
    const float* Uj = U + (size_t)j * LM_K;
    const BF* xm = x + (size_t)m * LM_K;
    for (int k = lane; k < LM_K; k += 32) {
        float uu = Uj[k];
        float xv = __bfloat162float(xm[k]);
        s = __fmaf_rn(uu, xv, s);
        mag = __fadd_ru(mag, __fmul_ru(fabsf(uu), fabsf(xv)));
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) {
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
        mag = __fadd_ru(mag, __shfl_xor_sync(0xffffffffu, mag, off));
    }
    if (lane == 0) {
        u[(size_t)m * R + j] = s;
        eu[(size_t)m * R + j] = __fmul_ru(LM_EPS_U, mag);
    }
}

template <int S>
__global__ __launch_bounds__(256)
void k_xperp(float* xseg, const float* U, const BF* x, const float* u, const float* eu,
             int m_tot, int R) {
    const int m = blockIdx.x;
    if (m >= m_tot) return;
    constexpr int TPS = 256 / S;
    constexpr int SEG_LEN = LM_K / S;
    constexpr int ITERS = SEG_LEN / TPS;
    static_assert(ITERS == 20, "K/S/(256/S) == 20");
    __shared__ float su[LM_MAX_RANK], seu[LM_MAX_RANK], red[256];
    const int tid = threadIdx.x;
    if (tid < R) {
        su[tid] = u[(size_t)m * R + tid];
        seu[tid] = eu[(size_t)m * R + tid];
    }
    __syncthreads();
    const int seg = tid / TPS;
    const int li = tid - seg * TPS;
    float acc = 0.f;
    for (int i = 0; i < ITERS; ++i) {
        const int k = seg * SEG_LEN + i * TPS + li;
        float q = 0.f, mag = 0.f, eusum = 0.f;
        for (int j = 0; j < R; ++j) {
            float Ujk = U[(size_t)j * LM_K + k];
            float uj = su[j];
            q = __fmaf_rn(Ujk, uj, q);
            float aU = fabsf(Ujk);
            mag = __fadd_ru(mag, __fmul_ru(aU, fabsf(uj)));
            eusum = __fadd_ru(eusum, __fmul_ru(aU, seu[j]));
        }
        float xv = __bfloat162float(x[(size_t)m * LM_K + k]);
        float xp = __fsub_rn(xv, q);
        float err = __fadd_ru(__fadd_ru(__fmul_ru(0x1p-15f, mag), eusum),
                              __fmul_ru(0x1p-23f, __fadd_ru(fabsf(xv), mag)));
        float val = __fadd_ru(fabsf(xp), err);
        acc = __fadd_ru(acc, __fmul_ru(val, val));
    }
    red[tid] = acc;
    __syncthreads();
    if (tid < S) {
        float v = 0.f;
        for (int i = 0; i < TPS; ++i) v = __fadd_ru(v, red[tid * TPS + i]);
        float rn = up_margin(__fsqrt_ru(v));
        xseg[(size_t)m * S + tid] = rn;
    }
}

__global__ __launch_bounds__(256)
void k_token_metrics(float4* tokScal, const float* u, const float* eu, const BF* x,
                     int m_tot, int R) {
    const int m = blockIdx.x;
    if (m >= m_tot) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float acc = 0.f;
    const BF* xm = x + (size_t)m * LM_K;
    for (int k = tid; k < LM_K; k += 256) {
        float xv = __bfloat162float(xm[k]);
        acc = __fadd_ru(acc, __fmul_ru(xv, xv));
    }
#pragma unroll
    for (int off = 16; off; off >>= 1)
        acc = __fadd_ru(acc, __shfl_xor_sync(0xffffffffu, acc, off));
    __shared__ float wsum[8];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float xs2 = 0.f;
        for (int w = 0; w < 8; ++w) xs2 = __fadd_ru(xs2, wsum[w]);
        float xnorm = up_margin(__fsqrt_ru(xs2));
        float E_u = 0.f, un2 = 0.f;
        for (int j = 0; j < R; ++j) {
            float e = eu[(size_t)m * R + j];
            E_u = fmaxf(E_u, e);
            float wj = __fadd_ru(fabsf(u[(size_t)m * R + j]), __fmul_ru(2.f, e));
            un2 = __fadd_ru(un2, __fmul_ru(wj, wj));
        }
        float unorm = up_margin(__fsqrt_ru(un2));
        float4 out;
        out.x = E_u;
        out.y = __fmul_ru(LM_EPS_DOT, unorm);
        out.z = unorm;
        out.w = __fmul_ru(LM_EPS_MMA, xnorm);
        tokScal[m] = out;
    }
}

template <int R>
__global__ __launch_bounds__(256)
void k_screen(const __half* P16soa, const __half* R16, const float4* rowScal,
              const float* Uproj, const float* xseg, const float4* tokScal,
              unsigned* ukey, unsigned long long* seed_top,
              int rows, int valid, int m_tot, int S) {
    __shared__ float su[8][R];
    __shared__ float sx[8][LM_MAX_SEGS];
    __shared__ float4 st[8];
    const int tid = threadIdx.x;
    const int v = blockIdx.x * 256 + tid;
    const bool active = (v < valid);
    const int vs = active ? v : (valid - 1);
    const float4 rs = rowScal[vs];
    for (int m0 = 0; m0 < m_tot; m0 += 8) {
        const int cm = min(8, m_tot - m0);
        for (int idx = tid; idx < 8 * R; idx += 256) {
            int ci = idx / R, j = idx - ci * R;
            su[ci][j] = (ci < cm) ? Uproj[(size_t)(m0 + ci) * R + j] : 0.f;
        }
        for (int idx = tid; idx < 8 * S; idx += 256) {
            int ci = idx / S, s = idx - ci * S;
            sx[ci][s] = (ci < cm) ? xseg[(size_t)(m0 + ci) * S + s] : 0.f;
        }
        if (tid < 8) st[tid] = (tid < cm) ? tokScal[m0 + tid] : make_float4(0, 0, 0, 0);
        __syncthreads();
        float acc[8];
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) acc[ci] = 0.f;
#pragma unroll 4
        for (int j = 0; j < R; ++j) {
            float p = __half2float(P16soa[(size_t)j * rows + vs]);
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) acc[ci] = __fmaf_rn(p, su[ci][j], acc[ci]);
        }
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) {
            if (ci < cm) {
                float y = acc[ci];
                unsigned long long key = 0ull;
                if (isfinite(y))
                    key = ((unsigned long long)f32_ord(y) << 32) |
                          (unsigned long long)(0xffffffffu - (unsigned)vs);
#pragma unroll
                for (int off = 16; off; off >>= 1) {
                    unsigned long long o = __shfl_xor_sync(0xffffffffu, key, off);
                    key = key > o ? key : o;
                }
                if (active && (tid & 31) == 0 && key != 0ull)
                    atomicMax(&seed_top[m0 + ci], key);
            }
        }
        for (int s = 0; s < S; ++s) {
            float rr = __half2float(R16[(size_t)s * rows + vs]);
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) acc[ci] = __fmaf_ru(rr, sx[ci][s], acc[ci]);
        }
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) {
            if (ci < cm) {
                const float4 ts = st[ci];
                float u = acc[ci];
                u = __fmaf_ru(rs.x, ts.x, u);
                u = __fmaf_ru(rs.y, ts.y, u);
                u = __fmaf_ru(rs.z, ts.z, u);
                u = __fmaf_ru(rs.w, ts.w, u);
                u = __fadd_ru(u, 0x1p-40f);
                if (active) ukey[(size_t)(m0 + ci) * rows + vs] = ub_key(u);
            }
        }
        __syncthreads();
    }
}

template <int MTILES>
__global__ __launch_bounds__(256)
void k_verify_seeds(const BF* x, const BF* W, const unsigned long long* seed_top,
                    unsigned* tau_key, int* seed_row, int valid, int m_tot) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, t4 = lane & 3;
    __shared__ int s_srow[64];
    if (tid < 64) {
        int id = -1;
        if (tid < m_tot) {
            unsigned long long k = seed_top[tid];
            if (k != 0ull) {
                unsigned low = (unsigned)k;
                id = (int)(~low);
                if (id < 0 || id >= valid) id = -1;
            }
        }
        s_srow[tid] = id;
        if (tid < m_tot) seed_row[tid] = id;
    }
    __syncthreads();
    constexpr int S_ROW_U4 = 9;
    constexpr int S_ROW_BF16 = S_ROW_U4 * 8;
    __shared__ __align__(16) uint4 sA_u4[2][MTILES][16 * S_ROW_U4];
    __shared__ __align__(16) uint4 sB_u4[2][64 * S_ROW_U4];
    const int a_row = tid >> 3, a_ck = tid & 7;
    const int b_row0 = tid >> 3, b_ck0 = tid & 7;
    const int b_row1 = (tid + 256) >> 3, b_ck1 = (tid + 256) & 7;
    const int sB_row = warp * 8 + group;
    const int gr0 = s_srow[b_row0], gr1 = s_srow[b_row1];
    float d[MTILES][4];
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
#pragma unroll
        for (int q = 0; q < 4; ++q) d[mt][q] = 0.f;
    auto load_a = [&](int kt, uint4 out[MTILES]) {
        if (tid < 128) {
#pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                int tok = mt * 16 + a_row;
                out[mt] = (tok < m_tot)
                    ? __ldg((const uint4*)(x + (size_t)tok * LM_K + kt * 64 + a_ck * 8))
                    : make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto load_b = [&](int kt, uint4& v0, uint4& v1) {
        v0 = (gr0 >= 0) ? __ldg((const uint4*)(W + (size_t)gr0 * LM_K + kt * 64 + b_ck0 * 8))
                        : make_uint4(0, 0, 0, 0);
        v1 = (gr1 >= 0) ? __ldg((const uint4*)(W + (size_t)gr1 * LM_K + kt * 64 + b_ck1 * 8))
                        : make_uint4(0, 0, 0, 0);
    };
    uint4 curA[MTILES], curB0, curB1;
    load_a(0, curA);
    load_b(0, curB0, curB1);
    if (tid < 128)
#pragma unroll
        for (int mt = 0; mt < MTILES; ++mt)
            sA_u4[0][mt][a_row * S_ROW_U4 + a_ck] = curA[mt];
    sB_u4[0][b_row0 * S_ROW_U4 + b_ck0] = curB0;
    sB_u4[0][b_row1 * S_ROW_U4 + b_ck1] = curB1;
    __syncthreads();
    int buf = 0;
    constexpr int ntiles = LM_K / 64;
    for (int kt = 0; kt < ntiles; ++kt) {
        const bool has_next = (kt + 1 < ntiles);
        uint4 nxtA[MTILES], nxtB0, nxtB1;
        if (has_next) {
            load_a(kt + 1, nxtA);
            load_b(kt + 1, nxtB0, nxtB1);
        }
        const __nv_bfloat16* sB = reinterpret_cast<const __nv_bfloat16*>(sB_u4[buf]);
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int koff = ks + t4 * 2;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff + 8);
#pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                const __nv_bfloat16* sA = reinterpret_cast<const __nv_bfloat16*>(sA_u4[buf][mt]);
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff + 8);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff + 8);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[mt][0]), "+f"(d[mt][1]), "+f"(d[mt][2]), "+f"(d[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        if (has_next) {
            if (tid < 128)
#pragma unroll
                for (int mt = 0; mt < MTILES; ++mt)
                    sA_u4[buf ^ 1][mt][a_row * S_ROW_U4 + a_ck] = nxtA[mt];
            sB_u4[buf ^ 1][b_row0 * S_ROW_U4 + b_ck0] = nxtB0;
            sB_u4[buf ^ 1][b_row1 * S_ROW_U4 + b_ck1] = nxtB1;
        }
        __syncthreads();
        buf ^= 1;
    }
    __shared__ float s_wval[16][8];
    const int col0 = warp * 8 + t4 * 2;
    const int col1 = col0 + 1;
    for (int mt = 0; mt < MTILES; ++mt) {
        const int tok_base = mt * 16;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int rloc = group + half * 8;
            const bool row_ok = tok_base + rloc < m_tot;
            float bv = (row_ok && col0 < m_tot) ? d[mt][half * 2] : -CUDART_INF_F;
            if (row_ok && col1 < m_tot) bv = fmaxf(bv, d[mt][half * 2 + 1]);
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                bv = fmaxf(bv, ov);
            }
            if (t4 == 0) s_wval[rloc][warp] = bv;
        }
        __syncthreads();
        if (tid < 128) {
            const int r = tid >> 3, w = tid & 7;
            const int tok = tok_base + r;
            float bv = (tok < m_tot) ? s_wval[r][w] : -CUDART_INF_F;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, off));
            if (tok < m_tot && w == 0) {
                unsigned key;
                if (isnan(bv)) key = 0xffffffffu;
                else if (isinf(bv)) key = bv > 0 ? 0xffffffffu : 0u;
                else key = f32_ord(bv);
                tau_key[tok] = key;
            }
        }
        __syncthreads();
    }
}

__global__ void k_collect(const unsigned* ukey, const unsigned* tau_key, const int* seed_row,
                          int* ids, int* count, int rows, int valid, int m_tot) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    bool take = false;
    if (v < valid) {
        for (int m = 0; m < m_tot; ++m) {
            take |= (ukey[(size_t)m * rows + v] >= tau_key[m]);
            take |= (v == seed_row[m]);
        }
    }
    const unsigned mask = __ballot_sync(0xffffffffu, take);
    int pos = 0;
    if (!lane && mask) pos = atomicAdd(count, __popc(mask));
    pos = __shfl_sync(0xffffffffu, pos, 0);
    if (take) ids[pos + __popc(mask & ((1u << lane) - 1u))] = v;
}

template <int MTILES>
__global__ __launch_bounds__(256)
void k_verify(const BF* A, const BF* B, Top1Pair* partials, int M, int N, int valid,
              int num_blocks, int vocab_offset, const int* ids, const int* count) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, t4 = lane & 3;
    const int nbase = blockIdx.x * 64;
    constexpr int ntiles = LM_K / 64;
    const int candidates = *count;
    const bool gather = candidates > 0 && candidates < valid / 2;
    const int limit = gather ? candidates : valid;
    if (nbase >= limit) {
        if (tid < M) partials[(size_t)tid * num_blocks + blockIdx.x] = Top1Pair{-CUDART_INF_F, vocab_offset};
        return;
    }
    auto row_id = [&](int i) { return (gather && i < limit) ? ids[i] : i; };
    constexpr int S_ROW_U4 = 9;
    constexpr int S_ROW_BF16 = S_ROW_U4 * 8;
    __shared__ __align__(16) uint4 sA_u4[2][MTILES][16 * S_ROW_U4];
    __shared__ __align__(16) uint4 sB_u4[2][64 * S_ROW_U4];
    const int a_row = tid >> 3, a_ck = tid & 7;
    const int b_row0 = tid >> 3, b_ck0 = tid & 7;
    const int b_row1 = (tid + 256) >> 3, b_ck1 = (tid + 256) & 7;
    const int sB_row = warp * 8 + group;
    const int gr0 = row_id(nbase + b_row0);
    const int gr1 = row_id(nbase + b_row1);
    float d[MTILES][4];
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
#pragma unroll
        for (int q = 0; q < 4; ++q) d[mt][q] = 0.f;
    auto load_a = [&](int kt, uint4 out[MTILES]) {
        if (tid < 128) {
#pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                int tok = mt * 16 + a_row;
                out[mt] = (tok < M)
                    ? __ldg((const uint4*)(A + (size_t)tok * LM_K + kt * 64 + a_ck * 8))
                    : make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto load_b = [&](int kt, uint4& v0, uint4& v1) {
        v0 = (gr0 < N) ? __ldcs((const uint4*)(B + (size_t)gr0 * LM_K + kt * 64 + b_ck0 * 8))
                       : make_uint4(0, 0, 0, 0);
        v1 = (gr1 < N) ? __ldcs((const uint4*)(B + (size_t)gr1 * LM_K + kt * 64 + b_ck1 * 8))
                       : make_uint4(0, 0, 0, 0);
    };
    uint4 curA[MTILES], curB0, curB1;
    load_a(0, curA);
    load_b(0, curB0, curB1);
    if (tid < 128)
#pragma unroll
        for (int mt = 0; mt < MTILES; ++mt)
            sA_u4[0][mt][a_row * S_ROW_U4 + a_ck] = curA[mt];
    sB_u4[0][b_row0 * S_ROW_U4 + b_ck0] = curB0;
    sB_u4[0][b_row1 * S_ROW_U4 + b_ck1] = curB1;
    __syncthreads();
    int buf = 0;
    for (int kt = 0; kt < ntiles; ++kt) {
        const bool has_next = (kt + 1 < ntiles);
        uint4 nxtA[MTILES], nxtB0, nxtB1;
        if (has_next) {
            load_a(kt + 1, nxtA);
            load_b(kt + 1, nxtB0, nxtB1);
        }
        const __nv_bfloat16* sB = reinterpret_cast<const __nv_bfloat16*>(sB_u4[buf]);
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int koff = ks + t4 * 2;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff + 8);
#pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                const __nv_bfloat16* sA = reinterpret_cast<const __nv_bfloat16*>(sA_u4[buf][mt]);
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff + 8);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff + 8);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[mt][0]), "+f"(d[mt][1]), "+f"(d[mt][2]), "+f"(d[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        if (has_next) {
            if (tid < 128)
#pragma unroll
                for (int mt = 0; mt < MTILES; ++mt)
                    sA_u4[buf ^ 1][mt][a_row * S_ROW_U4 + a_ck] = nxtA[mt];
            sB_u4[buf ^ 1][b_row0 * S_ROW_U4 + b_ck0] = nxtB0;
            sB_u4[buf ^ 1][b_row1 * S_ROW_U4 + b_ck1] = nxtB1;
        }
        __syncthreads();
        buf ^= 1;
    }
    const int lim = (limit < N) ? limit : N;
    __shared__ float s_wval[16][8];
    __shared__ int s_widx[16][8];
    const int col0 = nbase + warp * 8 + t4 * 2;
    const int col1 = col0 + 1;
    const int id0 = row_id(col0), id1 = row_id(col1);
    for (int mt = 0; mt < MTILES; ++mt) {
        const int tok_base = mt * 16;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int rloc = group + half * 8;
            const bool row_ok = tok_base + rloc < M;
            const int c0i = half * 2, c1i = half * 2 + 1;
            float bv = (row_ok && col0 < lim) ? d[mt][c0i] : -3.402823466e+38F;
            int bi = (row_ok && col0 < lim) ? id0 : 0;
            if (row_ok && col1 < lim &&
                (d[mt][c1i] > bv || (d[mt][c1i] == bv && id1 < bi))) {
                bv = d[mt][c1i]; bi = id1;
            }
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (t4 == 0) { s_wval[rloc][warp] = bv; s_widx[rloc][warp] = bi; }
        }
        __syncthreads();
        if (tid < 128) {
            const int r = tid >> 3, w = tid & 7;
            const int tok = tok_base + r;
            float bv = (tok < M) ? s_wval[r][w] : -3.402823466e+38F;
            int bi = (tok < M) ? s_widx[r][w] : 0;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (tok < M && w == 0)
                partials[(size_t)tok * num_blocks + blockIdx.x] = Top1Pair{bv, vocab_offset + bi};
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void k_top1_reduce(const Top1Pair* __restrict__ partials, int num_blocks,
                   Top1Pair* __restrict__ out, int M, int vocab_offset) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const Top1Pair* p = partials + (size_t)row * num_blocks;
    float best = -3.402823466e+38F;
    int besti = vocab_offset;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        Top1Pair cur = p[i];
        if (cur.logit > best || (cur.logit == best && cur.token_id < besti)) {
            best = cur.logit;
            besti = cur.token_id;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, besti, o);
        if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sv[warp] = best; si[warp] = besti; }
    __syncthreads();
    if (warp == 0) {
        best = (lane < 8) ? sv[lane] : -3.402823466e+38F;
        besti = (lane < 8) ? si[lane] : vocab_offset;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, o);
            int oi = __shfl_xor_sync(0xffffffffu, besti, o);
            if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
        }
        if (lane == 0) { out[row].logit = best; out[row].token_id = besti; }
    }
}

__global__ void k_init_state(unsigned long long* seed_top, int* count) {
    int i = threadIdx.x;
    if (i < LM_MAX_M) seed_top[i] = 0ull;
    if (i == 0) *count = 0;
}

// ---------------------------------------------------------------------------
// L2LmHead class
// ---------------------------------------------------------------------------
class L2LmHead {
  public:
    struct Impl {
        int rows = 0, valid = 0, offset = 0, rank = 0, segs = 0;
        float g_bound = 0.f;
        const BF* W = nullptr;
        float* U = nullptr;           // [rank, K] FP32
        __half* P16 = nullptr;        // SoA [rank, rows]
        __half* R16 = nullptr;        // SoA [segs, rows]
        float4* rowScal = nullptr;    // [rows]
        unsigned* ukey = nullptr;     // [LM_MAX_M, rows] FP32-ordered upper keys
        unsigned* tau_key = nullptr;  // [LM_MAX_M]
        int* seed_row = nullptr;      // [LM_MAX_M]
        int* ids = nullptr;           // [rows]
        int* count = nullptr;         // [1]
        unsigned long long* seed_top = nullptr; // [LM_MAX_M]
        Top1Pair* partials = nullptr; // [LM_MAX_M, num_blocks]
        float* u = nullptr;           // [LM_MAX_M, rank]
        float* eu = nullptr;          // [LM_MAX_M, rank]
        float* xseg = nullptr;        // [LM_MAX_M, segs]
        float4* tokScal = nullptr;    // [LM_MAX_M]
        int num_blocks = 0;
        size_t bytes = 0;
    };
    Impl* p_ = nullptr;

    L2LmHead() = default;
    ~L2LmHead() { shutdown(); }
    L2LmHead(const L2LmHead&) = delete;
    L2LmHead& operator=(const L2LmHead&) = delete;

    bool active() const { return p_ != nullptr; }
    bool initialized() const { return p_ != nullptr; }
    const int* count() const { return p_ ? p_->count : nullptr; }
    size_t bytes() const { return p_ ? p_->bytes : 0; }
    int rank() const { return p_ ? p_->rank : 0; }
    int segs() const { return p_ ? p_->segs : 0; }
    const float* dbg_U() const { return p_ ? p_->U : nullptr; }
    float dbg_g() const { return p_ ? p_->g_bound : 0.f; }
    const unsigned* dbg_tau_key() const { return p_ ? p_->tau_key : nullptr; }
    const int* dbg_seed_row() const { return p_ ? p_->seed_row : nullptr; }
    const unsigned* dbg_ukey() const { return p_ ? p_->ukey : nullptr; }
    const float4* dbg_rowScal() const { return p_ ? p_->rowScal : nullptr; }
    const __half* dbg_R16() const { return p_ ? p_->R16 : nullptr; }
    const __half* dbg_P16() const { return p_ ? p_->P16 : nullptr; }
    const float* dbg_u() const { return p_ ? p_->u : nullptr; }
    const float* dbg_xseg() const { return p_ ? p_->xseg : nullptr; }
    const float4* dbg_tokScal() const { return p_ ? p_->tokScal : nullptr; }
    const unsigned long long* dbg_seed_top() const { return p_ ? p_->seed_top : nullptr; }

    void shutdown() {
        if (!p_) return;
        auto cf = [](auto* q) { if (q) cudaFree(q); };
        cf(p_->U); cf(p_->P16); cf(p_->R16); cf(p_->rowScal);
        cf(p_->ukey); cf(p_->tau_key); cf(p_->seed_row); cf(p_->ids);
        cf(p_->count); cf(p_->seed_top); cf(p_->partials);
        cf(p_->u); cf(p_->eu); cf(p_->xseg); cf(p_->tokScal);
        delete p_;
        p_ = nullptr;
    }

    cudaError_t init(const BF* weight, int rows, int valid, int offset,
                     int rank, int segs, cudaStream_t stream) {
        shutdown();
        if (!weight || rows <= 0 || rows > VOCAB_SIZE || rows % 16 || valid <= 0 ||
            valid > rows || offset < 0 || offset > VOCAB_SIZE - valid)
            return cudaErrorInvalidValue;
        if (!(rank == 32 || rank == 64 || rank == 96 || rank == 128)) return cudaErrorInvalidValue;
        if (!(segs == 8 || segs == 16 || segs == 32)) return cudaErrorInvalidValue;
        cudaError_t ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) return ce;
        auto* P = new (std::nothrow) Impl{};
        if (!P) return cudaErrorMemoryAllocation;
        P->rows = rows; P->valid = valid; P->offset = offset;
        P->rank = rank; P->segs = segs; P->W = weight;
        P->num_blocks = (rows + 63) / 64;
        p_ = P;

        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { shutdown(); return cudaErrorUnknown; }
        cublasSetStream(h, 0);

        const int r = rank, S = segs, Kdim = LM_K, V = rows;
        const int p = r + 48;
        std::vector<void*> tmps;
        auto alloc = [&](size_t bytes) -> void* {
            void* q = nullptr;
            if (cudaMalloc(&q, bytes) != cudaSuccess) { q = nullptr; }
            if (q) tmps.push_back(q);
            return q;
        };
        int dbg_stage = 0;
        auto fail = [&](cudaError_t e) {
            (void)dbg_stage;
            for (void* q : tmps) cudaFree(q);
            if (h) cublasDestroy(h);
            shutdown();
            return (e == cudaSuccess) ? cudaErrorUnknown : e;
        };
        const size_t nVK = (size_t)V * Kdim;
        __half* Wh = (__half*)alloc(nVK * sizeof(__half));
        float* Om = (float*)alloc((size_t)Kdim * p * sizeof(float));
        __half* Omh = (__half*)alloc((size_t)Kdim * p * sizeof(__half));
        float* Yf = (float*)alloc((size_t)V * p * sizeof(float));
        float* Qf = (float*)alloc((size_t)V * p * sizeof(float));
        double* Yd = (double*)alloc((size_t)V * p * sizeof(double));
        double* Gd = (double*)alloc((size_t)p * p * sizeof(double));
        __half* Qh = (__half*)alloc((size_t)V * p * sizeof(__half));
        float* Zf = (float*)alloc((size_t)Kdim * p * sizeof(float));
        float* Qzf = (float*)alloc((size_t)Kdim * p * sizeof(float));
        double* Zd = (double*)alloc((size_t)Kdim * p * sizeof(double));
        float* RinvF = (float*)alloc((size_t)p * p * sizeof(float));
        float* U_Kr = (float*)alloc((size_t)Kdim * r * sizeof(float));
        float* Uf = (float*)alloc((size_t)r * Kdim * sizeof(float));
        double* Ud = (double*)alloc((size_t)r * Kdim * sizeof(double));
        double* GUd = (double*)alloc((size_t)r * r * sizeof(double));
        float* Pf = (float*)alloc((size_t)V * r * sizeof(float));
        __half* P16s = (__half*)alloc((size_t)r * V * sizeof(__half));
        __half* R16s = (__half*)alloc((size_t)S * V * sizeof(__half));
        float* Pnorm = (float*)alloc((size_t)V * sizeof(float));
        float* Pnorm1 = (float*)alloc((size_t)V * sizeof(float));
        float* eP = (float*)alloc((size_t)V * sizeof(float));
        double* Pd = (double*)alloc((size_t)V * r * sizeof(double));
        double* Def = (double*)alloc((size_t)V * r * sizeof(double));
        float* DefN = (float*)alloc((size_t)V * sizeof(float));
        float4* rowSc = (float4*)alloc((size_t)V * sizeof(float4));
        if (!Wh || !Om || !Omh || !Yf || !Qf || !Yd || !Gd || !Qh || !Zf || !Qzf || !Zd ||
            !RinvF || !U_Kr || !Uf || !Ud || !GUd || !Pf || !P16s || !R16s || !Pnorm ||
            !Pnorm1 || !eP || !Pd || !Def || !DefN || !rowSc)
            return fail(cudaErrorMemoryAllocation);

        cudaError_t e;
        dbg_stage = 1;
        // 1. W bf16 -> fp16 temp
        { size_t blocks = (nVK + 255) / 256;
          k_bf16_to_f16<<<(unsigned)blocks, 256>>>(Wh, weight, nVK); }
        e = cudaGetLastError(); if (e != cudaSuccess) return fail(e);
        dbg_stage = 2;
        // 2. random Omega
        { size_t blocks = ((size_t)Kdim * p + 255) / 256;
          k_fill_rand_f32<<<(unsigned)blocks, 256>>>(Om, (size_t)Kdim * p, 0x9e3779b9u); }
        e = cudaGetLastError(); if (e != cudaSuccess) return fail(e);

        std::vector<double> Gh((size_t)p * p), RinvD, eigw;
        auto to_half = [&](__half* dst, const float* src, size_t n) -> cudaError_t {
            k_f32_to_f16<<<(unsigned)((n + 255) / 256), 256>>>(dst, src, n);
            cudaError_t ee = cudaGetLastError();
            if (ee != cudaSuccess) return ee;
            return cudaDeviceSynchronize();
        };
        auto orth_cols = [&](float*& cur, float* scratch, int rows_n) -> cudaError_t {
            for (int pass = 0; pass < 2; ++pass) {
                size_t n = (size_t)rows_n * p;
                k_f32_to_f64<<<(unsigned)((n + 255) / 256), 256>>>(Yd, cur, n);
                cudaError_t ee = lm_gemm_tn_dd(h, Gd, Yd, Yd, p, p, rows_n);
                if (ee != cudaSuccess) { fprintf(stderr, "[orth] gemm fail pass=%d est=%d\n", pass, ee); return ee; }
                ee = cudaDeviceSynchronize();
                if (ee != cudaSuccess) { fprintf(stderr, "[orth] sync1 fail %d\n", ee); return ee; }
                ee = cudaMemcpy(Gh.data(), Gd, (size_t)p * p * sizeof(double), cudaMemcpyDeviceToHost);
                if (ee != cudaSuccess) { fprintf(stderr, "[orth] copy fail %d\n", ee); return ee; }
                if (lm_chol_inv(Gh, p, RinvD) != 0) { fprintf(stderr, "[orth] chol fail pass=%d G00=%g\n", pass, Gh[0]); return cudaErrorUnknown; }
                {
                    std::vector<float> Rf((size_t)p * p);
                    for (size_t i = 0; i < Rf.size(); ++i) Rf[i] = (float)RinvD[i];
                    ee = cudaMemcpy(RinvF, Rf.data(), Rf.size() * sizeof(float), cudaMemcpyHostToDevice);
                    if (ee != cudaSuccess) return ee;
                }
                ee = lm_gemm_nn_ff(h, scratch, cur, RinvF, rows_n, p, p);
                if (ee != cudaSuccess) return ee;
                ee = cudaDeviceSynchronize();
                if (ee != cudaSuccess) return ee;
                std::swap(cur, scratch);
            }
            return cudaSuccess;
        };

        // 3. subspace iterations
        float* curY = Yf;
        float* scrY = Qf;
        float* curZ = Zf;
        float* scrZ = Qzf;
        dbg_stage = 3;
        for (int it = 0; it < 3; ++it) {
            dbg_stage = 30 + it * 10 + 1;
            e = to_half(Omh, Om, (size_t)Kdim * p);
            if (e != cudaSuccess) return fail(e);
            // Y = Wh * Omh  (V x p)
            e = lm_gemm_nn_hf(h, curY, Wh, Omh, V, p, Kdim);
            if (e != cudaSuccess) return fail(e);
            e = cudaDeviceSynchronize();
            if (e != cudaSuccess) return fail(e);
            dbg_stage = 30 + it * 10 + 2;
            e = orth_cols(curY, scrY, V);
            if (e != cudaSuccess) return fail(e);
            e = to_half(Qh, curY, (size_t)V * p);
            if (e != cudaSuccess) return fail(e);
            dbg_stage = 30 + it * 10 + 3;
            // Z = Wh^T * Qh  (K x p)
            e = lm_gemm_tn_hf(h, curZ, Wh, Qh, Kdim, p, V);
            if (e != cudaSuccess) return fail(e);
            e = cudaDeviceSynchronize();
            if (e != cudaSuccess) return fail(e);
            dbg_stage = 30 + it * 10 + 4;
            // orthonormalize Z in place using Qzf scratch; Gram uses Yd as double buf (K*p <= V*p)
            for (int pass = 0; pass < 2; ++pass) {
                size_t n = (size_t)Kdim * p;
                k_f32_to_f64<<<(unsigned)((n + 255) / 256), 256>>>(Yd, curZ, n);
                e = lm_gemm_tn_dd(h, Gd, Yd, Yd, p, p, Kdim);
                if (e != cudaSuccess) return fail(e);
                e = cudaDeviceSynchronize();
                if (e != cudaSuccess) return fail(e);
                e = cudaMemcpy(Gh.data(), Gd, (size_t)p * p * sizeof(double), cudaMemcpyDeviceToHost);
                if (e != cudaSuccess) return fail(e);
                if (lm_chol_inv(Gh, p, RinvD) != 0) return fail(cudaErrorUnknown);
                {
                    std::vector<float> Rf((size_t)p * p);
                    for (size_t i = 0; i < Rf.size(); ++i) Rf[i] = (float)RinvD[i];
                    e = cudaMemcpy(RinvF, Rf.data(), Rf.size() * sizeof(float), cudaMemcpyHostToDevice);
                    if (e != cudaSuccess) return fail(e);
                }
                e = lm_gemm_nn_ff(h, scrZ, curZ, RinvF, Kdim, p, p);
                if (e != cudaSuccess) return fail(e);
                e = cudaDeviceSynchronize();
                if (e != cudaSuccess) return fail(e);
                std::swap(curZ, scrZ);
            }
            // copy orthonormal Z into Om
            e = cudaMemcpy(Om, curZ, (size_t)Kdim * p * sizeof(float), cudaMemcpyDeviceToDevice);
            if (e != cudaSuccess) return fail(e);
            e = cudaDeviceSynchronize();
            if (e != cudaSuccess) return fail(e);
        }

        dbg_stage = 4;
        // 4. final basis: Y = Wh * Om -> H = Y^T Y -> top r eigenvectors
        e = to_half(Omh, Om, (size_t)Kdim * p);
        if (e != cudaSuccess) return fail(e);
        e = lm_gemm_nn_hf(h, curY, Wh, Omh, V, p, Kdim);
        if (e != cudaSuccess) return fail(e);
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) return fail(e);
        {
            size_t n = (size_t)V * p;
            k_f32_to_f64<<<(unsigned)((n + 255) / 256), 256>>>(Yd, curY, n);
        }
        e = lm_gemm_tn_dd(h, Gd, Yd, Yd, p, p, V);
        if (e != cudaSuccess) return fail(e);
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) return fail(e);
        e = cudaMemcpy(Gh.data(), Gd, (size_t)p * p * sizeof(double), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return fail(e);
        std::vector<double> Vmat;
        lm_jacobi(p, Gh, Vmat, eigw);
        std::vector<int> order(p);
        for (int i = 0; i < p; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return eigw[a] > eigw[b]; });
        // T_r [p, r] double -> float
        std::vector<float> Tr((size_t)p * r);
        for (int j = 0; j < p; ++j)
            for (int i = 0; i < r; ++i)
                Tr[(size_t)j * r + i] = (float)Vmat[(size_t)j * p + order[i]];
        float* TrF = (float*)alloc((size_t)p * r * sizeof(float));
        if (!TrF) return fail(cudaErrorMemoryAllocation);
        e = cudaMemcpy(TrF, Tr.data(), Tr.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return fail(e);
        // OmT? U_Kr [K, r] = Om [K, p] * T_r [p, r]
        e = lm_gemm_nn_ff(h, U_Kr, Om, TrF, Kdim, r, p);
        if (e != cudaSuccess) return fail(e);
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) return fail(e);
        // transpose U_Kr -> Uf [r, K]
        {
            dim3 blk(16, 16);
            dim3 grd((r + 15) / 16, (Kdim + 15) / 16);
            k_transpose_f32<<<grd, blk>>>(Uf, U_Kr, Kdim, r);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return fail(e);
        // Gram of U rows in double: U U^T
        {
            size_t n = (size_t)r * Kdim;
            k_f32_to_f64<<<(unsigned)((n + 255) / 256), 256>>>(Ud, Uf, n);
            e = cudaDeviceSynchronize();
            if (e != cudaSuccess) return fail(e);
            // GUd = U * U^T: use rm_tn with UT? Instead compute via Gram kernel on rows.
            dim3 grd(r, r);
            k_gram_from_rows_d<<<grd, 128>>>(GUd, Ud, r, Kdim);
            e = cudaGetLastError();
            if (e != cudaSuccess) return fail(e);
            e = cudaDeviceSynchronize();
            if (e != cudaSuccess) return fail(e);
        }
        std::vector<double> GUh((size_t)r * r);
        e = cudaMemcpy(GUh.data(), GUd, GUh.size() * sizeof(double), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return fail(e);
        double g2 = 0.0;
        for (int i = 0; i < r; ++i)
            for (int j = 0; j < r; ++j) {
                double dv = GUh[(size_t)i * r + j] - (i == j ? 1.0 : 0.0);
                g2 += dv * dv;
            }
        double g_bound = 4.0 * sqrt(g2) + 1e-12;
        P->g_bound = (float)g_bound;

        dbg_stage = 5;
        // 5. P_f32 = W_bf16 * U^T (FP32 tiled) + P16 SoA + eP
        {
            auto launch_proj = [&](auto rtag) {
                constexpr int RR = decltype(rtag)::value;
                int blocks = (V + 15) / 16;
                k_project_W_U<RR><<<blocks, 256>>>(Pf, P16s, eP, weight, Uf, V);
            };
            switch (r) {
                case 32: launch_proj(std::integral_constant<int, 32>{}); break;
                case 64: launch_proj(std::integral_constant<int, 64>{}); break;
                case 96: launch_proj(std::integral_constant<int, 96>{}); break;
                default: launch_proj(std::integral_constant<int, 128>{}); break;
            }
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return fail(e);
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) return fail(e);

        dbg_stage = 6;
        // 6. P norms
        {
            auto launch_pn = [&](auto rtag) {
                constexpr int RR = decltype(rtag)::value;
                k_p16_norms<RR><<<(V + 127) / 128, 128>>>(P16s, Pnorm, Pnorm1, V);
            };
            switch (r) {
                case 32: launch_pn(std::integral_constant<int, 32>{}); break;
                case 64: launch_pn(std::integral_constant<int, 64>{}); break;
                case 96: launch_pn(std::integral_constant<int, 96>{}); break;
                default: launch_pn(std::integral_constant<int, 128>{}); break;
            }
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return fail(e);

        dbg_stage = 7;
        // 7. residual segment norms R16 SoA
        {
            auto launch_res = [&](auto rtag) {
                constexpr int RR = decltype(rtag)::value;
                k_residual_norms<RR><<<(V + 31) / 32, 256>>>(R16s, weight, P16s, Uf, V, S);
            };
            switch (r) {
                case 32: launch_res(std::integral_constant<int, 32>{}); break;
                case 64: launch_res(std::integral_constant<int, 64>{}); break;
                case 96: launch_res(std::integral_constant<int, 96>{}); break;
                default: launch_res(std::integral_constant<int, 128>{}); break;
            }
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return fail(e);
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) return fail(e);

        dbg_stage = 8;
        // 8. DefectNorm = || P16 * (U U^T) - P_f32 || + eP
        {
            size_t n = (size_t)V * r;
            k_p16_to_double_rows<<<(unsigned)((n + 255) / 256), 256>>>(Pd, P16s, V, r);
            e = lm_gemm_nn_dd(h, Def, Pd, GUd, V, r, r);
            if (e != cudaSuccess) return fail(e);
            e = cudaDeviceSynchronize();
            if (e != cudaSuccess) return fail(e);
            k_defect_row_norm<<<(V + 127) / 128, 128>>>(DefN, Def, Pf, eP, V, r);
            e = cudaGetLastError();
            if (e != cudaSuccess) return fail(e);
            k_finalize_rowscal<<<(V + 127) / 128, 128>>>(rowSc, Pnorm, Pnorm1, DefN, R16s, V, S,
                                                         (float)g_bound);
            e = cudaGetLastError();
            if (e != cudaSuccess) return fail(e);
            e = cudaDeviceSynchronize();
            if (e != cudaSuccess) return fail(e);
        }

        dbg_stage = 9;
        // 9. Persistent buffers
        auto palloc = [&](size_t bytes) -> void* {
            void* q = nullptr;
            if (cudaMalloc(&q, bytes) != cudaSuccess) return nullptr;
            return q;
        };
        P->U = (float*)palloc((size_t)r * Kdim * sizeof(float));
        P->P16 = (__half*)palloc((size_t)r * V * sizeof(__half));
        P->R16 = (__half*)palloc((size_t)S * V * sizeof(__half));
        P->rowScal = (float4*)palloc((size_t)V * sizeof(float4));
        P->ukey = (unsigned*)palloc((size_t)LM_MAX_M * V * sizeof(unsigned));
        P->tau_key = (unsigned*)palloc(LM_MAX_M * sizeof(unsigned));
        P->seed_row = (int*)palloc(LM_MAX_M * sizeof(int));
        P->ids = (int*)palloc((size_t)V * sizeof(int));
        P->count = (int*)palloc(sizeof(int));
        P->seed_top = (unsigned long long*)palloc(LM_MAX_M * sizeof(unsigned long long));
        P->partials = (Top1Pair*)palloc((size_t)LM_MAX_M * P->num_blocks * sizeof(Top1Pair));
        P->u = (float*)palloc((size_t)LM_MAX_M * r * sizeof(float));
        P->eu = (float*)palloc((size_t)LM_MAX_M * r * sizeof(float));
        P->xseg = (float*)palloc((size_t)LM_MAX_M * S * sizeof(float));
        P->tokScal = (float4*)palloc(LM_MAX_M * sizeof(float4));
        if (!P->U || !P->P16 || !P->R16 || !P->rowScal || !P->ukey || !P->tau_key ||
            !P->seed_row || !P->ids || !P->count || !P->seed_top || !P->partials ||
            !P->u || !P->eu || !P->xseg || !P->tokScal)
            return fail(cudaErrorMemoryAllocation);
        e = cudaMemcpy(P->U, Uf, (size_t)r * Kdim * sizeof(float), cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) return fail(e);
        e = cudaMemcpy(P->P16, P16s, (size_t)r * V * sizeof(__half), cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) return fail(e);
        e = cudaMemcpy(P->R16, R16s, (size_t)S * V * sizeof(__half), cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) return fail(e);
        e = cudaMemcpy(P->rowScal, rowSc, (size_t)V * sizeof(float4), cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) return fail(e);
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) return fail(e);

        P->bytes = (size_t)r * Kdim * sizeof(float) + (size_t)r * V * sizeof(__half) +
                   (size_t)S * V * sizeof(__half) + (size_t)V * sizeof(float4) +
                   (size_t)LM_MAX_M * V * sizeof(unsigned) +
                   (size_t)LM_MAX_M * P->num_blocks * sizeof(Top1Pair) +
                   2 * (size_t)LM_MAX_M * r * sizeof(float) +
                   (size_t)LM_MAX_M * S * sizeof(float);

        for (void* q : tmps) cudaFree(q);
        cublasDestroy(h);
        return cudaSuccess;
    }

    template <int R>
    cudaError_t top1_r(const BF* x, Top1Pair* out, int m, int S, cudaStream_t s) {
        Impl* P = p_;
        const int V = P->rows, valid = P->valid, nb = P->num_blocks;
        auto launch_xperp = [&](auto stag) -> cudaError_t {
            constexpr int SS = decltype(stag)::value;
            k_xperp<SS><<<m, 256, 0, s>>>(P->xseg, P->U, x, P->u, P->eu, m, R);
            return cudaGetLastError();
        };
        k_init_state<<<1, 64, 0, s>>>(P->seed_top, P->count);
        int gy = (R + 3) / 4;
        k_u_proj<R><<<dim3(m, gy), 128, 0, s>>>(P->u, P->eu, P->U, x, m);
        cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) return e;
        if (S == 8) e = launch_xperp(std::integral_constant<int, 8>{});
        else if (S == 16) e = launch_xperp(std::integral_constant<int, 16>{});
        else e = launch_xperp(std::integral_constant<int, 32>{});
        if (e != cudaSuccess) return e;
        k_token_metrics<<<m, 256, 0, s>>>(P->tokScal, P->u, P->eu, x, m, R);
        e = cudaGetLastError(); if (e != cudaSuccess) return e;
        static const bool w72_wide = [] {
            const char* v = std::getenv("DSV41_W72_LMHEAD_WIDE");
            return v && v[0] == '1' && !v[1];
        }();
        if (w72_wide && m > 8) {
            aldrise_dsv41::w72_dec::w72_l2_screen_wide_kernel<R, 16, false>
                <<<(V + 255) / 256, 256, 0, s>>>(
                    P->P16, P->R16, P->rowScal, P->u, P->xseg, P->tokScal, nullptr,
                    P->ukey, nullptr, P->seed_top, V, valid, m, S, P->offset);
        } else {
            k_screen<R><<<(V + 255) / 256, 256, 0, s>>>(P->P16, P->R16, P->rowScal, P->u,
                                                        P->xseg, P->tokScal, P->ukey,
                                                        P->seed_top, V, valid, m, S);
        }
        e = cudaGetLastError(); if (e != cudaSuccess) return e;
        const int mt = (m + 15) / 16;
        switch (mt) {
            case 1:
                k_verify_seeds<1><<<1, 256, 0, s>>>(x, P->W, P->seed_top, P->tau_key,
                                                    P->seed_row, valid, m);
                break;
            case 2:
                k_verify_seeds<2><<<1, 256, 0, s>>>(x, P->W, P->seed_top, P->tau_key,
                                                    P->seed_row, valid, m);
                break;
            case 3:
                k_verify_seeds<3><<<1, 256, 0, s>>>(x, P->W, P->seed_top, P->tau_key,
                                                    P->seed_row, valid, m);
                break;
            default:
                k_verify_seeds<4><<<1, 256, 0, s>>>(x, P->W, P->seed_top, P->tau_key,
                                                    P->seed_row, valid, m);
                break;
        }
        e = cudaGetLastError(); if (e != cudaSuccess) return e;
        k_collect<<<(valid + 255) / 256, 256, 0, s>>>(P->ukey, P->tau_key, P->seed_row,
                                                      P->ids, P->count, V, valid, m);
        e = cudaGetLastError(); if (e != cudaSuccess) return e;
        if (w72_wide) {
            switch (mt) {
                case 1:
                    aldrise_dsv41::w72_dec::w72_l2_verify_mma_ef_kernel<1><<<nb, 256, 0, s>>>(
                        x, P->W, P->partials, m, V, valid, nb, P->offset, P->ids, P->count);
                    break;
                case 2:
                    aldrise_dsv41::w72_dec::w72_l2_verify_mma_ef_kernel<2><<<nb, 256, 0, s>>>(
                        x, P->W, P->partials, m, V, valid, nb, P->offset, P->ids, P->count);
                    break;
                case 3:
                    aldrise_dsv41::w72_dec::w72_l2_verify_mma_ef_kernel<3><<<nb, 256, 0, s>>>(
                        x, P->W, P->partials, m, V, valid, nb, P->offset, P->ids, P->count);
                    break;
                default:
                    aldrise_dsv41::w72_dec::w72_l2_verify_mma_ef_kernel<4><<<nb, 256, 0, s>>>(
                        x, P->W, P->partials, m, V, valid, nb, P->offset, P->ids, P->count);
                    break;
            }
        } else {
            switch (mt) {
                case 1:
                    k_verify<1><<<nb, 256, 0, s>>>(x, P->W, P->partials, m, V, valid, nb,
                                                   P->offset, P->ids, P->count);
                    break;
                case 2:
                    k_verify<2><<<nb, 256, 0, s>>>(x, P->W, P->partials, m, V, valid, nb,
                                                   P->offset, P->ids, P->count);
                    break;
                case 3:
                    k_verify<3><<<nb, 256, 0, s>>>(x, P->W, P->partials, m, V, valid, nb,
                                                   P->offset, P->ids, P->count);
                    break;
                default:
                    k_verify<4><<<nb, 256, 0, s>>>(x, P->W, P->partials, m, V, valid, nb,
                                                   P->offset, P->ids, P->count);
                    break;
            }
        }
        e = cudaGetLastError(); if (e != cudaSuccess) return e;
        k_top1_reduce<<<m, 256, 0, s>>>(P->partials, nb, out, m, P->offset);
        return cudaGetLastError();
    }

    cudaError_t top1(const BF* x, Top1Pair* out, int m, cudaStream_t s) {
        if (!p_ || !x || !out || m <= 0 || m > LM_MAX_M) return cudaErrorInvalidValue;
        const int r = p_->rank, S = p_->segs;
        switch (r) {
            case 32: return top1_r<32>(x, out, m, S, s);
            case 64: return top1_r<64>(x, out, m, S, s);
            case 96: return top1_r<96>(x, out, m, S, s);
            case 128: return top1_r<128>(x, out, m, S, s);
            default: return cudaErrorInvalidValue;
        }
    }
};

} // namespace w43lm
} // namespace aldrise_dsv41
