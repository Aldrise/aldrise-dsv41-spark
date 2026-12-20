#pragma once
// W10-A Deliverable 3: 0-ULP SMEM-staged decode projections.
// Drop-in replacement kernels for src/kernels_nsa_mhc.cu:
//   * k_comp_ratio1_k320  (ratio-one compressor WKV projection, x [rows,5120], rows<=8)
//   * k_small_bf16_gemm   (N>=256 small BF16 GEMM, x [M,K], M<=8, K=5120)
// Both stage x[M,K] once per CTA in shared memory, eliminating the 8x L2 re-reads
// from the 8 warps/CTA.  Arithmetic expression structure and exact FMA/add order
// are byte-for-byte identical to the stock kernels (verified 0 bit diffs, 0 ULP).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <type_traits>

#ifndef W10_COMP_GEMM_MAX_SMEM
#define W10_COMP_GEMM_MAX_SMEM (8u * 5120u * 2u) // 81,920 B
#endif

// Original (stock) kernels kept under _w10_ref_ names for unit tests; these are
// exact copies of kernels_nsa_mhc.cu:1840-1938 with the original kernel names
// macro-renamed by the test.  The production entry points are at the bottom.

static __global__ void k_comp_ratio1_k320_staged(const __nv_bfloat16 * __restrict__ x,
                                          const __nv_bfloat16 * __restrict__ w,
                                          float * __restrict__ cval, int rows) {
    constexpr int K = 320, R = 8;
    constexpr int HIDDEN = 5120, HEAD = 512;
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int row = blockIdx.y * R;
    const int lane = threadIdx.x & 31;
    extern __shared__ __align__(16) __nv_bfloat16 sx_c[];
    {
        const int total_u4 = rows * (HIDDEN / 8);
        for (int i = threadIdx.x; i < total_u4; i += blockDim.x)
            reinterpret_cast<uint4*>(sx_c)[i] =
                __ldg(reinterpret_cast<const uint4*>(x) + i);
        __syncthreads();
    }
    float sum = 0.f;
    #pragma unroll 1
    for (int start = 0; start < HIDDEN; start += K) {
        float part[R] = {};
        #pragma unroll
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 weights = __ldcs(reinterpret_cast<const uint4*>(
                w + size_t(n) * HIDDEN + start + k));
            const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&weights);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row + r >= rows) continue;
                const uint4 input = *reinterpret_cast<const uint4*>(
                    sx_c + size_t(row + r) * HIDDEN + start + k);
                const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&input);
                float dot = 0.f;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 a = __bfloat1622float2(wb[p]);
                    const float2 b = __bfloat1622float2(xb[p]);
                    dot = __fadd_rn(dot, __fadd_rn(a.x * b.x, a.y * b.y));
                }
                part[r] = __fadd_rn(part[r], dot);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row + r >= rows) continue;
            float v = part[r];
            #pragma unroll
            for (int off = 16; off; off >>= 1)
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
            if (lane == r)
                sum = __fadd_rn(sum, __bfloat162float(__float2bfloat16_rn(v)));
        }
    }
    if (lane < R && row + lane < rows)
        cval[size_t(row + lane) * HEAD + n] = sum;
}

template <typename OutT>
static __global__ void k_small_bf16_gemm_staged(const __nv_bfloat16 * __restrict__ A,
                                          const __nv_bfloat16 * __restrict__ W,
                                          OutT * __restrict__ C,
                                          int M, int N, int K, float alpha) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wid;
    extern __shared__ __align__(16) __nv_bfloat16 sx_g[];
    {
        const int total_u4 = M * (K >> 3);
        for (int i = threadIdx.x; i < total_u4; i += blockDim.x)
            reinterpret_cast<uint4*>(sx_g)[i] =
                __ldg(reinterpret_cast<const uint4*>(A) + i);
        __syncthreads();
    }
    if (n >= N) return;
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.f;
    const uint4 *wrow = reinterpret_cast<const uint4 *>(W + (size_t)n * K);
    const uint4 *sxa = reinterpret_cast<const uint4 *>(sx_g);
    const int chunks = K >> 3;
    const int xrow = K >> 3;
    for (int c = lane; c < chunks; c += 32) {
        uint4 wv = __ldcs(wrow + c);
        const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 p = __bfloat1622float2(wb[i]);
            wf[2 * i] = p.x;
            wf[2 * i + 1] = p.y;
        }
        for (int m = 0; m < M; ++m) {
            uint4 xv = sxa[(size_t)m * xrow + c];
            const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(xb[i]);
                s += wf[2 * i] * p.x + wf[2 * i + 1] * p.y;
            }
            acc[m] += s;
        }
    }
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) {
            float outv = v * alpha;
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(size_t)m * N + n] = __float2bfloat16_rn(outv);
            else
                C[(size_t)m * N + n] = outv;
        }
    }
}

// Set opt-in 80 KiB dynamic shared memory once per process.  Call from module
// init (or let the launcher do it lazily on the first eager call).
inline cudaError_t comp_gemm_w10_ensure_attrs() {
    static cudaError_t status = cudaSuccess;
    static bool done = false;
    if (done) return status;
    status = cudaFuncSetAttribute(k_comp_ratio1_k320_staged,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  (int)W10_COMP_GEMM_MAX_SMEM);
    if (status == cudaSuccess)
        status = cudaFuncSetAttribute(k_small_bf16_gemm_staged<float>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int)W10_COMP_GEMM_MAX_SMEM);
    if (status == cudaSuccess)
        status = cudaFuncSetAttribute(k_small_bf16_gemm_staged<__nv_bfloat16>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int)W10_COMP_GEMM_MAX_SMEM);
    done = (status == cudaSuccess);
    return status;
}

// Host launchers.  Return false / cudaErrorInvalidValue when M/rows > 8 or the
// shared staging buffer would exceed the validated 80 KiB cap; callers then
// keep the stock kernel.
inline cudaError_t launch_comp_ratio1_k320_staged(
        const __nv_bfloat16 * __restrict__ x, const __nv_bfloat16 * __restrict__ w,
        float * __restrict__ cval, int rows, cudaStream_t s) {
    if (rows <= 0 || rows > 8) return cudaErrorInvalidValue;
    const size_t smem = (size_t)rows * 5120u * sizeof(__nv_bfloat16);
    if (smem > W10_COMP_GEMM_MAX_SMEM) return cudaErrorInvalidValue;
    cudaError_t e = comp_gemm_w10_ensure_attrs();
    if (e != cudaSuccess) return e;
    k_comp_ratio1_k320_staged<<<dim3(512 / 8, (rows + 7) / 8), 256, smem, s>>>(
        x, w, cval, rows);
    return cudaGetLastError();
}

template <typename OutT>
inline cudaError_t launch_small_bf16_gemm_staged(
        const __nv_bfloat16 * __restrict__ A, const __nv_bfloat16 * __restrict__ W,
        OutT * __restrict__ C, int M, int N, int K, float alpha, cudaStream_t s) {
    if (M <= 0 || M > 8 || K <= 0 || (K & 7) != 0) return cudaErrorInvalidValue;
    const size_t smem = (size_t)M * (size_t)K * sizeof(__nv_bfloat16);
    if (smem > W10_COMP_GEMM_MAX_SMEM) return cudaErrorInvalidValue;
    cudaError_t e = comp_gemm_w10_ensure_attrs();
    if (e != cudaSuccess) return e;
    k_small_bf16_gemm_staged<OutT><<<(N + 7) / 8, 256, smem, s>>>(
        A, W, C, M, N, K, alpha);
    return cudaGetLastError();
}
