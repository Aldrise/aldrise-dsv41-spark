#include "dsv41_aldrise.cuh"

#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

namespace aldrise_dsv41 {

namespace {

__constant__ float c_e2m1_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float ref_e4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ uint8_t ref_f32_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint8_t ref_quant_scale(float amax) {
    amax = fmaxf(amax, 1e-4f);
    return float_to_ue8m0_ceil(amax, 1.0f / 448.0f);
}

__device__ __forceinline__ uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__global__ void quant_act_ref_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ x_fp8,
    uint8_t* __restrict__ x_scale,
    int M, int K
) {
    int nb = K / 32;
    int total = M * nb;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g >= total) return;
    int row = g / nb;
    int blk = g - row * nb;
    int idx = row * K + blk * 32 + lane;
    float v = __bfloat162float(x[idx]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    uint8_t sc = ref_quant_scale(amax);
    float sf = ue8m0_to_float(sc);
    x_fp8[idx] = ref_f32_to_e4m3(v / sf);
    if (lane == 0) x_scale[row * nb + blk] = sc;
}

__global__ void tc_fp8_gemm_small_m_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ As,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Ws,
    float* __restrict__ C,
    int M, int N, int K, int splitk, int kpart
) {
    constexpr int KC = 128;
    constexpr int SA_S = KC + 16;
    constexpr int SB_S = KC + 16;
    constexpr int KBL = KC / 32;
    extern __shared__ uint8_t smem[];
    uint8_t* s_A = smem;
    uint8_t* s_B = s_A + 16 * SA_S;
    uint8_t* s_As = s_B + 64 * SB_S;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int t4 = lane & 3;
    int ntiles = N / 64;
    int nt = blockIdx.x % ntiles;
    int sk = blockIdx.x / ntiles;
    int kblocks_total = kpart / 32;
    int kb_n = K / 32;
    int kb_base = sk * kblocks_total;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int col_local = wid * 8 + gid;
    int grow = nt * 64 + col_local;
    int nblk = grow >> 5;

    for (int kk = 0; kk < kblocks_total; kk += KBL) {
        int segs_b = (64 * KC) / 16;
        for (int it = 0; it < (segs_b + 255) / 256; ++it) {
            int idx = it * 256 + tid;
            if (idx < segs_b) {
                int r = idx / (KC / 16);
                int seg = idx - r * (KC / 16);
                int row = nt * 64 + r;
                uint4 v = *reinterpret_cast<const uint4*>(
                    W + (int64_t)row * K + (kb_base + kk) * 32 + seg * 16);
                *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = v;
            }
        }
        int segs_a = (M * KC) / 16;
        for (int it = 0; it < (segs_a + 255) / 256; ++it) {
            int idx = it * 256 + tid;
            if (idx < segs_a) {
                int r = idx / (KC / 16);
                int seg = idx - r * (KC / 16);
                uint4 v = *reinterpret_cast<const uint4*>(
                    A + (int64_t)r * K + (kb_base + kk) * 32 + seg * 16);
                *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = v;
            }
        }
        if (tid < M) {
            int kb0 = kb_base + kk;
            uint32_t v = *reinterpret_cast<const uint32_t*>(As + (int64_t)tid * kb_n + kb0);
            *reinterpret_cast<uint32_t*>(s_As + tid * KBL) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kb = 0; kb < KBL; ++kb) {
            int r0 = gid;
            int r1 = gid + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + t4 * 4);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + t4 * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + 16 + t4 * 4);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + 16 + t4 * 4);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_B + col_local * SB_S + kb * 32 + t4 * 4);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_B + col_local * SB_S + kb * 32 + 16 + t4 * 4);
            uint8_t sa0 = s_As[r0 * KBL + kb];
            uint8_t sa8 = s_As[r1 * KBL + kb];
            uint8_t sa_lane = (t4 & 1) ? sa8 : sa0;
            int kb_g = kb_base + kk + kb;
            uint8_t sb = Ws[(int64_t)nblk * kb_n + kb_g];
            sm12x_mma_m16n8k32_fp8_ue8m0(
                acc0, acc1, acc2, acc3,
                a0, a1, a2, a3, b0, b1, sa_lane, sa_lane, sb);
        }
        __syncthreads();
    }

    int col0 = wid * 8 + 2 * t4;
    int gcol = nt * 64 + col0;
    if (gid < M) {
        float* dst = C + (int64_t)gid * N + gcol;
        if (splitk == 1) {
            dst[0] = acc0;
            dst[1] = acc1;
        } else {
            atomicAdd(dst, acc0);
            atomicAdd(dst + 1, acc1);
        }
    }
    if (gid + 8 < M) {
        float* dst = C + (int64_t)(gid + 8) * N + gcol;
        if (splitk == 1) {
            dst[0] = acc2;
            dst[1] = acc3;
        } else {
            atomicAdd(dst, acc2);
            atomicAdd(dst + 1, acc3);
        }
    }
}

__global__ void naive_fp8_gemm_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ As,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Ws,
    float* __restrict__ C,
    int M, int N, int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int m = idx / N;
    int n = idx - m * N;
    int kb_n = K / 32;
    const uint8_t* arow = A + (int64_t)m * K;
    const uint8_t* as = As + (int64_t)m * kb_n;
    const uint8_t* wrow = W + (int64_t)n * K;
    const uint8_t* ws = Ws + (int64_t)(n >> 5) * kb_n;
    float acc = 0.0f;
    for (int kb = 0; kb < kb_n; ++kb) {
        float sa = ue8m0_to_float(as[kb]);
        float sw = ue8m0_to_float(ws[kb]);
        float sum = 0.0f;
        int base = kb * 32;
        for (int j = 0; j < 32; ++j) {
            float av = ref_e4m3_to_f32(arow[base + j]);
            float wv = ref_e4m3_to_f32(wrow[base + j]);
            sum += av * wv;
        }
        acc += sum * sa * sw;
    }
    C[idx] = acc;
}

__global__ void ref_gate_up_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ topk_idx,
    const uint8_t* __restrict__ w1w,
    const uint8_t* __restrict__ w1s,
    const uint8_t* __restrict__ w3w,
    const uint8_t* __restrict__ w3s,
    float* __restrict__ gate_out,
    float* __restrict__ up_out,
    int Ktopk
) {
    int p = blockIdx.x;
    int m = p / Ktopk;
    int e = topk_idx[p];
    __shared__ uint8_t s_A[5120];
    __shared__ uint8_t s_As[160];
    int tid = threadIdx.x;
    for (int idx = tid; idx < 5120 / 16; idx += 128) {
        uint4 v = *reinterpret_cast<const uint4*>(x_fp8 + (int64_t)m * 5120 + idx * 16);
        *reinterpret_cast<uint4*>(s_A + idx * 16) = v;
    }
    for (int idx = tid; idx < 160; idx += 128) {
        s_As[idx] = x_scale[(int64_t)m * 160 + idx];
    }
    __syncthreads();
    int n = blockIdx.y * 128 + tid;
    if (n >= 768) return;
    const uint8_t* wr1 = w1w + ((int64_t)e * 768 + n) * 2560;
    const uint8_t* ws1 = w1s + ((int64_t)e * 768 + n) * 160;
    const uint8_t* wr3 = w3w + ((int64_t)e * 768 + n) * 2560;
    const uint8_t* ws3 = w3s + ((int64_t)e * 768 + n) * 160;
    float ag = 0.0f;
    float au = 0.0f;
    for (int kb = 0; kb < 160; ++kb) {
        float sa = ue8m0_to_float(s_As[kb]);
        float sg_scale = ue8m0_to_float(ws1[kb]);
        float su_scale = ue8m0_to_float(ws3[kb]);
        float sg = 0.0f;
        float su = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t b1 = wr1[kb * 16 + j];
            uint8_t b3 = wr3[kb * 16 + j];
            int k0 = kb * 32 + j * 2;
            float a0 = ref_e4m3_to_f32(s_A[k0]);
            float a1 = ref_e4m3_to_f32(s_A[k0 + 1]);
            float w10 = c_e2m1_lut[b1 & 15];
            float w11 = c_e2m1_lut[b1 >> 4];
            float w30 = c_e2m1_lut[b3 & 15];
            float w31 = c_e2m1_lut[b3 >> 4];
            sg += a0 * w10 + a1 * w11;
            su += a0 * w30 + a1 * w31;
        }
        ag += sg * sa * sg_scale;
        au += su * sa * su_scale;
    }
    gate_out[(int64_t)p * 768 + n] = ag;
    up_out[(int64_t)p * 768 + n] = au;
}

__global__ void ref_swiglu_quant_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ topk_w,
    uint8_t* __restrict__ inter_fp8,
    uint8_t* __restrict__ inter_scale,
    int pairs
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int total = pairs * 24;
    int g = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g >= total) return;
    int p = g / 24;
    int b = g - p * 24;
    int n = b * 32 + lane;
    float gg = fminf(gate[(int64_t)p * 768 + n], SWIGLU_LIMIT);
    float uu = fminf(fmaxf(up[(int64_t)p * 768 + n], -SWIGLU_LIMIT), SWIGLU_LIMIT);
    float y = (gg / (1.0f + expf(-gg))) * uu * topk_w[p];
    __nv_bfloat16 yb = __float2bfloat16_rn(y);
    float yv = __bfloat162float(yb);
    float amax = fabsf(yv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    uint8_t sc = ref_quant_scale(amax);
    float sf = ue8m0_to_float(sc);
    inter_fp8[(int64_t)p * 768 + n] = ref_f32_to_e4m3(yv / sf);
    if (lane == 0) inter_scale[(int64_t)p * 24 + b] = sc;
}

__global__ void ref_stage2_kernel(
    const uint8_t* __restrict__ inter_fp8,
    const uint8_t* __restrict__ inter_scale,
    const int32_t* __restrict__ topk_idx,
    const uint8_t* __restrict__ w2w,
    const uint8_t* __restrict__ w2s,
    float* __restrict__ pair_out,
    int Ktopk
) {
    int p = blockIdx.x;
    int e = topk_idx[p];
    __shared__ uint8_t s_A[768];
    __shared__ uint8_t s_As[24];
    int tid = threadIdx.x;
    for (int idx = tid; idx < 768 / 16; idx += 128) {
        uint4 v = *reinterpret_cast<const uint4*>(inter_fp8 + (int64_t)p * 768 + idx * 16);
        *reinterpret_cast<uint4*>(s_A + idx * 16) = v;
    }
    if (tid < 24) s_As[tid] = inter_scale[(int64_t)p * 24 + tid];
    __syncthreads();
    int n = blockIdx.y * 128 + tid;
    if (n >= 5120) return;
    const uint8_t* wr = w2w + ((int64_t)e * 5120 + n) * 384;
    const uint8_t* ws = w2s + ((int64_t)e * 5120 + n) * 24;
    float acc = 0.0f;
    for (int kb = 0; kb < 24; ++kb) {
        float sa = ue8m0_to_float(s_As[kb]);
        float sw = ue8m0_to_float(ws[kb]);
        float sum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t b = wr[kb * 16 + j];
            int k0 = kb * 32 + j * 2;
            float a0 = ref_e4m3_to_f32(s_A[k0]);
            float a1 = ref_e4m3_to_f32(s_A[k0 + 1]);
            float w0 = c_e2m1_lut[b & 15];
            float w1 = c_e2m1_lut[b >> 4];
            sum += a0 * w0 + a1 * w1;
        }
        acc += sum * sa * sw;
    }
    pair_out[(int64_t)p * 5120 + n] = acc;
}

__global__ void ref_add_routed_kernel(
    const float* __restrict__ pair_out,
    float* __restrict__ out,
    int M, int Ktopk
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * 5120) return;
    int m = idx / 5120;
    int n = idx - m * 5120;
    float acc = out[idx];
    for (int k = 0; k < Ktopk; ++k) {
        acc += pair_out[(int64_t)(m * Ktopk + k) * 5120 + n];
    }
    out[idx] = acc;
}

__global__ void ref_shared_swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float g = fminf(gate[idx], SWIGLU_LIMIT);
    float u = fminf(fmaxf(up[idx], -SWIGLU_LIMIT), SWIGLU_LIMIT);
    float y = (g / (1.0f + expf(-g))) * u;
    out[idx] = __float2bfloat16_rn(y);
}

__global__ void fill_fp4_kernel(
    uint8_t* __restrict__ w,
    uint8_t* __restrict__ sc,
    size_t n_vec16,
    uint32_t seed
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec16) return;
    uint32_t h = hash32((uint32_t)idx * 2654435761u ^ seed);
    uint4 v;
    v.x = hash32(h ^ 0x1234567u);
    v.y = hash32(h ^ 0x89abcdefu);
    v.z = hash32(v.x ^ 0x55aa55aau);
    v.w = hash32(v.y ^ 0x0f0f0f0fu);
    reinterpret_cast<uint4*>(w)[idx] = v;
    uint32_t hs = hash32((uint32_t)idx * 0x9e3779b9u ^ (seed + 77u));
    sc[idx] = (uint8_t)(118u + (hs % 5u));
}

__global__ void fill_fp8_weight_kernel(
    uint8_t* __restrict__ w,
    size_t n_bytes,
    uint32_t seed
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bytes) return;
    uint32_t h = hash32((uint32_t)idx ^ seed);
    uint32_t sign = (h >> 7) & 1u;
    uint32_t exp = 3u + ((h >> 4) & 3u);
    uint32_t mant = h & 7u;
    w[idx] = (uint8_t)((sign << 7) | (exp << 3) | mant);
}

__global__ void fill_fp8_scale_kernel(
    uint8_t* __restrict__ sc,
    size_t n_bytes,
    uint32_t seed
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bytes) return;
    uint32_t h = hash32((uint32_t)idx * 0x85ebca6bu ^ seed);
    sc[idx] = (uint8_t)(121u + (h % 4u));
}

__global__ void make_corr_x_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int M, int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K) return;
    int m = idx / K;
    int k = idx - m * K;
    float v = __bfloat162float(src[k]);
    float s = 1.0f - 0.002f * (float)m;
    dst[idx] = __float2bfloat16_rn(v * s);
}

__nv_bfloat16 host_f2bf(float f) {
    return __float2bfloat16_rn(f);
}

} // namespace

struct Fp8GemmWorkspace::Impl {
    int max_rows = 0;
    int max_k = 0;
    uint8_t* fp8 = nullptr;
    uint8_t* scale = nullptr;
    cublasHandle_t cublas = nullptr;
};

Fp8GemmWorkspace::Fp8GemmWorkspace() : impl_(nullptr), bytes_(0) {}

Fp8GemmWorkspace::~Fp8GemmWorkspace() { shutdown(); }

cudaError_t Fp8GemmWorkspace::init(int max_rows, int max_k, int max_n) {
    if (impl_) shutdown();
    Fp8GemmWorkspace::Impl* im = new Fp8GemmWorkspace::Impl();
    im->max_rows = max_rows;
    im->max_k = max_k;
    size_t b = 0;
    cudaError_t err = cudaMalloc((void**)&im->fp8, (size_t)max_rows * max_k);
    if (err != cudaSuccess) { delete im; return err; }
    b += (size_t)max_rows * max_k;
    err = cudaMalloc((void**)&im->scale, (size_t)max_rows * (max_k / 32 + 1));
    if (err != cudaSuccess) { cudaFree(im->fp8); delete im; return err; }
    b += (size_t)max_rows * (max_k / 32 + 1);
    {
        cublasStatus_t cst = cublasCreate(&im->cublas);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            cudaFree(im->fp8); cudaFree(im->scale); delete im; return cudaErrorUnknown;
        }
    }
    impl_ = im;
    bytes_ = b;
    (void)max_n;
    return cudaSuccess;
}

void Fp8GemmWorkspace::shutdown() {
    if (!impl_) return;
    Fp8GemmWorkspace::Impl* im = impl_;
    if (im->cublas) cublasDestroy(im->cublas);
    cudaFree(im->fp8);
    cudaFree(im->scale);
    delete im;
    impl_ = nullptr;
    bytes_ = 0;
}

size_t Fp8GemmWorkspace::lt_packed_scale_bytes(int rows, int cols) {
    return (size_t)((rows + 31) / 32) * ((cols + 31) / 32);
}

cudaError_t Fp8GemmWorkspace::pack_weight_scales_for_lt(
    const uint8_t* raw_scales, uint8_t* dst_lt_scales, int rows, int cols, cudaStream_t s
) {
    size_t n = lt_packed_scale_bytes(rows, cols);
    if (n == 0) return cudaSuccess;
    return cudaMemcpyAsync(dst_lt_scales, raw_scales, n, cudaMemcpyDeviceToDevice, s);
}

cudaError_t Fp8GemmWorkspace::quantize_act(
    const __nv_bfloat16* x_bf16, uint8_t* x_fp8, uint8_t* x_ue8m0,
    int M, int K, cudaStream_t s
) {
    int total_blocks = M * (K / 32);
    int blocks = (total_blocks + 7) / 8;
    quant_act_ref_kernel<<<blocks, 256, 0, s>>>(x_bf16, x_fp8, x_ue8m0, M, K);
    return cudaSuccess;
}

cudaError_t Fp8GemmWorkspace::quantize_inplace_fp8_grid(
    __nv_bfloat16* x, int M, int K, cudaStream_t s
) {
    (void)x; (void)M; (void)K; (void)s;
    return cudaSuccess;
}

cudaError_t Fp8GemmWorkspace::gemm_bf16_out(
    const __nv_bfloat16* x, const Fp8Block32Mat& w, __nv_bfloat16* y, int M, cudaStream_t s
) {
    (void)x; (void)w; (void)y; (void)M; (void)s;
    return cudaErrorNotSupported;
}

cudaError_t Fp8GemmWorkspace::gemm_f32_out(
    const __nv_bfloat16* x, const Fp8Block32Mat& w, float* y, int M, cudaStream_t s
) {
    if (!impl_) return cudaErrorInvalidValue;
    Fp8GemmWorkspace::Impl* im = impl_;
    int K = w.cols;
    int N = w.rows;
    int total_blocks = M * (K / 32);
    int qb = (total_blocks + 7) / 8;
    quant_act_ref_kernel<<<qb, 256, 0, s>>>(x, im->fp8, im->scale, M, K);
    if (M <= 16 && (N % 64) == 0 && K % 256 == 0) {
        int splitk = 1;
        if (K == 5120) splitk = 8;
        else if (K == 768) splitk = 3;
        else if (K % 512 == 0) splitk = 4;
        int kpart = K / splitk;
        if (kpart % 128 != 0) { splitk = 1; kpart = K; }
        if (splitk > 1) cudaMemsetAsync(y, 0, (size_t)M * N * sizeof(float), s);
        int blocks = (N / 64) * splitk;
        size_t smem = (size_t)16 * (128 + 16) + 64 * (128 + 16) + 16 * 4;
        tc_fp8_gemm_small_m_kernel<<<blocks, 256, smem, s>>>(
            im->fp8, im->scale, w.weight, w.scale, y, M, N, K, splitk, kpart);
    } else {
        int total_out = M * N;
        int blocks = (total_out + 255) / 256;
        naive_fp8_gemm_kernel<<<blocks, 256, 0, s>>>(
            im->fp8, im->scale, w.weight, w.scale, y, M, N, K);
    }
    return cudaSuccess;
}

cudaError_t Fp8GemmWorkspace::grouped_woa_bf16(
    const __nv_bfloat16* x, const Fp8Block32Mat& wo_a, __nv_bfloat16* y,
    int M, int g_local, cudaStream_t s
) {
    (void)x; (void)wo_a; (void)y; (void)M; (void)g_local; (void)s;
    return cudaErrorNotSupported;
}

cudaError_t Fp8GemmWorkspace::head_top1(
    const __nv_bfloat16* x, const Fp8Block32Mat& head_tp, float* logits_scratch,
    Top1Pair* out_local_top1, int M, int vocab_offset, int valid_rows_in_shard, cudaStream_t s
) {
    (void)x; (void)head_tp; (void)logits_scratch; (void)out_local_top1;
    (void)M; (void)vocab_offset; (void)valid_rows_in_shard; (void)s;
    return cudaErrorNotSupported;
}

cublasHandle_t Fp8GemmWorkspace::cublas() const {
    if (!impl_) return nullptr;
    return reinterpret_cast<const Fp8GemmWorkspace::Impl*>(impl_)->cublas;
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

} // namespace aldrise_dsv41

using namespace aldrise_dsv41;

int main(int argc, char** argv) {
    bool bench_only = (argc > 1 && std::strcmp(argv[1], "bench") == 0);
    cudaSetDevice(0);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    printf("GB10 SMs: %d\n", sms);

    const int E = 384;
    const int Ktopk = 6;
    const int H = 5120;
    const int I = MOE_INTER_TP;
    const int MAX_M = 1024;

    size_t w1_bytes = (size_t)E * I * (H / 2);
    size_t w1_sc = (size_t)E * I * (H / 32);
    size_t w2_bytes = (size_t)E * H * (I / 2);
    size_t w2_sc = (size_t)E * H * (I / 32);

    uint8_t *d_w1, *d_w1s, *d_w3, *d_w3s, *d_w2, *d_w2s;
    cudaMalloc(&d_w1, w1_bytes);
    cudaMalloc(&d_w1s, w1_sc);
    cudaMalloc(&d_w3, w1_bytes);
    cudaMalloc(&d_w3s, w1_sc);
    cudaMalloc(&d_w2, w2_bytes);
    cudaMalloc(&d_w2s, w2_sc);

    {
        size_t nv = w1_bytes / 16;
        int blocks = (int)((nv + 255) / 256);
        fill_fp4_kernel<<<blocks, 256>>>(d_w1, d_w1s, nv, 0x11111111u);
        fill_fp4_kernel<<<blocks, 256>>>(d_w3, d_w3s, nv, 0x22222222u);
        size_t nv2 = w2_bytes / 16;
        int blocks2 = (int)((nv2 + 255) / 256);
        fill_fp4_kernel<<<blocks2, 256>>>(d_w2, d_w2s, nv2, 0x33333333u);
    }

    auto make_fp8_mat = [&](int rows, int cols, uint32_t seed) {
        uint8_t* w = nullptr;
        uint8_t* sc = nullptr;
        size_t wb = (size_t)rows * cols;
        size_t sb = (size_t)((rows + 31) / 32) * ((cols + 31) / 32);
        cudaMalloc(&w, wb);
        cudaMalloc(&sc, sb);
        int bw = (int)((wb + 255) / 256);
        int bs = (int)((sb + 255) / 256);
        fill_fp8_weight_kernel<<<bw, 256>>>(w, wb, seed);
        fill_fp8_scale_kernel<<<bs, 256>>>(sc, sb, seed + 99u);
        Fp8Block32Mat m;
        m.weight = w;
        m.scale = sc;
        m.rows = rows;
        m.cols = cols;
        return m;
    };
    Fp8Block32Mat sh_w1 = make_fp8_mat(I, H, 0x44440001u);
    Fp8Block32Mat sh_w3 = make_fp8_mat(I, H, 0x44440002u);
    Fp8Block32Mat sh_w2 = make_fp8_mat(H, I, 0x44440003u);

    std::mt19937 rng(1234567u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> gd(0.0f, 0.04f);
    std::vector<__nv_bfloat16> h_gate_w((size_t)E * H);
    std::vector<float> h_bias(E);
    for (auto& v : h_gate_w) v = host_f2bf(gd(rng) * 1.25f);
    for (auto& v : h_bias) v = gd(rng) * 0.5f;
    __nv_bfloat16* d_gate_w = nullptr;
    float* d_bias = nullptr;
    cudaMalloc(&d_gate_w, (size_t)E * H * sizeof(__nv_bfloat16));
    cudaMalloc(&d_bias, (size_t)E * sizeof(float));
    cudaMemcpy(d_gate_w, h_gate_w.data(), (size_t)E * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias.data(), (size_t)E * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<__nv_bfloat16> h_x((size_t)MAX_M * H);
    for (auto& v : h_x) v = host_f2bf(nd(rng));
    __nv_bfloat16* d_x = nullptr;
    cudaMalloc(&d_x, (size_t)MAX_M * H * sizeof(__nv_bfloat16));
    cudaMemcpy(d_x, h_x.data(), (size_t)MAX_M * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    LayerMoeWeights moe;
    moe.gate_weight = d_gate_w;
    moe.gate_bias = d_bias;
    moe.gate_bias_vl = nullptr;
    moe.num_experts = E;
    moe.topk = Ktopk;
    moe.shared_w1 = sh_w1;
    moe.shared_w3 = sh_w3;
    moe.shared_w2 = sh_w2;
    moe.routed.w1_weight = d_w1;
    moe.routed.w1_scale = d_w1s;
    moe.routed.w3_weight = d_w3;
    moe.routed.w3_scale = d_w3s;
    moe.routed.w2_weight = d_w2;
    moe.routed.w2_scale = d_w2s;
    moe.routed.num_experts = E;
    moe.routed.inter_dim = I;
    moe.routed.hidden_dim = H;

    Mxfp4MoeWorkspace moe_ws;
    Fp8GemmWorkspace fp8_ws;
    if (moe_ws.init(MAX_M) != cudaSuccess) { printf("moe init fail\n"); return 1; }
    if (fp8_ws.init(MAX_M, 15360, 32768) != cudaSuccess) { printf("fp8 init fail\n"); return 1; }

    cublasHandle_t ref_cublas = nullptr;
    cublasCreate(&ref_cublas);

    if (!bench_only) {
    int Ms[4] = {1, 6, 64, 1024};
    for (int mi = 0; mi < 4; ++mi) {
        int M = Ms[mi];
        int pairs = M * Ktopk;
        float* d_out_mod = nullptr;
        cudaMalloc(&d_out_mod, (size_t)M * H * sizeof(float));
        cudaMemset(d_out_mod, 0, (size_t)M * H * sizeof(float));

        cudaError_t err = moe_ws.forward_tp3(d_x, moe, fp8_ws, d_out_mod, M, 0);
        cudaError_t sync = cudaDeviceSynchronize();
        if (err != cudaSuccess || sync != cudaSuccess) {
            printf("M=%d forward error %s / %s\n", M, cudaGetErrorString(err), cudaGetErrorString(sync));
            return 1;
        }

        float* d_logits = nullptr;
        cudaMalloc(&d_logits, (size_t)M * E * sizeof(float));
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(ref_cublas, 0);
        cublasStatus_t cst = cublasGemmEx(
            ref_cublas, CUBLAS_OP_T, CUBLAS_OP_N, E, M, H, &alpha,
            d_gate_w, CUDA_R_16BF, H, d_x, CUDA_R_16BF, H,
            &beta, d_logits, CUDA_R_32F, E,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (cst != CUBLAS_STATUS_SUCCESS) { printf("ref cublas fail\n"); return 1; }
        cudaDeviceSynchronize();
        std::vector<float> h_logits((size_t)M * E);
        cudaMemcpy(h_logits.data(), d_logits, (size_t)M * E * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_logits);

        std::vector<int32_t> h_idx(pairs);
        std::vector<float> h_w(pairs);
        for (int m = 0; m < M; ++m) {
            std::vector<float> score(E);
            std::vector<float> key(E);
            for (int e = 0; e < E; ++e) {
                float z = h_logits[(size_t)m * E + e];
                float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
                score[e] = std::sqrt(sp);
                key[e] = score[e] + h_bias[e];
            }
            float chosen_s[6];
            int chosen_e[6];
            for (int k = 0; k < Ktopk; ++k) {
                float best = -INFINITY;
                int be = -1;
                for (int e = 0; e < E; ++e) {
                    if (key[e] > best || (key[e] == best && (be < 0 || e < be))) {
                        best = key[e];
                        be = e;
                    }
                }
                chosen_e[k] = be;
                chosen_s[k] = score[be];
                key[be] = -INFINITY;
            }
            float sum = 0.0f;
            for (int k = 0; k < Ktopk; ++k) sum += chosen_s[k];
            float inv = ROUTED_SCALE_FACTOR / (sum + 1e-20f);
            for (int k = 0; k < Ktopk; ++k) {
                h_idx[m * Ktopk + k] = chosen_e[k];
                h_w[m * Ktopk + k] = chosen_s[k] * inv;
            }
        }
        int32_t* d_idx = nullptr;
        float* d_w = nullptr;
        cudaMalloc(&d_idx, (size_t)pairs * sizeof(int32_t));
        cudaMalloc(&d_w, (size_t)pairs * sizeof(float));
        cudaMemcpy(d_idx, h_idx.data(), (size_t)pairs * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), (size_t)pairs * sizeof(float), cudaMemcpyHostToDevice);

        uint8_t* d_xfp8 = nullptr;
        uint8_t* d_xsc = nullptr;
        cudaMalloc(&d_xfp8, (size_t)M * H);
        cudaMalloc(&d_xsc, (size_t)M * (H / 32));
        fp8_ws.quantize_act(d_x, d_xfp8, d_xsc, M, H, 0);

        float *d_gate = nullptr, *d_up = nullptr;
        cudaMalloc(&d_gate, (size_t)pairs * I * sizeof(float));
        cudaMalloc(&d_up, (size_t)pairs * I * sizeof(float));
        dim3 grid1(pairs, I / 128);
        ref_gate_up_kernel<<<grid1, 128>>>(
            d_xfp8, d_xsc, d_idx, d_w1, d_w1s, d_w3, d_w3s, d_gate, d_up, Ktopk);

        uint8_t* d_ifp8 = nullptr;
        uint8_t* d_isc = nullptr;
        cudaMalloc(&d_ifp8, (size_t)pairs * I);
        cudaMalloc(&d_isc, (size_t)pairs * (I / 32));
        int sw_blocks = (pairs * 24 + 7) / 8;
        ref_swiglu_quant_kernel<<<sw_blocks, 256>>>(
            d_gate, d_up, d_w, d_ifp8, d_isc, pairs);

        float* d_pair_out = nullptr;
        cudaMalloc(&d_pair_out, (size_t)pairs * H * sizeof(float));
        dim3 grid2(pairs, H / 128);
        ref_stage2_kernel<<<grid2, 128>>>(
            d_ifp8, d_isc, d_idx, d_w2, d_w2s, d_pair_out, Ktopk);

        float* d_ref = nullptr;
        cudaMalloc(&d_ref, (size_t)M * H * sizeof(float));
        cudaMemset(d_ref, 0, (size_t)M * H * sizeof(float));
        float* d_sh_gate = nullptr;
        float* d_sh_up = nullptr;
        __nv_bfloat16* d_sh_inter = nullptr;
        cudaMalloc(&d_sh_gate, (size_t)M * I * sizeof(float));
        cudaMalloc(&d_sh_up, (size_t)M * I * sizeof(float));
        cudaMalloc(&d_sh_inter, (size_t)M * I * sizeof(__nv_bfloat16));
        fp8_ws.gemm_f32_out(d_x, moe.shared_w1, d_sh_gate, M, 0);
        fp8_ws.gemm_f32_out(d_x, moe.shared_w3, d_sh_up, M, 0);
        int shw_blocks = (M * I + 255) / 256;
        ref_shared_swiglu_kernel<<<shw_blocks, 256>>>(d_sh_gate, d_sh_up, d_sh_inter, M * I);
        fp8_ws.gemm_f32_out(d_sh_inter, moe.shared_w2, d_ref, M, 0);
        int add_blocks = (M * H + 255) / 256;
        ref_add_routed_kernel<<<add_blocks, 256>>>(d_pair_out, d_ref, M, Ktopk);
        cudaDeviceSynchronize();
        cudaError_t rerr = cudaGetLastError();
        if (rerr != cudaSuccess) {
            printf("M=%d ref error %s\n", M, cudaGetErrorString(rerr));
            return 1;
        }

        std::vector<float> h_mod((size_t)M * H);
        std::vector<float> h_ref((size_t)M * H);
        cudaMemcpy(h_mod.data(), d_out_mod, (size_t)M * H * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ref.data(), d_ref, (size_t)M * H * sizeof(float), cudaMemcpyDeviceToHost);
        double cos = cosine_sim(h_mod, h_ref);
        double max_abs = 0.0;
        for (size_t i = 0; i < h_mod.size(); ++i) {
            double d = std::fabs((double)h_mod[i] - (double)h_ref[i]);
            if (d > max_abs) max_abs = d;
        }
        printf("M=%4d cos_sim=%.8f max_abs_diff=%.6g\n", M, cos, max_abs);
        cudaFree(d_out_mod);
        cudaFree(d_idx);
        cudaFree(d_w);
        cudaFree(d_xfp8);
        cudaFree(d_xsc);
        cudaFree(d_gate);
        cudaFree(d_up);
        cudaFree(d_ifp8);
        cudaFree(d_isc);
        cudaFree(d_pair_out);
        cudaFree(d_ref);
        cudaFree(d_sh_gate);
        cudaFree(d_sh_up);
        cudaFree(d_sh_inter);
    }

    }

    {
        int graph_Ms[2] = {6, 16};
        for (int gi = 0; gi < 2; ++gi) {
            const int M = graph_Ms[gi];
            float* d_eager = nullptr;
            float* d_graph = nullptr;
            cudaMalloc(&d_eager, (size_t)M * H * sizeof(float));
            cudaMalloc(&d_graph, (size_t)M * H * sizeof(float));
            cudaMemset(d_eager, 0, (size_t)M * H * sizeof(float));
            cudaMemset(d_graph, 0, (size_t)M * H * sizeof(float));
            moe_ws.forward_tp3(d_x, moe, fp8_ws, d_eager, M, 0);
            cudaDeviceSynchronize();

            cudaStream_t cap_stream = nullptr;
            cudaStreamCreate(&cap_stream);
            moe_ws.forward_tp3(d_x, moe, fp8_ws, d_graph, M, cap_stream);
            cudaStreamSynchronize(cap_stream);
            cudaMemset(d_graph, 0, (size_t)M * H * sizeof(float));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;
            cudaError_t ce = cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal);
            if (ce != cudaSuccess) { printf("begin capture fail %s\n", cudaGetErrorString(ce)); return 1; }
            moe_ws.forward_tp3(d_x, moe, fp8_ws, d_graph, M, cap_stream);
            ce = cudaStreamEndCapture(cap_stream, &graph);
            if (ce != cudaSuccess) { printf("end capture fail %s\n", cudaGetErrorString(ce)); return 1; }
            ce = cudaGraphInstantiate(&graph_exec, graph, 0);
            if (ce != cudaSuccess) { printf("instantiate fail %s\n", cudaGetErrorString(ce)); return 1; }
            ce = cudaGraphLaunch(graph_exec, cap_stream);
            if (ce != cudaSuccess) { printf("graph launch fail %s\n", cudaGetErrorString(ce)); return 1; }
            cudaStreamSynchronize(cap_stream);
            cudaError_t ge = cudaGetLastError();
            if (ge != cudaSuccess) { printf("graph replay error %s\n", cudaGetErrorString(ge)); return 1; }
            std::vector<float> he((size_t)M * H), hg((size_t)M * H);
            cudaMemcpy(he.data(), d_eager, (size_t)M * H * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hg.data(), d_graph, (size_t)M * H * sizeof(float), cudaMemcpyDeviceToHost);
            double cos = cosine_sim(he, hg);
            printf("GRAPH M=%d replay cos_sim=%.8f\n", M, cos);
            if (cos < 0.9999) { printf("graph parity fail\n"); return 1; }
            cudaGraphExecDestroy(graph_exec);
            cudaGraphDestroy(graph);
            cudaStreamDestroy(cap_stream);
            cudaFree(d_eager);
            cudaFree(d_graph);
        }
    }

    if (bench_only) {
        std::vector<int32_t> uni_idx;
        for (int m = 0; m < 6; ++m) {
            std::vector<float> score(E), key(E);
            for (int e = 0; e < E; ++e) {
                double dot = 0.0;
                for (int k = 0; k < H; ++k) {
                    float xv = __bfloat162float(h_x[(size_t)m * H + k]);
                    float wv = __bfloat162float(h_gate_w[(size_t)e * H + k]);
                    dot += (double)xv * wv;
                }
                float z = (float)dot;
                float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
                score[e] = std::sqrt(sp);
                key[e] = score[e] + h_bias[e];
            }
            for (int kk = 0; kk < Ktopk; ++kk) {
                float best = -INFINITY; int be = -1;
                for (int e = 0; e < E; ++e) {
                    if (key[e] > best) { best = key[e]; be = e; }
                }
                key[be] = -INFINITY;
                uni_idx.push_back(be);
            }
        }
        std::sort(uni_idx.begin(), uni_idx.end());
        int uniq = (int)(std::unique(uni_idx.begin(), uni_idx.end()) - uni_idx.begin());
        printf("M=6 uniform-random routing: unique_experts=%d pairs=%d\n", uniq, 36);
    }

    {
        const int M = 6;
        float* d_bench = nullptr;
        cudaMalloc(&d_bench, (size_t)M * H * sizeof(float));
        for (int i = 0; i < 5; ++i) {
            moe_ws.forward_tp3(d_x, moe, fp8_ws, d_bench, M, 0);
        }
        cudaDeviceSynchronize();
        const int iters = 30;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0, 0);
        for (int i = 0; i < iters; ++i) {
            moe_ws.forward_tp3(d_x, moe, fp8_ws, d_bench, M, 0);
        }
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        printf("BENCH M=6: %.2f us/layer (target < 650 us)\n", ms * 1000.0f / iters);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_bench);
    }

    {
        const int M = 6;
        __nv_bfloat16* d_x_corr = nullptr;
        cudaMalloc(&d_x_corr, (size_t)M * H * sizeof(__nv_bfloat16));
        int total = M * H;
        make_corr_x_kernel<<<(total + 255) / 256, 256>>>(d_x, d_x_corr, M, H);
        float* d_bench = nullptr;
        cudaMalloc(&d_bench, (size_t)M * H * sizeof(float));
        for (int i = 0; i < 5; ++i) {
            moe_ws.forward_tp3(d_x_corr, moe, fp8_ws, d_bench, M, 0);
        }
        cudaDeviceSynchronize();
        const int iters = 30;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0, 0);
        for (int i = 0; i < iters; ++i) {
            moe_ws.forward_tp3(d_x_corr, moe, fp8_ws, d_bench, M, 0);
        }
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        printf("BENCH M=6 correlated-verify batch: %.2f us/layer\n", ms * 1000.0f / iters);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_bench);
        cudaFree(d_x_corr);
    }

    cublasDestroy(ref_cublas);
    moe_ws.shutdown();
    fp8_ws.shutdown();
    cudaFree(d_w1); cudaFree(d_w1s);
    cudaFree(d_w3); cudaFree(d_w3s);
    cudaFree(d_w2); cudaFree(d_w2s);
    cudaFree((void*)sh_w1.weight); cudaFree((void*)sh_w1.scale);
    cudaFree((void*)sh_w3.weight); cudaFree((void*)sh_w3.scale);
    cudaFree((void*)sh_w2.weight); cudaFree((void*)sh_w2.scale);
    cudaFree(d_gate_w);
    cudaFree(d_bias);
    cudaFree(d_x);
    return 0;
}
