#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

namespace aldrise_dsv41::mhc_detail {
constexpr int kMhc = 4, kDim = 5120, kStream = kMhc * kDim, kMix = (2 + kMhc) * kMhc;

__global__ void init_identity_pre_mix_kernel(float* pre_mix, int M) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M) { float* p = pre_mix + m * kMhc; p[0] = 1.f; p[1] = p[2] = p[3] = 0.f; }
}
inline void launch_init_identity_pre_mix(float* pre_mix, int M, cudaStream_t s) {
    if (M > 0) init_identity_pre_mix_kernel<<<(M + 255) / 256, 256, 0, s>>>(pre_mix, M);
}

// Split-K=4 tiled 64-row x 8-col shared-memory prefill mHC projection (384..768 CTAs saturating all 48 SMs,
// 4x fewer barriers, and fused row sum-of-squares eliminating mhc_rms_rows_kernel!).
__global__ __launch_bounds__(256)
void mhc_mixes_tiled64_split4_kernel(const __nv_bfloat16* __restrict__ h_stream,
                                     const float* __restrict__ hc_fn,
                                     float* __restrict__ d_rms_partial,
                                     float* __restrict__ d_mix_partial, int M) {
    constexpr int kSplitK = 4;
    constexpr int kChunk = kStream / kSplitK; // 5120
    const int j0 = blockIdx.x * 8;            // 0, 8, 16
    const int m0 = blockIdx.y * 64;
    const int sk = blockIdx.z;                // 0..3
    const int k_begin = sk * kChunk;
    const int k_end = k_begin + kChunk;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;                // 0..7 -> output col j = j0 + warp
    const int lane = tid & 31;                // 0..31 -> rows m0 + lane and m0 + lane + 32

    __shared__ float s_h[64][65];
    __shared__ float s_fn[8][65];

    float acc0 = 0.f;
    float acc1 = 0.f;
    float sq_r0 = 0.f;
    float sq_r1 = 0.f;

    for (int k0 = k_begin; k0 < k_end; k0 += 64) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u * 256 + tid;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int gm = m0 + r;
            float4 hv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gm < M) {
                hv = __ldg(reinterpret_cast<const float4*>(
                    h_stream + (size_t)gm * kStream + k0 + c8));
            }
            const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&hv);
            float lsq = 0.f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 hf = __bfloat1622float2(hh[q]);
                s_h[c8 + 2 * q + 0][r] = hf.x;
                s_h[c8 + 2 * q + 1][r] = hf.y;
                if (blockIdx.x == 0) lsq += hf.x * hf.x + hf.y * hf.y;
            }
            if (blockIdx.x == 0) {
                if (u == 0) sq_r0 += lsq;
                else        sq_r1 += lsq;
            }
        }
        if (tid < 128) {
            const int c = tid >> 4;
            const int k4 = (tid & 15) << 2;
            const int gj = j0 + c;
            float4 fv = (gj < kMix)
                ? __ldg(reinterpret_cast<const float4*>(hc_fn + (size_t)gj * kStream + k0 + k4))
                : make_float4(0.f, 0.f, 0.f, 0.f);
            s_fn[c][k4 + 0] = fv.x;
            s_fn[c][k4 + 1] = fv.y;
            s_fn[c][k4 + 2] = fv.z;
            s_fn[c][k4 + 3] = fv.w;
        }
        __syncthreads();

        #pragma unroll 16
        for (int k = 0; k < 64; ++k) {
            const float fv = s_fn[warp][k];
            acc0 = fmaf(s_h[k][lane],      fv, acc0);
            acc1 = fmaf(s_h[k][lane + 32], fv, acc1);
        }
        __syncthreads();
    }

    if (blockIdx.x == 0 && d_rms_partial) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sq_r0 += __shfl_xor_sync(0xffffffffu, sq_r0, off);
            sq_r1 += __shfl_xor_sync(0xffffffffu, sq_r1, off);
        }
        if ((tid & 7) == 0) {
            const int r0 = tid >> 3;
            const int r1 = r0 + 32;
            if (m0 + r0 < M) d_rms_partial[(size_t)sk * M + (m0 + r0)] = sq_r0;
            if (m0 + r1 < M) d_rms_partial[(size_t)sk * M + (m0 + r1)] = sq_r1;
        }
    }

    const int gj = j0 + warp;
    if (gj < kMix && d_mix_partial) {
        if (m0 + lane < M) {
            d_mix_partial[((size_t)sk * M + (m0 + lane)) * kMix + gj] = acc0;
        }
        if (m0 + lane + 32 < M) {
            d_mix_partial[((size_t)sk * M + (m0 + lane + 32)) * kMix + gj] = acc1;
        }
    }
}

__global__ void mhc_mixes_split8_kernel(const __nv_bfloat16* __restrict__ h_stream, const float* __restrict__ hc_fn,
                                        float* __restrict__ d_rms_partial, float* __restrict__ d_mix_partial, int M) {
    constexpr int kSplitK = 8;
    constexpr int kSplitElems = kStream / kSplitK;
    constexpr int kSplitVec = (kStream / 8) / kSplitK;
    const int m = blockIdx.y, sk = blockIdx.z, j0 = blockIdx.x * 4, tid = threadIdx.x;
    const int base_v = sk * kSplitVec;
    const float4* hrow = reinterpret_cast<const float4*>(h_stream + (size_t)m * kStream);
    const float4* fn0 = reinterpret_cast<const float4*>(hc_fn + (size_t)(j0 + 0) * kStream);
    const float4* fn1 = reinterpret_cast<const float4*>(hc_fn + (size_t)(j0 + 1) * kStream);
    const float4* fn2 = reinterpret_cast<const float4*>(hc_fn + (size_t)(j0 + 2) * kStream);
    const float4* fn3 = reinterpret_cast<const float4*>(hc_fn + (size_t)(j0 + 3) * kStream);
    float sq = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    for (int v = tid; v < kSplitVec; v += 256) {
        int gv = base_v + v;
        float4 hv = __ldg(hrow + gv);
        float4 a0 = __ldg(fn0 + 2 * gv), b0 = __ldg(fn0 + 2 * gv + 1);
        float4 a1 = __ldg(fn1 + 2 * gv), b1 = __ldg(fn1 + 2 * gv + 1);
        float4 a2 = __ldg(fn2 + 2 * gv), b2 = __ldg(fn2 + 2 * gv + 1);
        float4 a3 = __ldg(fn3 + 2 * gv), b3 = __ldg(fn3 + 2 * gv + 1);
        const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const float f0[8] = {a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, b0.z, b0.w};
        const float f1[8] = {a1.x, a1.y, a1.z, a1.w, b1.x, b1.y, b1.z, b1.w};
        const float f2[8] = {a2.x, a2.y, a2.z, a2.w, b2.x, b2.y, b2.z, b2.w};
        const float f3[8] = {a3.x, a3.y, a3.z, a3.w, b3.x, b3.y, b3.z, b3.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 hf = __bfloat1622float2(hh[u]); int i = u * 2;
            sq += hf.x * hf.x + hf.y * hf.y;
            d0 += hf.x * f0[i] + hf.y * f0[i + 1];
            d1 += hf.x * f1[i] + hf.y * f1[i + 1];
            d2 += hf.x * f2[i] + hf.y * f2[i + 1];
            d3 += hf.x * f3[i] + hf.y * f3[i + 1];
        }
    }
    __shared__ float sh[8][5];
    float vals[5] = {sq, d0, d1, d2, d3};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        float v = vals[k];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5][k] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float t[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
        for (int w = 0; w < 8; ++w) for (int k = 0; k < 5; ++k) t[k] += sh[w][k];
        if (blockIdx.x == 0 && d_rms_partial) d_rms_partial[(size_t)sk * M + m] = t[0];
        if (d_mix_partial) {
            float* o = d_mix_partial + ((size_t)sk * M + m) * kMix + j0;
            o[0] = t[1]; o[1] = t[2]; o[2] = t[3]; o[3] = t[4];
        }
    }
    (void)kSplitElems;
}

__global__ void mhc_sinkhorn_kernel(const float* __restrict__ mixes, const float* __restrict__ rms_partial,
                                    const float* __restrict__ hc_scale,
                                    const float* __restrict__ hc_base, float* __restrict__ out_pre,
                                    float* __restrict__ out_post, float* __restrict__ out_comb, int M,
                                    int split_k) {
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    __shared__ float smix[kMix];
    __shared__ float rs_sh;
    const float* mix;
    if (split_k > 1) {
        if (tid == 0) {
            float sq = 0.f;
            for (int sk = 0; sk < split_k; ++sk) sq += rms_partial[(size_t)sk * M + m];
            rs_sh = rsqrtf(sq / float(kStream) + 1e-20f);
        }
        __syncthreads();
        float rs = rs_sh;
        for (int idx = tid; idx < kMix; idx += 32) {
            float acc = 0.f;
            for (int sk = 0; sk < split_k; ++sk) acc += mixes[((size_t)sk * M + m) * kMix + idx];
            smix[idx] = acc * rs;
        }
        __syncthreads();
        mix = smix;
    } else {
        mix = mixes + (size_t)m * kMix;
    }
    const float eps = 1e-6f;
    if (tid < kMhc) {
        float v = mix[tid] * hc_scale[0] + hc_base[tid];
        out_pre[(size_t)m * kMhc + tid] = 1.f / (1.f + expf(-v)) + eps;
        float p = mix[tid + kMhc] * hc_scale[1] + hc_base[tid + kMhc];
        out_post[(size_t)m * kMhc + tid] = 2.f / (1.f + expf(-p));
    }
    __shared__ float c[16];
    if (tid < 16) { int j = tid >> 2, k = tid & 3, idx = 8 + j * 4 + k; c[tid] = mix[idx] * hc_scale[2] + hc_base[idx]; }
    __syncthreads();
    if (tid < 4) {
        int j = tid; float mx = -INFINITY, s = 0.f, e[4];
        for (int k = 0; k < 4; ++k) mx = fmaxf(mx, c[j * 4 + k]);
        for (int k = 0; k < 4; ++k) { e[k] = expf(c[j * 4 + k] - mx); s += e[k]; }
        for (int k = 0; k < 4; ++k) c[j * 4 + k] = e[k] / s + eps;
    }
    __syncthreads();
    if (tid < 4) {
        int k = tid; float cs = c[k] + c[4 + k] + c[8 + k] + c[12 + k], inv = 1.f / (cs + eps);
        for (int j = 0; j < 4; ++j) c[j * 4 + k] *= inv;
    }
    __syncthreads();
    for (int it = 1; it < 20; ++it) {
        if (tid < 4) {
            int j = tid; float rs = c[j * 4] + c[j * 4 + 1] + c[j * 4 + 2] + c[j * 4 + 3], inv = 1.f / (rs + eps);
            for (int k = 0; k < 4; ++k) c[j * 4 + k] *= inv;
        }
        __syncthreads();
        if (tid < 4) {
            int k = tid; float cs = c[k] + c[4 + k] + c[8 + k] + c[12 + k], inv = 1.f / (cs + eps);
            for (int j = 0; j < 4; ++j) c[j * 4 + k] *= inv;
        }
        __syncthreads();
    }
    if (tid < 16) out_comb[(size_t)m * 16 + tid] = c[tid];
}

inline void launch_mhc_compute_coeffs(const __nv_bfloat16* h_stream, const float* hc_fn, const float* hc_scale,
                                      const float* hc_base, float* d_rms_scratch, float* d_mix_scratch,
                                      cublasHandle_t cublas_or_null, float* out_next_pre, float* out_post,
                                      float* out_comb, int M, cudaStream_t s) {
    (void)cublas_or_null;
    if (M <= 0) return;
    if (M <= 64) {
        constexpr int kSplitK = 8;
        mhc_mixes_split8_kernel<<<dim3(6, M, kSplitK), 256, 0, s>>>(h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        mhc_sinkhorn_kernel<<<M, 32, 0, s>>>(d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
                                             out_next_pre, out_post, out_comb, M, kSplitK);
    } else {
        constexpr int kSplitK = 4;
        mhc_mixes_tiled64_split4_kernel<<<dim3(3, (M + 63) / 64, kSplitK), 256, 0, s>>>(
            h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        mhc_sinkhorn_kernel<<<M, 32, 0, s>>>(d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
                                             out_next_pre, out_post, out_comb, M, kSplitK);
    }
}

__global__ __launch_bounds__(640)
void mhc_collapse_rmsnorm_kernel(const __nv_bfloat16* __restrict__ h_stream, const float* __restrict__ pre_mix,
                                 const __nv_bfloat16* __restrict__ rms_weight, __nv_bfloat16* __restrict__ out_x, int M) {
    // 640 threads x 8 BF16 (float4 = 16 B) = 5120 dims in ONE zero-loop 128-bit vectorized pass!
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* hb = h_stream + (size_t)m * kStream;
    const float p0 = pre_mix[m * kMhc + 0], p1 = pre_mix[m * kMhc + 1];
    const float p2 = pre_mix[m * kMhc + 2], p3 = pre_mix[m * kMhc + 3];
    const int d0 = tid << 3;
    const float4 r0v = __ldg(reinterpret_cast<const float4*>(hb + 0 * kDim + d0));
    const float4 r1v = __ldg(reinterpret_cast<const float4*>(hb + 1 * kDim + d0));
    const float4 r2v = __ldg(reinterpret_cast<const float4*>(hb + 2 * kDim + d0));
    const float4 r3v = __ldg(reinterpret_cast<const float4*>(hb + 3 * kDim + d0));
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3v);
    float y[8];
    float sum_sq = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 f0 = __bfloat1622float2(b0[q]);
        const float2 f1 = __bfloat1622float2(b1[q]);
        const float2 f2 = __bfloat1622float2(b2[q]);
        const float2 f3 = __bfloat1622float2(b3[q]);
        const float vx = p0 * f0.x + p1 * f1.x + p2 * f2.x + p3 * f3.x;
        const float vy = p0 * f0.y + p1 * f1.y + p2 * f2.y + p3 * f3.y;
        y[2 * q + 0] = vx;
        y[2 * q + 1] = vy;
        sum_sq += vx * vx + vy * vy;
    }
    float scale = 1.f;
    if (rms_weight) {
        __shared__ float sh[20];
        float v = sum_sq;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        if (tid < 32) {
            float t = (tid < 20) ? sh[tid] : 0.f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
            if (tid == 0) sh[0] = rsqrtf(t / float(kDim) + 1e-20f);
        }
        __syncthreads();
        scale = sh[0];
    }
    float4 outv;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&outv);
    if (rms_weight) {
        const float4 wv = __ldg(reinterpret_cast<const float4*>(rms_weight + d0));
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 wf = __bfloat1622float2(wb[q]);
            ob[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale * wf.x, y[2 * q + 1] * scale * wf.y);
        }
    } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            ob[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale, y[2 * q + 1] * scale);
        }
    }
    *reinterpret_cast<float4*>(out_x + (size_t)m * kDim + d0) = outv;
}
inline void launch_mhc_collapse_rmsnorm(const __nv_bfloat16* h_stream, const float* pre_mix,
                                        const __nv_bfloat16* rms_weight, __nv_bfloat16* out_x, int M, cudaStream_t s) {
    if (M > 0) mhc_collapse_rmsnorm_kernel<<<M, 640, 0, s>>>(h_stream, pre_mix, rms_weight, out_x, M);
}

__global__ void mhc_sinkhorn_and_collapse_kernel(const __nv_bfloat16* __restrict__ h_stream,
                                                 const float* __restrict__ mixes,
                                                 const float* __restrict__ rms_partial,
                                                 const float* __restrict__ hc_scale,
                                                 const float* __restrict__ hc_base,
                                                 const float* __restrict__ cur_pre_mix,
                                                 const __nv_bfloat16* __restrict__ rms_weight,
                                                 float* __restrict__ out_pre,
                                                 float* __restrict__ out_post,
                                                 float* __restrict__ out_comb,
                                                 __nv_bfloat16* __restrict__ out_x,
                                                 int M, int split_k) {
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    if (blockIdx.y == 0) {
        if (tid >= 32) return;
        __shared__ float smix[kMix];
        __shared__ float rs_sh;
        __shared__ float c[16];
        const float* mix;
        if (split_k > 1) {
            if (tid == 0) {
                float sq = 0.f;
                for (int sk = 0; sk < split_k; ++sk) sq += rms_partial[(size_t)sk * M + m];
                rs_sh = rsqrtf(sq / float(kStream) + 1e-20f);
            }
            __syncwarp();
            float rs = rs_sh;
            if (tid < kMix) {
                float acc = 0.f;
                for (int sk = 0; sk < split_k; ++sk) acc += mixes[((size_t)sk * M + m) * kMix + tid];
                smix[tid] = acc * rs;
            }
            __syncwarp();
            mix = smix;
        } else {
            mix = mixes + (size_t)m * kMix;
        }
        const float eps = 1e-6f;
        if (tid < kMhc) {
            float v = mix[tid] * hc_scale[0] + hc_base[tid];
            out_pre[(size_t)m * kMhc + tid] = 1.f / (1.f + expf(-v)) + eps;
            float p = mix[tid + kMhc] * hc_scale[1] + hc_base[tid + kMhc];
            out_post[(size_t)m * kMhc + tid] = 2.f / (1.f + expf(-p));
        }
        if (tid < 16) {
            int j = tid >> 2, k = tid & 3, idx = 8 + j * 4 + k;
            c[tid] = mix[idx] * hc_scale[2] + hc_base[idx];
        }
        __syncwarp();
        if (tid < 4) {
            int j = tid; float mx = -INFINITY, s = 0.f, e[4];
            for (int k = 0; k < 4; ++k) mx = fmaxf(mx, c[j * 4 + k]);
            for (int k = 0; k < 4; ++k) { e[k] = expf(c[j * 4 + k] - mx); s += e[k]; }
            for (int k = 0; k < 4; ++k) c[j * 4 + k] = e[k] / s + eps;
        }
        __syncwarp();
        if (tid < 4) {
            int k = tid; float cs = c[k] + c[4 + k] + c[8 + k] + c[12 + k], inv = 1.f / (cs + eps);
            for (int j = 0; j < 4; ++j) c[j * 4 + k] *= inv;
        }
        __syncwarp();
        for (int it = 1; it < 20; ++it) {
            if (tid < 4) {
                int j = tid; float rs = c[j * 4] + c[j * 4 + 1] + c[j * 4 + 2] + c[j * 4 + 3], inv = 1.f / (rs + eps);
                for (int k = 0; k < 4; ++k) c[j * 4 + k] *= inv;
            }
            __syncwarp();
            if (tid < 4) {
                int k = tid; float cs = c[k] + c[4 + k] + c[8 + k] + c[12 + k], inv = 1.f / (cs + eps);
                for (int j = 0; j < 4; ++j) c[j * 4 + k] *= inv;
            }
            __syncwarp();
        }
        if (tid < 16) out_comb[(size_t)m * 16 + tid] = c[tid];
        return;
    }
    const __nv_bfloat16* hb = h_stream + (size_t)m * kStream;
    float p0 = cur_pre_mix[m * kMhc], p1 = cur_pre_mix[m * kMhc + 1];
    float p2 = cur_pre_mix[m * kMhc + 2], p3 = cur_pre_mix[m * kMhc + 3];
    float y[kDim / 256], sum_sq = 0.f;
#pragma unroll
    for (int i = 0; i < kDim / 256; ++i) {
        int d = tid + i * 256;
        float v = p0 * __bfloat162float(hb[d]) + p1 * __bfloat162float(hb[kDim + d]) +
                  p2 * __bfloat162float(hb[2 * kDim + d]) + p3 * __bfloat162float(hb[3 * kDim + d]);
        y[i] = v; sum_sq += v * v;
    }
    float scale = 1.f;
    if (rms_weight) {
        __shared__ float sh[8];
        float v = sum_sq;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        if (tid == 0) { float t = 0.f; for (int w = 0; w < 8; ++w) t += sh[w]; sh[0] = t; }
        __syncthreads();
        scale = rsqrtf(sh[0] / float(kDim) + 1e-20f);
    }
    __nv_bfloat16* ob = out_x + (size_t)m * kDim;
#pragma unroll
    for (int i = 0; i < kDim / 256; ++i) {
        int d = tid + i * 256;
        float v = y[i] * scale;
        if (rms_weight) v *= __bfloat162float(rms_weight[d]);
        ob[d] = __float2bfloat16(v);
    }
}

inline void launch_mhc_coeffs_and_collapse(const __nv_bfloat16* h_stream, const float* hc_fn,
                                           const float* hc_scale, const float* hc_base,
                                           const float* cur_pre_mix, const __nv_bfloat16* rms_weight,
                                           float* d_rms_scratch, float* d_mix_scratch,
                                           float* out_next_pre, float* out_post, float* out_comb,
                                           __nv_bfloat16* out_x, int M, cudaStream_t s) {
    if (M <= 0) return;
    if (M <= 64) {
        constexpr int kSplitK = 8;
        mhc_mixes_split8_kernel<<<dim3(6, M, kSplitK), 256, 0, s>>>(h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        mhc_sinkhorn_and_collapse_kernel<<<dim3(M, 2), 256, 0, s>>>(
            h_stream, d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
            cur_pre_mix, rms_weight, out_next_pre, out_post, out_comb, out_x, M, kSplitK);
    } else {
        constexpr int kSplitK = 4;
        mhc_mixes_tiled64_split4_kernel<<<dim3(3, (M + 63) / 64, kSplitK), 256, 0, s>>>(
            h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        mhc_sinkhorn_and_collapse_kernel<<<dim3(M, 2), 256, 0, s>>>(
            h_stream, d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
            cur_pre_mix, rms_weight, out_next_pre, out_post, out_comb, out_x, M, kSplitK);
    }
}

__global__ __launch_bounds__(128)
void mhc_post_expand_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ residual,
                            const float* __restrict__ post, const float* __restrict__ comb,
                            __nv_bfloat16* __restrict__ out, int M) {
    // 5 CTAs per row x 128 threads x 8 BF16 (float4) = 5120 dims (parallelizes across 5*M CTAs for small M!)
    const int m = blockIdx.x / 5;
    const int tile = blockIdx.x - m * 5;
    if (m >= M) return;
    const int d0 = (tile * 128 + threadIdx.x) << 3;
    const __nv_bfloat16* xb = x + (size_t)m * kDim;
    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out + (size_t)m * kStream;
    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];

    const float4 xv  = __ldg(reinterpret_cast<const float4*>(xb + d0));
    const float4 r0v = __ldg(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
    const float4 r1v = __ldg(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
    const float4 r2v = __ldg(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
    const float4 r3v = __ldg(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));
    const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);
    float4 o0v, o1v, o2v, o3v;
    __nv_bfloat162* o02 = reinterpret_cast<__nv_bfloat162*>(&o0v);
    __nv_bfloat162* o12 = reinterpret_cast<__nv_bfloat162*>(&o1v);
    __nv_bfloat162* o22 = reinterpret_cast<__nv_bfloat162*>(&o2v);
    __nv_bfloat162* o32 = reinterpret_cast<__nv_bfloat162*>(&o3v);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 xf  = __bfloat1622float2(x2[q]);
        const float2 f0  = __bfloat1622float2(r02[q]);
        const float2 f1  = __bfloat1622float2(r12[q]);
        const float2 f2  = __bfloat1622float2(r22[q]);
        const float2 f3  = __bfloat1622float2(r32[q]);
        o02[q] = __floats2bfloat162_rn(pm0 * xf.x + c00 * f0.x + c01 * f1.x + c02 * f2.x + c03 * f3.x,
                                       pm0 * xf.y + c00 * f0.y + c01 * f1.y + c02 * f2.y + c03 * f3.y);
        o12[q] = __floats2bfloat162_rn(pm1 * xf.x + c10 * f0.x + c11 * f1.x + c12 * f2.x + c13 * f3.x,
                                       pm1 * xf.y + c10 * f0.y + c11 * f1.y + c12 * f2.y + c13 * f3.y);
        o22[q] = __floats2bfloat162_rn(pm2 * xf.x + c20 * f0.x + c21 * f1.x + c22 * f2.x + c23 * f3.x,
                                       pm2 * xf.y + c20 * f0.y + c21 * f1.y + c22 * f2.y + c23 * f3.y);
        o32[q] = __floats2bfloat162_rn(pm3 * xf.x + c30 * f0.x + c31 * f1.x + c32 * f2.x + c33 * f3.x,
                                       pm3 * xf.y + c30 * f0.y + c31 * f1.y + c32 * f2.y + c33 * f3.y);
    }
    *reinterpret_cast<float4*>(ob + 0 * kDim + d0) = o0v;
    *reinterpret_cast<float4*>(ob + 1 * kDim + d0) = o1v;
    *reinterpret_cast<float4*>(ob + 2 * kDim + d0) = o2v;
    *reinterpret_cast<float4*>(ob + 3 * kDim + d0) = o3v;
}
inline void launch_mhc_post_expand(const __nv_bfloat16* x, const __nv_bfloat16* residual, const float* post,
                                   const float* comb, __nv_bfloat16* out, int M, cudaStream_t s) {
    if (M > 0) mhc_post_expand_kernel<<<M * 5, 128, 0, s>>>(x, residual, post, comb, out, M);
}

__global__ __launch_bounds__(640)
void mhc_post_and_next_collapse_kernel(const __nv_bfloat16* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ residual,
                                       const float* __restrict__ post,
                                       const float* __restrict__ comb,
                                       __nv_bfloat16* __restrict__ out_h,
                                       const float* __restrict__ next_pre_mix,
                                       const __nv_bfloat16* __restrict__ next_rms_weight,
                                       __nv_bfloat16* __restrict__ out_next_x,
                                       __nv_bfloat16* __restrict__ opt_tap_15360,
                                       int opt_tap_slot, int M) {
    // 640 threads x 8 BF16 (float4 = 16 B) = 5120 dims in ONE zero-loop 128-bit vectorized pass (20x fewer mem ops)!
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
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
    const float np0 = next_pre_mix[m * kMhc + 0], np1 = next_pre_mix[m * kMhc + 1];
    const float np2 = next_pre_mix[m * kMhc + 2], np3 = next_pre_mix[m * kMhc + 3];
    __nv_bfloat16* tb = (opt_tap_15360 && opt_tap_slot >= 0)
        ? (opt_tap_15360 + (size_t)m * 15360 + (size_t)opt_tap_slot * kDim)
        : nullptr;

    const float4 xv  = __ldg(reinterpret_cast<const float4*>(xb + d0));
    const float4 r0v = __ldg(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
    const float4 r1v = __ldg(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
    const float4 r2v = __ldg(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
    const float4 r3v = __ldg(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));
    const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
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
        const float2 xf = __bfloat1622float2(x2[q]);
        const float2 f0 = __bfloat1622float2(r02[q]);
        const float2 f1 = __bfloat1622float2(r12[q]);
        const float2 f2 = __bfloat1622float2(r22[q]);
        const float2 f3 = __bfloat1622float2(r32[q]);

        const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
            pm0 * xf.x + c00 * f0.x + c01 * f1.x + c02 * f2.x + c03 * f3.x,
            pm0 * xf.y + c00 * f0.y + c01 * f1.y + c02 * f2.y + c03 * f3.y);
        const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
            pm1 * xf.x + c10 * f0.x + c11 * f1.x + c12 * f2.x + c13 * f3.x,
            pm1 * xf.y + c10 * f0.y + c11 * f1.y + c12 * f2.y + c13 * f3.y);
        const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
            pm2 * xf.x + c20 * f0.x + c21 * f1.x + c22 * f2.x + c23 * f3.x,
            pm2 * xf.y + c20 * f0.y + c21 * f1.y + c22 * f2.y + c23 * f3.y);
        const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
            pm3 * xf.x + c30 * f0.x + c31 * f1.x + c32 * f2.x + c33 * f3.x,
            pm3 * xf.y + c30 * f0.y + c31 * f1.y + c32 * f2.y + c33 * f3.y);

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
        const float vx = np0 * g0.x + np1 * g1.x + np2 * g2.x + np3 * g3.x;
        const float vy = np0 * g0.y + np1 * g1.y + np2 * g2.y + np3 * g3.y;
        y[2 * q + 0] = vx;
        y[2 * q + 1] = vy;
        sum_sq += vx * vx + vy * vy;
    }

    *reinterpret_cast<float4*>(ob + 0 * kDim + d0) = o0v;
    *reinterpret_cast<float4*>(ob + 1 * kDim + d0) = o1v;
    *reinterpret_cast<float4*>(ob + 2 * kDim + d0) = o2v;
    *reinterpret_cast<float4*>(ob + 3 * kDim + d0) = o3v;
    if (tb) *reinterpret_cast<float4*>(tb + d0) = tapv;

    float scale = 1.f;
    if (next_rms_weight) {
        __shared__ float sh[20];
        float v = sum_sq;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        if (tid < 32) {
            float t = (tid < 20) ? sh[tid] : 0.f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
            if (tid == 0) sh[0] = rsqrtf(t / float(kDim) + 1e-20f);
        }
        __syncthreads();
        scale = sh[0];
    }

    float4 nxv;
    __nv_bfloat162* nxb = reinterpret_cast<__nv_bfloat162*>(&nxv);
    if (next_rms_weight) {
        const float4 wv = __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 wf = __bfloat1622float2(wb[q]);
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale * wf.x, y[2 * q + 1] * scale * wf.y);
        }
    } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale, y[2 * q + 1] * scale);
        }
    }
    *reinterpret_cast<float4*>(out_next_x + (size_t)m * kDim + d0) = nxv;
}

inline void launch_mhc_post_and_next_collapse(const __nv_bfloat16* x, const __nv_bfloat16* residual,
                                              const float* post, const float* comb, __nv_bfloat16* out_h,
                                              const float* next_pre_mix, const __nv_bfloat16* next_rms_weight,
                                              __nv_bfloat16* out_next_x,
                                              __nv_bfloat16* opt_tap_15360, int opt_tap_slot,
                                              int M, cudaStream_t s) {
    if (M > 0) {
        mhc_post_and_next_collapse_kernel<<<M, 640, 0, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, M);
    }
}

__global__ void extract_dspark_tap_kernel(const __nv_bfloat16* __restrict__ h_stream, __nv_bfloat16* __restrict__ tap, int slot, int M) {
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* hb = h_stream + (size_t)m * kStream;
    __nv_bfloat16* tb = tap + (size_t)m * 15360 + (size_t)slot * kDim;
    for (int d = tid; d < kDim; d += 256) {
        tb[d] = __float2bfloat16(0.25f * (__bfloat162float(hb[d]) + __bfloat162float(hb[kDim + d]) +
                                          __bfloat162float(hb[2 * kDim + d]) + __bfloat162float(hb[3 * kDim + d])));
    }
}
inline void launch_extract_dspark_tap(const __nv_bfloat16* h_stream, __nv_bfloat16* tap_15360, int slot_0_to_2, int M, cudaStream_t s) {
    if (M > 0) extract_dspark_tap_kernel<<<M, 256, 0, s>>>(h_stream, tap_15360, slot_0_to_2, M);
}
} // namespace aldrise_dsv41::mhc_detail
