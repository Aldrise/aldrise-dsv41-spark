#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "v2_rank_map.cuh"

namespace aldrise_dsv41::nsa_detail {

inline void build_yarn_cos_sin_host(std::vector<float>& out_table,
                                    int max_seq_len, bool use_yarn) {
    if (max_seq_len <= 0) {
        out_table.clear();
        return;
    }
    out_table.resize((size_t)max_seq_len * 64);
    const float base = use_yarn ? 160000.0f : 10000.0f;
    const float kPi = 3.14159265358979323846f;
    float low = 0.0f, high = 63.0f;
    if (use_yarn) {
        auto corr = [&](float rot) {
            return 64.0f * logf(65536.0f / (rot * 2.0f * kPi)) /
                   (2.0f * logf(base));
        };
        low = fmaxf(floorf(corr(32.0f)), 0.0f);
        high = fminf(ceilf(corr(1.0f)), 63.0f);
    }
    float freq[32];
    for (int i = 0; i < 32; ++i) {
        float f = 1.0f / powf(base, float(2 * i) / 64.0f);
        if (use_yarn) {
            const float ramp = fminf(
                fmaxf((float(i) - low) / fmaxf(high - low, 1e-3f), 0.0f),
                1.0f);
            const float smooth = 1.0f - ramp;
            f = (f / 16.0f) * (1.0f - smooth) + f * smooth;
        }
        freq[i] = f;
    }
    for (int pos = 0; pos < max_seq_len; ++pos) {
        float* row = out_table.data() + (size_t)pos * 64;
        for (int i = 0; i < 32; ++i) {
            const float angle = (float)pos * freq[i];
            row[2 * i] = cosf(angle);
            row[2 * i + 1] = sinf(angle);
        }
    }
}

template <int BLOCK>
static __global__ void nsa_rmsnorm_inplace_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    int dim) {
    const int row = blockIdx.x;
    __nv_bfloat16* xr = x + (size_t)row * dim;
    float sum = 0.0f;
    for (int j = threadIdx.x; j < dim; j += BLOCK) {
        const float v = __bfloat162float(xr[j]);
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    __shared__ float warp_sums[BLOCK / 32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float total = (lane < BLOCK / 32) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(warp_sums[0] / (float)dim + 1e-20f);
    for (int j = threadIdx.x; j < dim; j += BLOCK) {
        const float v = __bfloat162float(xr[j]) * inv_rms;
        const float ww = __bfloat162float(w[j]);
        xr[j] = __float2bfloat16(v * ww);
    }
}

inline void launch_rmsnorm_inplace(__nv_bfloat16* x, const __nv_bfloat16* w,
                                   int rows, int dim, cudaStream_t s) {
    if (rows <= 0 || dim <= 0) return;
    constexpr int kBlock = 256;
    nsa_rmsnorm_inplace_kernel<kBlock><<<rows, kBlock, 0, s>>>(x, w, dim);
}

// Keep the two rounding modes common to the standalone and register paths.
static __device__ __forceinline__ __nv_bfloat162 rope_pair(float re, float im, float c, float sn, bool precise) {
    // Pin the original standalone kernel's two contraction orders. Otherwise
    // inlining into the unrolled Q load can change a BF16 halfway decision.
    const float real = __fmaf_rn(re,c,-__fmul_rn(im,sn));
    const float imag = precise ? __fmaf_rn(im,c,__fmul_rn(re,sn))
                               : __fmaf_rn(re,sn,__fmul_rn(im,c));
    return __floats2bfloat162_rn(real,imag);
}

static __global__ void nsa_rope_tail64_kernel(
    __nv_bfloat16* __restrict__ x, const float* __restrict__ table,
    long long total_pairs, int heads, int head_dim, int start_pos,
    int pos_stride, const int32_t* __restrict__ d_positions, bool inverse, bool precise,
    aldrise_dsv41::V2RowPos rp) {
    const int pairs_per_row = heads * 32;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_pairs;
         idx += (long long)gridDim.x * blockDim.x) {
        const int r = (int)(idx / pairs_per_row);
        const int rem = (int)(idx - (long long)r * pairs_per_row);
        const int h = rem >> 5;
        const int i = rem & 31;
        const int pos = d_positions ? d_positions[r] : rp.pos(r);
        const float* t = table + (size_t)pos * 64;
        const float c = t[2 * i];
        const float sn = t[2 * i + 1];
        const float s_val = inverse ? -sn : sn;
        const size_t base = ((size_t)r * heads + h) * (size_t)head_dim +
                            (size_t)(head_dim - 64);
        __nv_bfloat16* p = x + base + 2 * i;
        const float re = __bfloat162float(p[0]);
        const float im = __bfloat162float(p[1]);
        const auto z = rope_pair(re,im,c,s_val,precise);
        p[0] = z.x;
        p[1] = z.y;
    }
}

inline void launch_rope_tail64(__nv_bfloat16* x, const float* cos_sin_table,
                               int rows, int heads, int head_dim,
                               int start_pos, int pos_stride,
                               const int32_t* d_positions, bool inverse,
                               cudaStream_t s, bool precise=false,
                               const aldrise_dsv41::V2RowPos* rp = nullptr) {
    if (rows <= 0 || heads <= 0 || head_dim < 64) return;
    const long long total_pairs = (long long)rows * heads * 32;
    constexpr int kThreads = 256;
    long long blocks = (total_pairs + kThreads - 1) / kThreads;
    if (blocks > 65535) blocks = 65535;
    aldrise_dsv41::V2RowPos rowpos = rp ? *rp
        : aldrise_dsv41::V2RowPos::linear(start_pos, pos_stride);
    nsa_rope_tail64_kernel<<<(int)blocks, kThreads, 0, s>>>(
        x, cos_sin_table, total_pairs, heads, head_dim, start_pos, pos_stride,
        d_positions, inverse, precise, rowpos);
}

static __device__ __forceinline__ float nsa_e2m1_round(float v) {
    const float a = fabsf(v);
    float q;
    if (a <= 0.25f) q = 0.0f;
    else if (a < 0.75f) q = 0.5f;
    else if (a <= 1.25f) q = 1.0f;
    else if (a < 1.75f) q = 1.5f;
    else if (a <= 2.5f) q = 2.0f;
    else if (a < 3.5f) q = 3.0f;
    else if (a <= 5.0f) q = 4.0f;
    else q = 6.0f;
    return v < 0.0f ? -q : q;
}

static __device__ __forceinline__ float nsa_ue8m0_ceil_scale(float amax) {
    const float ratio = amax * (1.0f / 6.0f);
    const uint32_t bits = __float_as_uint(ratio);
    int exp2 = (int)((bits >> 23) & 0xffu);
    if (bits & 0x007fffffu) ++exp2;
    int e = exp2 - 127;
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    return ldexpf(1.0f, e);
}

static __global__ void nsa_fp4_inplace_kernel(
    __nv_bfloat16* __restrict__ x, long long total_elems, int block_size,
    bool e4m3_scale) {
    const int lane = threadIdx.x & 31;
    const long long warp_global =
        ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    long long group;
    int sublane;
    if (block_size == 16) {
        const int half = lane >> 4;
        sublane = lane & 15;
        group = warp_global * 2 + half;
    } else {
        sublane = lane;
        group = warp_global;
    }
    const long long total_groups =
        (total_elems + block_size - 1) / block_size;
    const long long idx = group * block_size + sublane;
    const bool valid = (group < total_groups) && (idx < total_elems);
    float amax = valid ? fabsf(__bfloat162float(x[idx])) : 0.0f;
    for (int off = block_size >> 1; off > 0; off >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, amax, off, block_size);
        amax = fmaxf(amax, other);
    }
    if (!valid) return;
    float scale;
    if (e4m3_scale) {
        amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -9));
        const uint8_t sb = __nv_cvt_float_to_fp8(__fdiv_rn(amax, 6.0f),
                                                 __NV_SATFINITE, __NV_E4M3);
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(sb, __NV_E4M3);
        scale = __half2float(*reinterpret_cast<const __half*>(&hr));
    } else {
        amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
        scale = nsa_ue8m0_ceil_scale(amax);
    }
    const float v = __bfloat162float(x[idx]);
    // Reciprocal multiplication can cross an E2M1 midpoint when the E4M3
    // scale has a nonzero mantissa. Retain the original power-of-two path.
    const float normalized = e4m3_scale ? __fdiv_rn(v, scale) : v / scale;
    x[idx] = __float2bfloat16(nsa_e2m1_round(normalized) * scale);
}

inline void launch_fp4_inplace_grid(__nv_bfloat16* x, int rows, int dim,
                                    int block_size, bool e4m3_scale,
                                    cudaStream_t s) {
    if (rows <= 0 || dim <= 0) return;
    const long long total_elems = (long long)rows * dim;
    const long long total_groups =
        (total_elems + block_size - 1) / block_size;
    constexpr int kThreads = 256;
    const long long groups_per_block =
        (long long)(kThreads / 32) * (32 / block_size);
    const long long blocks =
        (total_groups + groups_per_block - 1) / groups_per_block;
    nsa_fp4_inplace_kernel<<<(int)blocks, kThreads, 0, s>>>(
        x, total_elems, block_size, e4m3_scale);
}

}  // namespace aldrise_dsv41::nsa_detail
