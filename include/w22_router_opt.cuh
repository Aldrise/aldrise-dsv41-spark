#pragma once
// Wave 22-B: bit-exact fast decode router kernels.
//   * router_gemv_exact_staged_w22: identical cp.async stage + per-lane FMA
//     order as live r34 router_gemv_exact_staged_kernel, but warps 0..M-1
//     compute rows 0..M-1 in parallel instead of a single warp looping rows.
//   * router_topk_decode_w22: same softplus/sqrt/top-k/tie/normalization math
//     as live router_topk_kernel, using one 128-thread CTA per row.
#include "dsv41_aldrise.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
extern "C" __device__ float __nv_expf(float);
extern "C" __device__ float __nv_log1pf(float);

namespace aldrise_dsv41 {
namespace w22route {

constexpr int W22_MAX_EXPERTS_CAP = 384;
constexpr int W22_MAX_TOPK_CAP = 6;

struct W22RouteRow {
    int32_t ids[W22_MAX_TOPK_CAP];
    float weights[W22_MAX_TOPK_CAP];
};

template <int MAXROWS = 4, int NT = 256>
__global__ __launch_bounds__(NT)
void router_gemv_exact_staged_w22(const __nv_bfloat16* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ w,
                                  float* __restrict__ logits, int M, int E) {
    constexpr int VEC = HIDDEN_DIM / 8; // 640 uint4
    const int e = blockIdx.x;
    if (e >= E) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ __align__(16) __nv_bfloat16 sw[HIDDEN_DIM];
    const auto* wsrc = reinterpret_cast<const uint4*>(w + (size_t)e * HIDDEN_DIM);
    auto* wdst = reinterpret_cast<uint4*>(sw);
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    #pragma unroll
    for (int i = tid; i < VEC; i += NT) {
        unsigned dst = __cvta_generic_to_shared(wdst + i);
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                     ::"r"(dst), "l"(wsrc + i), "l"(pol) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (warp >= MAXROWS || warp >= M) return;
    const int m = warp;
    const auto* wr = reinterpret_cast<const uint4*>(sw);
    const auto* xr = reinterpret_cast<const uint4*>(x + (size_t)m * HIDDEN_DIM);
    float acc = 0.f;
    #pragma unroll 4
    for (int i = lane; i < VEC; i += 32) {
        uint4 wv = wr[i];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
        uint4 xv = __ldg(xr + i);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float s = acc;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            s = fmaf(wf[j].x, xf.x, s);
            s = fmaf(wf[j].y, xf.y, s);
        }
        acc = s;
    }
    float v = acc;
#pragma unroll
    for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (!lane) logits[(size_t)m * E + e] = v;
}

template <int NT = 128>
__global__ void router_topk_decode_w22(const float* __restrict__ logits,
                                       const float* __restrict__ bias,
                                       W22RouteRow* __restrict__ routes,
                                       int M, int E, int K, bool precise = false) {
    static_assert(NT == 128);
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_score[W22_MAX_EXPERTS_CAP];
    __shared__ float s_key[W22_MAX_EXPERTS_CAP];
    __shared__ float wbest_v[NT / 32];
    __shared__ int wbest_e[NT / 32];
    __shared__ int s_ci[W22_MAX_TOPK_CAP];
    __shared__ float s_cs[W22_MAX_TOPK_CAP];

    for (int e = tid; e < E; e += NT) {
        float z = logits[(int64_t)row * E + e];
        float sp = (z > 20.0f) ? z : (precise ? __nv_log1pf(__nv_expf(z)) : log1pf(expf(z)));
        float sc = precise ? __fsqrt_rn(sp) : sqrtf(sp);
        s_score[e] = sc;
        s_key[e] = sc + bias[e];
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float best = -INFINITY;
        int best_e = 0;
        for (int e = tid; e < E; e += NT) {
            float kv = s_key[e];
            bool better = (kv > best) || (kv == best && e < best_e);
            if (kv > -INFINITY && better) { best = kv; best_e = e; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, off);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if ((ov > best) || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
        }
        if (lane == 0) { wbest_v[warp] = best; wbest_e[warp] = best_e; }
        __syncthreads();
        if (tid == 0) {
            float bv = -INFINITY;
            int be = 0;
            for (int w = 0; w < NT / 32; ++w) {
                float kv = wbest_v[w];
                int ke = wbest_e[w];
                if ((kv > bv) || (kv == bv && ke < be)) { bv = kv; be = ke; }
            }
            s_ci[k] = be;
            s_cs[k] = s_score[be];
            s_key[be] = -INFINITY;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < W22_MAX_TOPK_CAP; ++k) {
            if (k < K) sum += s_cs[k];
        }
        if (precise && K == 6)
            sum = ((s_cs[0] + s_cs[4]) + s_cs[2]) + ((s_cs[1] + s_cs[5]) + s_cs[3]);
        float inv = ROUTED_SCALE_FACTOR / (sum + 1e-20f);
#pragma unroll
        for (int k = 0; k < W22_MAX_TOPK_CAP; ++k) {
            if (k < K) {
                int e = s_ci[k];
                int q = 0;
#pragma unroll
                for (int j = 0; j < W22_MAX_TOPK_CAP; ++j)
                    q += j < K && s_ci[j] < e;
                const float w = precise ? __fmul_rn(__fdiv_rn(s_cs[k], sum + 1e-20f), ROUTED_SCALE_FACTOR)
                                        : s_cs[k] * inv;
                routes[row].ids[q] = e;
                routes[row].weights[q] = w;
            }
        }
    }
}

} // namespace w22route
} // namespace aldrise_dsv41
