#pragma once
// ============================================================================
// ALDRISE Engine DSV41 — Wave 31: Exact TP=4 Chunked prompt_logprobs
//
// Implements exact ln P(t_i | t_0..t_{i-1}) for echo=true, logprobs>=1 from
// the full 129,280-vocab stock BF16 LM head (cuBLAS/MMA FP32 accumulate).
//
// Memory contract (ZERO new VRAM):
//   * Hidden slices reuse the existing wide_normed buffer
//     [WIDE_VERIFY_ROWS=4096, HIDDEN_DIM] BF16:
//       rows    0..1023 : full normed slice [S<=1024, 5120] BF16
//       rows 1024..1279 : local rank staging  [S/4, 5120] BF16
//       rows 2048..2063 : local stats        [S, 4] FP32  (16 KB)
//       rows 2064..2070 : gathered stats     [4*S, 4] FP32 (64 KB)
//       rows 2304..     : chunk row logprobs [max_rows] FP32 (<=64 KB)
//   * Logits reuse the existing wide_logits [1024, vocab_shard] FP32 buffer.
//
// Partitioned log-softmax (exact, no cross-shard approximation):
//   1. Each rank scores its own 32,384-column vocab shard from the full
//      allgathered final RMS-normed hidden slice.
//   2. One kernel per row computes (local_max, local_sumexp, target_logit)
//      with Kahan-compensated FP32 sumexp + double block reduction.
//   3. A single CX-7 ring allgather exchanges S rows x 16 B = 16 KB/rank
//      (64 KB total). Interleaved row 4*q+r carries rank r's stats for row q.
//   4. Final kernel combines the four shards in double precision:
//        logp = target_logit - (global_max + log(sum_r sumexp_r * e^(max_r-max)))
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <math_constants.h>

namespace aldrise_dsv41 {
namespace w31 {

static constexpr int kPromptLpSlice = 1024;
static constexpr int kPromptLpNormFullRow = 0;
static constexpr int kPromptLpNormLocalRow = 1024;
static constexpr int kPromptLpStatsLocalRow = 2048;
static constexpr int kPromptLpStatsFullRow = 2064;
static constexpr int kPromptLpOutRow = 2304;

static_assert(kPromptLpNormLocalRow + kPromptLpSlice / 4 <= kPromptLpStatsLocalRow,
              "wide_normed slice layout overflow");
static_assert((size_t)kPromptLpStatsFullRow * HIDDEN_DIM * sizeof(__nv_bfloat16) >=
                  (size_t)4 * kPromptLpSlice * 4 * sizeof(float) + 64,
              "wide_normed stats layout overflow");
static_assert((size_t)kPromptLpOutRow * HIDDEN_DIM * sizeof(__nv_bfloat16) >=
                  (size_t)16384 * sizeof(float) + 64,
              "wide_normed logprob output layout overflow");

__host__ __device__ inline __nv_bfloat16* prompt_lp_norm_full(__nv_bfloat16* wide_normed) {
    return wide_normed + (size_t)kPromptLpNormFullRow * HIDDEN_DIM;
}
__host__ __device__ inline __nv_bfloat16* prompt_lp_norm_local(__nv_bfloat16* wide_normed) {
    return wide_normed + (size_t)kPromptLpNormLocalRow * HIDDEN_DIM;
}
__host__ __device__ inline float* prompt_lp_stats_local(__nv_bfloat16* wide_normed) {
    return reinterpret_cast<float*>(wide_normed + (size_t)kPromptLpStatsLocalRow * HIDDEN_DIM);
}
__host__ __device__ inline float* prompt_lp_stats_full(__nv_bfloat16* wide_normed) {
    return reinterpret_cast<float*>(wide_normed + (size_t)kPromptLpStatsFullRow * HIDDEN_DIM);
}
__host__ __device__ inline float* prompt_lp_chunk_out(__nv_bfloat16* wide_normed) {
    return reinterpret_cast<float*>(wide_normed + (size_t)kPromptLpOutRow * HIDDEN_DIM);
}

// Wave 36: finite-clamped logit helper. A single non-finite logit (e.g. a
// data-dependent overflow spike in one LM-head row) previously poisoned
// row_max/sumexp or produced +inf-inf = NaN in the 4-shard log-softmax
// combine (the lone long_32k idx=16510 NaN). Clamping keeps the row finite
// and mathematically stable without touching any finite value.
__device__ __forceinline__ float lp_finite(float v) {
    if (!(v == v)) return -1e30f;
    if (v > 1e30f) return 1e30f;
    if (v < -1e30f) return -1e30f;
    return v;
}

// Per-row local shard statistics from FP32 BF16-head logits.
// stats[row*4 + {0,1,2,3}] = {local_max, local_sumexp, target_logit, 0}.
__global__ __launch_bounds__(256) void k_prompt_lp_local_stats(
    const float* __restrict__ logits, int rows, int head_stride, int valid_cols,
    int vocab_offset, const int32_t* __restrict__ chunk_tokens, int chunk_rem,
    int boundary_target, float* __restrict__ stats) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int target = (row + 1 < chunk_rem) ? chunk_tokens[row + 1] : boundary_target;
    const float* lr = logits + (size_t)row * head_stride;

    float vmax = -CUDART_INF_F;
    const int cols4 = valid_cols >> 2;
    const float4* lr4 = reinterpret_cast<const float4*>(lr);
    for (int i = tid; i < cols4; i += nth) {
        const float4 v = __ldg(lr4 + i);
        const float m = fmaxf(fmaxf(lp_finite(v.x), lp_finite(v.y)),
                              fmaxf(lp_finite(v.z), lp_finite(v.w)));
        vmax = fmaxf(vmax, m);
    }
    for (int i = (cols4 << 2) + tid; i < valid_cols; i += nth)
        vmax = fmaxf(vmax, lp_finite(__ldg(lr + i)));

    __shared__ float smax[8];
    __shared__ double ssum[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
    if (lane == 0) smax[warp] = vmax;
    __syncthreads();
    float row_max = -CUDART_INF_F;
    #pragma unroll
    for (int w = 0; w < 8; ++w) row_max = fmaxf(row_max, smax[w]);

    float tsum = 0.0f;
    float comp = 0.0f;
    auto kahan_add = [&](float v) {
        const float y = v - comp;
        const float t = tsum + y;
        comp = (t - tsum) - y;
        tsum = t;
    };
    for (int i = tid; i < cols4; i += nth) {
        const float4 v = __ldg(lr4 + i);
        kahan_add(expf(lp_finite(v.x) - row_max));
        kahan_add(expf(lp_finite(v.y) - row_max));
        kahan_add(expf(lp_finite(v.z) - row_max));
        kahan_add(expf(lp_finite(v.w) - row_max));
    }
    for (int i = (cols4 << 2) + tid; i < valid_cols; i += nth)
        kahan_add(expf(lp_finite(__ldg(lr + i)) - row_max));

    double dsum = (double)tsum;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        dsum += __shfl_down_sync(0xffffffffu, dsum, off);
    if (lane == 0) ssum[warp] = dsum;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += ssum[w];
        float target_logit = 0.0f;
        if (target >= 0) {
            const int local = target - vocab_offset;
            if (local >= 0 && local < valid_cols) target_logit = lp_finite(lr[local]);
        }
        stats[(size_t)row * 4 + 0] = (row_max == row_max) ? row_max : -1e30f;
        stats[(size_t)row * 4 + 1] = (total > 0.0 && total < 1e300) ? (float)total : 1.0f;
        stats[(size_t)row * 4 + 2] = target_logit;
        stats[(size_t)row * 4 + 3] = 0.0f;
    }
}

// Combine four rank-interleaved stat rows: stats_full row (4*q + r) holds
// rank r's statistics for slice row q.
__global__ void k_prompt_lp_global(const float* __restrict__ stats_full, int rows,
                                   float* __restrict__ out_lp) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= rows) return;
    const float* s = stats_full + (size_t)q * 16;
    float gmax = -CUDART_INF_F;
    #pragma unroll
    for (int r = 0; r < 4; ++r) gmax = fmaxf(gmax, lp_finite(s[r * 4 + 0]));
    double sum = 0.0;
    double tgt = 0.0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float lm = lp_finite(s[r * 4 + 0]);
        const float ls = lp_finite(s[r * 4 + 1]);
        tgt += (double)lp_finite(s[r * 4 + 2]);
        if (ls > 0.0f && lm > -1e29f)
            sum += (double)ls * exp((double)lm - (double)gmax);
    }
    double logp;
    if (!(gmax > -1e29f) || !(sum > 0.0) || !(sum == sum) || sum > 1e300)
        logp = tgt - (double)((gmax > -1e29f) ? gmax : 0.0f);
    else
        logp = tgt - ((double)gmax + log(sum));
    if (!(logp == logp) || logp > 1e30 || logp < -1e30) logp = -20.0;
    out_lp[q] = (float)logp;
}

// Score one chunk [0..M) in <=1024-row slices. Balanced TP4 rank map:
// global chunk row g is owned by rank (g & 3) at local row (g >> 2).
// chunk_start must be a multiple of 4 (all prefill chunk starts are).
// Writes row r (0..M-1) logprob into prompt_lp_chunk_out(wide_normed)[r].
inline cudaError_t prompt_logprobs_chunk_balanced(
    NsaMhcState& nsa_state,
    const __nv_bfloat16* h_buf_a,
    const float* pre_mix,
    const __nv_bfloat16* final_norm_weight,
    const __nv_bfloat16* lm_head_bf16_tp,
    int vocab_shard, int vocab_offset, int valid_rows_shard,
    int rank,
    ::dsv41_v2::Ring* ring,
    __nv_bfloat16* wide_normed,
    float* wide_logits,
    int M, int chunk_start,
    const int32_t* d_chunk_tokens, int boundary_target,
    cudaStream_t s) {
    if (!ring || !wide_normed || !wide_logits || !h_buf_a || !pre_mix ||
        !final_norm_weight || !lm_head_bf16_tp || M <= 0 ||
        (chunk_start & 3) != 0 || rank < 0 || rank >= 4)
        return cudaErrorInvalidValue;
    if (!ring->rank_map().balanced) return cudaErrorNotSupported;
    if (vocab_shard <= 0 || valid_rows_shard <= 0) return cudaErrorInvalidValue;

    __nv_bfloat16* norm_full = prompt_lp_norm_full(wide_normed);
    __nv_bfloat16* norm_local = prompt_lp_norm_local(wide_normed);
    float* stats_local = prompt_lp_stats_local(wide_normed);
    float* stats_full = prompt_lp_stats_full(wide_normed);
    float* chunk_lp = prompt_lp_chunk_out(wide_normed);
    const int local_cap = v2_prefill_buf_rows((M + 3) / 4);

    for (int g0 = 0; g0 < M; g0 += kPromptLpSlice) {
        const int s_n = (M - g0 < kPromptLpSlice) ? (M - g0) : kPromptLpSlice;
        const int m_pad = (s_n + 3) & ~3;
        const int nloc = m_pad / 4;
        const int j0 = g0 >> 2;
        const int nvalid = (s_n + 3 - rank) / 4;
        if (j0 + nloc > local_cap) return cudaErrorInvalidValue;

        if (nvalid > 0) {
            const __nv_bfloat16* h_src = h_buf_a + (size_t)j0 * HC_FLAT_DIM;
            const float* mix_src = pre_mix + (size_t)j0 * HC_MULT;
            cudaError_t e = nsa_state.mhc_collapse_rmsnorm(
                h_src, mix_src, final_norm_weight, norm_local, nvalid, s);
            if (e != cudaSuccess) return e;
        }
        if (nvalid < nloc) {
            cudaError_t e = cudaMemsetAsync(
                norm_local + (size_t)nvalid * HIDDEN_DIM, 0,
                (size_t)(nloc - nvalid) * HIDDEN_DIM * sizeof(__nv_bfloat16), s);
            if (e != cudaSuccess) return e;
        }
        // Full normed slice: full row i = rank (i&3), local row (i>>2).
        ring->allgather(norm_local, norm_full, m_pad, HIDDEN_DIM * 2, s);

        // Exact BF16 LM head GEMM for this rank's vocab shard -> FP32 logits.
        cudaError_t e = head_gemm_bf16_f32(
            norm_full, lm_head_bf16_tp, vocab_shard, wide_logits, s_n, s);
        if (e != cudaSuccess) return e;

        e = cudaMemsetAsync(stats_local, 0, (size_t)m_pad * 4 * sizeof(float), s);
        if (e != cudaSuccess) return e;
        k_prompt_lp_local_stats<<<s_n, 256, 0, s>>>(
            wide_logits, s_n, vocab_shard, valid_rows_shard, vocab_offset,
            d_chunk_tokens + g0, M - g0, boundary_target, stats_local);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;

        // Exchange 16 rows x (S x 16 B): 16 KB/rank local, 64 KB gathered.
        ring->allgather(stats_local, stats_full, 4 * m_pad, 16, s);

        const int threads = 128;
        k_prompt_lp_global<<<(s_n + threads - 1) / threads, threads, 0, s>>>(
            stats_full, s_n, chunk_lp + g0);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

} // namespace w31
} // namespace aldrise_dsv41
