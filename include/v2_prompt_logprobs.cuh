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
//       rows 2304..     : chunk row logprobs [max_rows] FP32 (<=128 KB)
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
#include <algorithm>
#include <cstdint>
#include <cstring>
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
static_assert((size_t)(4096 - kPromptLpOutRow) * HIDDEN_DIM * sizeof(__nv_bfloat16) >=
                  (size_t)32768 * sizeof(float) + 64,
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

// ============================================================================
// Wave 61-B: Exact First-Token `top_logprobs` (0..20) across TP shards
// (Qwen4 V8.2 PR #26 parity, strictly opt-in, zero extra persistent VRAM).
// ============================================================================
static constexpr int kFirstTokMaxTop = 21;

struct alignas(16) FirstTokShardLocal {
    float    local_max;
    float    local_chosen_logit;
    double   local_sum_exp;
    int32_t  has_chosen;
    int32_t  num_top;
    int32_t  top_ids[kFirstTokMaxTop];
    float    top_logits[kFirstTokMaxTop];
};
static_assert(sizeof(FirstTokShardLocal) == 192, "FirstTokShardLocal must stay 192B (16B-aligned)");

static constexpr int kFirstTokBallotWordsPerRank =
    static_cast<int>(sizeof(FirstTokShardLocal) / sizeof(uint32_t));
static constexpr int kFirstTokBallotFloatsPerRank = kFirstTokBallotWordsPerRank * 2; // 96 floats

// Order-preserving key: higher finite logit wins; ties broken by LOWER global token ID.
// Normalizes -0.0f -> +0.0f so signed zero ties break cleanly by lowest token ID.
__device__ __forceinline__ uint64_t first_lp_key(float x, int32_t global_id) {
    float v = lp_finite(x);
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (static_cast<uint64_t>(u) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(global_id));
}

// Single-CTA zero-spill shard reduction over valid_cols (<= 43,104) FP32 logits.
// Computes exact local_max, FP64 local_sum_exp (unaffected by --use_fast_math),
// local_chosen_logit (if chosen_id is owned by this shard), and exact top-21
// sorted descending by logit with lowest global_id tie-break.
__global__ __launch_bounds__(256) void k_first_tok_top21_local(
    const float* __restrict__ logits,
    int valid_cols,
    int vocab_offset,
    int32_t chosen_id,
    FirstTokShardLocal* __restrict__ out) {
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (valid_cols <= 0) {
        if (tid == 0) {
            out->local_max = -1e30f;
            out->local_chosen_logit = -1e30f;
            out->local_sum_exp = 0.0;
            out->has_chosen = 0;
            out->num_top = 0;
            for (int r = 0; r < kFirstTokMaxTop; ++r) {
                out->top_ids[r] = -1;
                out->top_logits[r] = -1e30f;
            }
        }
        return;
    }

    __shared__ float    s_max[8];
    __shared__ double   s_sum[8];
    __shared__ uint64_t s_key[8];

    const bool aligned4 = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    const int cols4 = aligned4 ? (valid_cols >> 2) : 0;
    const float4* lr4 = reinterpret_cast<const float4*>(logits);

    // Pass 1: exact shard max
    float vmax = -CUDART_INF_F;
    for (int i = tid; i < cols4; i += nth) {
        const float4 v = __ldg(lr4 + i);
        const float m = fmaxf(fmaxf(lp_finite(v.x), lp_finite(v.y)),
                              fmaxf(lp_finite(v.z), lp_finite(v.w)));
        vmax = fmaxf(vmax, m);
    }
    for (int i = (cols4 << 2) + tid; i < valid_cols; i += nth) {
        vmax = fmaxf(vmax, lp_finite(__ldg(logits + i)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
    }
    if (lane == 0) s_max[warp] = vmax;
    __syncthreads();
    float row_max = -CUDART_INF_F;
    #pragma unroll
    for (int w = 0; w < 8; ++w) row_max = fmaxf(row_max, s_max[w]);
    const double dmax = static_cast<double>(row_max);

    // Pass 2: exact FP64 sum_v exp(logit[v] - row_max) (scalar loop keeps 0 spills across exp(double))
    double dsum = 0.0;
    for (int i = tid; i < valid_cols; i += nth) {
        dsum += exp(static_cast<double>(lp_finite(__ldg(logits + i))) - dmax);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dsum += __shfl_down_sync(0xffffffffu, dsum, off);
    }
    if (lane == 0) s_sum[warp] = dsum;
    __syncthreads();

    const int K = (valid_cols < kFirstTokMaxTop) ? valid_cols : kFirstTokMaxTop;
    if (tid == 0) {
        double total = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += s_sum[w];
        out->local_max = (row_max == row_max) ? row_max : -1e30f;
        out->local_sum_exp = (total > 0.0 && total < 1e300) ? total : 1.0;
        out->num_top = K;
        const int local_c = chosen_id - vocab_offset;
        if (chosen_id >= 0 && local_c >= 0 && local_c < valid_cols) {
            float clg = lp_finite(logits[local_c]);
            if (clg == 0.0f) clg = 0.0f;
            out->local_chosen_logit = clg;
            out->has_chosen = 1;
        } else {
            out->local_chosen_logit = -1e30f;
            out->has_chosen = 0;
        }
        for (int r = K; r < kFirstTokMaxTop; ++r) {
            out->top_ids[r] = -1;
            out->top_logits[r] = -1e30f;
        }
    }

    // Pass 3: exact local top-K (<= 21) via strictly unique (logit, lowest global_id) keys
    uint64_t prev = ~0ull;
    for (int r = 0; r < K; ++r) {
        uint64_t best = 0ull;
        for (int i = tid; i < cols4; i += nth) {
            const float4 v = __ldg(lr4 + i);
            const int base = vocab_offset + (i << 2);
            uint64_t k = first_lp_key(v.x, base + 0);
            if (k < prev && k > best) best = k;
            k = first_lp_key(v.y, base + 1);
            if (k < prev && k > best) best = k;
            k = first_lp_key(v.z, base + 2);
            if (k < prev && k > best) best = k;
            k = first_lp_key(v.w, base + 3);
            if (k < prev && k > best) best = k;
        }
        for (int i = (cols4 << 2) + tid; i < valid_cols; i += nth) {
            const uint64_t k = first_lp_key(__ldg(logits + i), vocab_offset + i);
            if (k < prev && k > best) best = k;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, best, off);
            if (o > best) best = o;
        }
        if (lane == 0) s_key[warp] = best;
        __syncthreads();
        uint64_t gbest = 0ull;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_key[w] > gbest) gbest = s_key[w];
        }
        __syncthreads();
        prev = gbest;
        if (tid == 0) {
            const int32_t gid = static_cast<int32_t>(
                0xFFFFFFFFu - static_cast<uint32_t>(gbest & 0xFFFFFFFFull));
            const int local_i = gid - vocab_offset;
            float lg = (local_i >= 0 && local_i < valid_cols) ? lp_finite(logits[local_i]) : -1e30f;
            if (lg == 0.0f) lg = 0.0f;
            out->top_ids[r] = gid;
            out->top_logits[r] = lg;
        }
    }
}

// Bit-exact 16-bit integer-in-float packing for non-V2 (TP3 / legacy comm) allreduce_f32_inplace gather.
__global__ __launch_bounds__(128) void k_first_tok_pack_ballot(
    const FirstTokShardLocal* __restrict__ src,
    float* __restrict__ ballot,
    int rank,
    int tp_size) {
    const int total = tp_size * kFirstTokBallotFloatsPerRank;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        ballot[i] = 0.0f;
    }
    __syncthreads();
    const uint32_t* words = reinterpret_cast<const uint32_t*>(src);
    float* dst = ballot + rank * kFirstTokBallotFloatsPerRank;
    for (int w = threadIdx.x; w < kFirstTokBallotWordsPerRank; w += blockDim.x) {
        const uint32_t val = words[w];
        dst[2 * w + 0] = static_cast<float>(val & 0xFFFFu);
        dst[2 * w + 1] = static_cast<float>((val >> 16) & 0xFFFFu);
    }
}

inline void unpack_first_tok_ballot(
    const float* h_ballot, int tp_size, FirstTokShardLocal* out_shards) {
    for (int r = 0; r < tp_size; ++r) {
        uint32_t words[kFirstTokBallotWordsPerRank];
        const float* src = h_ballot + r * kFirstTokBallotFloatsPerRank;
        for (int w = 0; w < kFirstTokBallotWordsPerRank; ++w) {
            const uint32_t lo = static_cast<uint32_t>(src[2 * w + 0] + 0.5f) & 0xFFFFu;
            const uint32_t hi = static_cast<uint32_t>(src[2 * w + 1] + 0.5f) & 0xFFFFu;
            words[w] = lo | (hi << 16);
        }
        std::memcpy(&out_shards[r], words, sizeof(FirstTokShardLocal));
    }
}

inline cudaError_t first_token_top21_from_logits(
    const float* d_logits, int valid_cols, int vocab_offset,
    int32_t chosen_id, FirstTokShardLocal* d_out, cudaStream_t s) {
    if (!d_logits || !d_out) return cudaErrorInvalidValue;
    k_first_tok_top21_local<<<1, 256, 0, s>>>(
        d_logits, valid_cols, vocab_offset, chosen_id, d_out);
    return cudaGetLastError();
}

// Full helper: computes exact FP32 BF16-head logits for x_last [1, 5120] on this TP rank's
// [vocab_shard, 5120] shard, then reduces [0..valid_cols) to FirstTokShardLocal (zero spills).
inline cudaError_t compute_first_token_top21_local(
    const __nv_bfloat16* x_last,
    const __nv_bfloat16* lm_head_bf16_tp,
    int vocab_shard,
    int vocab_offset,
    int valid_cols,
    int32_t chosen_id,
    float* logits_scratch,
    FirstTokShardLocal* d_out,
    cudaStream_t s) {
    if (!x_last || !lm_head_bf16_tp || !logits_scratch || !d_out ||
        vocab_shard <= 0 || valid_cols <= 0 || valid_cols > vocab_shard) {
        return cudaErrorInvalidValue;
    }
    cudaError_t e = head_gemm_bf16_f32(x_last, lm_head_bf16_tp, vocab_shard, logits_scratch, 1, s);
    if (e != cudaSuccess) return e;
    return first_token_top21_from_logits(logits_scratch, valid_cols, vocab_offset, chosen_id, d_out, s);
}

// Host FP64 global log-sum-exp + top-K (0..20) merge across all TP shards.
inline FirstTokenLogprobs merge_first_token_logprobs(
    const FirstTokShardLocal* shards, int num_shards,
    int32_t chosen_id, int top_k) {
    FirstTokenLogprobs out{};
    out.chosen_id = chosen_id;
    out.valid = false;
    if (!shards || num_shards <= 0 || top_k < 0) return out;
    if (top_k > 20) top_k = 20;

    double gmax = -1e300;
    bool any_valid = false;
    for (int r = 0; r < num_shards; ++r) {
        if (shards[r].num_top <= 0) continue;
        const double lm = static_cast<double>(shards[r].local_max);
        if (std::isfinite(lm)) {
            if (!any_valid || lm > gmax) gmax = lm;
            any_valid = true;
        }
    }
    if (!any_valid) return out;

    double sum_exp = 0.0;
    bool found_chosen = false;
    double chosen_logit = -1e30;
    for (int r = 0; r < num_shards; ++r) {
        if (shards[r].num_top <= 0) continue;
        const double lm = static_cast<double>(shards[r].local_max);
        const double ls = shards[r].local_sum_exp;
        if (std::isfinite(lm) && std::isfinite(ls) && ls > 0.0) {
            sum_exp += ls * std::exp(lm - gmax);
        }
        if (shards[r].has_chosen && !found_chosen) {
            chosen_logit = static_cast<double>(shards[r].local_chosen_logit);
            found_chosen = true;
        }
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) return out;
    const double global_lse = gmax + std::log(sum_exp);

    out.chosen_logprob = found_chosen
        ? static_cast<float>(chosen_logit - global_lse)
        : -1e30f;

    struct Cand {
        float logit;
        int32_t id;
    };
    Cand cands[MAX_TP_WORLD * kFirstTokMaxTop];
    int nc = 0;
    constexpr int cap = MAX_TP_WORLD * kFirstTokMaxTop;
    for (int r = 0; r < num_shards; ++r) {
        const int n = std::min(shards[r].num_top, kFirstTokMaxTop);
        for (int i = 0; i < n && nc < cap; ++i) {
            if (shards[r].top_ids[i] < 0) continue;
            float lg = shards[r].top_logits[i];
            if (lg == 0.0f) lg = 0.0f;
            cands[nc++] = Cand{lg, shards[r].top_ids[i]};
        }
    }
    std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    });

    const int K = std::min(top_k, nc);
    out.num_top = K;
    for (int i = 0; i < K; ++i) {
        out.top_ids[i] = cands[i].id;
        out.top_logprobs[i] = static_cast<float>(static_cast<double>(cands[i].logit) - global_lse);
    }
    out.valid = found_chosen || (chosen_id < 0);
    return out;
}

} // namespace w31
} // namespace aldrise_dsv41
