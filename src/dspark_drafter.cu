// ALDRISE Engine DSV41 — Module 7b: CUDA-Graph TP=3 DSpark Drafter
// Implements DSparkTp3Drafter (include/dsv41_aldrise.cuh Section 11).
//
// Exact DeepSeek-V4.1-Flash-1214 DSpark speculative drafting path:
//   * seed_rings: backbone taps -> main_proj/main_norm -> per-MTP-layer wkv/kv_norm ->
//     standard RoPE (compress_ratio 0, theta 10000, last 64 dims) -> UE8M0 block-32 FP8
//     grid rounding -> 128-slot MTP KV ring write.
//   * draft_block5: one persistent device-argument-driven CUDA graph containing:
//       Step A: ring slots are seeded by seed_rings / push_provisional_rings (no per-step tap projection)
//       Step B: embed [anchor, noise x4] -> 4 HCA copies + identity pre_mix
//       Step C: MTP layers 40,41,42 (mHC attn -> DSparkAttention TP=3 -> mHC ffn -> TP=3 MoE)
//       Step D: forward_head (unnormed hc_pre for confidence, normed fp8 lm_head,
//               fused Markov GEMV+bias+local Top-1 argmax, comm allmax_top1,
//               confidence_proj + sigmoid) -> pinned output and optional CF D2H copies.

#include "dsv41_aldrise.cuh"
#include "shared_gumbel.cuh"
#include "svd.cuh"
#include "v2_lean_rdma.cuh"
#include "mxfp4_draft_gemv.cuh"
#include "v2_dec_fp4.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <type_traits>

namespace aldrise_dsv41 {

// W10-A bridge: weight_loader_tp3.cpp (g++ TU) calls these to convert only
// MTP layers 40..42 and the drafter-only Markov head when DSV41_DRAFT_FP4=1.
cudaError_t dsv41_launch_fp8_to_mxfp4(const uint8_t* fp8, const uint8_t* sc,
                                      uint8_t* packed, uint8_t* mxs,
                                      int N, int K, cudaStream_t s) {
    return mxfp4_draft::launch_fp8_to_mxfp4(fp8, sc, packed, mxs, N, K, s);
}
cudaError_t dsv41_launch_bf16_to_mxfp4(const __nv_bfloat16* src,
                                       uint8_t* packed, uint8_t* mxs,
                                       int N, int K, cudaStream_t s) {
    return mxfp4_draft::launch_bf16_to_mxfp4(src, packed, mxs, N, K, s);
}

namespace {

// Wave 35: raised from 16 to 64 so batched drafting (<= 8 slots x 7 rows)
// can pack all streams into one MTP dense/MoE/head4/Markov pass. Single-slot
// DraftOut still only uses the first <block_size> rows.
static constexpr int DSPARK_ROWS = 64; // compile-time buffer upper bound
static constexpr int DSPARK_BATCH_SLOTS = 8;
static constexpr int CF_CONF_TAIL = DSPARK_MAX_BLOCK; // 16 floats: covers B=1..15 (256 floats total at B=15)
static constexpr int DSPARK_CF_REC_MAX = MAX_TP_WORLD * DSPARK_MAX_BLOCK * 4; // 256
static constexpr int DSPARK_CF_WORDS_MAX = DSPARK_CF_REC_MAX + CF_CONF_TAIL; // 272
static constexpr int FORK_DEPTH = 3;
static constexpr int MARKOV_PATHS = FORK_DEPTH + 1;
static constexpr int MARKOV_GATHER_STRIDE = MARKOV_PATHS * 4 * MAX_TP_WORLD;
// W10-A: 512 blocks (4096 warps) fills 188-SM RTX PRO / hides L2 latency;
// partials2 allocation scales with MARKOV_PARTIALS below.
static constexpr int MARKOV_GEMV_BLOCKS = 512;
// Wave 32 GB10 A/B: 4 CTAs/SM (192 blocks on 48-SM GB10) is 15%/14% faster
// than 512 blocks for M=5/M=7 Markov chains; RTX 188-SM keeps 512. Grid size
// changes only the associative Top-1/Top-2 max reduction tree (bit-exact).
inline int markov_gemv_blocks() {
    static const int v = []() {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sms > 0) {
            int b = 4 * sms;
            if (b < 64) b = 64;
            if (b > MARKOV_GEMV_BLOCKS) b = MARKOV_GEMV_BLOCKS;
            return b;
        }
        return MARKOV_GEMV_BLOCKS;
    }();
    return v;
}
static constexpr int MARKOV_WARPS_PER_BLOCK = 8;
static constexpr int MARKOV_PARTIALS = MARKOV_GEMV_BLOCKS * MARKOV_WARPS_PER_BLOCK; // 4096
// Wave 15-B / Wave 58 CF-MLP lockstep layout: [tp_size][block_size][4] rank-summed
// records followed by CF_CONF_TAIL (16) floats; slots [0..rows-1] hold rank-0's
// confidence logits and inactive slots are zero (128 floats at B=7, 256 at B=15).

struct alignas(16) DraftArgs {
    int32_t anchor_token;
    int32_t anchor_pos;
    int32_t pad;
    uint32_t sync_seq;
    uint64_t seed;
    float temperature;
    // Wave 35 (BUG 5.3): batched draft fields (batch_rows == 0 selects the
    // untouched single-slot path).
    int32_t batch_rows;
    int32_t batch_nslots;
    int32_t row_pos[DSPARK_ROWS];       // absolute rope position per packed row
    int32_t row_tok[DSPARK_ROWS];       // input token per packed row (anchor/noise)
    int32_t slot_anchor_pos[DSPARK_BATCH_SLOTS];
    int32_t slot_anchor_tok[DSPARK_BATCH_SLOTS];
    uint64_t slot_seed[DSPARK_BATCH_SLOTS];
    float slot_temp[DSPARK_BATCH_SLOTS];
    // Wave 63: per-depth coupled Gumbel temperature scale for the drafter only
    // (DSV41_GCOUPLE; target verifier always uses exact 1.0 * T * G).
    float gcouple[DSPARK_MAX_BLOCK];
    // Wave 70: per-slot MTP window ring pointers in DraftArgs so draft_block_batch
    // CUDA graphs key only on (n_slots, rows, noisy) instead of bank-tuple LRU!
    const __nv_bfloat16* slot_rings[DSPARK_BATCH_SLOTS][NUM_MTP_LAYERS];
};

static const float* dspark_gcouple_env() {
    static const struct Table {
        float v[DSPARK_MAX_BLOCK];
        Table() {
            // Wave 63 default: balanced tapered coupled Gumbel scale for the drafter only
            // (calibrates 3L MTP logit temperature to 40L target; 100% lossless since
            // target verifier always uses exact 1.0*T*G; overridable via DSV41_GCOUPLE).
            static const float kDef[DSPARK_MAX_BLOCK] = {
                0.80f, 0.76f, 0.72f, 0.68f, 0.64f, 0.60f, 0.58f, 0.58f,
                0.58f, 0.58f, 0.58f, 0.58f, 0.58f, 0.58f, 0.58f, 0.58f
            };
            for (int i = 0; i < DSPARK_MAX_BLOCK; ++i) v[i] = kDef[i];
            const char* e = std::getenv("DSV41_GCOUPLE");
            if (!e || !*e) e = std::getenv("DSGB10_GCOUPLE");
            if (e && *e) {
                const char* p = e;
                int n = 0;
                float last = 1.0f;
                while (*p && n < DSPARK_MAX_BLOCK) {
                    char* end = nullptr;
                    const float x = std::strtof(p, &end);
                    if (end == p) break;
                    last = (x >= 0.0f && x <= 4.0f) ? x : 1.0f;
                    v[n++] = last;
                    p = (*end == ',') ? (end + 1) : end;
                    if (*end && *end != ',') break;
                }
                if (n > 0) {
                    for (int i = n; i < DSPARK_MAX_BLOCK; ++i) v[i] = last;
                }
            }
        }
    } tbl;
    return tbl.v;
}

struct DraftOut {
    int32_t toks[DSPARK_ROWS];
    float   conf[DSPARK_ROWS];
    int32_t top2_toks[DSPARK_ROWS];
    float   top2_gap[DSPARK_ROWS];
    // An alternate at slot i consumes row i, continuation d consumes row i+d.
    int32_t next[FORK_DEPTH][DSPARK_ROWS];
    float gaps[FORK_DEPTH][DSPARK_ROWS];
    // Wave 14-B: raw (pre-sigmoid) confidence logits for CfMlpW12.
    float conf_logit[DSPARK_ROWS];
    // Wave 43C: calibrated top-1 / top-2 marginal probabilities per slot for
    // the cost-aware verification tree builder (v2_tree_spec.h). Computed
    // from conf_logit + top2_gap with the draft_width logistic calibration.
    float top1_prob[DSPARK_ROWS];
    float top2_prob[DSPARK_ROWS];
};
static_assert(sizeof(DraftOut) == DSPARK_ROWS * (28 + 8 * FORK_DEPTH));

// Wave 16-B: DSV41_DRAFT_FP4 bitmask (standard =79 = bits 0,1,2,3,6; =95 adds bit4 wqkv_a):
//   bit0(1)  shared_w13 + shared_w2
//   bit1(2)  wo_b
//   bit2(4)  wo_a
//   bit3(8)  wq_b
//   bit4(16) wqkv_a (OFF in =79; pure FP8)
//   bit5(32) markov_head (kept pure FP8 even if set)
//   bit6(64) lm_head -> head4 (same MXFP4 copy as DSV41_DRAFT_HEAD4=1)
// =0 pure FP8 MTP; =1 legacy W10-A all-UE8M0 conversion (backwards compat);
// >1 selects the layout-1 FP16-scale v2_dec_fp4 path converted at init time.
static constexpr int DRAFT_FP4_BIT_SHARED = 1;
static constexpr int DRAFT_FP4_BIT_WO_B   = 2;
static constexpr int DRAFT_FP4_BIT_WO_A   = 4;
static constexpr int DRAFT_FP4_BIT_WQ_B   = 8;
static constexpr int DRAFT_FP4_BIT_WQKV_A = 16;
static constexpr int DRAFT_FP4_BIT_MARKOV = 32;
static constexpr int DRAFT_FP4_BIT_LMHEAD = 64;

static bool w57_spin_sync() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W57_SPIN_SYNC");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

__global__ void k_w57_signal_draft_done(uint32_t* __restrict__ d_flag,
                                        const DraftArgs* __restrict__ args) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        const uint32_t seq = args->sync_seq;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(d_flag), "r"(seq) : "memory");
    }
}

static int draft_fp4_env() {
    const char* ov = std::getenv("DSV41_W55_DRAFT_FP4_OVERRIDE");
    if (ov && ov[0]) {
        const int v = std::atoi(ov);
        return v > 0 ? v : 0;
    }
    const char* e = std::getenv("DSV41_DRAFT_FP4");
    if (!e || !e[0]) return 0;
    const int v = std::atoi(e);
    return v > 0 ? v : 0;
}
static int draft_fp4_mask() {
    const int v = draft_fp4_env();
    return v > 1 ? v : 0;
}
static bool draft_fp4_batch_only() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W69_DRAFT_FP4_BATCH_ONLY");
        return e && *e && std::atoi(e) != 0;
    }();
    return on;
}
static bool w70_batch_draft_fp4_95_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W70_BATCH_DRAFT_FP4_95");
        if (e && *e) return std::atoi(e) != 0;
        return true;
    }();
    return on;
}
static bool w70_draft_dyn_rings_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W70_DRAFT_DYN_RINGS");
        if (e && *e) return std::atoi(e) != 0;
        return true;
    }();
    return on;
}
static int w70_pctree_fuse1_mode() {
    static const int v = []() {
        const char* e = std::getenv("DSV41_W70_PCTREE_FUSE1");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return v;
}

// Wave 14-B: DSV41_DRAFT_HEAD4=1 selects full-vocab MXFP4 head4 + full-vocab
// FP8 Markov (never shortlist-truncated) and enables the per-rank CF scan.
// Wave 16-B: DSV41_DRAFT_FP4 bit6 (=64, e.g. =79) enables the same head4.
static bool draft_head4_enabled() {
    static const bool on = []() {
        const char* ov = std::getenv("DSV41_W55_DRAFT_FP4_OVERRIDE");
        if (ov && ov[0]) return (draft_fp4_mask() & DRAFT_FP4_BIT_LMHEAD) != 0;
        const char* e = std::getenv("DSV41_DRAFT_HEAD4");
        return (e && e[0] == '1' && !e[1]) || ((draft_fp4_mask() & DRAFT_FP4_BIT_LMHEAD) != 0);
    }();
    return on;
}

// Wave 63: optional FP8 drafter lm_head at T > 0 (eliminates 4-bit MXFP4 logit
// quantization noise on Gumbel-coupled drafts while keeping cf_piggy + TC Markov
// + clean CF-MLP and 0-ULP unchanged T = 0.0).
// 0 = head4 (default), 1 = FP8 solo T>0, 2 = FP8 solo+batch T>0, 3 = FP8 batch-only T>0.
static int draft_head_fp8_t1_mode() {
    static const int mode = []() {
        const char* e = std::getenv("DSV41_DRAFT_HEAD_FP8_T1");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return mode;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int rope_position(int base_pos, const int32_t* dyn_pos,
                                             int pos_offset, int row) {
    const int base = dyn_pos ? dyn_pos[0] : base_pos;
    return base + pos_offset + row;
}

// ----------------------------------------------------------------------------
// Basic kernels: RMSNorm, RoPE, embed, copy helpers
// ----------------------------------------------------------------------------
__global__ void k_rmsnorm_rows_bf16(const __nv_bfloat16* src,
                                    const __nv_bfloat16* __restrict__ weight,
                                    __nv_bfloat16* dst,
                                    int rows, int cols, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* srow = src + (size_t)row * cols;
    __nv_bfloat16* drow = dst + (size_t)row * cols;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = __bfloat162float(srow[i]);
        sum += v * v;
    }
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        const int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = __bfloat162float(srow[i]);
        const float w = __bfloat162float(weight[i]);
        drow[i] = __float2bfloat16_rn(v * inv_rms * w);
    }
}

// Wave 20-B: unrolled HIDDEN_DIM=5120 variant of k_rmsnorm_rows_bf16. Same
// per-thread summation order and block reduction (bit-exact); the compile-time
// unroll lets the 20 strided loads per thread issue concurrently (kills the
// ~12 us latency-bound final_norm launch).
__global__ void k_rmsnorm_final_h5120(const __nv_bfloat16* __restrict__ src,
                                      const __nv_bfloat16* __restrict__ weight,
                                      __nv_bfloat16* __restrict__ dst,
                                      int rows, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* srow = src + (size_t)row * HIDDEN_DIM;
    __nv_bfloat16* drow = dst + (size_t)row * HIDDEN_DIM;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < HIDDEN_DIM / 256; ++k) {
        const float v = __bfloat162float(srow[tid + k * 256]);
        sum += v * v;
    }
    __shared__ float smem[32];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(HIDDEN_DIM) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    #pragma unroll
    for (int k = 0; k < HIDDEN_DIM / 256; ++k) {
        const int i = tid + k * 256;
        drow[i] = __float2bfloat16_rn(__bfloat162float(srow[i]) * inv_rms *
                                      __bfloat162float(weight[i]));
    }
}

// Applies RoPE (forward or inverse) to the last 64 dims of every [head, 512] vector.
// data layout: [rows, heads, head_dim] BF16. `rope_tbl` row stride 64: cos[32], sin[32].
__global__ void k_rope_last64_bf16(__nv_bfloat16* __restrict__ data,
                                   const float* __restrict__ rope_tbl,
                                   int rows, int heads, int head_dim,
                                   int base_pos, const int32_t* __restrict__ dyn_pos,
                                   int pos_offset, int inverse) {
    const int total = rows * heads * 32;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int j = tid & 31;
    const int hrow = tid >> 5; // row*heads + head
    const int row = hrow / heads;
    const int pos = rope_position(base_pos, dyn_pos, pos_offset, row);
    const int rbase = (pos >= 0 && pos < 100000000) ? (pos * 64) : 0;
    const float c = rope_tbl[rbase + j];
    const float s = rope_tbl[rbase + 32 + j];
    __nv_bfloat16* base = data + ((size_t)hrow * head_dim) + (head_dim - ROPE_DIM);
    const float x0 = __bfloat162float(base[2 * j]);
    const float x1 = __bfloat162float(base[2 * j + 1]);
    float y0, y1;
    if (inverse) {
        y0 = x0 * c + x1 * s;
        y1 = -x0 * s + x1 * c;
    } else {
        y0 = x0 * c - x1 * s;
        y1 = x0 * s + x1 * c;
    }
    base[2 * j]     = __float2bfloat16_rn(y0);
    base[2 * j + 1] = __float2bfloat16_rn(y1);
}

[[maybe_unused]] __global__ void k_store_ring_rows(__nv_bfloat16* __restrict__ ring,
                                  const __nv_bfloat16* __restrict__ src,
                                  int rows, int first_pos) {
    const int total = rows * HEAD_DIM;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int row = tid / HEAD_DIM;
    const int d = tid - row * HEAD_DIM;
    const int slot = (first_pos + row) & (WINDOW_SIZE - 1);
    ring[(size_t)slot * HEAD_DIM + d] = src[(size_t)row * HEAD_DIM + d];
}

__global__ void k_split_norm_qkv_dspark(const __nv_bfloat16* __restrict__ qkv,
                                        const __nv_bfloat16* __restrict__ q_norm,
                                        const __nv_bfloat16* __restrict__ kv_norm,
                                        const float* __restrict__ rope_tbl,
                                        const int32_t* __restrict__ dyn_pos,
                                        __nv_bfloat16* __restrict__ qr_out,
                                        __nv_bfloat16* __restrict__ kv_out,
                                        int rows, float eps) {
    const int row = blockIdx.x;
    const int is_kv = blockIdx.y;
    if (row >= rows) return;
    const int dim = is_kv ? HEAD_DIM : Q_LORA_RANK;
    const __nv_bfloat16* srow = qkv + (size_t)row * (Q_LORA_RANK + HEAD_DIM) + (is_kv ? Q_LORA_RANK : 0);
    const __nv_bfloat16* weight = is_kv ? kv_norm : q_norm;
    __nv_bfloat16* drow = (is_kv ? kv_out : qr_out) + (size_t)row * dim;
    float sum = 0.0f;
    if (!is_kv) {
        #pragma unroll
        for (int k = 0; k < Q_LORA_RANK / 256; ++k) {
            const float v = __bfloat162float(srow[threadIdx.x + k * 256]);
            sum += v * v;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < HEAD_DIM / 256; ++k) {
            const float v = __bfloat162float(srow[threadIdx.x + k * 256]);
            sum += v * v;
        }
    }
    __shared__ float smem[32];
    __shared__ float s_kv[HEAD_DIM];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        const int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    if (!is_kv) {
        #pragma unroll
        for (int k = 0; k < Q_LORA_RANK / 256; ++k) {
            const int i = threadIdx.x + k * 256;
            drow[i] = __float2bfloat16_rn(__bfloat162float(srow[i]) * inv_rms * __bfloat162float(weight[i]));
        }
        return;
    }
    #pragma unroll
    for (int k = 0; k < HEAD_DIM / 256; ++k) {
        const int i = threadIdx.x + k * 256;
        __nv_bfloat16 b = __float2bfloat16_rn(__bfloat162float(srow[i]) * inv_rms * __bfloat162float(weight[i]));
        s_kv[i] = __bfloat162float(b);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int j = threadIdx.x;
        const int pos = rope_position(0, dyn_pos, 1, row);
        const int rbase = (pos >= 0 && pos < 100000000) ? (pos * 64) : 0;
        const float c = rope_tbl[rbase + j];
        const float sn = rope_tbl[rbase + 32 + j];
        const int base = HEAD_DIM - ROPE_DIM + 2 * j;
        const float x0 = s_kv[base];
        const float x1 = s_kv[base + 1];
        s_kv[base]     = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * sn));
        s_kv[base + 1] = __bfloat162float(__float2bfloat16_rn(x0 * sn + x1 * c));
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int col = (pass * 8 + wid) * 32 + lane;
        const float val = s_kv[col];
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
        const float sf = ue8m0_to_float(ue);
        const float qv = fminf(fmaxf(val / sf, -448.0f), 448.0f);
        const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        const __half hv = __half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
        drow[col] = __float2bfloat16(__half2float(hv) * sf);
    }
}

// Wave 35: batched variant reading absolute per-row rope positions from
// DraftArgs::row_pos[] (identical arithmetic to k_split_norm_qkv_dspark).
__global__ void k_split_norm_qkv_dspark_batch(const __nv_bfloat16* __restrict__ qkv,
                                              const __nv_bfloat16* __restrict__ q_norm,
                                              const __nv_bfloat16* __restrict__ kv_norm,
                                              const float* __restrict__ rope_tbl,
                                              const DraftArgs* __restrict__ args,
                                              __nv_bfloat16* __restrict__ qr_out,
                                              __nv_bfloat16* __restrict__ kv_out,
                                              int rows, float eps) {
    const int row = blockIdx.x;
    const int is_kv = blockIdx.y;
    if (row >= rows) return;
    const int dim = is_kv ? HEAD_DIM : Q_LORA_RANK;
    const __nv_bfloat16* srow = qkv + (size_t)row * (Q_LORA_RANK + HEAD_DIM) + (is_kv ? Q_LORA_RANK : 0);
    const __nv_bfloat16* weight = is_kv ? kv_norm : q_norm;
    __nv_bfloat16* drow = (is_kv ? kv_out : qr_out) + (size_t)row * dim;
    float sum = 0.0f;
    if (!is_kv) {
        #pragma unroll
        for (int k = 0; k < Q_LORA_RANK / 256; ++k) {
            const float v = __bfloat162float(srow[threadIdx.x + k * 256]);
            sum += v * v;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < HEAD_DIM / 256; ++k) {
            const float v = __bfloat162float(srow[threadIdx.x + k * 256]);
            sum += v * v;
        }
    }
    __shared__ float smem[32];
    __shared__ float s_kv[HEAD_DIM];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        const int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    if (!is_kv) {
        #pragma unroll
        for (int k = 0; k < Q_LORA_RANK / 256; ++k) {
            const int i = threadIdx.x + k * 256;
            drow[i] = __float2bfloat16_rn(__bfloat162float(srow[i]) * inv_rms * __bfloat162float(weight[i]));
        }
        return;
    }
    #pragma unroll
    for (int k = 0; k < HEAD_DIM / 256; ++k) {
        const int i = threadIdx.x + k * 256;
        __nv_bfloat16 b = __float2bfloat16_rn(__bfloat162float(srow[i]) * inv_rms * __bfloat162float(weight[i]));
        s_kv[i] = __bfloat162float(b);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int j = threadIdx.x;
        const int pos = args->row_pos[row];
        const int rbase = (pos >= 0 && pos < 100000000) ? (pos * 64) : 0;
        const float c = rope_tbl[rbase + j];
        const float sn = rope_tbl[rbase + 32 + j];
        const int base = HEAD_DIM - ROPE_DIM + 2 * j;
        const float x0 = s_kv[base];
        const float x1 = s_kv[base + 1];
        s_kv[base]     = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * sn));
        s_kv[base + 1] = __bfloat162float(__float2bfloat16_rn(x0 * sn + x1 * c));
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int col = (pass * 8 + wid) * 32 + lane;
        const float val = s_kv[col];
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
        const float sf = ue8m0_to_float(ue);
        const float qv = fminf(fmaxf(val / sf, -448.0f), 448.0f);
        const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        const __half hv = __half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
        drow[col] = __float2bfloat16(__half2float(hv) * sf);
    }
}

__global__ void k_inv_rope_to_fp8_dspark(const __nv_bfloat16* __restrict__ data,
                                         uint8_t* __restrict__ out_fp8,
                                         uint8_t* __restrict__ out_scale,
                                         const float* __restrict__ rope_tbl,
                                         const int32_t* __restrict__ dyn_pos,
                                         int rows, int heads) {
    const long long total_blocks = (long long)rows * heads * (HEAD_DIM / 32);
    const long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int rh = (int)(wg >> 4);
    const int kb = (int)(wg & 15);
    const int col = kb * 32 + lane;
    float val = __bfloat162float(data[(size_t)rh * HEAD_DIM + col]);
    if (kb >= 14) {
        const int row = rh / heads;
        const int pos = rope_position(0, dyn_pos, 1, row);
        const int rbase = (pos >= 0 && pos < 100000000) ? (pos * 64) : 0;
        const int j = (col - (HEAD_DIM - ROPE_DIM)) >> 1;
        const float c = rope_tbl[rbase + j];
        const float sn = rope_tbl[rbase + 32 + j];
        const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        const float rot = (lane & 1) ? (-partner * sn + val * c) : (val * c + partner * sn);
        val = __bfloat162float(__float2bfloat16_rn(rot));
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const float inv_s = 1.0f / ue8m0_to_float(ue);
    const float qv = fminf(fmaxf(val * inv_s, -448.0f), 448.0f);
    out_fp8[(size_t)rh * HEAD_DIM + col] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) out_scale[wg] = ue;
}

// Wave 50 Lever 3A: scatter accepted rows from raw wkv scratch [M_total, 3, HEAD_DIM]
// into per-bank 128-slot MTP window rings with exact RMSNorm + RoPE(dst_pos) +
// block-32 E4M3(UE8M0) grid quant (bit-exact to k_norm_rope_fp8_store_ring).
struct SeedRingTable {
    __nv_bfloat16* r[8][NUM_MTP_LAYERS];
};
struct SeedNormTable {
    const __nv_bfloat16* w[NUM_MTP_LAYERS];
};
__global__ __launch_bounds__(256)
void k_norm_rope_fp8_scatter_ring(const __nv_bfloat16* __restrict__ scratch,
                                  const DSparkTp3Drafter::SeedScatterItem* __restrict__ items,
                                  int n_items,
                                  int M_total,
                                  const __grid_constant__ SeedRingTable rings,
                                  const __grid_constant__ SeedNormTable norms,
                                  const float* __restrict__ rope_tbl,
                                  float eps) {
    const int item_idx = blockIdx.x;
    const int mtp_idx = blockIdx.y;
    if (item_idx >= n_items || mtp_idx >= NUM_MTP_LAYERS) return;
    const auto it = items[item_idx];
    if (it.row_idx < 0 || it.row_idx >= M_total || it.bank < 0 || it.bank >= 8) return;
    __nv_bfloat16* ring = rings.r[it.bank][mtp_idx];
    const __nv_bfloat16* norm_w = norms.w[mtp_idx];
    if (!ring || !norm_w) return;
    const __nv_bfloat16* src = scratch + ((size_t)mtp_idx * M_total + it.row_idx) * HEAD_DIM;
    const int tid = threadIdx.x;
    const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(src + tid * 2);
    float2 f = __bfloat1622float2(sv);
    float sum = f.x * f.x + f.y * f.y;

    __shared__ float smem[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(HEAD_DIM) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const __nv_bfloat162 wv = __ldg(reinterpret_cast<const __nv_bfloat162*>(norm_w + tid * 2));
    const float2 wf = __bfloat1622float2(wv);
    f.x = __bfloat162float(__float2bfloat16_rn(f.x * inv_rms * wf.x));
    f.y = __bfloat162float(__float2bfloat16_rn(f.y * inv_rms * wf.y));

    if (tid >= 224) {
        const int j = tid - 224;
        const int pos = it.dst_pos;
        const int rbase = (pos >= 0 && pos < 100000000) ? (pos * 64) : 0;
        const float c = rope_tbl[rbase + j];
        const float s = rope_tbl[rbase + 32 + j];
        const float y0 = f.x * c - f.y * s;
        const float y1 = f.x * s + f.y * c;
        f.x = __bfloat162float(__float2bfloat16_rn(y0));
        f.y = __bfloat162float(__float2bfloat16_rn(y1));
    }

    float amax = fmaxf(fabsf(f.x), fabsf(f.y));
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const float sf = ue8m0_to_float(ue);
    const float inv_s = 1.0f / sf;
    const __nv_fp8_storage_t q0 = __nv_cvt_float_to_fp8(fminf(fmaxf(f.x * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t q1 = __nv_cvt_float_to_fp8(fminf(fmaxf(f.y * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3);
    const __half h0 = __half(__nv_cvt_fp8_to_halfraw(q0, __NV_E4M3));
    const __half h1 = __half(__nv_cvt_fp8_to_halfraw(q1, __NV_E4M3));
    const __nv_bfloat162 outv = __floats2bfloat162_rn(__half2float(h0) * sf, __half2float(h1) * sf);
    const int slot = it.dst_pos & (WINDOW_SIZE - 1);
    *reinterpret_cast<__nv_bfloat162*>(ring + (size_t)slot * HEAD_DIM + tid * 2) = outv;
}

// Fused MTP seed_rings post-projection kernel: RMSNorm(512) + RoPE(last 64) + block-32 E4M3(UE8M0) grid quant + ring store,
// replacing 4 separate kernels (12 eager launches -> 3 launches per speculative decode step!).
__global__ __launch_bounds__(256)
void k_norm_rope_fp8_store_ring(const __nv_bfloat16* __restrict__ src,
                                const __nv_bfloat16* __restrict__ norm_w,
                                const float* __restrict__ rope_tbl,
                                __nv_bfloat16* __restrict__ ring,
                                int rows, int first_pos, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x; // 0..255 -> elements [2*tid, 2*tid+1] of 512-dim row
    const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(src + (size_t)row * HEAD_DIM + tid * 2);
    float2 f = __bfloat1622float2(sv);
    float sum = f.x * f.x + f.y * f.y;

    __shared__ float smem[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(HEAD_DIM) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const __nv_bfloat162 wv = __ldg(reinterpret_cast<const __nv_bfloat162*>(norm_w + tid * 2));
    const float2 wf = __bfloat1622float2(wv);
    f.x = __bfloat162float(__float2bfloat16_rn(f.x * inv_rms * wf.x));
    f.y = __bfloat162float(__float2bfloat16_rn(f.y * inv_rms * wf.y));

    if (tid >= 224) {
        const int j = tid - 224; // 0..31
        const int pos = first_pos + row;
        const int rbase = (pos >= 0 && pos < 100000000) ? (pos * 64) : 0;
        const float c = rope_tbl[rbase + j];
        const float s = rope_tbl[rbase + 32 + j];
        const float y0 = f.x * c - f.y * s;
        const float y1 = f.x * s + f.y * c;
        f.x = __bfloat162float(__float2bfloat16_rn(y0));
        f.y = __bfloat162float(__float2bfloat16_rn(y1));
    }

    // Half-warp (16 threads x 2 elems = 32 elems) block-32 E4M3(UE8M0) grid rounding
    float amax = fmaxf(fabsf(f.x), fabsf(f.y));
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const float sf = ue8m0_to_float(ue);
    const float inv_s = 1.0f / sf;
    const __nv_fp8_storage_t q0 = __nv_cvt_float_to_fp8(fminf(fmaxf(f.x * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t q1 = __nv_cvt_float_to_fp8(fminf(fmaxf(f.y * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3);
    const __nv_bfloat16 b0 = __float2bfloat16(__half2float(__half(__nv_cvt_fp8_to_halfraw(q0, __NV_E4M3))) * sf);
    const __nv_bfloat16 b1 = __float2bfloat16(__half2float(__half(__nv_cvt_fp8_to_halfraw(q1, __NV_E4M3))) * sf);

    const int slot = (first_pos + row) & (WINDOW_SIZE - 1);
    *reinterpret_cast<__nv_bfloat162*>(ring + (size_t)slot * HEAD_DIM + tid * 2) = __halves2bfloat162(b0, b1);
}

__global__ void k_push_pop_provisional_ring(__nv_bfloat16* __restrict__ ring0,
                                            __nv_bfloat16* __restrict__ ring1,
                                            __nv_bfloat16* __restrict__ ring2,
                                            const __nv_bfloat16* __restrict__ draft_kvs,
                                            __nv_bfloat16* __restrict__ saved_slots,
                                            int first_pos, int is_pop, int rows) {
    const int mtp = blockIdx.x; // 0..2
    const int r   = blockIdx.y; // 0..rows-1
    if (mtp >= NUM_MTP_LAYERS || r >= rows) return;
    __nv_bfloat16* ring = (mtp == 0) ? ring0 : ((mtp == 1) ? ring1 : ring2);
    const int slot = (first_pos + r) & (WINDOW_SIZE - 1);
    const size_t flat = ((size_t)mtp * rows + r) * HEAD_DIM;
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        if (is_pop) {
            ring[(size_t)slot * HEAD_DIM + d] = saved_slots[flat + d];
        } else {
            saved_slots[flat + d] = ring[(size_t)slot * HEAD_DIM + d];
            ring[(size_t)slot * HEAD_DIM + d] = draft_kvs[flat + d];
        }
    }
}

__global__ void k_embed_draft(const __nv_bfloat16* __restrict__ embed,
                              const DraftArgs* __restrict__ args,
                              const __nv_bfloat16* __restrict__ l0_rms_weight,
                              int32_t* __restrict__ tok_ids,
                              float* __restrict__ pre0,
                              __nv_bfloat16* __restrict__ h,
                              __nv_bfloat16* __restrict__ out_x_norm) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= DSPARK_ROWS) return;
    const int raw_tok = (row == 0) ? args->anchor_token : DSPARK_NOISE_TOKEN;
    const int tok = (raw_tok >= 0 && raw_tok < VOCAB_SIZE) ? raw_tok : DSPARK_NOISE_TOKEN;
    const __nv_bfloat16* erow = embed + (size_t)tok * HIDDEN_DIM;
    float y[HIDDEN_DIM / 256];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < HIDDEN_DIM / 256; ++i) {
        const int d = tid + i * 256;
        const __nv_bfloat16 v = erow[d];
        #pragma unroll
        for (int c = 0; c < HC_MULT; ++c) {
            h[((size_t)row * HC_MULT + c) * HIDDEN_DIM + d] = v;
        }
        const float fv = __bfloat162float(v);
        y[i] = fv;
        sum_sq += fv * fv;
    }
    if (l0_rms_weight && out_x_norm) {
        __shared__ float sh[8];
        float v = sum_sq;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        if (tid == 0) {
            float t = 0.0f;
            for (int w = 0; w < 8; ++w) t += sh[w];
            sh[0] = t;
        }
        __syncthreads();
        const float scale = rsqrtf(sh[0] / float(HIDDEN_DIM) + 1e-20f);
        __nv_bfloat16* nx = out_x_norm + (size_t)row * HIDDEN_DIM;
        #pragma unroll
        for (int i = 0; i < HIDDEN_DIM / 256; ++i) {
            const int d = tid + i * 256;
            nx[d] = __float2bfloat16(y[i] * scale * __bfloat162float(l0_rms_weight[d]));
        }
    }
    if (tid < HC_MULT) {
        pre0[row * HC_MULT + tid] = (tid == 0) ? 1.0f : 0.0f;
    }
    if (row == 0 && tid == 0) {
        tok_ids[0] = args->anchor_token;
        #pragma unroll
        for (int i = 1; i <= DSPARK_MAX_BLOCK; ++i) tok_ids[i] = 0;
    }
}

// Wave 35: batched embed over packed per-slot rows (row_tok[]).
__global__ void k_embed_draft_batch(const __nv_bfloat16* __restrict__ embed,
                                    const DraftArgs* __restrict__ args,
                                    const __nv_bfloat16* __restrict__ l0_rms_weight,
                                    float* __restrict__ pre0,
                                    __nv_bfloat16* __restrict__ h,
                                    __nv_bfloat16* __restrict__ out_x_norm,
                                    int rows_total) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows_total) return;
    const int tok = args->row_tok[row];
    const __nv_bfloat16* erow = embed + (size_t)tok * HIDDEN_DIM;
    float y[HIDDEN_DIM / 256];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < HIDDEN_DIM / 256; ++i) {
        const int d = tid + i * 256;
        const __nv_bfloat16 v = erow[d];
        #pragma unroll
        for (int c = 0; c < HC_MULT; ++c) {
            h[((size_t)row * HC_MULT + c) * HIDDEN_DIM + d] = v;
        }
        const float fv = __bfloat162float(v);
        y[i] = fv;
        sum_sq += fv * fv;
    }
    if (l0_rms_weight && out_x_norm) {
        __shared__ float sh[8];
        float v = sum_sq;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        if (tid == 0) {
            float t = 0.0f;
            for (int w = 0; w < 8; ++w) t += sh[w];
            sh[0] = t;
        }
        __syncthreads();
        const float scale = rsqrtf(sh[0] / float(HIDDEN_DIM) + 1e-20f);
        __nv_bfloat16* nx = out_x_norm + (size_t)row * HIDDEN_DIM;
        #pragma unroll
        for (int i = 0; i < HIDDEN_DIM / 256; ++i) {
            const int d = tid + i * 256;
            nx[d] = __float2bfloat16(y[i] * scale * __bfloat162float(l0_rms_weight[d]));
        }
    }
    if (tid < HC_MULT) pre0[row * HC_MULT + tid] = (tid == 0) ? 1.0f : 0.0f;
}

// ----------------------------------------------------------------------------
// DSpark sparse attention (DSPARK_ROWS draft queries, heads_local heads, head_dim 512).
// Rows 0..4 attend to 5 draft KVs (exact trained block); rows 5..6 attend to all DSPARK_ROWS KVs.
// ----------------------------------------------------------------------------
__global__ void k_dspark_sparse_attn(const __nv_bfloat16* __restrict__ q,
                                     const __nv_bfloat16* __restrict__ ring,
                                     const __nv_bfloat16* __restrict__ draft_kv,
                                     const float* __restrict__ attn_sink,
                                     __nv_bfloat16* __restrict__ out,
                                     const int32_t* __restrict__ dyn_pos,
                                     const float* __restrict__ rope_tbl,
                                     int heads, float scale, int rows, int inv_rope_out,
                                     int full_block_mask) {
    const int r = blockIdx.x / heads;
    const int h = blockIdx.x - r * heads;
    if (r >= rows) return;

    const int anchor_pos = dyn_pos ? dyn_pos[0] : 0;
    int n_valid = anchor_pos + 1;
    if (n_valid > WINDOW_SIZE) n_valid = WINDOW_SIZE;
    if (n_valid < 0) n_valid = 0;
    const int draft_vis = full_block_mask ? rows : ((r < 5 && rows > 5) ? 5 : rows);
    const int total_kv = n_valid + draft_vis;

    __shared__ float s_q[HEAD_DIM];
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        s_q[d] = __bfloat162float(q[((size_t)r * heads + h) * HEAD_DIM + d]);
    }
    __syncthreads();
    // Wave 18: forward tail-64 rotary rotation folded into the Q load
    // (bit-exact with the removed k_rope_last64_bf16 launch).
    if (threadIdx.x < 32) {
        const int j = threadIdx.x;
        const int pos = rope_position(0, dyn_pos, 1, r);
        const int rbase = (pos >= 0 && pos < 100000000) ? (pos * 64) : 0;
        const float c = rope_tbl[rbase + j];
        const float sn = rope_tbl[rbase + 32 + j];
        const int dbase = HEAD_DIM - ROPE_DIM + 2 * j;
        const float x0 = s_q[dbase];
        const float x1 = s_q[dbase + 1];
        s_q[dbase] = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * sn));
        s_q[dbase + 1] = __bfloat162float(__float2bfloat16_rn(x0 * sn + x1 * c));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    float qv[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) qv[d] = s_q[lane * 16 + d];

    float m = -1e30f;
    float l = 0.0f;
    float acc[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) acc[d] = 0.0f;
    bool have = false;

    for (int idx = wid; idx < total_kv; idx += nwarps) {
        const __nv_bfloat16* krow;
        if (idx < n_valid) {
            krow = ring + (size_t)idx * HEAD_DIM;
        } else {
            krow = draft_kv + (size_t)(idx - n_valid) * HEAD_DIM;
        }
        // Wave 20-B: two 128-bit coalesced loads instead of 16 scalar BF16
        // loads per key per lane; identical conversion/dot/softmax order.
        const uint4* kp = reinterpret_cast<const uint4*>(krow + lane * 16);
        const uint4 w0 = __ldg(kp);
        const uint4 w1 = __ldg(kp + 1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* b2b = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float kv[16];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            kv[2 * p] = f.x;
            kv[2 * p + 1] = f.y;
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2b[p]);
            kv[8 + 2 * p] = f.x;
            kv[9 + 2 * p] = f.y;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) dot += qv[d] * kv[d];
        dot = warp_reduce_sum(dot);
        const float score = dot * scale;
        if (!have) {
            m = score;
            l = 1.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] = kv[d];
            have = true;
        } else if (score > m) {
            const float alpha = expf(m - score);
            l = l * alpha + 1.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] = acc[d] * alpha + kv[d];
            m = score;
        } else {
            const float w = expf(score - m);
            l += w;
            #pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] += w * kv[d];
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_w[8];
    __shared__ float s_acc[8][HEAD_DIM];
    __shared__ float s_denom;
    if (lane == 0) {
        s_m[wid] = m;
        s_l[wid] = have ? l : 0.0f;
    }
    #pragma unroll
    for (int d = 0; d < 16; ++d) s_acc[wid][lane * 16 + d] = acc[d];
    __syncthreads();

    if (threadIdx.x == 0) {
        float mg = -1e30f;
        for (int w = 0; w < nwarps; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > mg) mg = s_m[w];
        }
        float denom = expf(attn_sink[h] - mg);
        for (int w = 0; w < nwarps; ++w) {
            const float e = (s_l[w] > 0.0f) ? expf(s_m[w] - mg) : 0.0f;
            s_w[w] = e;
            denom += s_l[w] * e;
        }
        s_denom = denom;
    }
    __syncthreads();

    const float denom = s_denom;
    __nv_bfloat16* orow = out + ((size_t)r * heads + h) * HEAD_DIM;
    // Wave 18: 256 threads own one adjacent pair each; inverse tail-64 RoPE
    // is folded directly into the BF16 epilogue (bit-exact with the removed
    // k_rope_last64_bf16 inverse launch when inv_rope_out != 0).
    for (int p = threadIdx.x; p < HEAD_DIM / 2; p += blockDim.x) {
        const int d0 = 2 * p;
        float num0 = 0.0f, num1 = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            num0 += s_acc[w][d0] * s_w[w];
            num1 += s_acc[w][d0 + 1] * s_w[w];
        }
        float b0 = __bfloat162float(__float2bfloat16_rn(num0 / denom));
        float b1 = __bfloat162float(__float2bfloat16_rn(num1 / denom));
        if (inv_rope_out && d0 >= HEAD_DIM - ROPE_DIM) {
            const int j = p - (HEAD_DIM - ROPE_DIM) / 2;
            const int pos = rope_position(0, dyn_pos, 1, r);
            const int rbase = (pos >= 0 && pos < 100000000) ? (pos * 64) : 0;
            const float c = rope_tbl[rbase + j];
            const float sn = rope_tbl[rbase + 32 + j];
            const float y0 = b0 * c + b1 * sn;
            const float y1 = -b0 * sn + b1 * c;
            b0 = __bfloat162float(__float2bfloat16_rn(y0));
            b1 = __bfloat162float(__float2bfloat16_rn(y1));
        }
        *reinterpret_cast<__nv_bfloat162*>(orow + d0) = __floats2bfloat162_rn(b0, b1);
    }
}

// Wave 70: Batched dynamic-ring DSpark sparse attention (grid = dim3(rows * heads, n_slots)).
// Reads each slot's MTP window ring pointer from DraftArgs::slot_rings[sl][mtp_idx],
// eliminating bank-tuple CUDA graph LRU thrash AND collapsing n_slots launches to 1.
// Bit-exact 0-ULP match with k_dspark_sparse_attn.
__global__ void k_dspark_sparse_attn_batch_dyn(const __nv_bfloat16* __restrict__ q_all,
                                               const DraftArgs* __restrict__ args,
                                               int mtp_idx,
                                               const __nv_bfloat16* __restrict__ draft_kv_all,
                                               const float* __restrict__ attn_sink,
                                               __nv_bfloat16* __restrict__ out_all,
                                               const float* __restrict__ rope_tbl,
                                               int heads, float scale, int rows, int inv_rope_out,
                                               int full_block_mask) {
    const int sl = blockIdx.y;
    const int r = blockIdx.x / heads;
    const int h = blockIdx.x - r * heads;
    if (r >= rows) return;

    const __nv_bfloat16* q = q_all + (size_t)sl * rows * heads * HEAD_DIM;
    const __nv_bfloat16* ring = args->slot_rings[sl][mtp_idx];
    const __nv_bfloat16* draft_kv = draft_kv_all + (size_t)sl * rows * HEAD_DIM;
    __nv_bfloat16* out = out_all + (size_t)sl * rows * heads * HEAD_DIM;
    const int32_t* dyn_pos = &args->slot_anchor_pos[sl];

    const int anchor_pos = dyn_pos[0];
    int n_valid = anchor_pos + 1;
    if (n_valid > WINDOW_SIZE) n_valid = WINDOW_SIZE;
    if (n_valid < 0) n_valid = 0;
    const int draft_vis = full_block_mask ? rows : ((r < 5 && rows > 5) ? 5 : rows);
    const int total_kv = n_valid + draft_vis;

    __shared__ float s_q[HEAD_DIM];
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        s_q[d] = __bfloat162float(q[((size_t)r * heads + h) * HEAD_DIM + d]);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int j = threadIdx.x;
        const int pos = rope_position(0, dyn_pos, 1, r);
        const int rbase = (pos >= 0 && pos < 100000000) ? (pos * 64) : 0;
        const float c = rope_tbl[rbase + j];
        const float sn = rope_tbl[rbase + 32 + j];
        const int dbase = HEAD_DIM - ROPE_DIM + 2 * j;
        const float x0 = s_q[dbase];
        const float x1 = s_q[dbase + 1];
        s_q[dbase] = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * sn));
        s_q[dbase + 1] = __bfloat162float(__float2bfloat16_rn(x0 * sn + x1 * c));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    float qv[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) qv[d] = s_q[lane * 16 + d];

    float m = -1e30f;
    float l = 0.0f;
    float acc[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) acc[d] = 0.0f;
    bool have = false;

    for (int idx = wid; idx < total_kv; idx += nwarps) {
        const __nv_bfloat16* krow = (idx < n_valid)
            ? (ring + (size_t)idx * HEAD_DIM)
            : (draft_kv + (size_t)(idx - n_valid) * HEAD_DIM);
        const uint4* kp = reinterpret_cast<const uint4*>(krow + lane * 16);
        const uint4 w0 = __ldg(kp);
        const uint4 w1 = __ldg(kp + 1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* b2b = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float kv[16];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            kv[2 * p] = f.x;
            kv[2 * p + 1] = f.y;
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2b[p]);
            kv[8 + 2 * p] = f.x;
            kv[9 + 2 * p] = f.y;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) dot += qv[d] * kv[d];
        dot = warp_reduce_sum(dot);
        const float score = dot * scale;
        if (!have) {
            m = score;
            l = 1.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] = kv[d];
            have = true;
        } else if (score > m) {
            const float alpha = expf(m - score);
            l = l * alpha + 1.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] = acc[d] * alpha + kv[d];
            m = score;
        } else {
            const float w = expf(score - m);
            l += w;
            #pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] += w * kv[d];
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_w[8];
    __shared__ float s_acc[8][HEAD_DIM];
    __shared__ float s_denom;
    if (lane == 0) {
        s_m[wid] = m;
        s_l[wid] = have ? l : 0.0f;
    }
    #pragma unroll
    for (int d = 0; d < 16; ++d) s_acc[wid][lane * 16 + d] = acc[d];
    __syncthreads();

    if (threadIdx.x == 0) {
        float mg = -1e30f;
        for (int w = 0; w < nwarps; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > mg) mg = s_m[w];
        }
        float denom = expf(attn_sink[h] - mg);
        for (int w = 0; w < nwarps; ++w) {
            const float e = (s_l[w] > 0.0f) ? expf(s_m[w] - mg) : 0.0f;
            s_w[w] = e;
            denom += s_l[w] * e;
        }
        s_denom = denom;
    }
    __syncthreads();

    const float denom = s_denom;
    __nv_bfloat16* orow = out + ((size_t)r * heads + h) * HEAD_DIM;
    for (int p = threadIdx.x; p < HEAD_DIM / 2; p += blockDim.x) {
        const int d0 = 2 * p;
        float num0 = 0.0f, num1 = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            num0 += s_acc[w][d0] * s_w[w];
            num1 += s_acc[w][d0 + 1] * s_w[w];
        }
        float b0 = __bfloat162float(__float2bfloat16_rn(num0 / denom));
        float b1 = __bfloat162float(__float2bfloat16_rn(num1 / denom));
        if (inv_rope_out && d0 >= HEAD_DIM - ROPE_DIM) {
            const int j = p - (HEAD_DIM - ROPE_DIM) / 2;
            const int pos = rope_position(0, dyn_pos, 1, r);
            const int rbase = (pos >= 0 && pos < 100000000) ? (pos * 64) : 0;
            const float c = rope_tbl[rbase + j];
            const float sn = rope_tbl[rbase + 32 + j];
            const float y0 = b0 * c + b1 * sn;
            const float y1 = -b0 * sn + b1 * c;
            b0 = __bfloat162float(__float2bfloat16_rn(y0));
            b1 = __bfloat162float(__float2bfloat16_rn(y1));
        }
        *reinterpret_cast<__nv_bfloat162*>(orow + d0) = __floats2bfloat162_rn(b0, b1);
    }
}

// ----------------------------------------------------------------------------
// Fused Markov head: base_logits[i,v] + dot(markov_embed[tok_i], markov_head_tp[v])
// with local Top-2 argmax (tie-break smallest global token id).
// `d_tok_ptr` points to a device int32 holding tok_i (device-resident chain).
// ----------------------------------------------------------------------------
__device__ __forceinline__ bool pair_better(const Top1Pair& a, const Top1Pair& b) {
    return (a.logit > b.logit) || (a.logit == b.logit && a.token_id < b.token_id);
}

__device__ __forceinline__ void push_top2(Top1Pair& b1, Top1Pair& b2, const Top1Pair& cand) {
    if (cand.token_id >= 0x7fffffff) return;
    if (cand.token_id == b1.token_id) {
        if (cand.logit > b1.logit) b1.logit = cand.logit;
        return;
    }
    if (pair_better(cand, b1)) {
        b2 = b1;
        b1 = cand;
    } else if (cand.token_id != b2.token_id && pair_better(cand, b2)) {
        b2 = cand;
    }
}

__global__ void k_quantize_markov_head_fp8(const __nv_bfloat16* __restrict__ src_bf16,
                                           uint8_t* __restrict__ dst_fp8,
                                           float* __restrict__ dst_scale,
                                           int valid_rows) {
    const int v = blockIdx.x;
    if (v >= valid_rows) return;
    const int lane = threadIdx.x & 31;
    const int blk32 = lane >> 2; // 0..7 (each group of 4 lanes = 32 contiguous cols)
    const uint4 wv = *reinterpret_cast<const uint4*>(
        src_bf16 + (size_t)v * DSPARK_MARKOV_RANK + lane * 8);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float f[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 p = __bfloat1622float2(b2[k]);
        f[2 * k + 0] = p.x;
        f[2 * k + 1] = p.y;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(f[k]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;
    uint8_t qb[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qb[k] = static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(f[k] * inv_scale, __NV_SATFINITE, __NV_E4M3));
    }
    uint2 packed;
    packed.x = static_cast<uint32_t>(qb[0]) |
               (static_cast<uint32_t>(qb[1]) << 8) |
               (static_cast<uint32_t>(qb[2]) << 16) |
               (static_cast<uint32_t>(qb[3]) << 24);
    packed.y = static_cast<uint32_t>(qb[4]) |
               (static_cast<uint32_t>(qb[5]) << 8) |
               (static_cast<uint32_t>(qb[6]) << 16) |
               (static_cast<uint32_t>(qb[7]) << 24);
    reinterpret_cast<uint2*>(dst_fp8 + (size_t)v * DSPARK_MARKOV_RANK)[lane] = packed;
    if ((lane & 3) == 0) dst_scale[(size_t)v * 8 + blk32] = scale;
}

__device__ __forceinline__ int32_t decode_global_top2(const float* __restrict__ allgather_buf,
                                                      int tp_size,
                                                      int32_t* out_tok2,
                                                      float* out_gap) {
    Top1Pair g1{-INFINITY, 0x7fffffff};
    Top1Pair g2{-INFINITY, 0x7fffffff};
    const int n_cands = 2 * tp_size;
    for (int k = 0; k < n_cands; ++k) {
        const float lg = allgather_buf[2 * k + 0];
        const int32_t id = static_cast<int32_t>(allgather_buf[2 * k + 1]);
        if (id >= 0 && id < VOCAB_SIZE) {
            push_top2(g1, g2, Top1Pair{lg, id});
        }
    }
    const int32_t tok1 = (g1.token_id < VOCAB_SIZE) ? g1.token_id : 0;
    const int32_t tok2 = (g2.token_id < VOCAB_SIZE) ? g2.token_id : tok1;
    const float gap = (g2.token_id < VOCAB_SIZE && g2.token_id != tok1) ? (g1.logit - g2.logit) : 1e9f;
    if (out_tok2) *out_tok2 = tok2;
    if (out_gap)  *out_gap  = gap;
    return tok1;
}

// Fused previous-step Top-2 decode + L2-resident FP8 Markov GEMV + last-CTA Top-2 reduction/allgather staging
// (eliminates 14 separate k_update_tok + k_reduce_top2_stage kernel nodes per DSpark-7 CUDA Graph!)
// Wave 62.5: fast FP32 coupled Gumbel noise for the drafter only (64x faster
// than FP64 log on sm_121a + 2x less DRAM; target verifier stays exact FP64).
__global__ void draft_noise(const DraftArgs* args, float* out, int vocab, int start) {
    if (args->temperature <= 0.f) return;
    int v = blockIdx.x * 256 + threadIdx.x;
    if (v < vocab) {
        const float gc = args->gcouple[blockIdx.y];
        out[(size_t)blockIdx.y * vocab + v] = (gc > 0.f)
            ? (gc * coupled::noise_f32(args->seed, unsigned(args->anchor_pos + 2 + blockIdx.y), unsigned(start + v)))
            : 0.f;
    }
}
// Wave 62.5: precompute fast FP32 coupled Gumbel noise across all (slot, step, v)
// into d_gumbel [DSPARK_ROWS * vocab_shard] (half the VRAM traffic, 64x faster).
__global__ void draft_noise_batch(const DraftArgs* args, float* out,
                                  int rows, int stride, int valid, int start) {
    const int flat = int(blockIdx.y);
    const int sl = flat / rows;
    const int step = flat % rows;
    if (sl >= args->batch_nslots || sl >= DSPARK_BATCH_SLOTS) return;
    const float temp = args->slot_temp[sl];
    if (temp <= 0.f) return;
    const int v = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (v < valid) {
        const float gc = args->gcouple[step];
        out[(size_t)flat * stride + v] = (gc > 0.f)
            ? (temp * gc * coupled::noise_f32(args->slot_seed[sl],
                                              unsigned(args->slot_anchor_pos[sl] + 2 + step),
                                              unsigned(start + v)))
            : 0.f;
    }
}
template <bool USE_MX>
__global__ __launch_bounds__(256)
void k_markov_gemv_argmax(const DraftArgs* args, const float* noise, const float* __restrict__ base_row,
                          float* __restrict__ biased_row,
                          const int* __restrict__ shortlist,
                          const __nv_bfloat16* __restrict__ markov_embed,
                          const uint8_t* __restrict__ markov_head_fp8,
                          const float* __restrict__ markov_head_scale,
                          const uint8_t* __restrict__ markov_head_mx,
                          const uint8_t* __restrict__ markov_head_mx_scale,
                          int32_t* __restrict__ tok_ids,
                          int step_i, int tp_rank, int tp_size,
                          int valid_rows, int vocab_offset,
                          __nv_bfloat16* __restrict__ save_emb,
                          Top1Pair* __restrict__ partials2,
                          int* __restrict__ blk_done,
                          const float* __restrict__ prev_step,
                          float* __restrict__ allgather_buf,
                          DraftOut* __restrict__ out) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int blk32 = lane >> 2;
    const int wid = tid >> 5;
    // Adjacent CTAs score the same FP8 vocabulary tile with different
    // predecessor tokens. Each path owns independent partials and counter.
    const int depth = int(blockIdx.x);
    // Wave 12-B DSV41_DRAFT_DYN: linear Markov mode skips fork-path CTAs
    // (depth >= active_paths returns before touching partials/counters).
    {
        const int active_paths = (args->pad >= 1 && args->pad <= MARKOV_PATHS)
                                     ? args->pad : MARKOV_PATHS;
        if (depth >= active_paths) return;
    }
    const int gwarp = blockIdx.y * MARKOV_WARPS_PER_BLOCK + wid;
    const int total_warps = gridDim.y * MARKOV_WARPS_PER_BLOCK;
    const bool primary_writer = depth == 0 && blockIdx.y == 0;
    partials2 += 2 * total_warps * depth;
    blk_done += depth;
    allgather_buf += 4 * tp_size * depth;

    __shared__ float s_emb[8][32];
    __shared__ int s_tok;
    if (tid == 0) {
        int32_t tok = 0;
        if (step_i == 0) {
            tok = tok_ids[0];
        } else {
            int32_t tok2 = 0;
            float gap = 1e9f;
            // Row i, depth 0 follows the primary winner. Depth 1 follows
            // the runner-up of primary row i-1. Larger depths continue
            // the same alternate with the previous row's depth-1 winner.
            const int prev_depth = depth > 0 ? depth - 1 : 0;
            tok = decode_global_top2(prev_step + prev_depth * 4 * tp_size, tp_size, &tok2, &gap);
            if (depth == 1) tok = tok2;
            if (primary_writer) {
                const int prev = step_i - 1;
                tok_ids[step_i] = tok;
                out->toks[prev] = tok;
                out->top2_toks[prev] = tok2;
                out->top2_gap[prev] = gap;
            }
        }
        s_tok = tok;
    }
    __syncthreads();

    const int tok = s_tok;
    const __nv_bfloat16* erow = markov_embed + (size_t)tok * DSPARK_MARKOV_RANK;
    if (tid < DSPARK_MARKOV_RANK) {
        const int l = tid >> 3; // 0..31
        const int k = tid & 7;  // 0..7
        s_emb[k][l] = __bfloat162float(erow[tid]);
        if (primary_writer) save_emb[tid] = erow[tid];
    }
    __syncthreads();

    const float e0 = s_emb[0][lane], e1 = s_emb[1][lane], e2 = s_emb[2][lane], e3 = s_emb[3][lane];
    const float e4 = s_emb[4][lane], e5 = s_emb[5][lane], e6 = s_emb[6][lane], e7 = s_emb[7][lane];
    __half2 ev[4];
    if constexpr (USE_MX) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            ev[j] = __floats2half2_rn(s_emb[2 * j][lane], s_emb[2 * j + 1][lane]);
    }

    Top1Pair best1{-INFINITY, 0x7fffffff};
    Top1Pair best2{-INFINITY, 0x7fffffff};

    // Non-shortlisted logits are -infinity. Finite Markov or Gumbel
    // terms cannot move them into the top two. Preserve the original
    // vocabulary ID for noise, tie breaking and the last rank's padding.
    const int count = shortlist ? LowRankHead::shortlist_size : valid_rows;
    for (int j = gwarp; j < count; j += total_warps) {
        const int v = shortlist ? shortlist[j] : j;
        if (v >= valid_rows) continue;
        float dot = 0.0f;
        if constexpr (USE_MX) {
            const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(
                markov_head_mx + (size_t)v * (DSPARK_MARKOV_RANK / 2) + lane * 4));
            __half2 d2 = __float2half2_rn(0.f);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t by = static_cast<uint8_t>((qw >> (8 * b)) & 0xffu);
                const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(
                    static_cast<__nv_fp4x2_storage_t>(by), __NV_E2M1);
                d2 = __hfma2(*reinterpret_cast<const __half2*>(&hr), ev[b], d2);
            }
            const float2 af = __half22float2(d2);
            dot = (af.x + af.y) *
                  mxfp4_draft::mx_ue8m0_to_float_hot(
                      __ldg(markov_head_mx_scale + (size_t)v * 8 + blk32));
        } else {
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(
                markov_head_fp8 + (size_t)v * DSPARK_MARKOV_RANK + lane * 8));
            union H2Cvt { __half2_raw raw; __half2 h; };
            H2Cvt cv0, cv1, cv2, cv3;
            cv0.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(qv.x & 0xffffu), __NV_E4M3);
            cv1.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>((qv.x >> 16) & 0xffffu), __NV_E4M3);
            cv2.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(qv.y & 0xffffu), __NV_E4M3);
            cv3.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>((qv.y >> 16) & 0xffffu), __NV_E4M3);
            const float2 f0 = __half22float2(cv0.h);
            const float2 f1 = __half22float2(cv1.h);
            const float2 f2 = __half22float2(cv2.h);
            const float2 f3 = __half22float2(cv3.h);
            dot += f0.x * e0;
            dot += f0.y * e1;
            dot += f1.x * e2;
            dot += f1.y * e3;
            dot += f2.x * e4;
            dot += f2.y * e5;
            dot += f3.x * e6;
            dot += f3.y * e7;
            dot *= __ldg(markov_head_scale + (size_t)v * 8 + blk32);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            const float clean_q = base_row[v] + dot;
            float q = clean_q;
            if(args->temperature>0.f)
                q=fmaf(args->temperature, noise[v], q);
            // Wave 15-B / Wave 63: publish clean Markov-biased logits (never
            // Gumbel-corrupted, where E[exp(G)] = +inf destroys CF-MLP features).
            if (biased_row && depth == 0) biased_row[v] = clean_q;
            Top1Pair c{q, vocab_offset + v};
            push_top2(best1, best2, c);
        }
    }
    if (lane == 0) {
        partials2[2 * gwarp + 0] = best1;
        partials2[2 * gwarp + 1] = best2;
        __threadfence();
    }
    // All writer lanes have published before this CTA increments its count.
    __syncthreads();

    __shared__ int s_is_last;
    if (tid == 0) {
        s_is_last = (atomicAdd(blk_done, 1) == static_cast<int>(gridDim.y) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    __shared__ Top1Pair s1[256];
    __shared__ Top1Pair s2[256];
    if (tid == 0) *blk_done = 0;
    const int n_pairs = 2 * total_warps;
    Top1Pair b1{-INFINITY, 0x7fffffff};
    Top1Pair b2{-INFINITY, 0x7fffffff};
    for (int idx = tid; idx < n_pairs; idx += 256) {
        push_top2(b1, b2, partials2[idx]);
    }
    s1[tid] = b1;
    s2[tid] = b2;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            Top1Pair a1 = s1[tid], a2 = s2[tid];
            push_top2(a1, a2, s1[tid + stride]);
            push_top2(a1, a2, s2[tid + stride]);
            s1[tid] = a1;
            s2[tid] = a2;
        }
        __syncthreads();
    }
    if (tid < 4 * tp_size) allgather_buf[tid] = 0.0f;
    __syncthreads();
    if (tid == 0) {
        const Top1Pair r1 = s1[0];
        const Top1Pair r2 = s2[0];
        const int base = tp_rank * 4;
        allgather_buf[base + 0] = (r1.token_id < 0x7fffffff) ? r1.logit : -1e30f;
        allgather_buf[base + 1] = (r1.token_id < 0x7fffffff) ? static_cast<float>(r1.token_id) : -1.0f;
        allgather_buf[base + 2] = (r2.token_id < 0x7fffffff) ? r2.logit : -1e30f;
        allgather_buf[base + 3] = (r2.token_id < 0x7fffffff) ? static_cast<float>(r2.token_id) : -1.0f;
    }
}

// Wave 35: batched Markov chain GEMV (paths=1 greedy batch draft).
// Grid = (n_slots, markov_gemv_blocks()); each slot block scans the vocabulary
// with its own token chain and writes its rank's 4 staging floats into
// cur_all[slot*4*tp + tp_rank*4..]. One combined allreduce_f32 over
// n_slots*4*tp floats then serves all slots (elementwise sum bit-exact).
template <bool USE_MX, bool NOISY = false>
__global__ __launch_bounds__(256)
void k_markov_gemv_argmax_batch(const DraftArgs* args,
                                const float* __restrict__ gumbel,
                                const float* __restrict__ base_logits,
                                int rows_per_slot, int vocab_shard,
                                const __nv_bfloat16* __restrict__ markov_embed,
                                const uint8_t* __restrict__ markov_head_fp8,
                                const float* __restrict__ markov_head_scale,
                                const uint8_t* __restrict__ markov_head_mx,
                                const uint8_t* __restrict__ markov_head_mx_scale,
                                int step_i, int tp_rank, int tp_size,
                                int valid_rows, int vocab_offset,
                                Top1Pair* __restrict__ partials2,
                                int* __restrict__ blk_done,
                                const float* __restrict__ prev_all,
                                float* __restrict__ cur_all,
                                int32_t* __restrict__ out_toks,
                                float* __restrict__ out_gaps,
                                int32_t* __restrict__ out_top2 = nullptr) {
    const int slot = int(blockIdx.x);
    const int n_slots = args->batch_nslots;
    const int rows = rows_per_slot;
    if (slot >= n_slots || slot >= DSPARK_BATCH_SLOTS) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int blk32 = lane >> 2;
    const int wid = tid >> 5;
    const int gwarp = blockIdx.y * MARKOV_WARPS_PER_BLOCK + wid;
    const int total_warps = gridDim.y * MARKOV_WARPS_PER_BLOCK;
    const bool primary_writer = blockIdx.y == 0;
    partials2 += 2 * total_warps * slot;
    blk_done += slot;
    cur_all += 4 * tp_size * slot;

    __shared__ float s_emb[8][32];
    __shared__ int s_tok;
    if (tid == 0) {
        int32_t tok = 0;
        if (step_i == 0) {
            tok = args->slot_anchor_tok[slot];
        } else {
            int32_t tok2 = 0;
            float gap = 1e9f;
            tok = decode_global_top2(prev_all + (size_t)slot * 4 * tp_size,
                                     tp_size, &tok2, &gap);
            if (primary_writer) {
                out_toks[slot * rows + (step_i - 1)] = tok;
                if (out_gaps) out_gaps[slot * rows + (step_i - 1)] = gap;
                if (out_top2) out_top2[slot * rows + (step_i - 1)] = tok2;
            }
        }
        s_tok = tok;
    }
    __syncthreads();
    const int tok = s_tok;
    const __nv_bfloat16* erow = markov_embed + (size_t)tok * DSPARK_MARKOV_RANK;
    if (tid < DSPARK_MARKOV_RANK) {
        const int l = tid >> 3;
        const int k = tid & 7;
        s_emb[k][l] = __bfloat162float(erow[tid]);
    }
    __syncthreads();
    const float e0 = s_emb[0][lane], e1 = s_emb[1][lane], e2 = s_emb[2][lane], e3 = s_emb[3][lane];
    const float e4 = s_emb[4][lane], e5 = s_emb[5][lane], e6 = s_emb[6][lane], e7 = s_emb[7][lane];
    __half2 ev[4];
    if constexpr (USE_MX) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            ev[j] = __floats2half2_rn(s_emb[2 * j][lane], s_emb[2 * j + 1][lane]);
    }
    const float* base_row = base_logits + (size_t)(slot * rows + step_i) * vocab_shard;
    Top1Pair best1{-INFINITY, 0x7fffffff};
    Top1Pair best2{-INFINITY, 0x7fffffff};
    for (int v = gwarp; v < valid_rows; v += total_warps) {
        float dot = 0.0f;
        if constexpr (USE_MX) {
            const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(
                markov_head_mx + (size_t)v * (DSPARK_MARKOV_RANK / 2) + lane * 4));
            __half2 d2 = __float2half2_rn(0.f);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t by = static_cast<uint8_t>((qw >> (8 * b)) & 0xffu);
                const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(
                    static_cast<__nv_fp4x2_storage_t>(by), __NV_E2M1);
                d2 = __hfma2(*reinterpret_cast<const __half2*>(&hr), ev[b], d2);
            }
            const float2 af = __half22float2(d2);
            dot = (af.x + af.y) *
                  mxfp4_draft::mx_ue8m0_to_float_hot(
                      __ldg(markov_head_mx_scale + (size_t)v * 8 + blk32));
        } else {
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(
                markov_head_fp8 + (size_t)v * DSPARK_MARKOV_RANK + lane * 8));
            union H2Cvt { __half2_raw raw; __half2 h; };
            H2Cvt cv0, cv1, cv2, cv3;
            cv0.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(qv.x & 0xffffu), __NV_E4M3);
            cv1.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>((qv.x >> 16) & 0xffffu), __NV_E4M3);
            cv2.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(qv.y & 0xffffu), __NV_E4M3);
            cv3.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>((qv.y >> 16) & 0xffffu), __NV_E4M3);
            const float2 f0 = __half22float2(cv0.h);
            const float2 f1 = __half22float2(cv1.h);
            const float2 f2 = __half22float2(cv2.h);
            const float2 f3 = __half22float2(cv3.h);
            dot += f0.x * e0;
            dot += f0.y * e1;
            dot += f1.x * e2;
            dot += f1.y * e3;
            dot += f2.x * e4;
            dot += f2.y * e5;
            dot += f3.x * e6;
            dot += f3.y * e7;
            dot *= __ldg(markov_head_scale + (size_t)v * 8 + blk32);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            float q = base_row[v] + dot;
            if constexpr (NOISY) {
                if (args->slot_temp[slot] > 0.f) {
                    q += gumbel[(size_t)(slot * rows + step_i) * vocab_shard + v];
                }
            }
            Top1Pair c{q, vocab_offset + v};
            push_top2(best1, best2, c);
        }
    }
    if (lane == 0) {
        partials2[2 * gwarp + 0] = best1;
        partials2[2 * gwarp + 1] = best2;
        __threadfence();
    }
    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        s_is_last = (atomicAdd(blk_done, 1) == static_cast<int>(gridDim.y) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;
    __shared__ Top1Pair s1[256];
    __shared__ Top1Pair s2[256];
    if (tid == 0) *blk_done = 0;
    const int n_pairs = 2 * total_warps;
    Top1Pair b1{-INFINITY, 0x7fffffff};
    Top1Pair b2{-INFINITY, 0x7fffffff};
    for (int idx = tid; idx < n_pairs; idx += 256) {
        push_top2(b1, b2, partials2[idx]);
    }
    s1[tid] = b1;
    s2[tid] = b2;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            Top1Pair a1 = s1[tid], a2 = s2[tid];
            push_top2(a1, a2, s1[tid + stride]);
            push_top2(a1, a2, s2[tid + stride]);
            s1[tid] = a1;
            s2[tid] = a2;
        }
        __syncthreads();
    }
    if (tid < 4 * tp_size) cur_all[tid] = 0.0f;
    __syncthreads();
    if (tid == 0) {
        const Top1Pair r1 = s1[0];
        const Top1Pair r2 = s2[0];
        const int base = tp_rank * 4;
        cur_all[base + 0] = (r1.token_id < 0x7fffffff) ? r1.logit : -1e30f;
        cur_all[base + 1] = (r1.token_id < 0x7fffffff) ? static_cast<float>(r1.token_id) : -1.0f;
        cur_all[base + 2] = (r2.token_id < 0x7fffffff) ? r2.logit : -1e30f;
        cur_all[base + 3] = (r2.token_id < 0x7fffffff) ? static_cast<float>(r2.token_id) : -1.0f;
    }
}

// Wave 46: single-DRAM-scan fused multi-slot Markov GEMV. Grid = (blocks)
// 1D; every warp reads each markov_head row ONCE and dots it against all
// n_slots <= 8 embeddings in registers, updating per-slot Top-1/Top-2.
// Bit-exact with k_markov_gemv_argmax_batch (same per-slot v sequence,
// reduction tree and allgather staging).
template <bool USE_MX, bool NOISY = false>
__global__ __launch_bounds__(256)
void k_markov_gemv_argmax_batch_fused(
        const DraftArgs* args,
        const float* __restrict__ gumbel,
        const float* __restrict__ base_logits,
        int rows_per_slot, int vocab_shard,
        const __nv_bfloat16* __restrict__ markov_embed,
        const uint8_t* __restrict__ markov_head_fp8,
        const float* __restrict__ markov_head_scale,
        const uint8_t* __restrict__ markov_head_mx,
        const uint8_t* __restrict__ markov_head_mx_scale,
        int step_i, int tp_rank, int tp_size,
        int valid_rows, int vocab_offset,
        Top1Pair* __restrict__ partials2,
        int* __restrict__ blk_done,
        const float* __restrict__ prev_all,
        float* __restrict__ cur_all,
        int32_t* __restrict__ out_toks,
        float* __restrict__ out_gaps,
        int32_t* __restrict__ out_top2 = nullptr) {
    const int n_slots = args->batch_nslots;
    if (n_slots <= 0 || n_slots > DSPARK_BATCH_SLOTS) return;
    const int rows = rows_per_slot;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int blk32 = lane >> 2;
    const int wid = tid >> 5;
    const int gwarp = int(blockIdx.x) * MARKOV_WARPS_PER_BLOCK + wid;
    const int total_warps = int(gridDim.x) * MARKOV_WARPS_PER_BLOCK;
    const bool primary_writer = blockIdx.x == 0;

    __shared__ int32_t s_tok[DSPARK_BATCH_SLOTS];
    __shared__ float s_emb[DSPARK_BATCH_SLOTS][8][32];
    if (tid < n_slots) {
        int32_t tok = 0;
        if (step_i == 0) {
            tok = args->slot_anchor_tok[tid];
        } else {
            int32_t tok2 = 0;
            float gap = 1e9f;
            tok = decode_global_top2(prev_all + (size_t)tid * 4 * tp_size,
                                     tp_size, &tok2, &gap);
            if (primary_writer) {
                out_toks[tid * rows + (step_i - 1)] = tok;
                if (out_gaps) out_gaps[tid * rows + (step_i - 1)] = gap;
                if (out_top2) out_top2[tid * rows + (step_i - 1)] = tok2;
            }
        }
        s_tok[tid] = tok;
    }
    __syncthreads();
    const int total_e = n_slots * DSPARK_MARKOV_RANK;
    for (int idx = tid; idx < total_e; idx += 256) {
        const int sl = idx >> 8;
        const int t = idx & 255;
        const int l = t >> 3;
        const int k = t & 7;
        const __nv_bfloat16* erow = markov_embed + (size_t)s_tok[sl] * DSPARK_MARKOV_RANK;
        s_emb[sl][k][l] = __bfloat162float(erow[t]);
    }
    __syncthreads();

    __half2 ev[DSPARK_BATCH_SLOTS][4];
    float ef[DSPARK_BATCH_SLOTS][8];
    if constexpr (USE_MX) {
        #pragma unroll
        for (int sl = 0; sl < DSPARK_BATCH_SLOTS; ++sl) {
            if (sl >= n_slots) break;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                ev[sl][j] = __floats2half2_rn(s_emb[sl][2 * j][lane], s_emb[sl][2 * j + 1][lane]);
        }
    } else {
        #pragma unroll
        for (int sl = 0; sl < DSPARK_BATCH_SLOTS; ++sl) {
            if (sl >= n_slots) break;
            #pragma unroll
            for (int k = 0; k < 8; ++k) ef[sl][k] = s_emb[sl][k][lane];
        }
    }
    Top1Pair best1[DSPARK_BATCH_SLOTS];
    Top1Pair best2[DSPARK_BATCH_SLOTS];
    #pragma unroll
    for (int sl = 0; sl < DSPARK_BATCH_SLOTS; ++sl) {
        best1[sl] = Top1Pair{-INFINITY, 0x7fffffff};
        best2[sl] = Top1Pair{-INFINITY, 0x7fffffff};
    }
    const float gc_step = NOISY ? args->gcouple[step_i] : 0.f;
    for (int v = gwarp; v < valid_rows; v += total_warps) {
        // Wave 63: compute coupled FP32 Gumbel noise inline across lanes 0..n_slots-1
        // in parallel (zero d_gumbel DRAM write/read, zero draft_noise_batch launch).
        float nv_lane = 0.f;
        if constexpr (NOISY) {
            if (gc_step > 0.f && lane < n_slots) {
                const float t_sl = args->slot_temp[lane];
                if (t_sl > 0.f) {
                    nv_lane = t_sl * gc_step *
                              coupled::noise_f32(args->slot_seed[lane],
                                                 unsigned(args->slot_anchor_pos[lane] + 2 + step_i),
                                                 unsigned(vocab_offset + v));
                }
            }
        }
        if constexpr (USE_MX) {
            const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(
                markov_head_mx + (size_t)v * (DSPARK_MARKOV_RANK / 2) + lane * 4));
            __half2 hr[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t by = static_cast<uint8_t>((qw >> (8 * b)) & 0xffu);
                const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(
                    static_cast<__nv_fp4x2_storage_t>(by), __NV_E2M1);
                hr[b] = *reinterpret_cast<const __half2*>(&h2);
            }
            const float sc = mxfp4_draft::mx_ue8m0_to_float_hot(
                __ldg(markov_head_mx_scale + (size_t)v * 8 + blk32));
            #pragma unroll
            for (int sl = 0; sl < DSPARK_BATCH_SLOTS; ++sl) {
                if (sl >= n_slots) break;
                __half2 d2 = __float2half2_rn(0.f);
                #pragma unroll
                for (int b = 0; b < 4; ++b)
                    d2 = __hfma2(hr[b], ev[sl][b], d2);
                const float2 af = __half22float2(d2);
                float dot = (af.x + af.y) * sc;
                dot = warp_reduce_sum(dot);
                float nv_sl = 0.f;
                if constexpr (NOISY) nv_sl = __shfl_sync(0xffffffffu, nv_lane, sl);
                if (lane == 0) {
                    const float* base_row = base_logits +
                        (size_t)(sl * rows + step_i) * vocab_shard;
                    float q = base_row[v] + dot;
                    if constexpr (NOISY) q += nv_sl;
                    push_top2(best1[sl], best2[sl], Top1Pair{q, vocab_offset + v});
                }
            }
        } else {
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(
                markov_head_fp8 + (size_t)v * DSPARK_MARKOV_RANK + lane * 8));
            union H2Cvt { __half2_raw raw; __half2 h; };
            H2Cvt cv0, cv1, cv2, cv3;
            cv0.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(qv.x & 0xffffu), __NV_E4M3);
            cv1.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>((qv.x >> 16) & 0xffffu), __NV_E4M3);
            cv2.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(qv.y & 0xffffu), __NV_E4M3);
            cv3.raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>((qv.y >> 16) & 0xffffu), __NV_E4M3);
            const float2 f0 = __half22float2(cv0.h);
            const float2 f1 = __half22float2(cv1.h);
            const float2 f2 = __half22float2(cv2.h);
            const float2 f3 = __half22float2(cv3.h);
            const float sc = __ldg(markov_head_scale + (size_t)v * 8 + blk32);
            #pragma unroll
            for (int sl = 0; sl < DSPARK_BATCH_SLOTS; ++sl) {
                if (sl >= n_slots) break;
                float dot = 0.0f;
                const float e0 = ef[sl][0], e1 = ef[sl][1], e2 = ef[sl][2], e3 = ef[sl][3];
                const float e4 = ef[sl][4], e5 = ef[sl][5], e6 = ef[sl][6], e7 = ef[sl][7];
                dot += f0.x * e0;
                dot += f0.y * e1;
                dot += f1.x * e2;
                dot += f1.y * e3;
                dot += f2.x * e4;
                dot += f2.y * e5;
                dot += f3.x * e6;
                dot += f3.y * e7;
                dot *= sc;
                dot = warp_reduce_sum(dot);
                float nv_sl = 0.f;
                if constexpr (NOISY) nv_sl = __shfl_sync(0xffffffffu, nv_lane, sl);
                if (lane == 0) {
                    const float* base_row = base_logits +
                        (size_t)(sl * rows + step_i) * vocab_shard;
                    float q = base_row[v] + dot;
                    if constexpr (NOISY) q += nv_sl;
                    push_top2(best1[sl], best2[sl], Top1Pair{q, vocab_offset + v});
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int sl = 0; sl < DSPARK_BATCH_SLOTS; ++sl) {
            if (sl >= n_slots) break;
            Top1Pair* pp = partials2 + (size_t)sl * 2 * total_warps;
            pp[2 * gwarp + 0] = best1[sl];
            pp[2 * gwarp + 1] = best2[sl];
        }
        __threadfence();
    }
    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        s_is_last = (atomicAdd(blk_done, 1) == (int)gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;
    if (tid == 0) *blk_done = 0;
    __shared__ Top1Pair s1[256];
    __shared__ Top1Pair s2[256];
    const int n_pairs = 2 * total_warps;
    for (int sl = 0; sl < n_slots; ++sl) {
        const Top1Pair* pp = partials2 + (size_t)sl * 2 * total_warps;
        Top1Pair b1{-INFINITY, 0x7fffffff};
        Top1Pair b2{-INFINITY, 0x7fffffff};
        for (int idx = tid; idx < n_pairs; idx += 256) {
            push_top2(b1, b2, pp[idx]);
        }
        s1[tid] = b1;
        s2[tid] = b2;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                Top1Pair a1 = s1[tid], a2 = s2[tid];
                push_top2(a1, a2, s1[tid + stride]);
                push_top2(a1, a2, s2[tid + stride]);
                s1[tid] = a1;
                s2[tid] = a2;
            }
            __syncthreads();
        }
        float* cur = cur_all + (size_t)sl * 4 * tp_size;
        if (tid < 4 * tp_size) cur[tid] = 0.0f;
        __syncthreads();
        if (tid == 0) {
            const Top1Pair r1 = s1[0];
            const Top1Pair r2 = s2[0];
            const int base = tp_rank * 4;
            cur[base + 0] = (r1.token_id < 0x7fffffff) ? r1.logit : -1e30f;
            cur[base + 1] = (r1.token_id < 0x7fffffff) ? static_cast<float>(r1.token_id) : -1.0f;
            cur[base + 2] = (r2.token_id < 0x7fffffff) ? r2.logit : -1e30f;
            cur[base + 3] = (r2.token_id < 0x7fffffff) ? static_cast<float>(r2.token_id) : -1.0f;
        }
        __syncthreads();
    }
}

__global__ void k_batch_decode_last(const float* __restrict__ last_all, int n_slots,
                                    int tp_size, int rows,
                                    int32_t* __restrict__ out_toks,
                                    float* __restrict__ out_gaps,
                                    int32_t* __restrict__ out_top2 = nullptr) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_slots) return;
    int32_t tok2 = 0;
    float gap = 1e9f;
    const int32_t tok1 = decode_global_top2(last_all + (size_t)s * 4 * tp_size,
                                            tp_size, &tok2, &gap);
    out_toks[s * rows + (rows - 1)] = tok1;
    if (out_gaps) out_gaps[s * rows + (rows - 1)] = gap;
    if (out_top2) out_top2[s * rows + (rows - 1)] = tok2;
}

// Wave 14-B: per-rank CF scan over the full-vocab head4 logits. For each row j
// computes (max, second-best value, sum exp(v - max)) in the rank's valid vocab
// and writes it into rec[(rank*DSPARK_ROWS + j)*4]; all other rank slots for
// that row are zeroed so the following rank-sum allreduce reproduces the
// [rank][depth][4] gather bit-exactly. Inactive rows are zeroed completely.
static __device__ __forceinline__ bool cf_better(float v, int i, float m, int mi) {
    return (v > m) || (v == m && i < mi);
}

__global__ __launch_bounds__(1024)
void k_cf_scan(const float* __restrict__ logits, int logits_stride, int valid_rows,
               float* __restrict__ rec, int rank, int tp_size, int rows_valid,
               const float* __restrict__ conf_logit, int cf_stride) {
    const int j = blockIdx.x;
    const int tail_base = cf_stride * MAX_TP_WORLD * 4;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float sv[32];
    __shared__ int   si[32];
    __shared__ float s_m;
    __shared__ int   s_mi;
    __shared__ float s_sum;
    __shared__ float s_m2;
    if (j >= rows_valid || valid_rows <= 0) {
        if (tid < tp_size) {
            float* dst = rec + (size_t)(tid * cf_stride + j) * 4;
            dst[0] = 0.f; dst[1] = 0.f; dst[2] = 0.f; dst[3] = 0.f;
        }
        if (tid == 0) rec[tail_base + j] = 0.f;
        if (j == 0 && tid >= cf_stride && tid < CF_CONF_TAIL) rec[tail_base + tid] = 0.f;
        return;
    }
    const float* x = logits + (size_t)j * logits_stride;
    float m = -INFINITY;
    int mi = 0x7fffffff;
    for (int i = tid; i < valid_rows; i += 1024) {
        const float v = x[i];
        if (cf_better(v, i, m, mi)) { m = v; mi = i; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, m, o);
        const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (cf_better(ov, oi, m, mi)) { m = ov; mi = oi; }
    }
    if (lane == 0) { sv[wid] = m; si[wid] = mi; }
    __syncthreads();
    if (wid == 0) {
        float bm = sv[lane];
        int bi = si[lane];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bm, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (cf_better(ov, oi, bm, bi)) { bm = ov; bi = oi; }
        }
        if (lane == 0) { s_m = bm; s_mi = bi; }
    }
    __syncthreads();
    const float M = s_m;
    const int MI = s_mi;
    float sum = 0.f;
    float m2 = -INFINITY;
    int m2i = 0x7fffffff;
    for (int i = tid; i < valid_rows; i += 1024) {
        const float v = x[i];
        sum += expf(v - M);
        if (i != MI && cf_better(v, i, m2, m2i)) { m2 = v; m2i = i; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float ov = __shfl_xor_sync(0xffffffffu, m2, o);
        const int oi = __shfl_xor_sync(0xffffffffu, m2i, o);
        if (cf_better(ov, oi, m2, m2i)) { m2 = ov; m2i = oi; }
    }
    __shared__ float s_s2[32];
    __shared__ float s_m22[32];
    if (lane == 0) { s_s2[wid] = sum; s_m22[wid] = m2; }
    __syncthreads();
    if (wid == 0) {
        float ts = s_s2[lane];
        float tm = s_m22[lane];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ts += __shfl_xor_sync(0xffffffffu, ts, o);
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
        }
        if (lane == 0) { s_sum = ts; s_m2 = tm; }
    }
    __syncthreads();
    if (tid < tp_size) {
        float* dst = rec + (size_t)(tid * cf_stride + j) * 4;
        if (tid == rank) {
            dst[0] = M;
            dst[1] = s_m2;
            dst[2] = s_sum;
            dst[3] = 0.f;
        } else {
            dst[0] = 0.f; dst[1] = 0.f; dst[2] = 0.f; dst[3] = 0.f;
        }
    }
    // Wave 20-B: stage rank-0 confidence logits in the same launch (replaces
    // the separate 1-block k_cf_stage_conf kernel).
    if (tid == 0) rec[tail_base + j] = (rank == 0) ? conf_logit[j] : 0.f;
    if (j == 0 && tid >= cf_stride && tid < CF_CONF_TAIL) rec[tail_base + tid] = 0.f;
}

// Wave 50 Lever 3B: per-row CF scan piggybacked onto Markov step i's existing
// allreduce_f32 (eliminates the 14th RDMA collective in draft_block5!).
static constexpr int CF_PIGGY_TAIL = MAX_TP_WORLD * 4 + 4; // 20 floats
static constexpr int CF_PIGGY_STRIDE = MARKOV_GATHER_STRIDE + CF_PIGGY_TAIL;

static_assert(CF_PIGGY_STRIDE % 4 == 0 && DSPARK_MARKOV_RANK == 256);

// Reduce disjoint (score,id) sets. No floating-point sums in this tree.
template<int Width>
__device__ __forceinline__ void markov_merge(Top1Pair& a, Top1Pair& b) {
    #pragma unroll
    for (int off = Width/2; off; off >>= 1) {
        const Top1Pair x{__shfl_down_sync(~0u, a.logit, off, Width),
                         __shfl_down_sync(~0u, a.token_id, off, Width)};
        const Top1Pair y{__shfl_down_sync(~0u, b.logit, off, Width),
                         __shfl_down_sync(~0u, b.token_id, off, Width)};
        // Inputs are sorted pairs from disjoint vocabulary slices. The
        // runner-up is the better of the losing first and winning second.
        const bool take = pair_better(x, a);
        const Top1Pair other = take ? a : x, next = take ? y : b;
        b = pair_better(other, next) ? other : next;
        a = take ? x : a;
    }
}

// Same 20+1 products and two XOR trees in both graph variants.
__device__ __forceinline__ float markov_confidence(const __nv_bfloat16* x,
        const __nv_bfloat16* emb, const __nv_bfloat16* proj) {
    __shared__ float partial[8];
    const int tid = threadIdx.x, lane = tid & 31;
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < HIDDEN_DIM / 256; ++k) {
        const int d = tid + k * 256;
        sum += __bfloat162float(x[d]) * __bfloat162float(proj[d]);
    }
    sum += __bfloat162float(emb[tid]) * __bfloat162float(proj[HIDDEN_DIM + tid]);
    sum = warp_reduce_sum(sum);
    if (!lane) partial[tid >> 5] = sum;
    __syncthreads();
    return warp_reduce_sum(lane < 8 ? partial[lane] : 0.f);
}

// One FP8 read/conversion per vocabulary item across all Y continuations.
// Each path still uses the scalar kernel's eight ordered products, scale,
// warp tree, noise, tie break and predecessor. Only the primary emits CF.
template<int Paths>
__global__ __launch_bounds__(256)
void k_markov_gemv_argmax_piggy(const DraftArgs* args, const float* noise,
        const float* base, float* biased, const __nv_bfloat16* embed,
        const uint8_t* head, const float* scales, int32_t* tokens,
        int step, int rank, int tp, int valid, int offset,
        const __nv_bfloat16* x, const __nv_bfloat16* proj,
        Top1Pair* partials, int* done, const float* prev, float* result, DraftOut* out) {
    constexpr Top1Pair empty{-INFINITY, 0x7fffffff};
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int active = min(Paths, max(1, args->pad));
    __shared__ int tok[Paths], last;
    __shared__ Top1Pair pairs[Paths][8][2];
    if (tid < active) {
        int second;
        float gap;
        int first = step ? decode_global_top2(prev + max(0,tid-1)*4*tp, tp, &second, &gap)
                         : tokens[0];
        tok[tid] = tid == 1 ? second : first;
        if (step && tid == 0 && !blockIdx.x) {
            tokens[step] = first;
            out->toks[step-1] = first;
            out->top2_toks[step-1] = second;
            out->top2_gap[step-1] = gap;
        }
    }
    __syncthreads();
    float e[Paths][8];
    Top1Pair best[Paths], runner[Paths];
    #pragma unroll
    for (int p = 0; p < Paths; ++p) {
        best[p] = runner[p] = empty;
        if (p < active) {
            // Each warp consumes a contiguous 512-byte embedding.
            const uint4 v = __ldg((const uint4*)(embed + size_t(tok[p])*256) + lane);
            const unsigned u[4] = {v.x,v.y,v.z,v.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                e[p][j] = __uint_as_float((u[j/2] >> (16*(j&1))) << 16);
        }
    }
    const float temperature = args->temperature;
    for (int v = blockIdx.x*8 + warp; v < valid; v += gridDim.x*8) {
        const uint2 q = __ldg((const uint2*)(head + size_t(v)*256) + lane);
        const float sc = __ldg(scales + size_t(v)*8 + (lane >> 2));
        const unsigned w[2] = {q.x, q.y};
        float f[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h = __nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w[j/2] >> (16*(j&1))), __NV_E4M3);
            const float2 a = __half22float2(h);
            f[2*j] = a.x;
            f[2*j+1] = a.y;
        }
        #pragma unroll
        for (int p = 0; p < Paths; ++p) {
            if (p < active) {
                float dot = 0.f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dot += f[j]*e[p][j];
                dot = warp_reduce_sum(dot * sc);
                if (!lane) {
                    float value = base[v] + dot;
                    if (temperature > 0.f)
                        value = fmaf(temperature, noise[v], value);
                    if (!p) __stcg(biased + v, value);
                    push_top2(best[p], runner[p], Top1Pair{value, offset+v});
                }
            }
        }
    }
    if (!lane) {
        #pragma unroll
        for (int p = 0; p < Paths; ++p) {
            pairs[p][warp][0] = best[p];
            pairs[p][warp][1] = runner[p];
        }
        __threadfence();
    }
    __syncthreads();
    if (warp == 0) {
        const int p = lane / 8;
        Top1Pair a = empty, b = empty;
        if (p < Paths) { a = pairs[p][lane%8][0]; b = pairs[p][lane%8][1]; }
        markov_merge<8>(a,b);
        if (p < Paths && lane%8 == 0) {
            Top1Pair* dst = partials + 2*(p*gridDim.x + blockIdx.x);
            dst[0] = a;
            dst[1] = b;
            __threadfence();
        }
    }
    __syncthreads();
    if (!tid) last = atomicAdd(done, 1) == int(gridDim.x)-1;
    __syncthreads();
    if (!last) return;
    if (!tid) *done = 0;
    // One CTA owns the complete record, including inactive paths and padding.
    if (tid < (Paths+1)*4*tp + 4) result[tid] = 0.f;
    #pragma unroll
    for (int p = 0; p < Paths; ++p) {
        Top1Pair a = empty, b = empty;
        const Top1Pair* src = partials + 2*p*gridDim.x;
        for (int j = tid; j < int(2*gridDim.x); j += 256) {
            const int2 u = __ldcg((const int2*)(src+j));
            push_top2(a,b,Top1Pair{__int_as_float(u.x),u.y});
        }
        markov_merge<32>(a,b);
        if (!lane) { pairs[p][warp][0] = a; pairs[p][warp][1] = b; }
    }
    __syncthreads();
    if (warp < active) {
        Top1Pair a = lane < 8 ? pairs[warp][lane][0] : empty;
        Top1Pair b = lane < 8 ? pairs[warp][lane][1] : empty;
        markov_merge<8>(a,b);
        if (!lane) {
            pairs[warp][0][0] = a;
            pairs[warp][0][1] = b;
            float* dst = result + 4*(warp*tp + rank);
            dst[0] = a.token_id != empty.token_id ? a.logit : -1e30f;
            dst[1] = a.token_id != empty.token_id ? float(a.token_id) : -1.f;
            dst[2] = b.token_id != empty.token_id ? b.logit : -1e30f;
            dst[3] = b.token_id != empty.token_id ? float(b.token_id) : -1.f;
        }
    }
    __syncthreads();
    const float m = pairs[0][0][0].logit;
    // Four virtual lanes per thread preserve k_cf_scan's 1024-stride sums
    // and both 32-way XOR trees. Never reduce the four accumulators together.
    float sums[4] = {};
    for (int i = tid; i < valid; i += 1024) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i + j*256 < valid) sums[j] += expf(__ldcg(biased + i + j*256) - m);
    }
    __shared__ float ws[32];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = warp_reduce_sum(sums[j]);
        if (!lane) ws[8*j + warp] = v;
    }
    const float conf = markov_confidence(x, embed + size_t(tok[0])*256, proj);
    if (!warp) {
        const float sum = warp_reduce_sum(ws[lane]);
        if (!lane) {
            float* cf = result + Paths*4*tp;
            cf[4*rank] = m;
            cf[4*rank+1] = pairs[0][0][1].logit;
            cf[4*rank+2] = sum;
            if (!rank) cf[4*tp] = conf;
            out->conf_logit[step] = conf;
        }
    }
}

// Arrange two consecutive 16x64 layout-1 tiles by MMA lane. Each lane
// owns rows g and g+8, and column pairs (2q, 2q+8) within each K16.
struct alignas(32) W55Fragment { unsigned v[8]; };
__global__ void k_w55_pack(const uint8_t* src, const unsigned* scales, W55Fragment* dst, int chunks) {
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 8 + threadIdx.x / 32;
    const int tile = c / chunks, k = c % chunks;
    W55Fragment w;
    #pragma unroll
    for (int t=0; t<2; ++t) {
        const uint8_t* a = src + ((tile * 2 + t) * chunks + k) * 512 + (lane >> 2) * 32 + (lane & 3);
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const auto* p = a + j * 8;
            w.v[4*t+j] = p[0] | unsigned(p[256])<<8 | unsigned(p[4])<<16 | unsigned(p[260])<<24;
        }
    }
    const int off = (k * (gridDim.x * 8 / chunks) + tile) * 36;
    dst[off + lane] = w;
    ((unsigned*)(dst+off+32))[lane] = scales[((tile*2+lane/16)*chunks+k)*16+lane%16];
}

// Round once on the XMODE=1 grid. Four adjacent lanes cover one
// activation row and keep both block-32 scales independent.
__global__ void k_w55_x(const __nv_bfloat16* x, W55Fragment* dst, int M, int stride) {
    using namespace v2_dec_fp4;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + threadIdx.x / 32;
    const int row = lane >> 2;
    W55Fragment v{};
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        float2 a[4];
        float mx = 0.f;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int idx = row * stride + c * 64 + b * 32 + j * 8 + (lane & 3) * 2;
            a[j] = row < M ? __bfloat1622float2(*(const __nv_bfloat162*)(x+idx)) : make_float2(0.f,0.f);
            mx = fmaxf(mx, fmaxf(fabsf(a[j].x),fabsf(a[j].y)));
        }
        mx = fmaxf(mx,__shfl_xor_sync(~0u,mx,1));
        mx = fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
        float scale = ue8m0_to_f(ue8m0_ceil(fmaxf(mx,1.e-4f),1.f/448.f));
        const __half2 hs = __float2half2_rn(fminf(scale,65504.f));
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const float2 z = make_float2(fminf(fmaxf(a[j].x/scale,-448.f),448.f),
                                         fminf(fmaxf(a[j].y/scale,-448.f),448.f));
            v.v[4*b+j] = hmul2_bits(cvt_fp8x2(__nv_cvt_float2_to_fp8x2(z,__NV_SATFINITE,__NV_E4M3)),hs);
        }
    }
    dst[c * 32 + lane] = v;
}
template<bool Weight>
__device__ __forceinline__ W55Fragment w55_load(const W55Fragment* p) {
    W55Fragment f;
    if constexpr (Weight) {
        asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(f.v[0]),"=r"(f.v[1]),"=r"(f.v[2]),"=r"(f.v[3]),
                       "=r"(f.v[4]),"=r"(f.v[5]),"=r"(f.v[6]),"=r"(f.v[7]) : "l"(p));
    } else {
        asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(f.v[0]),"=r"(f.v[1]),"=r"(f.v[2]),"=r"(f.v[3]),
                       "=r"(f.v[4]),"=r"(f.v[5]),"=r"(f.v[6]),"=r"(f.v[7]) : "l"(p));
    }
    return f;
}

template<class T, int Warps, int Chunks>
__global__ void k_w55_mma(const W55Fragment* __restrict__ x, const W55Fragment* __restrict__ w,
                          T* y, int m, int stride) {
    using namespace v2_dec_fp4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tile = blockIdx.x + blockIdx.y * gridDim.x;
    float accum[2][4] = {};
    #pragma unroll 2
    for (int c=warp; c<Chunks; c+=Warps) {
        const W55Fragment* block = w + (c * (stride/32) + tile) * 36;
        const W55Fragment a = w55_load<true>(block + lane);
        const W55Fragment b = w55_load<false>(x + (blockIdx.y * Chunks + c) * 32 + lane);
        #pragma unroll
        for (int t=0; t<2; ++t) {
            const unsigned* sc = (const unsigned*)(block+32) + t * 16 + lane / 4;
            __half2 lo = as_h2(__ldcs(sc)), hi = as_h2(__ldcs(sc + 8));
            #pragma unroll
            for (int j=0; j<4; ++j) {
                unsigned f[4];
                deq_w32(a.v[t*4+j], f);
                auto ls = j<2 ? __low2half2(lo) : __high2half2(lo);
                auto hs = j<2 ? __low2half2(hi) : __high2half2(hi);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(accum[t][0]),"+f"(accum[t][1]),"+f"(accum[t][2]),"+f"(accum[t][3])
                    : "r"(hmul2_bits(f[0],ls)), "r"(hmul2_bits(f[1],hs)),
                      "r"(hmul2_bits(f[2],ls)), "r"(hmul2_bits(f[3],hs)),
                      "r"(b.v[2*j]),"r"(b.v[2*j+1]));
            }
        }
    }
    __shared__ float ps[Warps][256];
    #pragma unroll
    for (int t=0; t<2; ++t) {
        #pragma unroll
        for (int j=0; j<4; ++j)
            ps[warp][t*128+lane*2+(j/2)*64+(j&1)] = accum[t][j];
    }
    __syncthreads();
    for (int i=threadIdx.x; i<256; i+=Warps*32) {
        const int token=i/32, row=i%32;
        if (token>=m) continue;
        float sum=0;
        #pragma unroll
        for (int z=0;z<Warps;++z) sum += ps[z][row*8+token];
        y[token*stride+tile*32+row] = T(sum);
    }
}


static bool w56_seed_fp4_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W56_SEED_FP4");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}

static bool draft_b1_w55() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W55_DRAFT_B1");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// Native MXFP8 carry over the complete K dimension. One warp computes
// eight columns. For WKV all three independent projections share a grid.
struct SeedWeights55 {
    const uint8_t* w[NUM_MTP_LAYERS];
    const uint8_t* sc[NUM_MTP_LAYERS];
};
template<int K, int N>
__global__ void k_w55_seed(const uint8_t* __restrict__ x, const uint8_t* __restrict__ xs,
                           const __grid_constant__ SeedWeights55 weights, __nv_bfloat16* __restrict__ y, int m) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3, row = r < m ? r : 0;
    const int col = (blockIdx.x * 4 + warp) * 8;
    const uint8_t* w = weights.w[blockIdx.y] + (col+r)*K;
    const uint8_t* sc = weights.sc[blockIdx.y] + (col/32)*(K/32);
    x += row*K;
    xs += row*(K/32);
    __shared__ __align__(32) unsigned sm[4][2][8][36];
    float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
    auto load = [&](auto weight, const uint8_t* p) {
        return w55_load<decltype(weight)::value>((const W55Fragment*)(p+t*32));
    };
    auto wb = load(std::true_type{},w);
    auto xb = load(std::false_type{},x);
    #pragma unroll 1
    for (int off=0;off<K;off+=128) {
        __syncwarp();
        #pragma unroll
        for (int i=0;i<8;++i) {
            sm[warp][0][r][t*8+i] = wb.v[i];
            sm[warp][1][r][t*8+i] = xb.v[i];
        }
        const unsigned sw = *(const unsigned*)(sc+off/32);
        const unsigned sx = *(const unsigned*)(xs+off/32);
        if (off+128<K) {
            wb = load(std::true_type{},w+off+128);
            xb = load(std::false_type{},x+off+128);
        }
        __syncwarp();
        #pragma unroll
        for (int j=0;j<4;++j) {
            const auto* lhs = &sm[warp][0][r][j*8+t];
            const auto* rhs = &sm[warp][1][r][j*8+t];
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                "%10, {%11,%11}, %12, {%11,%11};"
                : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
                : "r"(lhs[0]),"r"(0u),"r"(lhs[4]),"r"(0u),"r"(rhs[0]),"r"(rhs[4]),
                  "r"((sw>>(8*j))&255u),"h"(uint16_t(0)),"r"((sx>>(8*j))&255u));
        }
    }
    y += blockIdx.y * m * N + col + r;
    if (2*t < m) y[2*t*N] = __float2bfloat16_rn(a);
    if (2*t+1 < m) y[(2*t+1)*N] = __float2bfloat16_rn(b);
}

static bool w55_seed_weights(const ResidentModelWeights& model, SeedWeights55& main,
                             SeedWeights55& kv) {
    static const bool invariant = [] {
        const char* v = std::getenv("DSV41_INVARIANT_FP8");
        return v && v[0] == '1' && !v[1];
    }();
    if (!invariant || checkpoint_prefill) return false;
    auto bind = [](const Fp8Block32Mat& a, int n, int k, SeedWeights55& dst, int i) {
        if (!a.weight || !a.scale || a.rows != n || a.cols != k ||
            (a.ld && a.ld != k) || (a.ld_scale && a.ld_scale != k/32) ||
            (uintptr_t(a.weight) & 31) || (uintptr_t(a.scale) & 3)) return false;
        dst.w[i] = a.weight;
        dst.sc[i] = a.scale;
        return true;
    };
    if (!bind(model.dspark.main_proj, HIDDEN_DIM, 3*HIDDEN_DIM, main, 0)) return false;
    for (int i=0; i<NUM_MTP_LAYERS; ++i)
        if (!bind(model.layers[NUM_LAYERS+i].attn.wkv, HEAD_DIM, HIDDEN_DIM, kv, i))
            return false;
    return true;
}

static bool draft_opt_w54() {
    static const bool on = [] {
        auto enabled = [](const char* name) {
            const char* v = std::getenv(name);
            return v && v[0] == '1' && !v[1];
        };
        return enabled("DSV41_W54_DRAFT_OPT") && enabled("DSV41_W50_CF_PIGGYBACK") &&
               enabled("DSV41_W53_DRAFT_FAST");
    }();
    return on;
}

// Store each warp's eight k32 fragments in lane order. For each k16 a
// lane needs two adjacent FP8 pairs from rows gid and gid+8. No changes
// to quantization, k16 MMA, FP32 accumulation or the softmax tree.
__global__ void k_markov_pack_w54(const uint8_t* src, uint4* dst, int valid) {
    const int lane = threadIdx.x & 31, kb = threadIdx.x >> 5;
    const int row = blockIdx.x * 16 + lane / 4;
    const int d = kb * 32 + (lane & 3) * 2;
    unsigned w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int off = d + 8*i;
        const unsigned a = row < valid ?
            *reinterpret_cast<const uint16_t*>(src + row*256 + off) : 0;
        const unsigned b = row+8 < valid ?
            *reinterpret_cast<const uint16_t*>(src + (row+8)*256 + off) : 0;
        w[i] = a | (b << 16);
    }
    dst[blockIdx.x * 256 + threadIdx.x] = make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ unsigned markov_half_pair(unsigned v) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3);
    return unsigned(h.x) | (unsigned(h.y) << 16);
}

// Wave 53-A: Tensor-Core Markov piggyback kernel (DSV41_W53_DRAFT_FAST=1).
// Uses m16n8k16.row.col.f32.f16.f16.f32 (lossless E4M3->FP16 weights, 10-bit
// mantissa FP16 embeddings) + 256-bit ld.global.nc.L2::evict_last.v8.u32 so
// markov_head_fp8 stays L2-pinned + online softmax (eliminates biased write,
// __ldcg re-read, and 1-CTA serial expf tail) + hoisted markov_confidence on
// blockIdx.x==0 hidden behind the GEMV.
// Measured Spark 4 GB10: 2.38x faster at rows=7 cap=4 (0.484 -> 0.203 ms WARM,
// 0.608 -> 0.279 ms COLD), 1.30x at rows=5 cap=1, 0 id/logit diffs, 0 spills!
__device__ __forceinline__ void merge_clean_cf(float& m1, float& m2, float& l,
                                               float om1, float om2, float ol) {
    if (ol > 0.f) {
        if (l <= 0.f) {
            m1 = om1; m2 = om2; l = ol;
        } else if (om1 > m1) {
            l = l * expf(m1 - om1) + ol;
            m2 = fmaxf(m1, om2);
            m1 = om1;
        } else {
            l += ol * expf(om1 - m1);
            m2 = fmaxf(m2, om1);
        }
    }
}

template<int Paths, bool Packed = false>
__global__ __launch_bounds__(256, 4)
void k_markov_tc_w53(const DraftArgs* args, const float* noise,
        const float* base, const __nv_bfloat16* embed,
        const uint8_t* head, const float* scales, int32_t* tokens,
        int step, int rank, int tp, int valid, int offset,
        const __nv_bfloat16* x, const __nv_bfloat16* proj,
        Top1Pair* partials, float4* softmax_part, int* done,
        const float* prev, float* result, DraftOut* out) {
    constexpr Top1Pair empty{-INFINITY, 0x7fffffff};
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int active = min(Paths, max(1, args->pad));
    __shared__ __align__(16) int tok[Paths], last;
    __shared__ Top1Pair pairs[Paths][8][2];
    __shared__ float4 sm_part[8];
    __shared__ __align__(16) __half s_emb[8][256];
    __shared__ __align__(16) __half s_h[8][16][40];
    if (tid < active) {
        int second;
        float gap;
        int first = step ? decode_global_top2(prev + max(0, tid - 1) * 4 * tp, tp, &second, &gap)
                         : tokens[0];
        tok[tid] = tid == 1 ? second : first;
        if (step && tid == 0 && !blockIdx.x) {
            tokens[step] = first;
            out->toks[step - 1] = first;
            out->top2_toks[step - 1] = second;
            out->top2_gap[step - 1] = gap;
        }
    }
    __syncthreads();
    if (!blockIdx.x) {
        const float conf = markov_confidence(x, embed + size_t(tok[0]) * 256, proj);
        if (!tid) out->conf_logit[step] = conf;
    }
    if constexpr (Packed) {
        #pragma unroll
        for (int p = 0; p < Paths; ++p) {
            const float v = p < active ? __bfloat162float(embed[size_t(tok[p])*256 + tid]) : 0.f;
            s_emb[p][tid] = __float2half_rn(v);
        }
    } else for (int i = tid; i < 8 * 256; i += 256) {
        int p = i >> 8;
        int d = i & 255;
        if (p < active)
            s_emb[p][d] = __float2half_rn(__bfloat162float(__ldg(embed + size_t(tok[p]) * 256 + d)));
        else
            s_emb[p][d] = __float2half_rn(0.f);
    }
    __syncthreads();

    const int gid = lane >> 2;
    const int t4  = lane & 3;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const float temperature = args->temperature;
    // A lane owns at most two paths. Keep those records in registers
    // instead of dynamically indexing all paths in local memory.
    // Every lane has a fixed t4 = lane & 3, owning at most 2 paths (pc=0,1).
    // Keeping Slots<=2 for BOTH Packed=false and Packed=true eliminates 64-128B local stack!
    constexpr int Slots = Paths > 2 ? 2 : Paths;
    Top1Pair best[Slots], runner[Slots];
    #pragma unroll
    for (int p = 0; p < Slots; ++p) best[p] = runner[p] = empty;
    float local_m = -INFINITY, local_m2 = -INFINITY, local_l = 0.f;

    const int row_step = gridDim.x * 8 * 16;
    for (int v0 = (blockIdx.x * 8 + warp) * 16; v0 < valid; v0 += row_step) {
        const int vr = v0 + r16;
        const bool ok_r = (vr < valid);
        float d0[2] = {}, d1[2] = {};
        if constexpr (Packed) {
            const uint4* tile = reinterpret_cast<const uint4*>(head + v0 * 256);
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const uint4 u = __ldg(tile + kb*32 + lane);
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const unsigned lo = kk ? u.z : u.x, hi = kk ? u.w : u.y;
                    const int d = kb*32 + kk*16 + t4*2;
                    const unsigned bf0 = gid < Paths ? *reinterpret_cast<const unsigned*>(&s_emb[gid][d]) : 0;
                    const unsigned bf1 = gid < Paths ? *reinterpret_cast<const unsigned*>(&s_emb[gid][d+8]) : 0;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3)
                        : "r"(markov_half_pair(lo)), "r"(markov_half_pair(lo>>16)),
                          "r"(markov_half_pair(hi)), "r"(markov_half_pair(hi>>16)), "r"(bf0), "r"(bf1));
                }
                const float s_lo = v0+gid < valid ? __ldg(scales + (v0+gid)*8 + kb) : 0.f;
                const float s_hi = v0+gid+8 < valid ? __ldg(scales + (v0+gid+8)*8 + kb) : 0.f;
                d0[0] = fmaf(a0, s_lo, d0[0]);
                d0[1] = fmaf(a1, s_lo, d0[1]);
                d1[0] = fmaf(a2, s_hi, d1[0]);
                d1[1] = fmaf(a3, s_hi, d1[1]);
            }
        } else {
            #pragma unroll
            for (int bp = 0; bp < 4; ++bp) {
                const int kb = bp * 2 + half;
                uint32_t w[8] = {};
                if (ok_r) {
                    const uint8_t* hp = head + size_t(vr) * 256 + kb * 32;
                    asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]),
                          "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7]) : "l"(hp));
                }
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    if (half == hh) {
                        __half2* dst = reinterpret_cast<__half2*>(&s_h[warp][r16][0]);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(
                                static_cast<__nv_fp8x2_storage_t>(w[i]), __NV_E4M3);
                            __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(
                                static_cast<__nv_fp8x2_storage_t>(w[i] >> 16), __NV_E4M3);
                            dst[i * 2]     = *reinterpret_cast<__half2*>(&r0);
                            dst[i * 2 + 1] = *reinterpret_cast<__half2*>(&r1);
                        }
                    }
                    __syncwarp();
                    const int kb_cur = bp * 2 + hh;
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                    #pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
                        const int kbase = kk * 16;
                        uint32_t af0 = *reinterpret_cast<const uint32_t*>(&s_h[warp][gid][kbase + t4 * 2]);
                        uint32_t af1 = *reinterpret_cast<const uint32_t*>(&s_h[warp][gid + 8][kbase + t4 * 2]);
                        uint32_t af2 = *reinterpret_cast<const uint32_t*>(&s_h[warp][gid][kbase + 8 + t4 * 2]);
                        uint32_t af3 = *reinterpret_cast<const uint32_t*>(&s_h[warp][gid + 8][kbase + 8 + t4 * 2]);
                        uint32_t bf0 = *reinterpret_cast<const uint32_t*>(&s_emb[gid][kb_cur * 32 + kbase + t4 * 2]);
                        uint32_t bf1 = *reinterpret_cast<const uint32_t*>(&s_emb[gid][kb_cur * 32 + kbase + 8 + t4 * 2]);
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3)
                            : "r"(af0), "r"(af1), "r"(af2), "r"(af3), "r"(bf0), "r"(bf1));
                    }
                    const float s_lo = (v0 + gid < valid) ? __ldg(scales + size_t(v0 + gid) * 8 + kb_cur) : 0.f;
                    const float s_hi = (v0 + gid + 8 < valid) ? __ldg(scales + size_t(v0 + gid + 8) * 8 + kb_cur) : 0.f;
                    d0[0] = fmaf(a0, s_lo, d0[0]);
                    d0[1] = fmaf(a1, s_lo, d0[1]);
                    d1[0] = fmaf(a2, s_hi, d1[0]);
                    d1[1] = fmaf(a3, s_hi, d1[1]);
                    __syncwarp();
                }
            }
        }
        if (t4 < 2) {
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int v = v0 + gid + rr * 8;
                if (v < valid) {
                    const float bv = __ldg(base + v);
                    const float nv = (temperature > 0.f) ? noise[v] : 0.f;
                    #pragma unroll
                    for (int pc = 0; pc < 2; ++pc) {
                        const int p = t4 * 2 + pc;
                        if (p < Paths && p < active) {
                            const float clean_val = bv + (rr == 0 ? d0[pc] : d1[pc]);
                            float val = clean_val;
                            if (temperature > 0.f)
                                val = fmaf(temperature, nv, val);
                            const int slot = (Slots == 1) ? 0 : pc;
                            push_top2(best[slot], runner[slot], Top1Pair{val, offset + v});
                            if (p == 0) {
                                // Wave 63: compute CF-MLP softmax stats on clean logits so
                                // E[exp(G)] = +inf never corrupts p1/margin at T > 0.
                                if (clean_val > local_m) {
                                    local_l = (local_l > 0.f ? local_l * expf(local_m - clean_val) : 0.f) + 1.f;
                                    local_m2 = local_m;
                                    local_m = clean_val;
                                } else {
                                    if (clean_val > local_m2) local_m2 = clean_val;
                                    local_l += expf(clean_val - local_m);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int p = 0; p < Paths; ++p) {
        const int owner_t4 = p >> 1;
        const int slot = (Slots == 1) ? 0 : (p & 1);
        Top1Pair a = (t4 == owner_t4) ? best[slot] : empty;
        Top1Pair b = (t4 == owner_t4) ? runner[slot] : empty;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            Top1Pair x{__shfl_down_sync(~0u, a.logit, off), __shfl_down_sync(~0u, a.token_id, off)};
            Top1Pair y{__shfl_down_sync(~0u, b.logit, off), __shfl_down_sync(~0u, b.token_id, off)};
            const bool take = pair_better(x, a);
            const Top1Pair other = take ? a : x, next = take ? y : b;
            b = pair_better(other, next) ? other : next;
            a = take ? x : a;
        }
        if (lane == owner_t4) { pairs[p][warp][0] = a; pairs[p][warp][1] = b; }
    }
    {
        float m  = (t4 == 0) ? local_m  : -INFINITY;
        float m2 = (t4 == 0) ? local_m2 : -INFINITY;
        float l  = (t4 == 0) ? local_l  : 0.f;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            float om  = __shfl_down_sync(~0u, m, off);
            float om2 = __shfl_down_sync(~0u, m2, off);
            float ol  = __shfl_down_sync(~0u, l, off);
            merge_clean_cf(m, m2, l, om, om2, ol);
        }
        if (!lane) sm_part[warp] = make_float4(m, l, m2, 0.f);
    }
    __syncthreads();
    if (warp == 0) {
        const int p = lane / 8;
        Top1Pair a = empty, b = empty;
        if (p < Paths) { a = pairs[p][lane % 8][0]; b = pairs[p][lane % 8][1]; }
        markov_merge<8>(a, b);
        if (p < Paths && (lane % 8) == 0) {
            Top1Pair* dst = partials + 2 * (p * gridDim.x + blockIdx.x);
            dst[0] = a; dst[1] = b;
        }
        if (lane < 8) {
            float4 ml = sm_part[lane];
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float om  = __shfl_down_sync(0xffu, ml.x, off, 8);
                float ol  = __shfl_down_sync(0xffu, ml.y, off, 8);
                float om2 = __shfl_down_sync(0xffu, ml.z, off, 8);
                merge_clean_cf(ml.x, ml.z, ml.y, om, om2, ol);
            }
            if (!lane) softmax_part[blockIdx.x] = ml;
        }
    }
    __threadfence();
    __syncthreads();
    if (!tid) last = atomicAdd(done, 1) == int(gridDim.x) - 1;
    __syncthreads();
    if (!last) return;
    if (!tid) *done = 0;
    if (tid < (Paths + 1) * 4 * tp + 4) result[tid] = 0.f;
    #pragma unroll
    for (int p = 0; p < Paths; ++p) {
        Top1Pair a = empty, b = empty;
        const Top1Pair* src = partials + 2 * p * gridDim.x;
        for (int j = tid; j < int(2 * gridDim.x); j += 256) {
            const int2 u = __ldcg((const int2*)(src + j));
            push_top2(a, b, Top1Pair{__int_as_float(u.x), u.y});
        }
        markov_merge<32>(a, b);
        if (!lane) { pairs[p][warp][0] = a; pairs[p][warp][1] = b; }
    }
    {
        float m = -INFINITY, m2 = -INFINITY, l = 0.f;
        for (int j = tid; j < int(gridDim.x); j += 256) {
            float4 ml = __ldcg(softmax_part + j);
            merge_clean_cf(m, m2, l, ml.x, ml.z, ml.y);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om  = __shfl_down_sync(~0u, m, off);
            float om2 = __shfl_down_sync(~0u, m2, off);
            float ol  = __shfl_down_sync(~0u, l, off);
            merge_clean_cf(m, m2, l, om, om2, ol);
        }
        if (!lane) sm_part[warp] = make_float4(m, l, m2, 0.f);
    }
    __syncthreads();
    if (warp < active) {
        Top1Pair a = lane < 8 ? pairs[warp][lane][0] : empty;
        Top1Pair b = lane < 8 ? pairs[warp][lane][1] : empty;
        markov_merge<8>(a, b);
        if (!lane) {
            pairs[warp][0][0] = a; pairs[warp][0][1] = b;
            float* dst = result + 4 * (warp * tp + rank);
            dst[0] = a.token_id != empty.token_id ? a.logit : -1e30f;
            dst[1] = a.token_id != empty.token_id ? float(a.token_id) : -1.f;
            dst[2] = b.token_id != empty.token_id ? b.logit : -1e30f;
            dst[3] = b.token_id != empty.token_id ? float(b.token_id) : -1.f;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float4 ml = lane < 8 ? sm_part[lane] : make_float4(-INFINITY, 0.f, -INFINITY, 0.f);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float om  = __shfl_down_sync(0xffu, ml.x, off, 8);
            float ol  = __shfl_down_sync(0xffu, ml.y, off, 8);
            float om2 = __shfl_down_sync(0xffu, ml.z, off, 8);
            merge_clean_cf(ml.x, ml.z, ml.y, om, om2, ol);
        }
        if (!lane) {
            float* cf = result + Paths * 4 * tp;
            cf[4 * rank]     = (temperature > 0.f) ? ml.x : pairs[0][0][0].logit;
            cf[4 * rank + 1] = (temperature > 0.f) ? ml.z : pairs[0][0][1].logit;
            cf[4 * rank + 2] = ml.y;
            if (!rank) cf[4 * tp] = out->conf_logit[step];
        }
    }
}

// Wave 68: Tensor-Core packed batch Markov (adapted from k_pctree_markov_batch_w66<true>).
// Uses already-allocated d_markov_packed (TP=4, 8.89 MiB L2-hot), 96 CTAs, REG~64, STACK:0.
// Drops B=4 markov 1.35 -> 0.12 ms (11.3x) and B=8 markov 2.21 -> 0.11 ms (20.0x), 0-ULP!
template <bool NOISY = false>
__global__ __launch_bounds__(256, 4)
void k_markov_tc_batch_w68(
        const DraftArgs* args,
        const float* __restrict__ base_logits,
        int rows_per_slot, int vocab_shard,
        const __nv_bfloat16* __restrict__ markov_embed,
        const uint8_t* __restrict__ packed_head,
        const float* __restrict__ scales,
        int step_i, int tp_rank, int tp_size,
        int valid, int vocab_offset,
        Top1Pair* __restrict__ partials,
        int* __restrict__ blk_done,
        const float* __restrict__ prev_all,
        float* __restrict__ cur_all,
        int32_t* __restrict__ out_toks,
        float* __restrict__ out_gaps,
        int32_t* __restrict__ out_top2) {
    constexpr Top1Pair empty{-INFINITY, 0x7fffffff};
    const int n_slots = args->batch_nslots;
    if (n_slots <= 0 || n_slots > DSPARK_BATCH_SLOTS) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ __align__(16) int last;
    __shared__ int32_t s_tok[DSPARK_BATCH_SLOTS];
    __shared__ Top1Pair pairs[8][8][2];
    __shared__ __align__(16) __half s_emb[8][256];

    if (tid < n_slots) {
        int32_t tok = 0;
        if (step_i == 0) {
            tok = args->slot_anchor_tok[tid];
        } else {
            int32_t tok2 = 0;
            float gap = 1e9f;
            tok = decode_global_top2(prev_all + (size_t)tid * 4 * tp_size,
                                     tp_size, &tok2, &gap);
            if (blockIdx.x == 0) {
                out_toks[tid * rows_per_slot + (step_i - 1)] = tok;
                if (out_gaps) out_gaps[tid * rows_per_slot + (step_i - 1)] = gap;
                if (out_top2) out_top2[tid * rows_per_slot + (step_i - 1)] = tok2;
            }
        }
        s_tok[tid] = tok;
    }
    __syncthreads();
    for (int i = tid; i < 8 * 256; i += 256) {
        const int p = i >> 8, d = i & 255;
        s_emb[p][d] = (p < n_slots)
            ? __float2half_rn(__bfloat162float(__ldg(markov_embed + (size_t)s_tok[p] * 256 + d)))
            : __float2half_rn(0.f);
    }
    __syncthreads();

    const float gc_step = NOISY ? args->gcouple[step_i] : 0.f;
    const int gid = lane >> 2, t4 = lane & 3;
    Top1Pair best[2] = {empty, empty}, runner[2] = {empty, empty};
    const int row_step = gridDim.x * 8 * 16;
    for (int v0 = (blockIdx.x * 8 + warp) * 16; v0 < valid; v0 += row_step) {
        float d0[2] = {}, d1[2] = {};
        const uint4* tile = reinterpret_cast<const uint4*>(packed_head + (size_t)v0 * 256);
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const uint4 u = __ldg(tile + kb * 32 + lane);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const unsigned lo = kk ? u.z : u.x, hi = kk ? u.w : u.y;
                const int d = kb * 32 + kk * 16 + t4 * 2;
                const unsigned bf0 = *reinterpret_cast<const unsigned*>(&s_emb[gid][d]);
                const unsigned bf1 = *reinterpret_cast<const unsigned*>(&s_emb[gid][d + 8]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3)
                    : "r"(markov_half_pair(lo)), "r"(markov_half_pair(lo >> 16)),
                      "r"(markov_half_pair(hi)), "r"(markov_half_pair(hi >> 16)),
                      "r"(bf0), "r"(bf1));
            }
            const float s_lo = v0 + gid < valid ? __ldg(scales + (size_t)(v0 + gid) * 8 + kb) : 0.f;
            const float s_hi = v0 + gid + 8 < valid ? __ldg(scales + (size_t)(v0 + gid + 8) * 8 + kb) : 0.f;
            d0[0] = fmaf(a0, s_lo, d0[0]); d0[1] = fmaf(a1, s_lo, d0[1]);
            d1[0] = fmaf(a2, s_hi, d1[0]); d1[1] = fmaf(a3, s_hi, d1[1]);
        }
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int v = v0 + gid + rr * 8;
            if (v < valid) {
                #pragma unroll
                for (int pc = 0; pc < 2; ++pc) {
                    const int p = t4 * 2 + pc;
                    if (p < n_slots) {
                        float val = __ldg(base_logits + (size_t)(p * rows_per_slot + step_i) * vocab_shard + v) +
                                    (rr == 0 ? d0[pc] : d1[pc]);
                        if constexpr (NOISY) {
                            if (gc_step > 0.f) {
                                const float t_sl = args->slot_temp[p];
                                if (t_sl > 0.f) {
                                    val += t_sl * gc_step *
                                           coupled::noise_f32(args->slot_seed[p],
                                                              unsigned(args->slot_anchor_pos[p] + 2 + step_i),
                                                              unsigned(vocab_offset + v));
                                }
                            }
                        }
                        push_top2(best[pc], runner[pc], Top1Pair{val, vocab_offset + v});
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int owner_t4 = p >> 1, slot = p & 1;
        Top1Pair a = (t4 == owner_t4) ? best[slot] : empty;
        Top1Pair b = (t4 == owner_t4) ? runner[slot] : empty;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            Top1Pair x{__shfl_down_sync(~0u, a.logit, off), __shfl_down_sync(~0u, a.token_id, off)};
            Top1Pair y{__shfl_down_sync(~0u, b.logit, off), __shfl_down_sync(~0u, b.token_id, off)};
            const bool take = pair_better(x, a);
            const Top1Pair other = take ? a : x, next = take ? y : b;
            b = pair_better(other, next) ? other : next;
            a = take ? x : a;
        }
        if (lane == owner_t4) { pairs[p][warp][0] = a; pairs[p][warp][1] = b; }
    }
    __syncthreads();
    if (warp < n_slots) {
        Top1Pair a = lane < 8 ? pairs[warp][lane][0] : empty;
        Top1Pair b = lane < 8 ? pairs[warp][lane][1] : empty;
        markov_merge<8>(a, b);
        if (!lane) {
            Top1Pair* dst = partials + 2 * ((size_t)warp * gridDim.x + blockIdx.x);
            dst[0] = a; dst[1] = b;
        }
    }
    __threadfence();
    __syncthreads();
    if (!tid) last = atomicAdd(blk_done, 1) == int(gridDim.x) - 1;
    __syncthreads();
    if (!last) return;
    if (!tid) *blk_done = 0;
    for (int i = tid; i < n_slots * 4 * tp_size; i += 256) cur_all[i] = 0.f;
    __syncthreads();
    if (warp < n_slots) {
        Top1Pair a = empty, b = empty;
        const Top1Pair* src = partials + 2 * (size_t)warp * gridDim.x;
        for (int j = lane; j < int(2 * gridDim.x); j += 32) {
            const int2 u = __ldcg((const int2*)(src + j));
            push_top2(a, b, Top1Pair{__int_as_float(u.x), u.y});
        }
        markov_merge<32>(a, b);
        if (!lane) {
            float* dst = cur_all + 4 * (warp * tp_size + tp_rank);
            dst[0] = (a.token_id != empty.token_id) ? a.logit : -1e30f;
            dst[1] = (a.token_id != empty.token_id) ? float(a.token_id) : -1.f;
            dst[2] = (b.token_id != empty.token_id) ? b.logit : -1e30f;
            dst[3] = (b.token_id != empty.token_id) ? float(b.token_id) : -1.f;
        }
    }
}


// Wave 66 PCTree: Q <= 8 arbitrary (row, parent_tok) parent-conditioned Markov
// queries in ONE L2-resident pass over d_markov_packed (8.89 MiB TP4).
// Exploits the idle t4 = 2..3 (columns 4..7) lanes of m16n8k16.row.col.f32.f16.f16.f32.
// 0 extra VRAM, <= 5 KiB SMEM (Packed=true), ~17 us warm on GB10 / ~5 us on RTX PRO 6000.
struct PctreeQueryBatch {
    int32_t n;
    int32_t row[8];
    int32_t parent[8];
};

template<bool Packed = false>
__global__ __launch_bounds__(256, 4)
void k_pctree_markov_batch_w66(const __grid_constant__ PctreeQueryBatch qb,
                               float temperature,
                               const float* __restrict__ gumbel_all,
                               const float* __restrict__ base_all,
                               int vocab_shard,
                               const __nv_bfloat16* __restrict__ markov_embed,
                               const uint8_t* __restrict__ head,
                               const float* __restrict__ scales,
                               int rank, int tp, int valid, int offset,
                               Top1Pair* __restrict__ partials,
                               int* __restrict__ done,
                               float* __restrict__ result) {
    constexpr Top1Pair empty{-INFINITY, 0x7fffffff};
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int active = min(8, max(0, qb.n));
    if (active == 0) return;
    __shared__ __align__(16) int last;
    __shared__ Top1Pair pairs[8][8][2];
    __shared__ __align__(16) __half s_emb[8][256];
    __shared__ __align__(16) __half s_h[Packed ? 1 : 8][16][40];

    for (int i = tid; i < 8 * 256; i += 256) {
        const int p = i >> 8, d = i & 255;
        const int tok = (p < active) ? qb.parent[p] : 0;
        s_emb[p][d] = (p < active)
            ? __float2half_rn(__bfloat162float(__ldg(markov_embed + (size_t)tok * 256 + d)))
            : __float2half_rn(0.f);
    }
    __syncthreads();

    const int gid = lane >> 2, t4 = lane & 3, r16 = lane & 15, half = lane >> 4;
    Top1Pair best[2] = {empty, empty};
    Top1Pair runner[2] = {empty, empty};
    const int row_step = gridDim.x * 8 * 16;
    for (int v0 = (blockIdx.x * 8 + warp) * 16; v0 < valid; v0 += row_step) {
        const int vr = v0 + r16;
        const bool ok_r = (vr < valid);
        float d0[2] = {}, d1[2] = {};
        if constexpr (Packed) {
            const uint4* tile = reinterpret_cast<const uint4*>(head + (size_t)v0 * 256);
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const uint4 u = __ldg(tile + kb * 32 + lane);
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const unsigned lo = kk ? u.z : u.x, hi = kk ? u.w : u.y;
                    const int d = kb * 32 + kk * 16 + t4 * 2;
                    const unsigned bf0 = *reinterpret_cast<const unsigned*>(&s_emb[gid][d]);
                    const unsigned bf1 = *reinterpret_cast<const unsigned*>(&s_emb[gid][d + 8]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3)
                        : "r"(markov_half_pair(lo)), "r"(markov_half_pair(lo >> 16)),
                          "r"(markov_half_pair(hi)), "r"(markov_half_pair(hi >> 16)),
                          "r"(bf0), "r"(bf1));
                }
                const float s_lo = v0 + gid < valid ? __ldg(scales + (size_t)(v0 + gid) * 8 + kb) : 0.f;
                const float s_hi = v0 + gid + 8 < valid ? __ldg(scales + (size_t)(v0 + gid + 8) * 8 + kb) : 0.f;
                d0[0] = fmaf(a0, s_lo, d0[0]); d0[1] = fmaf(a1, s_lo, d0[1]);
                d1[0] = fmaf(a2, s_hi, d1[0]); d1[1] = fmaf(a3, s_hi, d1[1]);
            }
        } else {
            #pragma unroll
            for (int bp = 0; bp < 4; ++bp) {
                const int kb = bp * 2 + half;
                uint32_t w[8] = {};
                if (ok_r) {
                    const uint8_t* hp = head + (size_t)vr * 256 + kb * 32;
                    asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]),
                          "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7]) : "l"(hp));
                }
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    if (half == hh) {
                        __half2* dst = reinterpret_cast<__half2*>(&s_h[warp][r16][0]);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(
                                static_cast<__nv_fp8x2_storage_t>(w[i]), __NV_E4M3);
                            __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(
                                static_cast<__nv_fp8x2_storage_t>(w[i] >> 16), __NV_E4M3);
                            dst[i * 2] = *reinterpret_cast<__half2*>(&r0);
                            dst[i * 2 + 1] = *reinterpret_cast<__half2*>(&r1);
                        }
                    }
                    __syncwarp();
                    const int kb_cur = bp * 2 + hh;
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                    #pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
                        const int kbase = kk * 16;
                        uint32_t af0 = *reinterpret_cast<const uint32_t*>(&s_h[warp][gid][kbase + t4 * 2]);
                        uint32_t af1 = *reinterpret_cast<const uint32_t*>(&s_h[warp][gid + 8][kbase + t4 * 2]);
                        uint32_t af2 = *reinterpret_cast<const uint32_t*>(&s_h[warp][gid][kbase + 8 + t4 * 2]);
                        uint32_t af3 = *reinterpret_cast<const uint32_t*>(&s_h[warp][gid + 8][kbase + 8 + t4 * 2]);
                        uint32_t bf0 = *reinterpret_cast<const uint32_t*>(&s_emb[gid][kb_cur * 32 + kbase + t4 * 2]);
                        uint32_t bf1 = *reinterpret_cast<const uint32_t*>(&s_emb[gid][kb_cur * 32 + kbase + 8 + t4 * 2]);
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3)
                            : "r"(af0), "r"(af1), "r"(af2), "r"(af3), "r"(bf0), "r"(bf1));
                    }
                    const float s_lo = v0 + gid < valid ? __ldg(scales + (size_t)(v0 + gid) * 8 + kb_cur) : 0.f;
                    const float s_hi = v0 + gid + 8 < valid ? __ldg(scales + (size_t)(v0 + gid + 8) * 8 + kb_cur) : 0.f;
                    d0[0] = fmaf(a0, s_lo, d0[0]); d0[1] = fmaf(a1, s_lo, d0[1]);
                    d1[0] = fmaf(a2, s_hi, d1[0]); d1[1] = fmaf(a3, s_hi, d1[1]);
                    __syncwarp();
                }
            }
        }
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int v = v0 + gid + rr * 8;
            if (v < valid) {
                #pragma unroll
                for (int pc = 0; pc < 2; ++pc) {
                    const int p = t4 * 2 + pc;
                    if (p < active) {
                        const int qr = qb.row[p];
                        float val = __ldg(base_all + (size_t)qr * vocab_shard + v) + (rr == 0 ? d0[pc] : d1[pc]);
                        if (temperature > 0.f && gumbel_all)
                            val = fmaf(temperature, __ldg(gumbel_all + (size_t)qr * vocab_shard + v), val);
                        push_top2(best[pc], runner[pc], Top1Pair{val, offset + v});
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int owner_t4 = p >> 1, slot = p & 1;
        Top1Pair a = (t4 == owner_t4) ? best[slot] : empty;
        Top1Pair b = (t4 == owner_t4) ? runner[slot] : empty;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            Top1Pair x{__shfl_down_sync(~0u, a.logit, off), __shfl_down_sync(~0u, a.token_id, off)};
            Top1Pair y{__shfl_down_sync(~0u, b.logit, off), __shfl_down_sync(~0u, b.token_id, off)};
            const bool take = pair_better(x, a);
            const Top1Pair other = take ? a : x, next = take ? y : b;
            b = pair_better(other, next) ? other : next;
            a = take ? x : a;
        }
        if (lane == owner_t4) { pairs[p][warp][0] = a; pairs[p][warp][1] = b; }
    }
    __syncthreads();
    if (warp < active) {
        Top1Pair a = lane < 8 ? pairs[warp][lane][0] : empty;
        Top1Pair b = lane < 8 ? pairs[warp][lane][1] : empty;
        markov_merge<8>(a, b);
        if (!lane) {
            Top1Pair* dst = partials + 2 * ((size_t)warp * gridDim.x + blockIdx.x);
            dst[0] = a; dst[1] = b;
        }
    }
    __threadfence();
    __syncthreads();
    if (!tid) last = atomicAdd(done, 1) == int(gridDim.x) - 1;
    __syncthreads();
    if (!last) return;
    if (!tid) *done = 0;
    if (tid < active * 4 * tp) result[tid] = 0.f;
    __syncthreads();
    if (warp < active) {
        Top1Pair a = empty, b = empty;
        const Top1Pair* src = partials + 2 * (size_t)warp * gridDim.x;
        for (int j = lane; j < int(2 * gridDim.x); j += 32) {
            const int2 u = __ldcg((const int2*)(src + j));
            push_top2(a, b, Top1Pair{__int_as_float(u.x), u.y});
        }
        markov_merge<32>(a, b);
        if (!lane) {
            float* dst = result + 4 * (warp * tp + rank);
            dst[0] = a.token_id != empty.token_id ? a.logit : -1e30f;
            dst[1] = a.token_id != empty.token_id ? float(a.token_id) : -1.f;
            dst[2] = b.token_id != empty.token_id ? b.logit : -1e30f;
            dst[3] = b.token_id != empty.token_id ? float(b.token_id) : -1.f;
        }
    }
}

__device__ __forceinline__ void store_tree_probs(DraftOut* __restrict__ out, int row,
                                                 float logit, float gap) {
    const float l = fminf(13.8f, fmaxf(-13.8f, logit));
    const float g = fminf(10.0f, fmaxf(0.0f, gap));
    const float q0 = 1.0f / (1.0f + __expf(1.175f - 0.4846f * l - 0.5894f * g));
    const float r0 = 1.0f / (1.0f + __expf(0.3907f - 0.6926f * l + 0.1561f * g));
    const float q = fminf(0.9999f, fmaxf(0.0005f, q0));
    out->top1_prob[row] = q;
    out->top2_prob[row] = (1.0f - q) * fminf(0.999f, fmaxf(0.001f, r0));
}

__global__ void k_confidence(const __nv_bfloat16* __restrict__ x_unnorm,
                             const __nv_bfloat16* __restrict__ markov_embeds,
                             const __nv_bfloat16* __restrict__ proj,
                             const float* __restrict__ allgather_buf,
                             int32_t* __restrict__ tok_ids,
                             int tp_size,
                             DraftOut* __restrict__ out, int rows, int fork_depth,
                             const DraftArgs* __restrict__ args,
                             float* __restrict__ cf = nullptr, int block_size = 0,
                             int path_cap = 0) {
    const int row = blockIdx.x;
    const int d = int(threadIdx.x) + 1;
    const int stride = cf ? CF_PIGGY_STRIDE : MARKOV_GATHER_STRIDE;
    // The collective must finish before unpack. Consume its rank records
    // directly, without a second top-2 buffer or a host path table.
    if (cf) {
        const int tid = threadIdx.x;
        const int tail = block_size * MAX_TP_WORLD * 4;
        const float* record = allgather_buf + row*stride + min(row+1,path_cap)*4*tp_size;
        if (tid < MAX_TP_WORLD*4)
            cf[((tid/4)*block_size + row)*4 + tid%4] =
                row < rows && tid < tp_size*4 ? record[tid] : 0.f;
        if (!tid) cf[tail+row] = row < rows ? record[tp_size*4] : 0.f;
        if (!row && tid >= block_size && tid < CF_CONF_TAIL) cf[tail+tid] = 0.f;
        if (row >= rows) return;
    }
    const int active_paths = (args && args->pad >= 1 && args->pad <= MARKOV_PATHS)
                                 ? args->pad : (fork_depth + 1);
    const int active_fork = min(fork_depth, max(0, active_paths - 1));
    if (d <= FORK_DEPTH && row < rows) {
        int32_t token = -1;
        float gap = -1.f;
        if (d <= active_fork && row + d < rows) {
            const auto* result = allgather_buf + (row + d) * stride + d * 4 * tp_size;
            token = decode_global_top2(result, tp_size, nullptr, &gap);
        }
        out->next[d - 1][row] = token;
        out->gaps[d - 1][row] = gap;
    }
    // The old row-zero CTA read the last row's confidence before its
    // producer was guaranteed to run. Keep all final-row stores in that CTA.
    float v = 0.f;
    if (!cf) v = markov_confidence(x_unnorm + size_t(row)*HIDDEN_DIM,
                                   markov_embeds + size_t(row)*DSPARK_MARKOV_RANK, proj);
    if (!threadIdx.x) {
        if (cf) v = out->conf_logit[row];
        else out->conf_logit[row] = v;
        if (row == rows - 1) {
            int32_t tok2 = 0;
            float gap = 1e9f;
            const int32_t tok1 = decode_global_top2(allgather_buf + row*stride, tp_size, &tok2, &gap);
            tok_ids[rows] = tok1;
            out->toks[row] = tok1;
            out->top2_toks[row] = tok2;
            out->top2_gap[row] = gap;
        }
        out->conf[row] = 1.0f / (1.0f + expf(-v));
        store_tree_probs(out, row, v, out->top2_gap[row]);
    }
}

} // namespace

// ----------------------------------------------------------------------------
// Impl
// ----------------------------------------------------------------------------
struct DSparkTp3Drafter::Impl {
    int tp_rank = 0;
    int tp_size = 3;
    int block_size = DSPARK_BLOCK_SIZE;
    int last_rows = DSPARK_BLOCK_SIZE;
    int prov_rows = DSPARK_BLOCK_SIZE;
    int cf_rec_words = MAX_TP_WORLD * DSPARK_BLOCK_SIZE * 4;
    int vocab_shard = VOCAB_TP_SHARD;
    int max_seq_len = 0;
    int heads_start = 0;
    int heads_local = 0;
    int groups_start = 0;
    int groups_local = 0;
    int vocab_offset = 0;
    int valid_rows_shard = 0;
    int rope_rows = 0;

    DraftArgs* d_args = nullptr;
    DraftArgs* h_args_pinned = nullptr;
    DraftOut*  d_out = nullptr;
    DraftOut*  h_out_pinned = nullptr;
    uint32_t*  h_spin_flag = nullptr;
    uint32_t*  d_spin_flag = nullptr;
    uint32_t   spin_seq = 0;
    float* d_rope = nullptr; // [rope_rows, 64] cos[32], sin[32]

    // seed_rings scratch (up to 128 rows)
    __nv_bfloat16* d_seed_main_x = nullptr; // [128, 5120]
    __nv_bfloat16* d_seed_kv = nullptr;     // [128, 512]
    __nv_bfloat16* d_seed_taps = nullptr;   // [128, 15360] packed batch taps

    // graph scratch

    __nv_bfloat16* d_h_a = nullptr;           // [5, 4, 5120]
    __nv_bfloat16* d_h_b = nullptr;           // [5, 4, 5120]
    float* d_pre0 = nullptr;                  // [5, 4]
    float* d_pre1 = nullptr;
    float* d_pre2 = nullptr;
    float* d_post = nullptr;                  // [5, 4]
    float* d_comb = nullptr;                  // [5, 16]

    __nv_bfloat16* d_x_norm = nullptr;        // [5, 5120]
    __nv_bfloat16* d_qkv_a = nullptr;         // [5, 1792]
    __nv_bfloat16* d_qr = nullptr;            // [5, 1280]
    __nv_bfloat16* d_q = nullptr;             // [5, heads_local*512]
    __nv_bfloat16* d_kv = nullptr;            // [3 * 5, 512] per-MTP-layer draft KVs
    __nv_bfloat16* d_saved_ring = nullptr;    // [3 * 5, 512] backup for 2-block chaining
    __nv_bfloat16* d_attn_out = nullptr;      // [5, heads_local*512]
    __nv_bfloat16* d_o_lora = nullptr;        // [5, groups_local*1024]
    __nv_bfloat16* d_attn_partial = nullptr;  // [5, 5120]
    __nv_bfloat16* d_attn_allred = nullptr;   // [5, 5120]
    float* d_ffn_partial = nullptr;           // [5, 5120]
    __nv_bfloat16* d_ffn_allred = nullptr;    // [5, 5120]

    __nv_bfloat16* d_x_unnorm = nullptr;      // [5, 5120]
    __nv_bfloat16* d_x_final_norm = nullptr;  // [5, 5120]
    float* d_gumbel = nullptr;
    float* d_base_logits = nullptr;           // [5, VOCAB_TP_SHARD]
    float* d_biased_logits = nullptr;         // [DSPARK_ROWS, vocab_shard] primary Markov-biased logits (W15-B)
    __nv_bfloat16* d_markov_embeds = nullptr; // [7, 256]
    int32_t* d_tok_ids = nullptr;             // [8]
    Top1Pair* d_gemv_partials = nullptr;      // [MARKOV_PATHS, MARKOV_PARTIALS, 2]
    float* d_allgather_top2 = nullptr;        // [DSPARK_ROWS, MARKOV_GATHER_STRIDE]
    float* d_batch_agg = nullptr;             // [rows][DSPARK_BATCH_SLOTS][4*tp]
    int32_t* d_batch_toks = nullptr;          // [DSPARK_ROWS] batch draft tokens
    float*   d_batch_gaps = nullptr;          // [DSPARK_ROWS] wave46 per-slot logit gaps
    int32_t* d_batch_top2 = nullptr;          // [DSPARK_ROWS] wave50 per-slot runner-up tokens
    float*   d_cf_piggy = nullptr;            // [DSPARK_MAX_BLOCK, CF_PIGGY_STRIDE]
    // Wave 50 Lever 3A: isolated overlapped ring-seeding workspace.
    Fp8GemmWorkspace seed_fp8_ws;
    bool seed_fp8_ws_ready = false;
    __nv_bfloat16* d_seed_scratch = nullptr;  // [NUM_MTP_LAYERS, WINDOW_SIZE, HEAD_DIM]
    SeedScatterItem* d_seed_items = nullptr;  // [WINDOW_SIZE * 2]
    SeedScatterItem* h_seed_items = nullptr;  // pinned host mirror
    cudaStream_t seed_stream = nullptr;
    const ResidentModelWeights* seed_model = nullptr;
    int*   d_blk_done = nullptr;              // [max(MARKOV_PATHS,8)] CTA counters
    int fork_depth = 0;
    Top1Pair* d_local_top1 = nullptr;         // [DSPARK_ROWS]
    Top1Pair* d_global_top1 = nullptr;        // [DSPARK_ROWS]

    // Drafter-only L2-resident row-scaled FP8 Markov head (11.03 MB < 24 MB GB10 L2!)
    uint8_t* d_markov_packed = nullptr;       // W54 lane-major, solo TC path only
    uint8_t* d_markov_head_fp8 = nullptr;     // [VOCAB_TP_SHARD, 256]
    float*   d_markov_head_scale = nullptr;   // [VOCAB_TP_SHARD]
    float4*  d_markov_sm_part = nullptr;      // [MARKOV_GEMV_BLOCKS] online clean softmax partials (W53-A/W63)
    LowRankHead low_rank;
    bool apply_low_rank=false;
    bool share_routes=false;
    dsv41_v2::Ring* v2_ring = nullptr;
    dsv41_v2::Ring* cap_v2_ring = nullptr;
    const __nv_bfloat16* quantized_markov_src = nullptr;

    // Wave 14-B: full-vocab MXFP4 head4 (layout 1 FP16-scale tiled) + CF scan.
    v2_dec_fp4::Mxfp4DecMat lm_head4{};
    v2_dec_fp4::Mxfp4DecMat main_proj_fp4{};
    const void* main_proj_fp4_src = nullptr;
    __half* d_head4_scratch = nullptr;      // [DSPARK_ROWS, HIDDEN_DIM] legacy fallback
    const void* head4_src = nullptr;
    bool head4_ready = false;
    float* d_cf_records = nullptr;          // [tp_size, DSPARK_ROWS, 4]
    float* h_cf_records = nullptr;          // pinned host mirror
    int last_cf_nd = 0;
    int last_cf_tp = 0;

    // Wave 16-B: selective bitmask DSV41_DRAFT_FP4 (>1) layout-1 MXFP4 mats.
    // One DecFp4DenseLayer per MTP layer so the same v2_dec_fp4 fused BF16
    // GEMV used by target decode serves MTP wq_b / wo_a / wo_b / shared_*.
    v2_dec_fp4::DecFp4DenseLayer mtp_fp4[NUM_MTP_LAYERS];
    __half* d_draft_fp4_scratch = nullptr;
    W55Fragment* packed_q[NUM_MTP_LAYERS] = {};
    void free_w55_dense() {
        for (int i=0; i<NUM_MTP_LAYERS; ++i) {
            free_ptr(packed_q[i]);
        }
    }
    int draft_fp4_mask_cfg = 0;
    const void* draft_fp4_src = nullptr;
    bool draft_fp4_ready = false;

    // Secondary stream for SplitLaggedMHC overlap behind RoCE allreduce
    cudaStream_t mhc_stream = nullptr;
    cudaEvent_t  ev_mhc_fork = nullptr;
    cudaEvent_t  ev_mhc_join = nullptr;

    // Wave 20-B: side stream for MTP shared-expert overlap behind routed MoE.
    cudaStream_t shared_stream = nullptr;
    cudaEvent_t  ev_sh_fork = nullptr;
    cudaEvent_t  ev_sh_done = nullptr;

    // captured graph (Wave 12-B: separate 5-row and 7-row graph execs)
    // Wave 30: per-active-bank graph cache so B=1..8 streams keep distinct
    // MTP window rings without recapturing on every draft call.
    static constexpr int kSlotGraphCache = 8;
    const ResidentModelWeights* cap_model = nullptr;
    NsaMhcState* cap_nsa = nullptr;
    Fp8GemmWorkspace* cap_fp8 = nullptr;
    Mxfp4MoeWorkspace* cap_moe = nullptr;
    Tp3RdmaComm* cap_comm = nullptr;
    static constexpr int kRowGraphCache = 4;
    __nv_bfloat16* slot_cap_ring[kSlotGraphCache][NUM_MTP_LAYERS] = {};
    cudaGraphExec_t slot_graph_exec[kSlotGraphCache][kRowGraphCache] = {};
    int slot_graph_rows[kSlotGraphCache][kRowGraphCache] = {};
    bool slot_graph_noise[kSlotGraphCache] = {};

    cudaGraphExec_t find_slot_graph(int slot, int rows) const {
        if (slot < 0 || slot >= kSlotGraphCache || rows <= 0) return nullptr;
        for (int k = 0; k < kRowGraphCache; ++k) {
            if (slot_graph_rows[slot][k] == rows && slot_graph_exec[slot][k])
                return slot_graph_exec[slot][k];
        }
        return nullptr;
    }
    void store_slot_graph(int slot, int rows, cudaGraphExec_t exec) {
        if (slot < 0 || slot >= kSlotGraphCache) return;
        for (int k = 0; k < kRowGraphCache; ++k) {
            if (slot_graph_rows[slot][k] == rows) {
                if (slot_graph_exec[slot][k]) cudaGraphExecDestroy(slot_graph_exec[slot][k]);
                slot_graph_exec[slot][k] = exec;
                return;
            }
        }
        for (int k = 0; k < kRowGraphCache; ++k) {
            if (slot_graph_rows[slot][k] == 0) {
                slot_graph_rows[slot][k] = rows;
                slot_graph_exec[slot][k] = exec;
                return;
            }
        }
        if (slot_graph_exec[slot][0]) cudaGraphExecDestroy(slot_graph_exec[slot][0]);
        slot_graph_rows[slot][0] = rows;
        slot_graph_exec[slot][0] = exec;
    }
    // Wave 36: persistent per-(n_slots, rows, bank_tuple) CUDA graphs for
    // draft_block_batch (replaces eager hundreds-of-launches path).
    struct BatchGraphEntry {
        int n_slots = 0;
        int rows = 0;
        bool noisy = false;
        bool dyn_rings = false;
        int32_t banks[DSPARK_BATCH_SLOTS] = {};
        const __nv_bfloat16* rings[DSPARK_BATCH_SLOTS][NUM_MTP_LAYERS] = {};
        cudaGraphExec_t exec = nullptr;
        int last_use = 0;
    };
    std::vector<BatchGraphEntry> batch_graphs;
    int batch_graph_clock = 0;
    const ResidentModelWeights* bcap_model = nullptr;
    NsaMhcState* bcap_nsa = nullptr;
    Fp8GemmWorkspace* bcap_fp8 = nullptr;
    Mxfp4MoeWorkspace* bcap_moe = nullptr;
    Tp3RdmaComm* bcap_comm = nullptr;
    dsv41_v2::Ring* bcap_ring = nullptr;
    void destroy_batch_graphs() {
        for (auto& e : batch_graphs)
            if (e.exec) { cudaGraphExecDestroy(e.exec); e.exec = nullptr; }
        batch_graphs.clear();
        bcap_model = nullptr; bcap_nsa = nullptr; bcap_fp8 = nullptr;
        bcap_moe = nullptr; bcap_comm = nullptr; bcap_ring = nullptr;
    }
    bool any_graph_ready() const {
        for (int i = 0; i < kSlotGraphCache; ++i)
            for (int k = 0; k < kRowGraphCache; ++k)
                if (slot_graph_rows[i][k] > 0 && slot_graph_exec[i][k]) return true;
        return false;
    }
    int last_accepted = 0; // Wave 12-B DSV41_DRAFT_DYN feedback

    template <typename T>
    cudaError_t alloc(T** p, size_t count, const char* name) {
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(p), count * sizeof(T));
        if (e != cudaSuccess) {
            fprintf(stderr, "[dsv41-dspark] cudaMalloc %s (%zu elems) failed: %s\n",
                    name, count, cudaGetErrorString(e));
            *p = nullptr;
        }
        return e;
    }

    template <typename T>
    void free_ptr(T*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    }

    void destroy_graph() {
        for (int i = 0; i < kSlotGraphCache; ++i) {
            for (int k = 0; k < kRowGraphCache; ++k) {
                if (slot_graph_exec[i][k]) {
                    cudaGraphExecDestroy(slot_graph_exec[i][k]);
                    slot_graph_exec[i][k] = nullptr;
                }
                slot_graph_rows[i][k] = 0;
            }
            slot_graph_noise[i] = false;
            for (int j = 0; j < NUM_MTP_LAYERS; ++j) slot_cap_ring[i][j] = nullptr;
        }
    }

    void destroy_slot_graph(int slot) {
        if (slot < 0 || slot >= kSlotGraphCache) return;
        for (int k = 0; k < kRowGraphCache; ++k) {
            if (slot_graph_exec[slot][k]) {
                cudaGraphExecDestroy(slot_graph_exec[slot][k]);
                slot_graph_exec[slot][k] = nullptr;
            }
            slot_graph_rows[slot][k] = 0;
        }
        slot_graph_noise[slot] = false;
        for (int j = 0; j < NUM_MTP_LAYERS; ++j) slot_cap_ring[slot][j] = nullptr;
    }

    void free_all();

    cudaError_t ensure_markov_fp8(const ResidentModelWeights& model, cudaStream_t s);
    cudaError_t ensure_head4(const Fp8Block32Mat& lm_head_tp, cudaStream_t s);
    cudaError_t ensure_draft_fp4(const ResidentModelWeights& model, cudaStream_t s);

    cudaError_t run_mtp_attention_local(int mtp_idx, const LayerWeights& lw,
                                        NsaMhcState& nsa_state,
                                        Fp8GemmWorkspace& fp8_ws,
                                        int rows, cudaStream_t s);

    cudaError_t run_mtp_attention_local_batch(int mtp_idx, const LayerWeights& lw,
                                              Fp8GemmWorkspace& fp8_ws,
                                              int n_slots, int rows,
                                              const __nv_bfloat16* const* slot_rings,
                                              cudaStream_t s);

    cudaError_t launch_body(const ResidentModelWeights& model,
                            NsaMhcState& nsa_state,
                            Fp8GemmWorkspace& fp8_ws,
                            Mxfp4MoeWorkspace& moe_ws,
                            Tp3RdmaComm& comm,
                            int rows, cudaStream_t s, bool noise_on);

    cudaError_t launch_body_batch(const ResidentModelWeights& model,
                                  NsaMhcState& nsa_state,
                                  Fp8GemmWorkspace& fp8_ws,
                                  Mxfp4MoeWorkspace& moe_ws,
                                  Tp3RdmaComm& comm,
                                  int n_slots, int rows,
                                  const __nv_bfloat16* const* slot_rings,
                                  cudaStream_t s,
                                  bool noise_on = false);

    cudaError_t build_graph(const ResidentModelWeights& model,
                            NsaMhcState& nsa_state,
                            Fp8GemmWorkspace& fp8_ws,
                            Mxfp4MoeWorkspace& moe_ws,
                            Tp3RdmaComm& comm,
                            int rows, cudaStream_t s, bool noise_on, int graph_slot = 0);
};

void DSparkTp3Drafter::Impl::free_all() {
    destroy_graph();
    destroy_batch_graphs();
    free_ptr(d_args);
    free_ptr(d_out);
    free_ptr(d_rope);
    free_ptr(d_seed_main_x);
    free_ptr(d_seed_kv);
    free_ptr(d_seed_taps);
    free_ptr(d_h_a);
    free_ptr(d_h_b);
    free_ptr(d_pre0);
    free_ptr(d_pre1);
    free_ptr(d_pre2);
    free_ptr(d_post);
    free_ptr(d_comb);
    free_ptr(d_x_norm);
    free_ptr(d_qkv_a);
    free_ptr(d_qr);
    free_ptr(d_q);
    free_ptr(d_kv);
    free_ptr(d_saved_ring);
    free_ptr(d_attn_out);
    free_ptr(d_o_lora);
    free_ptr(d_attn_partial);
    free_ptr(d_attn_allred);
    free_ptr(d_ffn_partial);
    free_ptr(d_ffn_allred);
    free_ptr(d_x_unnorm);
    free_ptr(d_x_final_norm);
    low_rank.shutdown();apply_low_rank=false;
    v2_dec_fp4::free_mxfp4_dec_mat(lm_head4);
    v2_dec_fp4::free_mxfp4_dec_mat(main_proj_fp4);
    main_proj_fp4_src = nullptr;
    free_ptr(d_head4_scratch);
    free_ptr(d_cf_records);
    if (h_cf_records) { cudaFreeHost(h_cf_records); h_cf_records = nullptr; }
    head4_src = nullptr;
    head4_ready = false;
    for (int i = 0; i < NUM_MTP_LAYERS; ++i) {
        v2_dec_fp4::free_dec_fp4_layer(mtp_fp4[i]);
    }
    free_w55_dense();
    free_ptr(d_draft_fp4_scratch);
    draft_fp4_mask_cfg = 0;
    draft_fp4_src = nullptr;
    draft_fp4_ready = false;
    last_cf_nd = 0;
    last_cf_tp = 0;
    free_ptr(d_gumbel);
    free_ptr(d_base_logits);
    free_ptr(d_biased_logits);
    free_ptr(d_markov_embeds);
    free_ptr(d_tok_ids);
    free_ptr(d_gemv_partials);
    free_ptr(d_allgather_top2);
    free_ptr(d_batch_agg);
    free_ptr(d_batch_toks);
    free_ptr(d_batch_gaps);
    free_ptr(d_batch_top2);
    free_ptr(d_cf_piggy);
    free_ptr(d_seed_scratch);
    free_ptr(d_seed_items);
    if (h_seed_items) { cudaFreeHost(h_seed_items); h_seed_items = nullptr; }
    if (seed_fp8_ws_ready) { seed_fp8_ws.shutdown(); seed_fp8_ws_ready = false; }
    if (seed_stream) { cudaStreamSynchronize(seed_stream); cudaStreamDestroy(seed_stream); seed_stream = nullptr; }
    free_ptr(d_blk_done);
    free_ptr(d_local_top1);
    free_ptr(d_global_top1);
    free_ptr(d_markov_packed);
    free_ptr(d_markov_head_fp8);
    free_ptr(d_markov_head_scale);
    free_ptr(d_markov_sm_part);
    quantized_markov_src = nullptr;
    if (ev_mhc_fork) { cudaEventDestroy(ev_mhc_fork); ev_mhc_fork = nullptr; }
    if (ev_mhc_join) { cudaEventDestroy(ev_mhc_join); ev_mhc_join = nullptr; }
    if (mhc_stream)  { cudaStreamDestroy(mhc_stream); mhc_stream = nullptr; }
    if (shared_stream) { cudaStreamSynchronize(shared_stream); cudaStreamDestroy(shared_stream); shared_stream = nullptr; }
    if (ev_sh_fork) { cudaEventDestroy(ev_sh_fork); ev_sh_fork = nullptr; }
    if (ev_sh_done) { cudaEventDestroy(ev_sh_done); ev_sh_done = nullptr; }
    if (h_args_pinned) { cudaFreeHost(h_args_pinned); h_args_pinned = nullptr; }
    if (h_out_pinned)  { cudaFreeHost(h_out_pinned);  h_out_pinned = nullptr;  }
    if (h_spin_flag)   { cudaFreeHost(h_spin_flag);   h_spin_flag = nullptr; d_spin_flag = nullptr; }
    spin_seq = 0;
}

cudaError_t DSparkTp3Drafter::Impl::ensure_markov_fp8(
    const ResidentModelWeights& model, cudaStream_t s) {
    if (!model.dspark.markov_head_tp) return cudaErrorInvalidValue;
    const bool head4 = draft_head4_enabled();
    if (model.dspark.markov_head_mx.weight && !head4) {
        quantized_markov_src = model.dspark.markov_head_tp;
        return cudaSuccess;
    }
    if (quantized_markov_src == model.dspark.markov_head_tp) return cudaSuccess;
    if (valid_rows_shard > 0) {
        k_quantize_markov_head_fp8<<<valid_rows_shard, 32, 0, s>>>(
            model.dspark.markov_head_tp, d_markov_head_fp8, d_markov_head_scale,
            valid_rows_shard);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        if (d_markov_packed) {
            k_markov_pack_w54<<<(valid_rows_shard+15)/16,256,0,s>>>(
                d_markov_head_fp8, reinterpret_cast<uint4*>(d_markov_packed), valid_rows_shard);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
    }
    quantized_markov_src = model.dspark.markov_head_tp;
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::Impl::ensure_head4(
    const Fp8Block32Mat& lm_head_tp, cudaStream_t s) {
    if (!draft_head4_enabled()) return cudaSuccess;
    if (!lm_head_tp.weight || !lm_head_tp.scale) return cudaErrorInvalidValue;
    if (head4_ready && head4_src == lm_head_tp.weight) return cudaSuccess;
    if (lm_head4.weight) v2_dec_fp4::free_mxfp4_dec_mat(lm_head4);
    cudaError_t e = v2_dec_fp4::ensure_dec_fp4_attrs();
    if (e != cudaSuccess) return e;
    // FP16-scale tiled layout 1 consumed by the fused BF16 tensor-core GEMV.
    e = v2_dec_fp4::convert_fp8_to_mxfp4_dec(lm_head_tp, lm_head4, s, 1, "dspark.head4");
    if (e != cudaSuccess) {
        fprintf(stderr, "[dsv41-dspark] lm_head head4 convert failed: %s\n", cudaGetErrorString(e));
        return e;
    }
    if (!d_head4_scratch) {
        e = alloc(&d_head4_scratch, (size_t)DSPARK_ROWS * HIDDEN_DIM, "d_head4_scratch");
        if (e != cudaSuccess) return e;
    }
    head4_src = lm_head_tp.weight;
    head4_ready = true;
    fprintf(stderr, "[dsv41-dspark] rank=%d head4 MXFP4 ready [%d x %d] layout=1\n",
            tp_rank, lm_head4.rows, lm_head4.cols);
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::Impl::ensure_draft_fp4(
    const ResidentModelWeights& model, cudaStream_t s) {
    int mask = draft_fp4_mask();
    if (mask == 0) return cudaSuccess;
    // Wave 70: upgrade 79 -> 95 (+wqkv_a MXFP4) in BATCH_ONLY mode while B=1 stays untouched.
    if (draft_fp4_batch_only() && w70_batch_draft_fp4_95_enabled() &&
        (mask & DRAFT_FP4_BIT_SHARED) && !(mask & DRAFT_FP4_BIT_WQKV_A)) {
        mask |= DRAFT_FP4_BIT_WQKV_A;
    }
    if (mask & DRAFT_FP4_BIT_MARKOV) {
        fprintf(stderr, "[dsv41-dspark] DSV41_DRAFT_FP4 bit5 (markov_head) ignored in "
                        "layout-1 mode: markov_head stays pure FP8\n");
        mask &= ~DRAFT_FP4_BIT_MARKOV;
    }
    const void* src_sig = model.layers[NUM_LAYERS].attn.wq_b.weight;
    if (draft_fp4_ready && draft_fp4_mask_cfg == mask && draft_fp4_src == src_sig) return cudaSuccess;

    // Free any previous conversion before recapturing the graph/model.
    free_w55_dense();
    for (int i = 0; i < NUM_MTP_LAYERS; ++i)
        v2_dec_fp4::free_dec_fp4_layer(mtp_fp4[i]);
    for (int i = 0; i < NUM_MTP_LAYERS; ++i)
        const_cast<LayerMoeWeights&>(model.layers[NUM_LAYERS + i].moe).dec_fp4 = nullptr;
    draft_fp4_ready = false;
    draft_fp4_mask_cfg = 0;
    draft_fp4_src = nullptr;

    cudaError_t e = v2_dec_fp4::ensure_dec_fp4_attrs();
    if (e != cudaSuccess) return e;
    // Fused BF16 path needs no scratch; allocate for explicit-cfg/low-cfg fallback.
    if (!d_draft_fp4_scratch) {
        const int max_ktot = std::max(HIDDEN_DIM, groups_local * 4096);
        e = alloc(&d_draft_fp4_scratch, (size_t)DSPARK_ROWS * max_ktot, "d_draft_fp4_scratch");
        if (e != cudaSuccess) return e;
    }
    auto convert = [&](const Fp8Block32Mat& src, v2_dec_fp4::Mxfp4DecMat& dst,
                       const char* name, int mtp_idx, size_t& elems) -> cudaError_t {
        if (!src.weight || !src.scale) {
            fprintf(stderr, "[dsv41-dspark] MTP%d %s missing FP8 source\n", mtp_idx, name);
            return cudaErrorInvalidValue;
        }
        if ((src.rows & 31) || (src.cols & 63) || (src.rows & 15)) {
            fprintf(stderr, "[dsv41-dspark] MTP%d %s [%d x %d] not layout-1 aligned\n",
                    mtp_idx, name, src.rows, src.cols);
            return cudaErrorInvalidValue;
        }
        char pc_name[96];
        std::snprintf(pc_name, sizeof(pc_name), "dspark.mtp%d.%s", mtp_idx, name);
        cudaError_t ce = v2_dec_fp4::convert_fp8_to_mxfp4_dec(src, dst, s, 1, pc_name);
        if (ce != cudaSuccess) {
            fprintf(stderr, "[dsv41-dspark] MTP%d %s convert failed: %s\n",
                    mtp_idx, name, cudaGetErrorString(ce));
            return ce;
        }
        elems += (size_t)src.rows * src.cols;
        return cudaSuccess;
    };

    size_t elems = 0;
    int mats = 0;
    for (int i = 0; i < NUM_MTP_LAYERS; ++i) {
        const LayerWeights& lw = model.layers[NUM_LAYERS + i];
        v2_dec_fp4::DecFp4DenseLayer& d = mtp_fp4[i];
        if (mask & DRAFT_FP4_BIT_SHARED) {
            e = convert(lw.moe.shared_w13, d.shared_w13, "shared_w13", i, elems);
            if (e != cudaSuccess) return e;
            e = convert(lw.moe.shared_w2, d.shared_w2, "shared_w2", i, elems);
            if (e != cudaSuccess) return e;
            mats += 2;
        }
        if (mask & DRAFT_FP4_BIT_WO_B) {
            e = convert(lw.attn.wo_b, d.wo_b, "wo_b", i, elems);
            if (e != cudaSuccess) return e;
            ++mats;
        }
        if (mask & DRAFT_FP4_BIT_WO_A) {
            e = convert(lw.attn.wo_a, d.wo_a, "wo_a", i, elems);
            if (e != cudaSuccess) return e;
            ++mats;
        }
        if (mask & DRAFT_FP4_BIT_WQ_B) {
            e = convert(lw.attn.wq_b, d.wq_b, "wq_b", i, elems);
            if (e != cudaSuccess) return e;
            ++mats;
        }
        if (mask & DRAFT_FP4_BIT_WQKV_A) {
            e = convert(lw.attn.wqkv_a, d.wqkv_a, "wqkv_a", i, elems);
            if (e != cudaSuccess) return e;
            ++mats;
        }
        // The production GB10 Q-B path uses four split-K warps. Preserve
        // the original layout for batches, alternate configs and other widths.
        if (draft_b1_w55() && tp_size == 4 && d.wq_b.weight &&
            d.wq_b.rows == 8192 && d.wq_b.cols == 1280 && d.wq_b.layout == 1 &&
            !std::getenv("DSV41_DEC_FP4_CFG") && !std::getenv("DSV41_DEC_FP4_XMODE") &&
            !std::getenv("DSV41_DEC_FP4_FUSE_BF16") &&
            v2_dec_fp4::dec_fp4_default_cfg(8192,1280,5,1) == 11) {
            constexpr int chunks = 1280 / 64, tiles = (8192 / 32) * chunks;
            e = alloc(&packed_q[i], tiles * 36, "W55 MTP packed Q");
            if (e != cudaSuccess) return e;
            k_w55_pack<<<tiles/8,256,0,s>>>(d.wq_b.weight,
                reinterpret_cast<const unsigned*>(d.wq_b.scale), packed_q[i], chunks);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        d.active = (d.shared_w13.weight && d.shared_w2.weight);
        // forward_tp3 uses moe.dec_fp4 only for the shared expert.
        const_cast<LayerMoeWeights&>(model.layers[NUM_LAYERS + i].moe).dec_fp4 =
            d.active ? &d : nullptr;
    }
    draft_fp4_mask_cfg = mask;
    draft_fp4_src = src_sig;
    draft_fp4_ready = true;
    const double fp8_mb = double(elems) * (1.0 + 1.0 / 1024.0) / 1e6;
    const double mx_mb = double(elems) * (0.5 + 2.0 / 32.0) / 1e6;
    fprintf(stderr, "[dsv41-dspark] rank=%d DSV41_DRAFT_FP4=%d layout=1 MXFP4 ready: "
                    "%d mats x %d MTP layers, %.1f MB FP8 -> %.1f MB MXFP4 (saved %.1f MB; "
                    "bit4 wqkv_a=%s, markov=FP8, lm_head=%s)\n",
            tp_rank, draft_fp4_env(), mats / NUM_MTP_LAYERS, NUM_MTP_LAYERS, fp8_mb, mx_mb,
            fp8_mb - mx_mb, (mask & DRAFT_FP4_BIT_WQKV_A) ? "ON" : "OFF",
            draft_head4_enabled() ? "head4" : "FP8/SVD");
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::Impl::run_mtp_attention_local(
    int mtp_idx, const LayerWeights& lw,
    NsaMhcState& nsa_state, Fp8GemmWorkspace& fp8_ws, int rows, cudaStream_t s) {
    cudaError_t e;
    const int M = rows;
    const int q_cols = heads_local * HEAD_DIM;
    __nv_bfloat16* layer_kv = d_kv + (size_t)mtp_idx * M * HEAD_DIM;
    // Wave 16-B: selective layout-1 MXFP4 mats (empty unless mask bit set).
    const v2_dec_fp4::DecFp4DenseLayer& f4 = mtp_fp4[mtp_idx];
    const bool allow_b1_fp4 = !draft_fp4_batch_only();
    auto f4_ok = [allow_b1_fp4](const v2_dec_fp4::Mxfp4DecMat& m) {
        return allow_b1_fp4 && m.weight != nullptr && m.scale != nullptr && m.layout == 1;
    };

    const int32_t* dyn_pos = &d_args->anchor_pos;
    if (lw.attn.wqkv_a.weight) {
        if (f4_ok(f4.wqkv_a))
            e = v2_dec_fp4::dec_fp4_gemm_bf16_out(f4.wqkv_a, d_x_norm, d_qkv_a, M, 1,
                                                  d_draft_fp4_scratch, s);
        else if (lw.attn.wqkv_a_mx.weight)
            e = mxfp4_draft::gemm_bf16_out(d_x_norm, lw.attn.wqkv_a_mx, d_qkv_a, M, s);
        else
            e = fp8_ws.gemm_bf16_out(d_x_norm, lw.attn.wqkv_a, d_qkv_a, M, s);
        if (e != cudaSuccess) return e;
        k_split_norm_qkv_dspark<<<dim3(M, 2), 256, 0, s>>>(
            d_qkv_a, lw.attn.q_norm, lw.attn.kv_norm, d_rope, dyn_pos,
            d_qr, layer_kv, M, RMS_NORM_EPS);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    } else {
        e = fp8_ws.gemm_bf16_out(d_x_norm, lw.attn.wq_a, d_qr, M, s);
        if (e != cudaSuccess) return e;
        e = fp8_ws.gemm_bf16_out_reuse(lw.attn.wkv, layer_kv, M, s);
        if (e != cudaSuccess) return e;
        k_rmsnorm_rows_bf16<<<M, 256, 0, s>>>(d_qr, lw.attn.q_norm, d_qr, M,
                                              Q_LORA_RANK, RMS_NORM_EPS);
        k_rmsnorm_rows_bf16<<<M, 256, 0, s>>>(layer_kv, lw.attn.kv_norm, layer_kv, M,
                                              HEAD_DIM, RMS_NORM_EPS);
        k_rope_last64_bf16<<<(M * 32 + 255) / 256, 256, 0, s>>>(layer_kv, d_rope, M, 1, HEAD_DIM,
                                                                 0, dyn_pos, 1, 0);
        e = Fp8GemmWorkspace::quantize_inplace_fp8_grid(layer_kv, M, HEAD_DIM, s);
        if (e != cudaSuccess) return e;
    }
    // q = wq_b(qr) -> [M, heads_local, 512]
    if (allow_b1_fp4 && packed_q[mtp_idx] && (M == 5 || M == 7)) {
        auto* tmp = reinterpret_cast<W55Fragment*>(d_draft_fp4_scratch);
        k_w55_x<<<5,128,0,s>>>(d_qr, tmp, M, 1280);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        k_w55_mma<__nv_bfloat16,4,20><<<256,128,0,s>>>(tmp, packed_q[mtp_idx], d_q, M, 8192);
        e = cudaGetLastError();
    } else if (f4_ok(f4.wq_b))
        e = v2_dec_fp4::dec_fp4_gemm_bf16_out(f4.wq_b, d_qr, d_q, M, 1,
                                              d_draft_fp4_scratch, s);
    else if (lw.attn.wq_b_mx.weight)
        e = mxfp4_draft::gemm_bf16_out(d_qr, lw.attn.wq_b_mx, d_q, M, s);
    else
        e = fp8_ws.gemm_bf16_out(d_qr, lw.attn.wq_b, d_q, M, s);
    if (e != cudaSuccess) return e;

    __nv_bfloat16* ring = nsa_state.mtp_window_ring(mtp_idx);
    if (!ring) return cudaErrorInvalidValue;

    // Wave 18: forward Q RoPE and (for BF16-input wo_a) inverse output RoPE are
    // fused into k_dspark_sparse_attn, removing 6 drafter graph launches.
    const bool wo_a_f4 = f4_ok(f4.wo_a);
    const bool wo_a_bf16 = wo_a_f4 || (lw.attn.wo_a_mx.weight != nullptr);
    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));
    // W47: the W41 seven-row training mask is bidirectional.
    // fork_depth keys the graph and excludes the batch fallback (depth 0).
    static const bool full7 = [] {
        const char* v = std::getenv("DSV41_B1_FULL7");
        return v && std::atoi(v) != 0;
    }();
    const bool solo7 = full7 && tp_size == 4 && fork_depth > 0 && block_size == 7 && M == 7;
    k_dspark_sparse_attn<<<M * heads_local, 256, 0, s>>>(
        d_q, ring, layer_kv, lw.attn.attn_sink, d_attn_out, dyn_pos, d_rope,
        heads_local, scale, M, wo_a_bf16 ? 1 : 0,
        (block_size > DSPARK_BLOCK_SIZE || solo7) ? 1 : 0);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // Fused inverse RoPE on o[..., -64:] + wo_a projection.
    if (wo_a_bf16) {
        // MXFP4 drafter: inverse RoPE already applied in the attention epilogue.
        if (wo_a_f4)
            e = v2_dec_fp4::dec_fp4_gemm_bf16_out(f4.wo_a, d_attn_out, d_o_lora, M,
                                                  groups_local, d_draft_fp4_scratch, s);
        else
            e = mxfp4_draft::grouped_woa_bf16_out(
                d_attn_out, lw.attn.wo_a_mx, d_o_lora, M, groups_local, s);
        if (e != cudaSuccess) return e;
    } else {
        const long long total_blk = (long long)M * heads_local * (HEAD_DIM / 32);
        k_inv_rope_to_fp8_dspark<<<(int)((total_blk + 7) / 8), 256, 0, s>>>(
            d_attn_out, fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(), d_rope, dyn_pos, M, heads_local);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    (void)q_cols;

    // grouped wo_a -> [M, groups_local * 1024]
    if (!wo_a_f4 && !lw.attn.wo_a_mx.weight) {
        e = fp8_ws.grouped_woa_prequant_bf16(lw.attn.wo_a, d_o_lora, M, groups_local, s);
        if (e != cudaSuccess) return e;
    }
    // wo_b -> local partial [M, 5120]
    if (f4_ok(f4.wo_b))
        e = v2_dec_fp4::dec_fp4_gemm_bf16_out(f4.wo_b, d_o_lora, d_attn_partial, M, 1,
                                              d_draft_fp4_scratch, s);
    else if (lw.attn.wo_b_mx.weight)
        e = mxfp4_draft::gemm_bf16_out(d_o_lora, lw.attn.wo_b_mx, d_attn_partial, M, s);
    else
        e = fp8_ws.gemm_bf16_out(d_o_lora, lw.attn.wo_b, d_attn_partial, M, s);
    if (e != cudaSuccess) return e;
    return cudaGetLastError();
}

// ============================================================================
// Wave 35 (BUG 5.3): batched MTP draft (all slots share dense + MoE + head4
// + Markov passes; only the tiny per-slot sparse attention loops per slot).
// ============================================================================
cudaError_t DSparkTp3Drafter::Impl::run_mtp_attention_local_batch(
        int mtp_idx, const LayerWeights& lw, Fp8GemmWorkspace& fp8_ws,
        int n_slots, int rows, const __nv_bfloat16* const* slot_rings, cudaStream_t s) {
    const int T = n_slots * rows;
    const int heads = heads_local;
    const int groups = groups_local;
    __nv_bfloat16* layer_kv = d_kv + (size_t)mtp_idx * T * HEAD_DIM;
    const v2_dec_fp4::DecFp4DenseLayer& f4 = mtp_fp4[mtp_idx];
    auto f4_ok = [](const v2_dec_fp4::Mxfp4DecMat& m) {
        return m.weight != nullptr && m.scale != nullptr && m.layout == 1;
    };
    auto chunk_f4_bf16 = [&](const v2_dec_fp4::Mxfp4DecMat& w, const __nv_bfloat16* x,
                             __nv_bfloat16* y, int g) -> cudaError_t {
        static const bool wide_fp4 = []() {
            const char* ev = std::getenv("DSV41_W50_DEC_FP4_WIDE");
            return !(ev && *ev && std::atoi(ev) == 0);
        }();
        const int Ktot = w.cols * g;
        const int step = wide_fp4 ? 48 : 16;
        for (int r0 = 0; r0 < T; r0 += step) {
            const int rc = std::min(step, T - r0);
            cudaError_t e = v2_dec_fp4::dec_fp4_gemm_bf16_out(
                w, x + (size_t)r0 * Ktot, y + (size_t)r0 * w.rows, rc, g,
                reinterpret_cast<__half*>(d_draft_fp4_scratch), s);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    };
    auto chunk_mx_bf16 = [&](const Mxfp4Block32Mat& w, const __nv_bfloat16* x,
                             __nv_bfloat16* y, int g) -> cudaError_t {
        if (g == 1) {
            for (int r0 = 0; r0 < T; r0 += 16) {
                const int rc = std::min(16, T - r0);
                cudaError_t e = mxfp4_draft::gemm_bf16_out(
                    x + (size_t)r0 * w.cols, w, y + (size_t)r0 * w.rows, rc, s);
                if (e != cudaSuccess) return e;
            }
            return cudaSuccess;
        }
        for (int r0 = 0; r0 < T; r0 += 16) {
            const int rc = std::min(16, T - r0);
            cudaError_t e = mxfp4_draft::grouped_woa_bf16_out(
                x + (size_t)r0 * w.cols * g, w, y + (size_t)r0 * w.rows, rc, g, s);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    };
    cudaError_t e;
    if (!lw.attn.wqkv_a.weight) return cudaErrorInvalidValue;
    if (f4_ok(f4.wqkv_a))
        e = chunk_f4_bf16(f4.wqkv_a, d_x_norm, d_qkv_a, 1);
    else if (lw.attn.wqkv_a_mx.weight)
        e = chunk_mx_bf16(lw.attn.wqkv_a_mx, d_x_norm, d_qkv_a, 1);
    else
        e = fp8_ws.gemm_bf16_out(d_x_norm, lw.attn.wqkv_a, d_qkv_a, T, s);
    if (e != cudaSuccess) return e;
    k_split_norm_qkv_dspark_batch<<<dim3(T, 2), 256, 0, s>>>(
        d_qkv_a, lw.attn.q_norm, lw.attn.kv_norm, d_rope, d_args,
        d_qr, layer_kv, T, RMS_NORM_EPS);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (f4_ok(f4.wq_b))
        e = chunk_f4_bf16(f4.wq_b, d_qr, d_q, 1);
    else if (lw.attn.wq_b_mx.weight)
        e = chunk_mx_bf16(lw.attn.wq_b_mx, d_qr, d_q, 1);
    else
        e = fp8_ws.gemm_bf16_out(d_qr, lw.attn.wq_b, d_q, T, s);
    if (e != cudaSuccess) return e;
    const bool wo_a_f4 = f4_ok(f4.wo_a);
    const bool wo_a_bf16 = wo_a_f4 || (lw.attn.wo_a_mx.weight != nullptr);
    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));
    // Only the seven-row W41 draft changes visibility. Each slot retains
    // its own KV slice and window, including in a captured batch graph.
    static const bool batch_full7 = [] {
        const char* v = std::getenv("DSV41_BATCH_FULL7");
        return v && std::atoi(v) != 0;
    }();
    const bool full_mask = block_size > DSPARK_BLOCK_SIZE ||
                           (batch_full7 && tp_size == 4 && block_size == 7 && rows == 7);
    const int32_t* slot_pos_base = reinterpret_cast<const int32_t*>(
        reinterpret_cast<const uint8_t*>(d_args) + offsetof(DraftArgs, slot_anchor_pos));
    if (w70_draft_dyn_rings_enabled() || !slot_rings) {
        k_dspark_sparse_attn_batch_dyn<<<dim3(rows * heads, n_slots), 256, 0, s>>>(
            d_q, d_args, mtp_idx, layer_kv, lw.attn.attn_sink, d_attn_out,
            d_rope, heads, scale, rows, wo_a_bf16 ? 1 : 0, full_mask ? 1 : 0);
    } else {
        for (int sl = 0; sl < n_slots; ++sl) {
            const __nv_bfloat16* q_slice = d_q + (size_t)sl * rows * heads * HEAD_DIM;
            const __nv_bfloat16* kv_slice = layer_kv + (size_t)sl * rows * HEAD_DIM;
            __nv_bfloat16* out_slice = d_attn_out + (size_t)sl * rows * heads * HEAD_DIM;
            k_dspark_sparse_attn<<<rows * heads, 256, 0, s>>>(
                q_slice, slot_rings[size_t(sl) * NUM_MTP_LAYERS + mtp_idx], kv_slice,
                lw.attn.attn_sink, out_slice, slot_pos_base + sl, d_rope, heads, scale, rows,
                wo_a_bf16 ? 1 : 0, full_mask ? 1 : 0);
        }
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (wo_a_f4) {
        e = chunk_f4_bf16(f4.wo_a, d_attn_out, d_o_lora, groups);
    } else if (lw.attn.wo_a_mx.weight) {
        e = chunk_mx_bf16(lw.attn.wo_a_mx, d_attn_out, d_o_lora, groups);
    } else {
        for (int sl = 0; sl < n_slots; ++sl) {
            const long long total_blk = (long long)rows * heads * (HEAD_DIM / 32);
            k_inv_rope_to_fp8_dspark<<<(int)((total_blk + 7) / 8), 256, 0, s>>>(
                d_attn_out + (size_t)sl * rows * heads * HEAD_DIM,
                fp8_ws.act_fp8_buf() + (size_t)sl * rows * heads * HEAD_DIM,
                fp8_ws.act_scale_buf() + (size_t)sl * rows * (heads * HEAD_DIM / 32),
                d_rope, slot_pos_base + sl, rows, heads);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = fp8_ws.grouped_woa_prequant_bf16(lw.attn.wo_a, d_o_lora, T, groups, s);
    }
    if (e != cudaSuccess) return e;
    if (f4_ok(f4.wo_b))
        e = chunk_f4_bf16(f4.wo_b, d_o_lora, d_attn_partial, 1);
    else if (lw.attn.wo_b_mx.weight)
        e = chunk_mx_bf16(lw.attn.wo_b_mx, d_o_lora, d_attn_partial, 1);
    else
        e = fp8_ws.gemm_bf16_out(d_o_lora, lw.attn.wo_b, d_attn_partial, T, s);
    return e;
}

cudaError_t DSparkTp3Drafter::Impl::launch_body_batch(
        const ResidentModelWeights& model, NsaMhcState& nsa_state,
        Fp8GemmWorkspace& fp8_ws, Mxfp4MoeWorkspace& moe_ws, Tp3RdmaComm& comm,
        int n_slots, int rows, const __nv_bfloat16* const* slot_rings, cudaStream_t s,
        bool noise_on) {
    cudaError_t e;
    const int T = n_slots * rows;
    static const bool draft_prof = [] {
        const char* v = std::getenv("DSV41_DRAFT_PROF");
        const char* eg = std::getenv("DSV41_DSPARK_BATCH_EAGER");
        return v && v[0] == '1' && !v[1] && eg && eg[0] == '1' && !eg[1];
    }();
    static cudaEvent_t dp_ev[24] = {};
    static bool dp_ready = false;
    static int dp_calls = 0;
    static double dp_acc[24] = {};
    if (draft_prof && !dp_ready) {
        dp_ready = true;
        for (auto& ev : dp_ev) if (cudaEventCreate(&ev) != cudaSuccess) dp_ready = false;
    }
    int dp_i = 0;
    auto dp_mark = [&]() {
        if (draft_prof && dp_ready && dp_i < 24) cudaEventRecord(dp_ev[dp_i++], s);
    };
    dp_mark(); // 0: start
    k_embed_draft_batch<<<T, 256, 0, s>>>(
        model.embed, d_args, model.layers[NUM_LAYERS].attn_norm,
        d_pre0, d_h_a, d_x_norm, T);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    dp_mark(); // 1: after embed
    float* pre_cur = d_pre0;
    float* pre_attn = d_pre1;
    float* pre_ffn = d_pre2;
    for (int mtp_idx = 0; mtp_idx < NUM_MTP_LAYERS; ++mtp_idx) {
        const int layer_id = NUM_LAYERS + mtp_idx;
        const LayerWeights& lw = model.layers[layer_id];
        e = run_mtp_attention_local_batch(mtp_idx, lw, fp8_ws, n_slots, rows, slot_rings, s);
        if (e != cudaSuccess) return e;
        dp_mark(); // +0: attn
        e = cudaEventRecord(ev_mhc_fork, s);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
        if (e != cudaSuccess) return e;
        if (v2_ring) {
            try {
                v2_ring->allreduce(d_attn_partial, d_attn_allred, T, s);
                e = cudaGetLastError();
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] dspark batch allreduce(attn): %s\n", ex.what());
                e = cudaErrorUnknown;
            }
        } else {
            e = comm.allreduce_bf16(d_attn_partial, d_attn_allred, T * HIDDEN_DIM, s);
        }
        if (e != cudaSuccess) return e;
        e = nsa_state.mhc_compute_coeffs(
            d_h_a, lw.mhc.hc_attn_fn, lw.mhc.hc_attn_scale, lw.mhc.hc_attn_base,
            pre_attn, d_post, d_comb, T, mhc_stream);
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(ev_mhc_join, mhc_stream);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(s, ev_mhc_join, 0);
        if (e != cudaSuccess) return e;
        e = nsa_state.mhc_post_and_next_collapse(
            d_attn_allred, d_h_a, d_post, d_comb, d_h_b,
            pre_attn, lw.ffn_norm, d_x_norm, nullptr, -1, T, s);
        if (e != cudaSuccess) return e;
        dp_mark(); // +1: attn_ar+mhc1
        static const bool mtp_shared_ov = []() {
            const char* ev = std::getenv("DSV41_DRAFT_SHARED_OVERLAP");
            return !ev || std::atoi(ev) != 0;
        }();
        if (mtp_shared_ov && shared_stream && ev_sh_fork && ev_sh_done)
            e = moe_ws.forward_mtp_overlap(d_x_norm, lw.moe, fp8_ws, d_ffn_partial, T, s,
                                           shared_stream, ev_sh_fork, ev_sh_done);
        else
            e = moe_ws.forward_mtp(d_x_norm, lw.moe, fp8_ws, d_ffn_partial, T, s, false);
        if (e != cudaSuccess) return e;
        dp_mark(); // +2: moe
        e = cudaEventRecord(ev_mhc_fork, s);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
        if (e != cudaSuccess) return e;
        if (v2_ring) {
            try {
                v2_ring->allreduce_f32_to_bf16(d_ffn_partial, d_ffn_allred, T, s);
                e = cudaGetLastError();
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] dspark batch allreduce(ffn): %s\n", ex.what());
                e = cudaErrorUnknown;
            }
        } else {
            e = comm.sp4() ? comm.allreduce_rank_f32(d_ffn_partial, d_ffn_allred, T * HIDDEN_DIM, s)
                           : comm.allreduce_f32_to_bf16(d_ffn_partial, d_ffn_allred, T * HIDDEN_DIM, s);
        }
        if (e != cudaSuccess) return e;
        e = nsa_state.mhc_compute_coeffs(
            d_h_b, lw.mhc.hc_ffn_fn, lw.mhc.hc_ffn_scale, lw.mhc.hc_ffn_base,
            pre_ffn, d_post, d_comb, T, mhc_stream);
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(ev_mhc_join, mhc_stream);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(s, ev_mhc_join, 0);
        if (e != cudaSuccess) return e;
        if (mtp_idx + 1 < NUM_MTP_LAYERS) {
            e = nsa_state.mhc_post_and_next_collapse(
                d_ffn_allred, d_h_b, d_post, d_comb, d_h_a,
                pre_ffn, model.layers[NUM_LAYERS + mtp_idx + 1].attn_norm, d_x_norm,
                nullptr, -1, T, s);
        } else {
            e = nsa_state.mhc_post_and_next_collapse(
                d_ffn_allred, d_h_b, d_post, d_comb, d_h_a,
                pre_ffn, nullptr, d_x_unnorm, nullptr, -1, T, s);
        }
        if (e != cudaSuccess) return e;
        dp_mark(); // +3: ffn_ar+mhc2
        float* old_cur = pre_cur;
        float* old_attn = pre_attn;
        pre_cur = pre_ffn;
        pre_attn = old_cur;
        pre_ffn = old_attn;
    }
    k_rmsnorm_final_h5120<<<T, 256, 0, s>>>(d_x_unnorm, model.dspark.final_norm,
                                             d_x_final_norm, T, RMS_NORM_EPS);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    const bool use_head4 = draft_head4_enabled() && head4_ready;
    const bool fp8_head_t1 = noise_on && (draft_head_fp8_t1_mode() >= 2) && model.lm_head_tp.weight;
    if (use_head4 && !fp8_head_t1) {
        static const bool wide_fp4 = []() {
            const char* ev = std::getenv("DSV41_W50_DEC_FP4_WIDE");
            return !(ev && *ev && std::atoi(ev) == 0);
        }();
        static const int w68_h4_cfg_m32 = []() {
            const char* ev = std::getenv("DSV41_W68_HEAD4_CFG_M32");
            return (ev && *ev) ? std::atoi(ev) : 12;
        }();
        static const int w68_h4_cfg_m48 = []() {
            const char* ev = std::getenv("DSV41_W68_HEAD4_CFG_M48");
            return (ev && *ev) ? std::atoi(ev) : 10;
        }();
        static const int w68_h4_xmode = []() {
            const char* ev = std::getenv("DSV41_W68_HEAD4_XMODE");
            return (ev && *ev) ? std::atoi(ev) : -1;
        }();
        const int step = wide_fp4 ? 48 : 16;
        for (int r0 = 0; r0 < T; r0 += step) {
            const int rc = std::min(step, T - r0);
            int use_cfg = -1;
            if (rc > 32 && w68_h4_cfg_m48 >= 6) use_cfg = w68_h4_cfg_m48;
            else if (rc > 16 && w68_h4_cfg_m32 >= 6) use_cfg = w68_h4_cfg_m32;
            if (w68_h4_xmode >= 0 && lm_head4.layout == 1) {
                const int c_eff = (use_cfg >= 6) ? use_cfg
                    : v2_dec_fp4::dec_fp4_default_cfg(lm_head4.rows, lm_head4.cols, rc, 1);
                e = v2_dec_fp4::launch_dec_fp4_gemm_bf16_cfg<float>(
                    lm_head4, d_x_final_norm + (size_t)r0 * HIDDEN_DIM,
                    d_base_logits + (size_t)r0 * vocab_shard,
                    rc, 1, lm_head4.cols, lm_head4.rows, c_eff, w68_h4_xmode ? 1 : 0, s);
            } else {
                e = v2_dec_fp4::dec_fp4_gemm_f32_out(
                    lm_head4, d_x_final_norm + (size_t)r0 * HIDDEN_DIM,
                    d_base_logits + (size_t)r0 * vocab_shard, rc, 1, d_head4_scratch, s, use_cfg);
            }
            if (e != cudaSuccess) return e;
        }
    } else if (apply_low_rank && !fp8_head_t1 && T <= LowRankHead::max_batch) {
        e = low_rank.run(d_x_final_norm, T, d_base_logits, s);
        if (e != cudaSuccess) return e;
    } else {
        e = fp8_ws.gemm_f32_out(d_x_final_norm, model.lm_head_tp, d_base_logits, T, s);
        if (e != cudaSuccess) return e;
    }
    dp_mark(); // 14: head4
    const bool use_mx_markov = model.dspark.markov_head_mx.weight && !use_head4;
    const int blocks = markov_gemv_blocks();
    const int nf = n_slots * 4 * tp_size;
    const char* fm_env = std::getenv("DSV41_BATCH_MARKOV_FUSED");
    const bool fused_markov = !(fm_env && *fm_env && std::atoi(fm_env) == 0);
    static const bool w68_markov_tc = []() {
        const char* ev = std::getenv("DSV41_W68_MARKOV_TC");
        return !(ev && *ev && std::atoi(ev) == 0);
    }();
    static const int w68_markov_tc_blocks = []() {
        const char* ev = std::getenv("DSV41_W68_MARKOV_TC_BLOCKS");
        const int v = (ev && *ev) ? std::atoi(ev) : 96;
        return std::max(1, std::min(256, v));
    }();
    const bool use_markov_tc = w68_markov_tc && fused_markov && !use_mx_markov && (d_markov_packed != nullptr);
    const int tc_blocks = std::max(1, std::min(w68_markov_tc_blocks, (valid_rows_shard + 127) / 128));
    if (noise_on && !fused_markov) {
        draft_noise_batch<<<dim3((valid_rows_shard + 255) / 256, T), 256, 0, s>>>(
            d_args, d_gumbel, rows, vocab_shard, valid_rows_shard, vocab_offset);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    for (int i = 0; i < rows; ++i) {
        const float* prev = i ? d_batch_agg + (size_t)(i - 1) * n_slots * 4 * tp_size : nullptr;
        float* cur = d_batch_agg + (size_t)i * n_slots * 4 * tp_size;
        if (use_markov_tc) {
            if (noise_on) {
                k_markov_tc_batch_w68<true><<<tc_blocks, 256, 0, s>>>(
                    d_args, d_base_logits, rows, vocab_shard, model.dspark.markov_embed,
                    d_markov_packed, d_markov_head_scale,
                    i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                    d_gemv_partials, d_blk_done, prev, cur, d_batch_toks, d_batch_gaps,
                    d_batch_top2);
            } else {
                k_markov_tc_batch_w68<false><<<tc_blocks, 256, 0, s>>>(
                    d_args, d_base_logits, rows, vocab_shard, model.dspark.markov_embed,
                    d_markov_packed, d_markov_head_scale,
                    i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                    d_gemv_partials, d_blk_done, prev, cur, d_batch_toks, d_batch_gaps,
                    d_batch_top2);
            }
        } else if (fused_markov) {
            if (use_mx_markov) {
                if (noise_on) {
                    k_markov_gemv_argmax_batch_fused<true, true><<<blocks, 256, 0, s>>>(
                        d_args, d_gumbel, d_base_logits, rows, vocab_shard, model.dspark.markov_embed,
                        d_markov_head_fp8, d_markov_head_scale,
                        model.dspark.markov_head_mx.weight, model.dspark.markov_head_mx.scale,
                        i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                        d_gemv_partials, d_blk_done, prev, cur, d_batch_toks, d_batch_gaps,
                        d_batch_top2);
                } else {
                    k_markov_gemv_argmax_batch_fused<true, false><<<blocks, 256, 0, s>>>(
                        d_args, nullptr, d_base_logits, rows, vocab_shard, model.dspark.markov_embed,
                        d_markov_head_fp8, d_markov_head_scale,
                        model.dspark.markov_head_mx.weight, model.dspark.markov_head_mx.scale,
                        i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                        d_gemv_partials, d_blk_done, prev, cur, d_batch_toks, d_batch_gaps,
                        d_batch_top2);
                }
            } else {
                if (noise_on) {
                    k_markov_gemv_argmax_batch_fused<false, true><<<blocks, 256, 0, s>>>(
                        d_args, d_gumbel, d_base_logits, rows, vocab_shard, model.dspark.markov_embed,
                        d_markov_head_fp8, d_markov_head_scale,
                        nullptr, nullptr,
                        i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                        d_gemv_partials, d_blk_done, prev, cur, d_batch_toks, d_batch_gaps,
                        d_batch_top2);
                } else {
                    k_markov_gemv_argmax_batch_fused<false, false><<<blocks, 256, 0, s>>>(
                        d_args, nullptr, d_base_logits, rows, vocab_shard, model.dspark.markov_embed,
                        d_markov_head_fp8, d_markov_head_scale,
                        nullptr, nullptr,
                        i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                        d_gemv_partials, d_blk_done, prev, cur, d_batch_toks, d_batch_gaps,
                        d_batch_top2);
                }
            }
        } else if (use_mx_markov) {
            if (noise_on) {
                k_markov_gemv_argmax_batch<true, true><<<dim3(n_slots, blocks), 256, 0, s>>>(
                    d_args, d_gumbel, d_base_logits, rows, vocab_shard, model.dspark.markov_embed,
                    d_markov_head_fp8, d_markov_head_scale,
                    model.dspark.markov_head_mx.weight, model.dspark.markov_head_mx.scale,
                    i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                    d_gemv_partials, d_blk_done, prev, cur, d_batch_toks, d_batch_gaps,
                    d_batch_top2);
            } else {
                k_markov_gemv_argmax_batch<true, false><<<dim3(n_slots, blocks), 256, 0, s>>>(
                    d_args, nullptr, d_base_logits, rows, vocab_shard, model.dspark.markov_embed,
                    d_markov_head_fp8, d_markov_head_scale,
                    model.dspark.markov_head_mx.weight, model.dspark.markov_head_mx.scale,
                    i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                    d_gemv_partials, d_blk_done, prev, cur, d_batch_toks, d_batch_gaps,
                    d_batch_top2);
            }
        } else {
            if (noise_on) {
                k_markov_gemv_argmax_batch<false, true><<<dim3(n_slots, blocks), 256, 0, s>>>(
                    d_args, d_gumbel, d_base_logits, rows, vocab_shard, model.dspark.markov_embed,
                    d_markov_head_fp8, d_markov_head_scale,
                    nullptr, nullptr,
                    i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                    d_gemv_partials, d_blk_done, prev, cur, d_batch_toks, d_batch_gaps,
                    d_batch_top2);
            } else {
                k_markov_gemv_argmax_batch<false, false><<<dim3(n_slots, blocks), 256, 0, s>>>(
                    d_args, nullptr, d_base_logits, rows, vocab_shard, model.dspark.markov_embed,
                    d_markov_head_fp8, d_markov_head_scale,
                    nullptr, nullptr,
                    i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                    d_gemv_partials, d_blk_done, prev, cur, d_batch_toks, d_batch_gaps,
                    d_batch_top2);
            }
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        if (v2_ring) {
            try {
                v2_ring->allreduce_f32(cur, cur, nf, s);
                e = cudaGetLastError();
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] dspark batch allreduce(markov): %s\n", ex.what());
                e = cudaErrorUnknown;
            }
        } else {
            e = comm.allreduce_f32_inplace(cur, nf, s);
        }
        if (e != cudaSuccess) return e;
    }
    k_batch_decode_last<<<1, 256, 0, s>>>(
        d_batch_agg + (size_t)(rows - 1) * n_slots * 4 * tp_size,
        n_slots, tp_size, rows, d_batch_toks, d_batch_gaps, d_batch_top2);
    cudaError_t last_e = cudaGetLastError();
    if (draft_prof && dp_ready && last_e == cudaSuccess) {
        dp_mark(); // 15: markov
        if (cudaStreamSynchronize(s) == cudaSuccess && dp_i >= 16) {
            float ms;
            for (int k = 1; k < dp_i; ++k) {
                if (cudaEventElapsedTime(&ms, dp_ev[k - 1], dp_ev[k]) == cudaSuccess)
                    dp_acc[k] += ms;
            }
            if (++dp_calls % 8 == 0 && tp_rank == 0) {
                double embed = dp_acc[1] / dp_calls;
                double attn = (dp_acc[2] + dp_acc[6] + dp_acc[10]) / dp_calls;
                double a_ar = (dp_acc[3] + dp_acc[7] + dp_acc[11]) / dp_calls;
                double moe  = (dp_acc[4] + dp_acc[8] + dp_acc[12]) / dp_calls;
                double f_ar = (dp_acc[5] + dp_acc[9] + dp_acc[13]) / dp_calls;
                double head = dp_acc[14] / dp_calls;
                double mkv  = dp_acc[15] / dp_calls;
                double tot  = embed + attn + a_ar + moe + f_ar + head + mkv;
                fprintf(stderr, "[DRAFT_PROF r=0 B=%d rows=%d T=%d n=%d] tot=%.2f embed=%.2f attn=%.2f attn_ar=%.2f moe=%.2f ffn_ar=%.2f head=%.2f markov=%.2f ms\n",
                        n_slots, rows, T, dp_calls, tot, embed, attn, a_ar, moe, f_ar, head, mkv);
                std::memset(dp_acc, 0, sizeof(dp_acc));
                dp_calls = 0;
            }
        }
    }
    return last_e;
}

cudaError_t DSparkTp3Drafter::Impl::launch_body(
    const ResidentModelWeights& model, NsaMhcState& nsa_state,
    Fp8GemmWorkspace& fp8_ws, Mxfp4MoeWorkspace& moe_ws, Tp3RdmaComm& comm,
    int rows, cudaStream_t s, bool noise_on) {
    cudaError_t e;
    const int M = rows;

    // NOTE: ring slot anchor_pos % 128 is already seeded by seed_rings (prefill tail + verify commit),
    // eliminating the duplicate 78.6 MB main_proj + 3x mtp.wkv pass on every decode step!

    // ---------------- Step B: fused embed + identity pre_mix + MTP L0 attn_norm ----------------
    k_embed_draft<<<M, 256, 0, s>>>(
        model.embed, d_args, model.layers[NUM_LAYERS].attn_norm,
        d_tok_ids, d_pre0, d_h_a, d_x_norm);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // ---------------- Step C: MTP layers 40, 41, 42 (2-stream SplitLaggedMHC + fused post-collapse) ----------------
    float* pre_cur = d_pre0;
    float* pre_attn = d_pre1;
    float* pre_ffn = d_pre2;
    for (int mtp_idx = 0; mtp_idx < NUM_MTP_LAYERS; ++mtp_idx) {
        const int layer_id = NUM_LAYERS + mtp_idx;
        const LayerWeights& lw = model.layers[layer_id];

        // Attention local forward (d_x_norm already ready!)
        e = run_mtp_attention_local(mtp_idx, lw, nsa_state, fp8_ws, M, s);
        if (e != cudaSuccess) return e;

        // Overlap mhc_compute_coeffs(attn) on mhc_stream behind RoCE allreduce_bf16
        e = cudaEventRecord(ev_mhc_fork, s);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
        if (e != cudaSuccess) return e;

        if (v2_ring) {
            try {
                v2_ring->allreduce(d_attn_partial, d_attn_allred, M, s);
                e = cudaGetLastError();
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] dspark allreduce(attn): %s\n", ex.what());
                e = cudaErrorUnknown;
            }
        } else {
            e = comm.allreduce_bf16(d_attn_partial, d_attn_allred, M * HIDDEN_DIM, s);
        }
        if (e != cudaSuccess) return e;

        e = nsa_state.mhc_compute_coeffs(
            d_h_a, lw.mhc.hc_attn_fn, lw.mhc.hc_attn_scale, lw.mhc.hc_attn_base,
            pre_attn, d_post, d_comb, M, mhc_stream);
        if (e != cudaSuccess) return e;

        e = cudaEventRecord(ev_mhc_join, mhc_stream);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(s, ev_mhc_join, 0);
        if (e != cudaSuccess) return e;

        // Fused Attention post + FFN collapse
        e = nsa_state.mhc_post_and_next_collapse(
            d_attn_allred, d_h_a, d_post, d_comb, d_h_b,
            pre_attn, lw.ffn_norm, d_x_norm, nullptr, -1, M, s);
        if (e != cudaSuccess) return e;

        // All fork paths reuse the parallel MTP block. Only that block
        // may select a common expert set. Verification always routes per row.
        // Wave 20-B: overlap the replicated shared expert on shared_stream
        // behind router + routed MoE (bit-identical output).
        static const bool mtp_shared_ov = []() {
            const char* e = std::getenv("DSV41_DRAFT_SHARED_OVERLAP");
            return !e || std::atoi(e) != 0;
        }();
        LayerMoeWeights moe_b1 = lw.moe;
        if (draft_fp4_batch_only()) moe_b1.dec_fp4 = nullptr;
        if (mtp_shared_ov && shared_stream && ev_sh_fork && ev_sh_done)
            e = moe_ws.forward_mtp_overlap(d_x_norm, moe_b1, fp8_ws, d_ffn_partial, M, s,
                                           shared_stream, ev_sh_fork, ev_sh_done);
        else
            e = moe_ws.forward_mtp(d_x_norm, moe_b1, fp8_ws, d_ffn_partial, M, s,
                                   share_routes && fork_depth > 0);
        if (e != cudaSuccess) return e;

        // Overlap mhc_compute_coeffs(ffn) on mhc_stream behind RoCE allreduce_f32_to_bf16
        e = cudaEventRecord(ev_mhc_fork, s);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
        if (e != cudaSuccess) return e;

        if (v2_ring) {
            try {
                v2_ring->allreduce_f32_to_bf16(d_ffn_partial, d_ffn_allred, M, s);
                e = cudaGetLastError();
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] dspark allreduce(ffn): %s\n", ex.what());
                e = cudaErrorUnknown;
            }
        } else {
            e = comm.sp4() ? comm.allreduce_rank_f32(d_ffn_partial,d_ffn_allred,M*HIDDEN_DIM,s)
                           : comm.allreduce_f32_to_bf16(d_ffn_partial,d_ffn_allred,M*HIDDEN_DIM,s);
        }
        if (e != cudaSuccess) return e;

        e = nsa_state.mhc_compute_coeffs(
            d_h_b, lw.mhc.hc_ffn_fn, lw.mhc.hc_ffn_scale, lw.mhc.hc_ffn_base,
            pre_ffn, d_post, d_comb, M, mhc_stream);
        if (e != cudaSuccess) return e;

        e = cudaEventRecord(ev_mhc_join, mhc_stream);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(s, ev_mhc_join, 0);
        if (e != cudaSuccess) return e;

        if (mtp_idx + 1 < NUM_MTP_LAYERS) {
            e = nsa_state.mhc_post_and_next_collapse(
                d_ffn_allred, d_h_b, d_post, d_comb, d_h_a,
                pre_ffn, model.layers[NUM_LAYERS + mtp_idx + 1].attn_norm, d_x_norm,
                nullptr, -1, M, s);
        } else {
            // Final MTP layer: fuse post_expand + unnormed collapse directly into d_x_unnorm!
            e = nsa_state.mhc_post_and_next_collapse(
                d_ffn_allred, d_h_b, d_post, d_comb, d_h_a,
                pre_ffn, nullptr, d_x_unnorm, nullptr, -1, M, s);
        }
        if (e != cudaSuccess) return e;

        float* old_cur = pre_cur;
        float* old_attn = pre_attn;
        pre_cur = pre_ffn;
        pre_attn = old_cur;
        pre_ffn = old_attn;
    }

    // ---------------- Step D: forward_head (d_x_unnorm already computed!) ----------------
    k_rmsnorm_final_h5120<<<M, 256, 0, s>>>(d_x_unnorm, model.dspark.final_norm,
                                             d_x_final_norm, M, RMS_NORM_EPS);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // Sketches affect only proposals. Verification always uses the stock head.
    const bool use_head4 = draft_head4_enabled() && head4_ready;
    const int fp8_t1_m = draft_head_fp8_t1_mode();
    const bool fp8_head_t1 = noise_on && (fp8_t1_m == 1 || fp8_t1_m == 2) && model.lm_head_tp.weight;
    if (use_head4 && !fp8_head_t1) {
        e = v2_dec_fp4::dec_fp4_gemm_f32_out(lm_head4, d_x_final_norm, d_base_logits,
                                             M, 1, d_head4_scratch, s);
    } else if (apply_low_rank && !fp8_head_t1) {
        e = low_rank.run(d_x_final_norm, M, d_base_logits, s);
    } else {
        e = fp8_ws.gemm_f32_out(d_x_final_norm, model.lm_head_tp, d_base_logits, M, s);
    }
    if (e != cudaSuccess) return e;

    // Wave 15-B: the CF scan runs AFTER the Markov loop on the primary-path
    // Markov-biased logits (d_biased_logits), matching the CF-MLP
    // training distribution. d_biased_logits is filled in k_markov_gemv_argmax.
    if (noise_on)
        draft_noise<<<dim3((vocab_shard+255)/256,M),256,0,s>>>(d_args,d_gumbel,vocab_shard,vocab_offset);
    // M sequential Markov steps (L2-resident FP8 Markov head, fused last-CTA Top-2 + prev-step decode).
    static const int tree_paths_grid = []() {
        const char* e = std::getenv("DSV41_DRAFT_TREE_PATHS");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    // Only an unforced DYN short graph guarantees pad==1 on every replay.
    // Shrink the collective as well as the grid. Never read per-rank timing.
    static const bool draft_fast = [] {
        const char* v = std::getenv("DSV41_W52_DRAFT_FAST");
        return v && v[0] == '1' && !v[1];
    }();
    static const bool trim_short = [] {
        const char* v = std::getenv("DSV41_B1_SHORT_GRID");
        const char* dyn = std::getenv("DSV41_DRAFT_DYN");
        const char* rows_env = std::getenv("DSV41_DRAFT_ROWS");
        return (v ? std::atoi(v) != 0 : draft_fast) && dyn && std::atoi(dyn) && !rows_env;
    }();
    const int fuse1_mode = w70_pctree_fuse1_mode();
    const bool short_grid = trim_short && tp_size == 4 && fork_depth > 0 &&
                            block_size >= 7 && M == 5 && tree_paths_grid <= 0 &&
                            fuse1_mode <= 0;
    static const bool cf_piggyback_env = []() {
        const char* ev = std::getenv("DSV41_W50_CF_PIGGYBACK");
        return ev && ev[0] == '1' && !ev[1];
    }();
    static const bool w53_draft_fast = []() {
        const char* v = std::getenv("DSV41_W53_DRAFT_FAST");
        return v && v[0] == '1' && !v[1];
    }();
    const bool cf_piggy = cf_piggyback_env && use_head4 && d_cf_records && d_biased_logits &&
                          d_cf_piggy && !apply_low_rank && block_size <= CF_CONF_TAIL;
    const int eff_tp_grid = (fuse1_mode > 0 && fork_depth >= 1)
        ? std::max(tree_paths_grid > 0 ? tree_paths_grid : 2, 2)
        : tree_paths_grid;
    const int path_cap = short_grid ? 1 : std::min(fork_depth+1,
        eff_tp_grid > 0 ? eff_tp_grid : MARKOV_PATHS);
    for (int i = 0; i < M; ++i) {
        const int paths = std::min(i+1, path_cap);
        // Keep every previous result immutable. A fast path must never
        // overwrite a slower CTA's predecessor or the primary confidence.
        float* result = cf_piggy ? (d_cf_piggy + (size_t)i * CF_PIGGY_STRIDE)
                                 : (d_allgather_top2 + i * MARKOV_GATHER_STRIDE);
        const float* previous = i ? (cf_piggy ? (d_cf_piggy + (size_t)(i - 1) * CF_PIGGY_STRIDE)
                                              : (result - MARKOV_GATHER_STRIDE))
                                  : nullptr;
        static_assert(LowRankHead::shortlist_size % MARKOV_WARPS_PER_BLOCK == 0);
        const int blocks = apply_low_rank ? LowRankHead::shortlist_size / MARKOV_WARPS_PER_BLOCK
                                          : markov_gemv_blocks();
        const int* ids = apply_low_rank ? low_rank.shortlist_ids()+i*LowRankHead::shortlist_size
                                        : nullptr;
        const bool use_mx_markov = model.dspark.markov_head_mx.weight && !use_head4;
        float* biased_row = (use_head4 && d_biased_logits && !apply_low_rank)
                                ? d_biased_logits + (size_t)i * vocab_shard : nullptr;
        if (cf_piggy && w53_draft_fast && d_markov_sm_part) {
            auto run_tc = [&](auto count) {
                const auto fn = d_markov_packed ? k_markov_tc_w53<decltype(count)::value, true>
                                                : k_markov_tc_w53<decltype(count)::value>;
                fn<<<blocks, 256, 0, s>>>(
                    d_args, d_gumbel + size_t(i) * vocab_shard, d_base_logits + size_t(i) * vocab_shard,
                    model.dspark.markov_embed, d_markov_packed ? d_markov_packed : d_markov_head_fp8,
                    d_markov_head_scale,
                    d_tok_ids, i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                    d_x_unnorm + size_t(i) * HIDDEN_DIM, model.dspark.confidence_proj,
                    d_gemv_partials, d_markov_sm_part, d_blk_done, previous, result, d_out);
            };
            switch (paths) {
                case 1: run_tc(std::integral_constant<int,1>{}); break;
                case 2: run_tc(std::integral_constant<int,2>{}); break;
                case 3: run_tc(std::integral_constant<int,3>{}); break;
                case 4: run_tc(std::integral_constant<int,4>{}); break;
                default: return cudaErrorInvalidValue;
            }
        } else if (cf_piggy) {
            auto run = [&](auto count) {
                k_markov_gemv_argmax_piggy<decltype(count)::value><<<blocks,256,0,s>>>(
                    d_args, d_gumbel + size_t(i)*vocab_shard, d_base_logits + size_t(i)*vocab_shard,
                    biased_row, model.dspark.markov_embed, d_markov_head_fp8, d_markov_head_scale,
                    d_tok_ids, i, tp_rank, tp_size, valid_rows_shard, vocab_offset,
                    d_x_unnorm + size_t(i)*HIDDEN_DIM, model.dspark.confidence_proj,
                    d_gemv_partials, d_blk_done, previous, result, d_out);
            };
            switch (paths) {
                case 1: run(std::integral_constant<int,1>{}); break;
                case 2: run(std::integral_constant<int,2>{}); break;
                case 3: run(std::integral_constant<int,3>{}); break;
                case 4: run(std::integral_constant<int,4>{}); break;
                default: return cudaErrorInvalidValue;
            }
        } else if (use_mx_markov) {
            k_markov_gemv_argmax<true><<<dim3(paths, blocks), 256, 0, s>>>(
                d_args, d_gumbel+size_t(i)*vocab_shard, d_base_logits + (size_t)i * vocab_shard,
                nullptr, ids,
                model.dspark.markov_embed,
                d_markov_head_fp8,
                d_markov_head_scale,
                model.dspark.markov_head_mx.weight,
                model.dspark.markov_head_mx.scale,
                d_tok_ids,
                i, tp_rank, tp_size,
                valid_rows_shard, vocab_offset,
                d_markov_embeds + (size_t)i * DSPARK_MARKOV_RANK,
                d_gemv_partials,
                d_blk_done, previous, result, d_out);
        } else {
            k_markov_gemv_argmax<false><<<dim3(paths, blocks), 256, 0, s>>>(
                d_args, d_gumbel+size_t(i)*vocab_shard, d_base_logits + (size_t)i * vocab_shard,
                biased_row, ids,
                model.dspark.markov_embed,
                d_markov_head_fp8,
                d_markov_head_scale,
                nullptr, nullptr,
                d_tok_ids,
                i, tp_rank, tp_size,
                valid_rows_shard, vocab_offset,
                d_markov_embeds + (size_t)i * DSPARK_MARKOV_RANK,
                d_gemv_partials,
                d_blk_done, previous, result, d_out);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        // Confidence occupies a zero-padded float4. Both the transfer
        // length and every row start must be aligned, including TP3.
        const int nf_step = paths * 4 * tp_size + (cf_piggy ? tp_size * 4 + 4 : 0);
        if (v2_ring) {
            try {
                v2_ring->allreduce_f32(result, result, nf_step, s);
                e = cudaGetLastError();
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] dspark allreduce(markov): %s\n", ex.what());
                e = cudaErrorUnknown;
            }
        } else {
            e = comm.allreduce_f32_inplace(result, nf_step, s);
        }
        if (e != cudaSuccess) return e;
    }

    // With piggyback enabled the reductions are done. Only the first
    // 16 lanes unpack records and resolve the remaining fork decisions.
    k_confidence<<<cf_piggy ? block_size : M, cf_piggy && (draft_fast || w53_draft_fast) ? 32 : 256, 0, s>>>(
        d_x_unnorm, d_markov_embeds, model.dspark.confidence_proj,
        cf_piggy ? d_cf_piggy : d_allgather_top2, d_tok_ids, tp_size, d_out,
        M, fork_depth, d_args, cf_piggy ? d_cf_records : nullptr, block_size, path_cap);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // Wave 15-B: CF scan over the Markov-biased primary logits + ONE tiny
    // rank-sum allreduce of [112 record floats + 8 rank-0 shipped conf tail].
    // All ranks receive bit-identical features and shipped logits, making the
    // host-side CF-MLP survival / ratio gate / verify width provably lockstep.
    if (use_head4 && d_cf_records && d_biased_logits && !cf_piggy) {
        k_cf_scan<<<block_size, 1024, 0, s>>>(
            d_biased_logits, vocab_shard, valid_rows_shard, d_cf_records,
            tp_rank, tp_size, M, d_out->conf_logit, block_size);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        const int nf = MAX_TP_WORLD * block_size * 4 + CF_CONF_TAIL;
        if (v2_ring) {
            try {
                v2_ring->allreduce_f32(d_cf_records, d_cf_records, nf, s);
                e = cudaGetLastError();
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] dspark allreduce(cf): %s\n", ex.what());
                e = cudaErrorUnknown;
            }
        } else {
            e = comm.allreduce_f32_inplace(d_cf_records, nf, s);
        }
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::Impl::build_graph(
    const ResidentModelWeights& model, NsaMhcState& nsa_state,
    Fp8GemmWorkspace& fp8_ws, Mxfp4MoeWorkspace& moe_ws, Tp3RdmaComm& comm,
    int rows, cudaStream_t s, bool noise_on, int graph_slot) {
    graph_slot = std::max(0, std::min(graph_slot, kSlotGraphCache - 1));
    cudaError_t e = ensure_head4(model.lm_head_tp, s);
    if (e != cudaSuccess) return e;
    e = ensure_markov_fp8(model, s);
    if (e != cudaSuccess) return e;
    e = ensure_draft_fp4(model, s);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    e = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    if (e != cudaSuccess) return e;

    cudaError_t body_err = cudaMemcpyAsync(d_args, h_args_pinned, sizeof(DraftArgs),
                                            cudaMemcpyHostToDevice, s);
    if (body_err == cudaSuccess)
        body_err = launch_body(model, nsa_state, fp8_ws, moe_ws, comm, rows, s, noise_on);
    if (body_err == cudaSuccess && draft_head4_enabled() && d_cf_records && h_cf_records)
        body_err = cudaMemcpyAsync(h_cf_records, d_cf_records,
            size_t(cf_rec_words + CF_CONF_TAIL)*sizeof(float), cudaMemcpyDeviceToHost, s);
    if (body_err == cudaSuccess)
        body_err = cudaMemcpyAsync(h_out_pinned, d_out, sizeof(DraftOut), cudaMemcpyDeviceToHost, s);
    if (body_err == cudaSuccess && w57_spin_sync() && d_spin_flag) {
        k_w57_signal_draft_done<<<1, 1, 0, s>>>(d_spin_flag, d_args);
        body_err = cudaGetLastError();
    }
    cudaGraph_t g = nullptr;
    cudaError_t end_err = cudaStreamEndCapture(s, &g);
    if (body_err != cudaSuccess) {
        if (g) cudaGraphDestroy(g);
        return body_err;
    }
    if (end_err != cudaSuccess) {
        if (g) cudaGraphDestroy(g);
        return end_err;
    }
    // One-time audit of the real graph (including library dispatch choices).
    // No synchronous device queries or instrumentation on replay.
    const char* audit = std::getenv("DSV41_W51_DRAFT_AUDIT");
    if (audit && audit[0] == '1' && !audit[1]) {
        size_t n = 0, kernels = 0, copies = 0;
        e = cudaGraphGetNodes(g, nullptr, &n);
        std::vector<cudaGraphNode_t> nodes(n);
        if (e == cudaSuccess) e = cudaGraphGetNodes(g, nodes.data(), &n);
        for (size_t j = 0; j < n && e == cudaSuccess; ++j) {
            cudaGraphNodeType type{};
            e = cudaGraphNodeGetType(nodes[j], &type);
            kernels += type == cudaGraphNodeTypeKernel;
            copies += type == cudaGraphNodeTypeMemcpy;
        }
        if (e != cudaSuccess) { cudaGraphDestroy(g); return e; }
        fprintf(stderr, "[dspark-graph] rank=%d slot=%d rows=%d nodes=%zu kernels=%zu copies=%zu\n",
                tp_rank, graph_slot, rows, n, kernels, copies);
    }
    cudaGraphExec_t exec = nullptr;
    cudaError_t inst_err = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
    cudaGraphDestroy(g);
    if (inst_err != cudaSuccess) return inst_err;
    store_slot_graph(graph_slot, rows, exec);
    cap_model = &model;
    cap_nsa = &nsa_state;
    cap_fp8 = &fp8_ws;
    cap_moe = &moe_ws;
    cap_comm = &comm;
    cap_v2_ring = v2_ring;
    for (int i = 0; i < NUM_MTP_LAYERS; ++i)
        slot_cap_ring[graph_slot][i] = nsa_state.mtp_window_ring(i);
    slot_graph_noise[graph_slot] = noise_on;
    return cudaSuccess;
}

// ----------------------------------------------------------------------------
// DSparkTp3Drafter public API
// ----------------------------------------------------------------------------
DSparkTp3Drafter::DSparkTp3Drafter() : impl_(new Impl()) {}

DSparkTp3Drafter::~DSparkTp3Drafter() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

int DSparkTp3Drafter::block_size() const {
    return impl_ ? impl_->block_size : DSPARK_BLOCK_SIZE;
}

cudaError_t DSparkTp3Drafter::prepare_markov_l2_pin(
        const ResidentModelWeights& model, cudaStream_t s,
        const void** out_ptr, size_t* out_bytes) {
    if (out_ptr) *out_ptr = nullptr;
    if (out_bytes) *out_bytes = 0;
    if (!impl_ || !impl_->d_args) return cudaSuccess;
    cudaError_t e = impl_->ensure_markov_fp8(model, s);
    if (e != cudaSuccess) return e;
    const void* p = impl_->d_markov_packed
        ? static_cast<const void*>(impl_->d_markov_packed)
        : static_cast<const void*>(impl_->d_markov_head_fp8);
    if (p && impl_->valid_rows_shard > 0) {
        if (out_ptr) *out_ptr = p;
        if (out_bytes) *out_bytes = size_t(impl_->valid_rows_shard) * 256u;
    }
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::init_low_rank(const __nv_bfloat16* w,cudaStream_t s) {
    if(!impl_ || !impl_->d_args || impl_->any_graph_ready())return cudaErrorInvalidValue;
    return impl_->low_rank.init(w,impl_->vocab_shard,impl_->valid_rows_shard,HIDDEN_DIM,s);
}

cudaError_t DSparkTp3Drafter::init_head4(const Fp8Block32Mat& lm_head_tp, cudaStream_t s) {
    if (!impl_ || !impl_->d_args) return cudaErrorInvalidValue;
    if (!draft_head4_enabled()) return cudaSuccess;
    if (impl_->any_graph_ready()) {
        fprintf(stderr, "[dsv41-dspark] init_head4 called after graph capture\n");
        return cudaErrorInvalidValue;
    }
    return impl_->ensure_head4(lm_head_tp, s);
}

cudaError_t DSparkTp3Drafter::init_draft_fp4(const ResidentModelWeights& model, cudaStream_t s) {
    if (!impl_ || !impl_->d_args) return cudaErrorInvalidValue;
    if (draft_fp4_mask() == 0) return cudaSuccess;
    if (impl_->any_graph_ready()) {
        fprintf(stderr, "[dsv41-dspark] init_draft_fp4 called after graph capture\n");
        return cudaErrorInvalidValue;
    }
    return impl_->ensure_draft_fp4(model, s);
}

const float* DSparkTp3Drafter::last_conf_logits() const {
    if (!impl_ || !impl_->h_out_pinned) return nullptr;
    return impl_->h_out_pinned->conf_logit;
}

const float* DSparkTp3Drafter::last_cf_records() const {
    if (!impl_ || !impl_->h_cf_records || impl_->last_cf_nd <= 0) return nullptr;
    return impl_->h_cf_records;
}

const float* DSparkTp3Drafter::last_cf_conf_logits() const {
    if (!impl_ || !impl_->h_cf_records || impl_->last_cf_nd <= 0) return nullptr;
    return impl_->h_cf_records + impl_->cf_rec_words;
}

int DSparkTp3Drafter::last_cf_nd() const {
    return impl_ ? impl_->last_cf_nd : 0;
}

cudaError_t DSparkTp3Drafter::set_v2_comm(const DSparkV2Comm& c) {
    if (!impl_) return cudaErrorInvalidValue;
    Impl& im = *impl_;
    im.v2_ring = static_cast<dsv41_v2::Ring*>(c.ring);
    // Any previously captured graph used the legacy collective path.
    if (im.any_graph_ready()) im.destroy_graph();
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::init(int tp_rank, int max_seq_len, int tp_size, int block_size) {
    if (!impl_) return cudaErrorInvalidValue;
    if ((tp_size != 3 && tp_size != 4) || tp_rank < 0 || tp_rank >= tp_size) return cudaErrorInvalidValue;
    Impl& im = *impl_;
    if (im.d_args != nullptr) {
        // re-init: release previous allocations
        im.free_all();
    }
    const int bs = dspark_resolve_block_size(block_size);
    if (bs < 1 || bs > DSPARK_MAX_DRAFT) {
        fprintf(stderr, "[dsv41-dspark] invalid dspark_block_size=%d (valid 1..%d)\n",
                bs, DSPARK_MAX_DRAFT);
        return cudaErrorInvalidValue;
    }
    im.tp_rank = tp_rank;
    im.tp_size = tp_size;
    im.block_size = bs;
    im.last_rows = bs;
    im.cf_rec_words = MAX_TP_WORLD * bs * 4;
    im.vocab_shard = tp_vocab_shard(tp_size);
    if (tp_rank == 0)
        fprintf(stderr, "[dsv41-dspark] block_size=%d (workspace max=%d)\n",
                bs, DSPARK_MAX_BLOCK);
    const char* route_flag = std::getenv("DSV41_MTP_SHARED_ROUTE");
    im.share_routes = route_flag && !std::strcmp(route_flag,"1");
    im.heads_start = tp_heads_start(tp_rank, tp_size);
    im.heads_local = tp_heads_count(tp_rank, tp_size);
    im.groups_start = tp_o_groups_start(tp_rank, tp_size);
    im.groups_local = tp_o_groups_count(tp_rank, tp_size);
    im.vocab_offset = tp_rank * im.vocab_shard;
    int valid = VOCAB_SIZE - im.vocab_offset;
    im.valid_rows_shard = std::max(0, std::min(valid, im.vocab_shard));
    im.max_seq_len = (max_seq_len > 0) ? max_seq_len : 33792;
    im.rope_rows = im.max_seq_len + 64;

    cudaError_t e = cudaSuccess;
    e = im.alloc(&im.d_args, 1, "d_args");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_out, 1, "d_out");
    if (e != cudaSuccess) { im.free_all(); return e; }
    if (cudaMallocHost(reinterpret_cast<void**>(&im.h_args_pinned), sizeof(DraftArgs)) != cudaSuccess ||
        cudaMallocHost(reinterpret_cast<void**>(&im.h_out_pinned), sizeof(DraftOut)) != cudaSuccess) {
        im.free_all();
        return cudaErrorMemoryAllocation;
    }
    std::memset(im.h_args_pinned, 0, sizeof(DraftArgs));
    std::memset(im.h_out_pinned, 0, sizeof(DraftOut));

    e = im.alloc(&im.d_rope, (size_t)im.rope_rows * 64, "d_rope");
    if (e != cudaSuccess) { im.free_all(); return e; }
    {
        std::vector<float> host_rope((size_t)im.rope_rows * 64);
        float inv_freq[32];
        for (int j = 0; j < 32; ++j) {
            inv_freq[j] = 1.0f / std::pow(10000.0f, (2.0f * static_cast<float>(j)) / 64.0f);
        }
        for (int pos = 0; pos < im.rope_rows; ++pos) {
            for (int j = 0; j < 32; ++j) {
                const float angle = static_cast<float>(pos) * inv_freq[j];
                host_rope[(size_t)pos * 64 + j] = cosf(angle);
                host_rope[(size_t)pos * 64 + 32 + j] = sinf(angle);
            }
        }
        e = cudaMemcpy(im.d_rope, host_rope.data(),
                       host_rope.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { im.free_all(); return e; }
    }

    e = im.alloc(&im.d_seed_main_x, (size_t)WINDOW_SIZE * HIDDEN_DIM, "d_seed_main_x");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_seed_kv, (size_t)WINDOW_SIZE * HEAD_DIM, "d_seed_kv");
    if (e == cudaSuccess)
        e = im.alloc(&im.d_seed_taps, (size_t)WINDOW_SIZE * 3 * HIDDEN_DIM, "d_seed_taps");
    if (e != cudaSuccess) { im.free_all(); return e; }

    e = im.alloc(&im.d_h_a, (size_t)DSPARK_ROWS * HC_FLAT_DIM, "d_h_a");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_h_b, (size_t)DSPARK_ROWS * HC_FLAT_DIM, "d_h_b");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_pre0, (size_t)DSPARK_ROWS * HC_MULT, "d_pre0");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_pre1, (size_t)DSPARK_ROWS * HC_MULT, "d_pre1");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_pre2, (size_t)DSPARK_ROWS * HC_MULT, "d_pre2");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_post, (size_t)DSPARK_ROWS * HC_MULT, "d_post");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_comb, (size_t)DSPARK_ROWS * HC_MIX_DIM, "d_comb");
    if (e != cudaSuccess) { im.free_all(); return e; }

    e = im.alloc(&im.d_x_norm, (size_t)DSPARK_ROWS * HIDDEN_DIM, "d_x_norm");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_qkv_a, (size_t)DSPARK_ROWS * (Q_LORA_RANK + HEAD_DIM), "d_qkv_a");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_qr, (size_t)DSPARK_ROWS * Q_LORA_RANK, "d_qr");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_q, (size_t)DSPARK_ROWS * im.heads_local * HEAD_DIM, "d_q");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_kv, (size_t)NUM_MTP_LAYERS * DSPARK_ROWS * HEAD_DIM, "d_kv");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_saved_ring, (size_t)NUM_MTP_LAYERS * DSPARK_ROWS * HEAD_DIM, "d_saved_ring");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_attn_out, (size_t)DSPARK_ROWS * im.heads_local * HEAD_DIM, "d_attn_out");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_o_lora, (size_t)DSPARK_ROWS * im.groups_local * O_LORA_RANK, "d_o_lora");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_attn_partial, (size_t)DSPARK_ROWS * HIDDEN_DIM, "d_attn_partial");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_attn_allred, (size_t)DSPARK_ROWS * HIDDEN_DIM, "d_attn_allred");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_ffn_partial, (size_t)DSPARK_ROWS * HIDDEN_DIM, "d_ffn_partial");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_ffn_allred, (size_t)DSPARK_ROWS * HIDDEN_DIM, "d_ffn_allred");
    if (e != cudaSuccess) { im.free_all(); return e; }

    e = im.alloc(&im.d_x_unnorm, (size_t)DSPARK_ROWS * HIDDEN_DIM, "d_x_unnorm");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_x_final_norm, (size_t)DSPARK_ROWS * HIDDEN_DIM, "d_x_final_norm");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e=im.alloc(&im.d_gumbel,size_t(DSPARK_ROWS)*im.vocab_shard,"d_gumbel");
    if(e!=cudaSuccess)return e;
    e = im.alloc(&im.d_base_logits, (size_t)DSPARK_ROWS * im.vocab_shard, "d_base_logits");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_biased_logits, (size_t)DSPARK_ROWS * im.vocab_shard, "d_biased_logits");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_markov_embeds, (size_t)DSPARK_ROWS * DSPARK_MARKOV_RANK, "d_markov_embeds");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_tok_ids, DSPARK_ROWS + 1, "d_tok_ids");
    if (e != cudaSuccess) { im.free_all(); return e; }
    const int max_paths_or_slots = std::max(MARKOV_PATHS, DSPARK_BATCH_SLOTS);
    const size_t n_partials = size_t(max_paths_or_slots) * 2 * MARKOV_PARTIALS;
    e = im.alloc(&im.d_gemv_partials, n_partials, "d_gemv_partials");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_allgather_top2, DSPARK_ROWS * MARKOV_GATHER_STRIDE, "d_allgather_top2");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_batch_agg, (size_t)DSPARK_ROWS * DSPARK_BATCH_SLOTS * 4 * MAX_TP_WORLD,
                 "d_batch_agg");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_batch_toks, DSPARK_ROWS, "d_batch_toks");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_batch_gaps, DSPARK_ROWS, "d_batch_gaps");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_batch_top2, DSPARK_ROWS, "d_batch_top2");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_cf_piggy, (size_t)DSPARK_MAX_BLOCK * CF_PIGGY_STRIDE, "d_cf_piggy");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_blk_done, max_paths_or_slots, "d_blk_done");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = cudaMemset(im.d_blk_done, 0, max_paths_or_slots * sizeof(int));
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_local_top1, DSPARK_ROWS, "d_local_top1");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_global_top1, DSPARK_ROWS, "d_global_top1");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_markov_head_fp8, (size_t)im.vocab_shard * DSPARK_MARKOV_RANK, "d_markov_head_fp8");
    if (e != cudaSuccess) { im.free_all(); return e; }
    if (draft_opt_w54() && tp_size == 4 && draft_head4_enabled()) {
        e = im.alloc(&im.d_markov_packed, size_t((im.vocab_shard+15)&~15) * DSPARK_MARKOV_RANK,
                     "d_markov_packed");
        if (e != cudaSuccess) { im.free_all(); return e; }
    }
    e = im.alloc(&im.d_markov_head_scale, (size_t)im.vocab_shard * 8, "d_markov_head_scale");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_markov_sm_part, (size_t)MARKOV_GEMV_BLOCKS, "d_markov_sm_part");
    if (e != cudaSuccess) { im.free_all(); return e; }
    im.quantized_markov_src = nullptr;
    e = im.alloc(&im.d_cf_records, (size_t)DSPARK_CF_WORDS_MAX, "d_cf_records");
    if (e != cudaSuccess) { im.free_all(); return e; }
    if (cudaMallocHost(reinterpret_cast<void**>(&im.h_cf_records),
                       (size_t)DSPARK_CF_WORDS_MAX * sizeof(float)) != cudaSuccess) {
        im.free_all();
        return cudaErrorMemoryAllocation;
    }
    std::memset(im.h_cf_records, 0, (size_t)DSPARK_CF_WORDS_MAX * sizeof(float));
    if (cudaHostAlloc(reinterpret_cast<void**>(&im.h_spin_flag), 64,
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&im.d_spin_flag),
                                 im.h_spin_flag, 0) != cudaSuccess) {
        im.free_all();
        return cudaErrorMemoryAllocation;
    }
    *im.h_spin_flag = 0;
    im.spin_seq = 0;
    im.last_cf_nd = 0;
    im.last_cf_tp = 0;

    int least_prio = 0, greatest_prio = 0;
    cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    e = cudaStreamCreateWithPriority(&im.mhc_stream, cudaStreamNonBlocking, least_prio);
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = cudaEventCreateWithFlags(&im.ev_mhc_fork, cudaEventDisableTiming);
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = cudaEventCreateWithFlags(&im.ev_mhc_join, cudaEventDisableTiming);
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = cudaStreamCreateWithPriority(&im.shared_stream, cudaStreamNonBlocking, greatest_prio);
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = cudaEventCreateWithFlags(&im.ev_sh_fork, cudaEventDisableTiming);
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = cudaEventCreateWithFlags(&im.ev_sh_done, cudaEventDisableTiming);
    if (e != cudaSuccess) { im.free_all(); return e; }

    return cudaSuccess;
}

void DSparkTp3Drafter::shutdown() {
    if (!impl_) return;
    impl_->free_all();
}

cudaError_t DSparkTp3Drafter::reset(cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    Impl& im = *impl_;
    if (!im.d_out) return cudaSuccess;
    // Wave 15-B: reset the DSV41_DRAFT_DYN accepted-draft feedback on EVERY
    // request/prefix reset so 5-row vs 7-row graph selection cannot leak stale
    // state from a previous request on any rank.
    im.last_accepted = 0;
    im.last_cf_nd = 0;
    im.last_cf_tp = 0;
    // Reset only the tiny output buffer; the captured graph itself remains valid across resets.
    cudaError_t e = cudaMemsetAsync(im.d_out, 0, sizeof(DraftOut), s);
    if (e != cudaSuccess) return e;
    if (im.d_blk_done) {
        e = cudaMemsetAsync(im.d_blk_done, 0,
                            sizeof(int) * std::max(MARKOV_PATHS, DSPARK_BATCH_SLOTS), s);
        if (e != cudaSuccess) return e;
    }
    return cudaMemsetAsync(im.d_tok_ids, 0, (DSPARK_ROWS + 1) * sizeof(int32_t), s);
}

void DSparkTp3Drafter::set_accept_feedback(int accepted_drafts) {
    if (impl_) impl_->last_accepted = accepted_drafts > 0 ? accepted_drafts : 0;
}

cudaError_t DSparkTp3Drafter::seed_rings(const __nv_bfloat16* taps_15360,
                                         const ResidentModelWeights& model,
                                         NsaMhcState& nsa_state,
                                         Fp8GemmWorkspace& fp8_ws,
                                         int start_pos, int M, cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    if (M <= 0 || taps_15360 == nullptr) return cudaSuccess;
    Impl& im = *impl_;
    const int kept = std::min(M, WINDOW_SIZE);
    const int first = M - kept;
    const __nv_bfloat16* taps = taps_15360 + (size_t)first * 15360;

    SeedWeights55 main{}, kv{};
    const bool native = draft_b1_w55() && im.tp_size == 4 && kept <= 8 &&
                        w55_seed_weights(model, main, kv);
    const bool use_main_fp4 = w56_seed_fp4_enabled() && im.tp_size == 4 && kept <= 16 &&
                              model.dspark.main_proj.weight && model.dspark.main_proj.scale &&
                              model.dspark.main_proj.rows == HIDDEN_DIM &&
                              model.dspark.main_proj.cols == 3 * HIDDEN_DIM;
    // The solo path never uses the batched tap gather. Reuse that private
    // arena for the two quantizations in stream order, with no new storage.
    auto* q = reinterpret_cast<uint8_t*>(im.d_seed_taps);
    auto* qs = q + 8 * 3 * HIDDEN_DIM;
    static_assert(8 * NUM_MTP_LAYERS <= WINDOW_SIZE);
    cudaError_t e;
    if (use_main_fp4) {
        if (!im.main_proj_fp4.weight || im.main_proj_fp4_src != model.dspark.main_proj.weight) {
            v2_dec_fp4::free_mxfp4_dec_mat(im.main_proj_fp4);
            im.main_proj_fp4_src = nullptr;
            e = v2_dec_fp4::ensure_dec_fp4_attrs();
            if (e != cudaSuccess) return e;
            e = v2_dec_fp4::convert_fp8_to_mxfp4_dec(
                model.dspark.main_proj, im.main_proj_fp4, s, 1, "dspark.main_proj");
            if (e != cudaSuccess) return e;
            im.main_proj_fp4_src = model.dspark.main_proj.weight;
        }
        e = v2_dec_fp4::dec_fp4_gemm_bf16_out(
            im.main_proj_fp4, taps, im.d_seed_main_x, kept, 1, nullptr, s);
    } else if (native) {
        e = fp8_ws.quantize_act(taps, q, qs, kept, 3 * HIDDEN_DIM, s);
        if (e != cudaSuccess) return e;
        k_w55_seed<3*HIDDEN_DIM,HIDDEN_DIM><<<HIDDEN_DIM/32,128,0,s>>>(
            q, qs, main, im.d_seed_main_x, kept);
        e = cudaGetLastError();
    } else {
        e = fp8_ws.gemm_bf16_out(taps, model.dspark.main_proj, im.d_seed_main_x, kept, s);
    }
    if (e != cudaSuccess) return e;
    k_rmsnorm_rows_bf16<<<kept, 256, 0, s>>>(im.d_seed_main_x, model.dspark.main_norm,
                                             im.d_seed_main_x, kept, HIDDEN_DIM,
                                             RMS_NORM_EPS);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    if (native) {
        e = fp8_ws.quantize_act(im.d_seed_main_x, q, qs, kept, HIDDEN_DIM, s);
        if (e != cudaSuccess) return e;
        k_w55_seed<HIDDEN_DIM,HEAD_DIM><<<dim3(HEAD_DIM/32,NUM_MTP_LAYERS),128,0,s>>>(
            q, qs, kv, im.d_seed_kv, kept);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    for (int mtp_idx = 0; mtp_idx < NUM_MTP_LAYERS; ++mtp_idx) {
        const auto& attn = model.layers[NUM_LAYERS + mtp_idx].attn;
        __nv_bfloat16* ring = nsa_state.mtp_window_ring(mtp_idx);
        if (!ring) return cudaErrorInvalidValue;
        auto* projected = im.d_seed_kv;
        if (native) projected += mtp_idx * kept * HEAD_DIM;
        else {
            e = (mtp_idx == 0)
                ? fp8_ws.gemm_bf16_out(im.d_seed_main_x, attn.wkv, projected, kept, s)
                : fp8_ws.gemm_bf16_out_reuse(attn.wkv, projected, kept, s);
            if (e != cudaSuccess) return e;
        }
        k_norm_rope_fp8_store_ring<<<kept, 256, 0, s>>>(
            projected, attn.kv_norm, im.d_rope, ring, kept, start_pos + first, RMS_NORM_EPS);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::seed_rings_batch(int n_slots,
                                                 const int32_t* slot_banks,
                                                 const __nv_bfloat16* const* taps_ptrs,
                                                 const int32_t* start_pos,
                                                 const int32_t* accepted_rows,
                                                 const ResidentModelWeights& model,
                                                 NsaMhcState& nsa_state,
                                                 Fp8GemmWorkspace& fp8_ws,
                                                 cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    if (n_slots < 1 || n_slots > DSPARK_BATCH_SLOTS) return cudaErrorInvalidValue;
    if (!slot_banks || !taps_ptrs || !start_pos || !accepted_rows)
        return cudaErrorInvalidValue;
    Impl& im = *impl_;
    // Determine kept rows per slot and total rows to pack.
    int kept[DSPARK_BATCH_SLOTS] = {};
    int first[DSPARK_BATCH_SLOTS] = {};
    int off[DSPARK_BATCH_SLOTS] = {};
    int total = 0;
    for (int sl = 0; sl < n_slots; ++sl) {
        const int M = accepted_rows[sl];
        if (M <= 0) continue;
        if (!taps_ptrs[sl]) return cudaErrorInvalidValue;
        kept[sl] = std::min(M, WINDOW_SIZE);
        first[sl] = M - kept[sl];
        off[sl] = total;
        total += kept[sl];
    }
    if (total <= 0) return cudaSuccess;
    // Bit-exactness caveat: without the invariant Lt path the small-M GEMM
    // dispatcher changes kernel geometry across M buckets; fall back to the
    // per-slot path so results stay bit-identical. Live TP4 runs set
    // DSV41_INVARIANT_FP8=1 (verified 0-diff up to 8x7 packed rows).
    const bool inv = [] {
        const char* v = std::getenv("DSV41_INVARIANT_FP8");
        return v && v[0] == '1' && !v[1];
    }();
    if (!inv || total > WINDOW_SIZE || n_slots == 1) {
        for (int sl = 0; sl < n_slots; ++sl) {
            const int M = accepted_rows[sl];
            if (M <= 0) continue;
            cudaError_t e = seed_rings(taps_ptrs[sl], model, nsa_state, fp8_ws,
                                       start_pos[sl], M, s);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }
    if (!im.d_seed_taps || !im.d_seed_main_x || !im.d_seed_kv)
        return cudaErrorInvalidValue;
    // Gather accepted taps into one contiguous [total, 15360] buffer.
    for (int sl = 0; sl < n_slots; ++sl) {
        const int M = accepted_rows[sl];
        if (M <= 0) continue;
        const __nv_bfloat16* src = taps_ptrs[sl] + (size_t)first[sl] * 3 * HIDDEN_DIM;
        cudaError_t ce = cudaMemcpyAsync(
            im.d_seed_taps + (size_t)off[sl] * 3 * HIDDEN_DIM, src,
            (size_t)kept[sl] * 3 * HIDDEN_DIM * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, s);
        if (ce != cudaSuccess) return ce;
    }
    static const bool w69_batch_seed_fp4 = [] {
        const char* e = std::getenv("DSV41_W69_BATCH_SEED_FP4");
        return !(e && e[0] == '0' && !e[1]);
    }();
    const bool use_main_fp4_batch = w69_batch_seed_fp4 && w56_seed_fp4_enabled() &&
        im.tp_size == 4 && total <= 48 &&
        model.dspark.main_proj.weight && model.dspark.main_proj.scale &&
        model.dspark.main_proj.rows == HIDDEN_DIM &&
        model.dspark.main_proj.cols == 3 * HIDDEN_DIM;
    cudaError_t e = cudaSuccess;
    if (use_main_fp4_batch) {
        if (!im.main_proj_fp4.weight || im.main_proj_fp4_src != model.dspark.main_proj.weight) {
            v2_dec_fp4::free_mxfp4_dec_mat(im.main_proj_fp4);
            im.main_proj_fp4_src = nullptr;
            e = v2_dec_fp4::ensure_dec_fp4_attrs();
            if (e != cudaSuccess) return e;
            e = v2_dec_fp4::convert_fp8_to_mxfp4_dec(
                model.dspark.main_proj, im.main_proj_fp4, s, 1, "dspark.main_proj");
            if (e != cudaSuccess) return e;
            im.main_proj_fp4_src = model.dspark.main_proj.weight;
        }
        e = v2_dec_fp4::dec_fp4_gemm_bf16_out(
            im.main_proj_fp4, im.d_seed_taps, im.d_seed_main_x, total, 1, nullptr, s);
    } else {
        e = fp8_ws.gemm_bf16_out(im.d_seed_taps, model.dspark.main_proj,
                                 im.d_seed_main_x, total, s);
    }
    if (e != cudaSuccess) return e;
    k_rmsnorm_rows_bf16<<<total, 256, 0, s>>>(im.d_seed_main_x, model.dspark.main_norm,
                                              im.d_seed_main_x, total, HIDDEN_DIM,
                                              RMS_NORM_EPS);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    // Resolve each slot's three MTP window rings once.
    __nv_bfloat16* rings[DSPARK_BATCH_SLOTS * NUM_MTP_LAYERS] = {};
    const int saved_slot = nsa_state.selected_slot();
    for (int sl = 0; sl < n_slots; ++sl) {
        if (accepted_rows[sl] <= 0) continue;
        nsa_state.select_slot(slot_banks[sl]);
        for (int m = 0; m < NUM_MTP_LAYERS; ++m)
            rings[size_t(sl) * NUM_MTP_LAYERS + m] = nsa_state.mtp_window_ring(m);
    }
    nsa_state.select_slot(saved_slot);
    for (int mtp_idx = 0; mtp_idx < NUM_MTP_LAYERS; ++mtp_idx) {
        const int layer_id = NUM_LAYERS + mtp_idx;
        const LayerWeights& lw = model.layers[layer_id];
        e = (mtp_idx == 0)
            ? fp8_ws.gemm_bf16_out(im.d_seed_main_x, lw.attn.wkv, im.d_seed_kv, total, s)
            : fp8_ws.gemm_bf16_out_reuse(lw.attn.wkv, im.d_seed_kv, total, s);
        if (e != cudaSuccess) return e;
        for (int sl = 0; sl < n_slots; ++sl) {
            if (accepted_rows[sl] <= 0) continue;
            __nv_bfloat16* ring = rings[size_t(sl) * NUM_MTP_LAYERS + mtp_idx];
            if (!ring) return cudaErrorInvalidValue;
            k_norm_rope_fp8_store_ring<<<kept[sl], 256, 0, s>>>(
                im.d_seed_kv + (size_t)off[sl] * HEAD_DIM, lw.attn.kv_norm,
                im.d_rope, ring, kept[sl], start_pos[sl] + first[sl], RMS_NORM_EPS);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
    }
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::draft_block5(int32_t anchor_token, int anchor_pos,
                                           const __nv_bfloat16* anchor_tap_15360,
                                           const ResidentModelWeights& model,
                                           NsaMhcState& nsa_state,
                                           Fp8GemmWorkspace& fp8_ws,
                                           Mxfp4MoeWorkspace& moe_ws,
                                           Tp3RdmaComm& comm,
                                           int32_t out_tokens[DSPARK_MAX_BLOCK],
                                           float out_conf[DSPARK_MAX_BLOCK],
                                           cudaStream_t s,
                                           int32_t* out_top2_tokens,
                                           float* out_top2_gap,
                                           int32_t* out_top2_next,
                                           int32_t* out_top2_next2,
                                           int32_t* out_top2_next3,
                                           float* out_fork_gaps,
                                           int fork_depth, uint64_t seed, float temperature, bool use_svd,
                                           float* out_top1_prob, float* out_top2_prob) {
    if (!impl_ || fork_depth < 0 || fork_depth > FORK_DEPTH) return cudaErrorInvalidValue;
    if (anchor_token < 0 || anchor_token >= VOCAB_SIZE) return cudaErrorInvalidValue;
    if (anchor_pos < 1) return cudaErrorInvalidValue;
    (void)anchor_tap_15360;
    if (!out_tokens || !out_conf) return cudaErrorInvalidValue;
    if (anchor_pos + impl_->block_size >= impl_->rope_rows) return cudaErrorInvalidValue;
    Impl& im = *impl_;
    static const bool eager_mode = []() {
        const char* e = std::getenv("DSV41_DSPARK_EAGER");
        return e && std::atoi(e) != 0;
    }();

    const bool head4_cfg = draft_head4_enabled();
    const bool apply=use_svd && im.low_rank.ready() && !head4_cfg &&
                     (im.block_size <= LowRankHead::max_batch);
    if (im.fork_depth != fork_depth || im.apply_low_rank!=apply) {
        im.apply_low_rank=apply;
        im.destroy_graph();
        im.fork_depth = fork_depth;
    }
    // Wave 12-B DSV41_DRAFT_DYN: 5-row pass unless the previous verify accepted
    // at least dynL drafts, then 7 rows; in the short/linear regime run only
    // the primary Markov path (active_paths=1) cutting 22 path-passes -> 5..7.
    static const bool dyn_cfg = []() {
        const char* e = std::getenv("DSV41_DRAFT_DYN");
        return e && std::atoi(e) != 0;
    }();
    static const int dyn_after = []() {
        const char* e = std::getenv("DSV41_DRAFT_DYN");
        int v = e ? std::atoi(e) : 0;
        return v > 1 ? v : 2; // DSV41_DRAFT_DYN=1 -> threshold 2
    }();
    static const bool linear_cfg = []() {
        const char* e = std::getenv("DSV41_DRAFT_LINEAR");
        return e && std::atoi(e) != 0;
    }();
    // Wave 59: optional 3-tier dynamic drafting (DSV41_DRAFT_DYN_TIERS=5,7,15,
    // DSV41_DRAFT_DYN_THR=2,5, DSV41_DRAFT_DYN_PATHS=1,0,0 where 0 = full paths).
    // Caches all 3 CUDA graphs per slot (kRowGraphCache=4) with zero recapture.
    struct DynTierCfg {
        bool enabled = false;
        int rows[3] = {5, 7, 15};
        int thr_mid = 2;
        int thr_high = 5;
        int paths[3] = {1, 0, 0};
    };
    static const DynTierCfg dyn_tiers = []() {
        DynTierCfg c{};
        const char* te = std::getenv("DSV41_DRAFT_DYN_TIERS");
        if (te && *te) {
            int r0 = 0, r1 = 0, r2 = 0;
            if (std::sscanf(te, "%d,%d,%d", &r0, &r1, &r2) == 3 &&
                r0 >= 1 && r1 >= 1 && r2 >= 1) {
                c.enabled = true;
                c.rows[0] = r0; c.rows[1] = r1; c.rows[2] = r2;
            }
        }
        const char* he = std::getenv("DSV41_DRAFT_DYN_THR");
        if (he && *he) {
            int tm = 2, th = 5;
            if (std::sscanf(he, "%d,%d", &tm, &th) == 2 && tm >= 0 && th >= tm) {
                c.thr_mid = tm; c.thr_high = th;
            }
        }
        const char* pe = std::getenv("DSV41_DRAFT_DYN_PATHS");
        if (pe && *pe) {
            int p0 = 1, p1 = 0, p2 = 0;
            if (std::sscanf(pe, "%d,%d,%d", &p0, &p1, &p2) == 3) {
                c.paths[0] = p0; c.paths[1] = p1; c.paths[2] = p2;
            }
        }
        return c;
    }();
    const int active_B = im.block_size;
    int rows = active_B;
    int active_paths = fork_depth + 1;
    {
        const char* re = std::getenv("DSV41_DRAFT_ROWS");
        const int rfv = re ? std::atoi(re) : 0;
        if (rfv >= 5 && rfv <= active_B) {
            rows = rfv;
        } else if (dyn_tiers.enabled && active_B >= 5) {
            const int tier = (im.last_accepted < dyn_tiers.thr_mid) ? 0
                           : (im.last_accepted < dyn_tiers.thr_high) ? 1 : 2;
            rows = std::max(1, std::min(dyn_tiers.rows[tier], active_B));
            if (dyn_tiers.paths[tier] > 0) active_paths = dyn_tiers.paths[tier];
        } else if (dyn_cfg && active_B >= 5) {
            rows = (im.last_accepted >= dyn_after) ? active_B : 5;
            if (im.last_accepted < dyn_after) active_paths = 1;
        }
    }
    if (linear_cfg) active_paths = 1;
    // Wave 43C: decouple top-2 / fork-chain Markov path count from DYN rows.
    // DSV41_DRAFT_TREE_PATHS=1 keeps the full per-slot top-2 (computed on path
    // 0) with zero extra fork-path GEMV passes; 2/3/4 add 1/2/3 continuation
    // tokens per fork. Full 7-step draft savings on Spark 4: 0.63ms -> 0.25ms.
    static const int tree_paths_cfg = []() {
        const char* e = std::getenv("DSV41_DRAFT_TREE_PATHS");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    if (tree_paths_cfg > 0)
        active_paths = std::max(1, std::min(tree_paths_cfg, FORK_DEPTH + 1));
    // Wave 70: optional in-graph hop-1 top-2 Markov fusion (zero extra host sync/RDMA).
    // mode=1: always fuse hop-1 (active_paths >= 2); mode=2: fuse hop-1 when last_accepted >= 2.
    {
        const int f1 = w70_pctree_fuse1_mode();
        if (f1 > 0 && fork_depth >= 1 && (f1 == 1 || im.last_accepted >= 2))
            active_paths = std::max(active_paths, 2);
    }
    active_paths = std::max(1, std::min(active_paths, FORK_DEPTH + 1));

    const bool noise_on = temperature > 0.f;
    const int graph_slot = std::max(0, std::min(nsa_state.selected_slot(),
                                                DSparkTp3Drafter::Impl::kSlotGraphCache - 1));
    cudaGraphExec_t cached_exec = nullptr;
    if (!eager_mode) {
        const bool cap_same =
            im.cap_model == &model && im.cap_nsa == &nsa_state &&
            im.cap_fp8 == &fp8_ws && im.cap_moe == &moe_ws &&
            im.cap_comm == &comm && im.cap_v2_ring == im.v2_ring;
        bool rings_same = cap_same;
        if (rings_same) {
            for (int i = 0; i < NUM_MTP_LAYERS; ++i) {
                if (im.slot_cap_ring[graph_slot][i] != nsa_state.mtp_window_ring(i)) {
                    rings_same = false;
                    break;
                }
            }
        }
        const bool noise_same = (im.slot_graph_noise[graph_slot] == noise_on);
        cached_exec = noise_same ? im.find_slot_graph(graph_slot, rows) : nullptr;
        if (!cached_exec || !rings_same) {
            if (!rings_same || !noise_same) im.destroy_slot_graph(graph_slot);
            if (!cap_same) im.destroy_graph();
            cudaError_t e = im.build_graph(model, nsa_state, fp8_ws, moe_ws, comm, rows,
                                           s, noise_on, graph_slot);
            if (e != cudaSuccess) return e;
            cached_exec = im.find_slot_graph(graph_slot, rows);
        }
    }

    im.h_args_pinned->anchor_token = anchor_token;
    im.h_args_pinned->anchor_pos = anchor_pos;
    im.h_args_pinned->pad = active_paths; // Wave 12-B: active Markov paths (1..4)
    im.h_args_pinned->sync_seq = !eager_mode && w57_spin_sync() && im.h_spin_flag
                                     ? ++im.spin_seq : 0u;
    im.h_args_pinned->seed=seed;
    im.h_args_pinned->temperature=temperature;
    {
        const float* gc = dspark_gcouple_env();
        for (int j = 0; j < DSPARK_MAX_BLOCK; ++j) im.h_args_pinned->gcouple[j] = gc[j];
    }
    cudaError_t e = cudaSuccess;
    if (eager_mode) {
        e = cudaMemcpyAsync(im.d_args, im.h_args_pinned, sizeof(DraftArgs), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return e;
        e = im.ensure_head4(model.lm_head_tp, s);
        if (e != cudaSuccess) return e;
        e = im.ensure_draft_fp4(model, s);
        if (e != cudaSuccess) return e;
        e = im.ensure_markov_fp8(model, s);
        if (e != cudaSuccess) return e;
        im.last_rows = rows;
        e = im.launch_body(model, nsa_state, fp8_ws, moe_ws, comm, rows, s, noise_on);
    } else {
        if (!cached_exec) return cudaErrorInvalidValue;
        im.last_rows = rows;
        e = cudaGraphLaunch(cached_exec, s);
    }
    if (e != cudaSuccess) return e;

    if (head4_cfg && im.d_cf_records && im.h_cf_records) {
        const int nf = MAX_TP_WORLD * active_B * 4 + CF_CONF_TAIL;
        if (eager_mode) e = cudaMemcpyAsync(im.h_cf_records, im.d_cf_records,
                            (size_t)nf * sizeof(float),
                            cudaMemcpyDeviceToHost, s);
        if (e != cudaSuccess) return e;
        im.last_cf_nd = rows;
        im.last_cf_tp = im.tp_size;
    } else {
        im.last_cf_nd = 0;
        im.last_cf_tp = 0;
    }

    if (eager_mode) e = cudaMemcpyAsync(im.h_out_pinned, im.d_out, sizeof(DraftOut),
                        cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    if (!eager_mode && w57_spin_sync() && im.h_spin_flag) {
        const uint32_t target = im.spin_seq;
        uint32_t spins = 0;
        while (__atomic_load_n(im.h_spin_flag, __ATOMIC_ACQUIRE) != target) {
            if (!(++spins & 4095u)) {
                if (!comm.check_health()) return cudaErrorUnknown;
            }
        }
    } else {
        e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) return e;
    }

    if (rows < active_B) {
        for (int i = rows; i < active_B; ++i) {
            im.h_out_pinned->toks[i] = -1;
            im.h_out_pinned->conf[i] = 0.0f;
            im.h_out_pinned->conf_logit[i] = 0.0f;
            im.h_out_pinned->top2_toks[i] = -1;
            im.h_out_pinned->top2_gap[i] = 0.0f;
            im.h_out_pinned->top1_prob[i] = 0.0f;
            im.h_out_pinned->top2_prob[i] = 0.0f;
            for (int d = 0; d < FORK_DEPTH; ++d) {
                im.h_out_pinned->next[d][i] = -1;
                im.h_out_pinned->gaps[d][i] = 0.0f;
            }
        }
    }
    std::memcpy(out_tokens, im.h_out_pinned->toks, active_B * sizeof(int32_t));
    std::memcpy(out_conf, im.h_out_pinned->conf, active_B * sizeof(float));
    if (out_top2_tokens) std::memcpy(out_top2_tokens, im.h_out_pinned->top2_toks, active_B * sizeof(int32_t));
    if (out_top2_gap)    std::memcpy(out_top2_gap,    im.h_out_pinned->top2_gap,  active_B * sizeof(float));
    int32_t* next[FORK_DEPTH] = {out_top2_next, out_top2_next2, out_top2_next3};
    for (int d = 0; d < FORK_DEPTH; ++d) {
        if (next[d]) std::memcpy(next[d], im.h_out_pinned->next[d], active_B * sizeof(int32_t));
    }
    if (out_fork_gaps)
        for (int d = 0; d < FORK_DEPTH; ++d)
            std::memcpy(out_fork_gaps + d * active_B, im.h_out_pinned->gaps[d],
                        active_B * sizeof(float));
    if (out_top1_prob)
        std::memcpy(out_top1_prob, im.h_out_pinned->top1_prob, active_B * sizeof(float));
    if (out_top2_prob)
        std::memcpy(out_top2_prob, im.h_out_pinned->top2_prob, active_B * sizeof(float));
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::draft_block_batch(int n_slots,
                                                 const int32_t* anchor_tokens,
                                                 const int32_t* anchor_positions,
                                                 const int32_t* slot_banks,
                                                 int rows_per_slot,
                                                 const ResidentModelWeights& model,
                                                 NsaMhcState& nsa_state,
                                                 Fp8GemmWorkspace& fp8_ws,
                                                 Mxfp4MoeWorkspace& moe_ws,
                                                 Tp3RdmaComm& comm,
                                                 int32_t* out_tokens,
                                                 cudaStream_t s,
                                                 bool use_svd,
                                                 float* out_gaps,
                                                 int32_t* out_top2,
                                                 const uint64_t* slot_seeds,
                                                 const float* slot_temps) {
    if (!impl_) return cudaErrorInvalidValue;
    if (n_slots < 1 || n_slots > DSPARK_BATCH_SLOTS) return cudaErrorInvalidValue;
    if (rows_per_slot < 1 || rows_per_slot > DSPARK_MAX_BLOCK ||
        n_slots * rows_per_slot > DSPARK_ROWS)
        return cudaErrorInvalidValue;
    if (!anchor_tokens || !anchor_positions || !out_tokens) return cudaErrorInvalidValue;
    (void)use_svd;
    Impl& im = *impl_;
    if (!im.d_args || !im.d_out) return cudaErrorInvalidValue;
    for (int sl = 0; sl < n_slots; ++sl) {
        if (anchor_positions[sl] < 1) return cudaErrorInvalidValue;
        if (anchor_positions[sl] + rows_per_slot >= im.rope_rows)
            return cudaErrorInvalidValue;
    }
    // Populate device draft arguments (packed slot-major rows).
    im.h_args_pinned->anchor_token = anchor_tokens[0];
    im.h_args_pinned->anchor_pos = anchor_positions[0];
    im.h_args_pinned->pad = 1;
    im.h_args_pinned->seed = 0;
    im.h_args_pinned->temperature = 0.0f;
    im.h_args_pinned->batch_rows = rows_per_slot;
    im.h_args_pinned->batch_nslots = n_slots;
    {
        const float* gc = dspark_gcouple_env();
        for (int j = 0; j < DSPARK_MAX_BLOCK; ++j) im.h_args_pinned->gcouple[j] = gc[j];
    }
    bool any_noisy = false;
    for (int sl = 0; sl < DSPARK_BATCH_SLOTS; ++sl) {
        im.h_args_pinned->slot_anchor_tok[sl] = (sl < n_slots) ? anchor_tokens[sl] : 0;
        im.h_args_pinned->slot_anchor_pos[sl] = (sl < n_slots) ? anchor_positions[sl] : 0;
        im.h_args_pinned->slot_seed[sl] = (sl < n_slots && slot_seeds) ? slot_seeds[sl] : 0ull;
        const float st = (sl < n_slots && slot_temps) ? slot_temps[sl] : 0.0f;
        im.h_args_pinned->slot_temp[sl] = st;
        if (st > 0.0f) any_noisy = true;
    }
    for (int r = 0; r < DSPARK_ROWS; ++r) {
        im.h_args_pinned->row_tok[r] = 0;
        im.h_args_pinned->row_pos[r] = 0;
    }
    for (int sl = 0; sl < n_slots; ++sl) {
        for (int r = 0; r < rows_per_slot; ++r) {
            const int idx = sl * rows_per_slot + r;
            im.h_args_pinned->row_tok[idx] = (r == 0) ? anchor_tokens[sl] : DSPARK_NOISE_TOKEN;
            im.h_args_pinned->row_pos[idx] = anchor_positions[sl] + 1 + r;
        }
    }
    // Resolve each slot's three MTP window rings by selecting its bank briefly.
    const __nv_bfloat16* slot_rings[DSPARK_BATCH_SLOTS * NUM_MTP_LAYERS] = {};
    const int saved_slot = nsa_state.selected_slot();
    for (int sl = 0; sl < DSPARK_BATCH_SLOTS; ++sl) {
        for (int m = 0; m < NUM_MTP_LAYERS; ++m) im.h_args_pinned->slot_rings[sl][m] = nullptr;
    }
    for (int sl = 0; sl < n_slots; ++sl) {
        const int bank = slot_banks ? slot_banks[sl] : sl;
        nsa_state.select_slot(bank);
        for (int m = 0; m < NUM_MTP_LAYERS; ++m) {
            const __nv_bfloat16* rp = nsa_state.mtp_window_ring(m);
            slot_rings[size_t(sl) * NUM_MTP_LAYERS + m] = rp;
            im.h_args_pinned->slot_rings[sl][m] = rp;
        }
    }
    nsa_state.select_slot(saved_slot);
    cudaError_t e = cudaMemcpyAsync(im.d_args, im.h_args_pinned, sizeof(DraftArgs),
                                    cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    const bool head4_cfg = draft_head4_enabled();
    const bool apply = use_svd && im.low_rank.ready() && !head4_cfg &&
                       (im.block_size <= LowRankHead::max_batch);
    im.apply_low_rank = apply;
    im.last_rows = rows_per_slot;
    const char* eager_env = std::getenv("DSV41_DSPARK_BATCH_EAGER");
    const bool batch_eager = eager_env && std::atoi(eager_env) != 0;
    if (batch_eager) {
        // Match build_graph's one-time weight prep (head4 MXFP4, Markov FP8
        // quantization, selective draft MXFP4) so batch drafting works on the
        // very first request before any single-stream draft_block5 capture.
        e = im.ensure_head4(model.lm_head_tp, s);
        if (e != cudaSuccess) return e;
        e = im.ensure_markov_fp8(model, s);
        if (e != cudaSuccess) return e;
        e = im.ensure_draft_fp4(model, s);
        if (e != cudaSuccess) return e;
        e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) return e;
        e = im.launch_body_batch(model, nsa_state, fp8_ws, moe_ws, comm, n_slots,
                                 rows_per_slot, slot_rings, s, any_noisy);
        if (e != cudaSuccess) return e;
    } else {
        const bool cap_same = im.bcap_model == &model && im.bcap_nsa == &nsa_state &&
            im.bcap_fp8 == &fp8_ws && im.bcap_moe == &moe_ws && im.bcap_comm == &comm &&
            im.bcap_ring == im.v2_ring;
        if (!cap_same) im.destroy_batch_graphs();
        const bool dyn_rings = w70_draft_dyn_rings_enabled();
        Impl::BatchGraphEntry* hit = nullptr;
        for (auto& ent : im.batch_graphs) {
            if (ent.n_slots != n_slots || ent.rows != rows_per_slot ||
                ent.noisy != any_noisy || ent.dyn_rings != dyn_rings) continue;
            if (dyn_rings) { hit = &ent; break; }
            bool eq = true;
            for (int sl = 0; sl < n_slots && eq; ++sl) {
                const int bank = slot_banks ? slot_banks[sl] : sl;
                if (ent.banks[sl] != bank) { eq = false; break; }
                for (int m = 0; m < NUM_MTP_LAYERS; ++m)
                    if (ent.rings[sl][m] != slot_rings[size_t(sl) * NUM_MTP_LAYERS + m]) {
                        eq = false; break;
                    }
            }
            if (eq) { hit = &ent; break; }
        }
        if (!hit) {
            e = im.ensure_head4(model.lm_head_tp, s);
            if (e != cudaSuccess) return e;
            e = im.ensure_markov_fp8(model, s);
            if (e != cudaSuccess) return e;
            e = im.ensure_draft_fp4(model, s);
            if (e != cudaSuccess) return e;
            e = cudaStreamSynchronize(s);
            if (e != cudaSuccess) return e;
            const size_t max_bgraphs = dyn_rings ? 64u : 16u;
            if (im.batch_graphs.size() >= max_bgraphs) {
                size_t lru = 0;
                for (size_t i = 1; i < im.batch_graphs.size(); ++i)
                    if (im.batch_graphs[i].last_use < im.batch_graphs[lru].last_use) lru = i;
                if (im.batch_graphs[lru].exec) cudaGraphExecDestroy(im.batch_graphs[lru].exec);
                im.batch_graphs.erase(im.batch_graphs.begin() + lru);
            }
            e = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
            if (e != cudaSuccess) return e;
            e = im.launch_body_batch(model, nsa_state, fp8_ws, moe_ws, comm, n_slots,
                                     rows_per_slot, dyn_rings ? nullptr : slot_rings, s, any_noisy);
            cudaGraph_t g = nullptr;
            cudaError_t end_err = cudaStreamEndCapture(s, &g);
            if (e != cudaSuccess) { if (g) cudaGraphDestroy(g); return e; }
            if (end_err != cudaSuccess) { if (g) cudaGraphDestroy(g); return end_err; }
            cudaGraphExec_t exec = nullptr;
            cudaError_t inst_err = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
            cudaGraphDestroy(g);
            if (inst_err != cudaSuccess) return inst_err;
            Impl::BatchGraphEntry ent;
            ent.n_slots = n_slots;
            ent.rows = rows_per_slot;
            ent.noisy = any_noisy;
            ent.dyn_rings = dyn_rings;
            for (int sl = 0; sl < n_slots; ++sl) {
                ent.banks[sl] = slot_banks ? slot_banks[sl] : sl;
                for (int m = 0; m < NUM_MTP_LAYERS; ++m)
                    ent.rings[sl][m] = slot_rings[size_t(sl) * NUM_MTP_LAYERS + m];
            }
            ent.exec = exec;
            ent.last_use = 0;
            im.batch_graphs.push_back(ent);
            im.bcap_model = &model; im.bcap_nsa = &nsa_state; im.bcap_fp8 = &fp8_ws;
            im.bcap_moe = &moe_ws; im.bcap_comm = &comm; im.bcap_ring = im.v2_ring;
            hit = &im.batch_graphs.back();
        }
        hit->last_use = ++im.batch_graph_clock;
        e = cudaMemcpyAsync(im.d_args, im.h_args_pinned, sizeof(DraftArgs),
                            cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return e;
        e = cudaGraphLaunch(hit->exec, s);
        if (e != cudaSuccess) return e;
    }
    e = cudaMemcpyAsync(im.h_out_pinned->toks, im.d_batch_toks,
                        (size_t)n_slots * rows_per_slot * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    if (out_gaps) {
        e = cudaMemcpyAsync(im.h_out_pinned->top2_gap, im.d_batch_gaps,
                            (size_t)n_slots * rows_per_slot * sizeof(float),
                            cudaMemcpyDeviceToHost, s);
        if (e != cudaSuccess) return e;
    }
    if (out_top2) {
        e = cudaMemcpyAsync(im.h_out_pinned->top2_toks, im.d_batch_top2,
                            (size_t)n_slots * rows_per_slot * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, s);
        if (e != cudaSuccess) return e;
    }
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    std::memcpy(out_tokens, im.h_out_pinned->toks,
                (size_t)n_slots * rows_per_slot * sizeof(int32_t));
    if (out_gaps)
        std::memcpy(out_gaps, im.h_out_pinned->top2_gap,
                    (size_t)n_slots * rows_per_slot * sizeof(float));
    if (out_top2)
        std::memcpy(out_top2, im.h_out_pinned->top2_toks,
                    (size_t)n_slots * rows_per_slot * sizeof(int32_t));
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::ensure_seed_overlap_ready(int max_banks) {
    (void)max_banks;
    if (!impl_) return cudaErrorInvalidValue;
    Impl& im = *impl_;
    if (!im.seed_fp8_ws_ready) {
        cudaError_t e = im.seed_fp8_ws.init(WINDOW_SIZE, 15360, HIDDEN_DIM);
        if (e != cudaSuccess) return e;
        im.seed_fp8_ws_ready = true;
    }
    if (!im.d_seed_scratch) {
        cudaError_t e = im.alloc(&im.d_seed_scratch,
                                 (size_t)NUM_MTP_LAYERS * WINDOW_SIZE * HEAD_DIM,
                                 "d_seed_scratch");
        if (e != cudaSuccess) return e;
    }
    if (!im.d_seed_items) {
        cudaError_t e = im.alloc(&im.d_seed_items, (size_t)WINDOW_SIZE * 2, "d_seed_items");
        if (e != cudaSuccess) return e;
    }
    if (!im.h_seed_items) {
        cudaError_t e = cudaMallocHost(reinterpret_cast<void**>(&im.h_seed_items),
                                       (size_t)WINDOW_SIZE * 2 * sizeof(SeedScatterItem));
        if (e != cudaSuccess) return e;
    }
    if (!im.seed_stream) {
        cudaError_t e = cudaStreamCreateWithFlags(&im.seed_stream, cudaStreamNonBlocking);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

__nv_bfloat16* DSparkTp3Drafter::seed_scratch_buf() const {
    return impl_ ? impl_->d_seed_scratch : nullptr;
}

cudaStream_t DSparkTp3Drafter::seed_overlap_stream() const {
    return impl_ ? impl_->seed_stream : nullptr;
}

// Wave 70: thread-local toggle set only during batch post-accept selective seed
// so seed_scratch reuses im.main_proj_fp4 (41.8 MB vs 78.6 MB) on B>=2 while B=1 stays FP8/FP8H.
thread_local bool dsv41_w70_seed_use_fp4 = false;

cudaError_t DSparkTp3Drafter::seed_scratch(const __nv_bfloat16* taps_15360,
                                           const ResidentModelWeights& model,
                                           __nv_bfloat16* out_scratch,
                                           int M, cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    if (M <= 0 || !taps_15360) return cudaSuccess;
    if (M > WINDOW_SIZE) return cudaErrorInvalidValue;
    Impl& im = *impl_;
    if (!im.seed_fp8_ws_ready || !out_scratch || !im.d_seed_main_x) return cudaErrorNotReady;
    im.seed_model = &model;
    static const bool w69_batch_seed_fp4 = [] {
        const char* e = std::getenv("DSV41_W69_BATCH_SEED_FP4");
        return !(e && e[0] == '0' && !e[1]);
    }();
    const bool use_fp4_main = dsv41_w70_seed_use_fp4 && w69_batch_seed_fp4 &&
        w56_seed_fp4_enabled() && im.tp_size == 4 && M <= 48 &&
        model.dspark.main_proj.weight && model.dspark.main_proj.scale &&
        model.dspark.main_proj.rows == HIDDEN_DIM &&
        model.dspark.main_proj.cols == 3 * HIDDEN_DIM;
    SeedWeights55 main{}, kv{};
    const bool native = !use_fp4_main && draft_b1_w55() && im.tp_size == 4 && M <= 8 &&
                        w55_seed_weights(model, main, kv);
    cudaError_t e;
    if (use_fp4_main) {
        if (!im.main_proj_fp4.weight || im.main_proj_fp4_src != model.dspark.main_proj.weight) {
            v2_dec_fp4::free_mxfp4_dec_mat(im.main_proj_fp4);
            im.main_proj_fp4_src = nullptr;
            e = v2_dec_fp4::ensure_dec_fp4_attrs();
            if (e != cudaSuccess) return e;
            e = v2_dec_fp4::convert_fp8_to_mxfp4_dec(
                model.dspark.main_proj, im.main_proj_fp4, s, 1, "dspark.main_proj");
            if (e != cudaSuccess) return e;
            im.main_proj_fp4_src = model.dspark.main_proj.weight;
        }
        e = v2_dec_fp4::dec_fp4_gemm_bf16_out(
            im.main_proj_fp4, taps_15360, im.d_seed_main_x, M, 1, nullptr, s);
    } else if (native) {
        auto* q = im.seed_fp8_ws.act_fp8_buf();
        auto* qs = im.seed_fp8_ws.act_scale_buf();
        e = im.seed_fp8_ws.quantize_act(taps_15360, q, qs, M, 3 * HIDDEN_DIM, s);
        if (e != cudaSuccess) return e;
        k_w55_seed<3*HIDDEN_DIM,HIDDEN_DIM><<<HIDDEN_DIM/32,128,0,s>>>(
            q, qs, main, im.d_seed_main_x, M);
        e = cudaGetLastError();
    } else {
        e = im.seed_fp8_ws.gemm_bf16_out(taps_15360, model.dspark.main_proj,
                                         im.d_seed_main_x, M, s);
    }
    if (e != cudaSuccess) return e;
    k_rmsnorm_rows_bf16<<<M, 256, 0, s>>>(im.d_seed_main_x, model.dspark.main_norm,
                                          im.d_seed_main_x, M, HIDDEN_DIM, RMS_NORM_EPS);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (native) {
        auto* q = im.seed_fp8_ws.act_fp8_buf();
        auto* qs = im.seed_fp8_ws.act_scale_buf();
        e = im.seed_fp8_ws.quantize_act(im.d_seed_main_x, q, qs, M, HIDDEN_DIM, s);
        if (e != cudaSuccess) return e;
        k_w55_seed<HIDDEN_DIM,HEAD_DIM><<<dim3(HEAD_DIM/32,NUM_MTP_LAYERS),128,0,s>>>(
            q, qs, kv, out_scratch, M);
        return cudaGetLastError();
    }
    for (int mtp_idx = 0; mtp_idx < NUM_MTP_LAYERS; ++mtp_idx) {
        const LayerWeights& lw = model.layers[NUM_LAYERS + mtp_idx];
        __nv_bfloat16* dst = out_scratch + (size_t)mtp_idx * M * HEAD_DIM;
        e = (mtp_idx == 0)
            ? im.seed_fp8_ws.gemm_bf16_out(im.d_seed_main_x, lw.attn.wkv, dst, M, s)
            : im.seed_fp8_ws.gemm_bf16_out_reuse(lw.attn.wkv, dst, M, s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::scatter_seed_scratch_batch(const __nv_bfloat16* scratch,
                                                         const SeedScatterItem* h_items,
                                                         int n_items,
                                                         int M_total,
                                                         NsaMhcState& nsa_state,
                                                         cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    if (n_items <= 0) return cudaSuccess;
    if (!scratch || !h_items || n_items > WINDOW_SIZE * 2 || M_total <= 0)
        return cudaErrorInvalidValue;
    Impl& im = *impl_;
    if (!im.d_seed_items || !im.h_seed_items || !im.d_rope) return cudaErrorNotReady;
    std::memcpy(im.h_seed_items, h_items, (size_t)n_items * sizeof(SeedScatterItem));
    cudaError_t e = cudaMemcpyAsync(im.d_seed_items, im.h_seed_items,
                                    (size_t)n_items * sizeof(SeedScatterItem),
                                    cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    SeedRingTable rings{};
    const int saved_slot = nsa_state.selected_slot();
    bool seen[8] = {};
    for (int i = 0; i < n_items; ++i) {
        const int b = h_items[i].bank;
        if (b < 0 || b >= 8 || seen[b]) continue;
        seen[b] = true;
        nsa_state.select_slot(b);
        for (int m = 0; m < NUM_MTP_LAYERS; ++m)
            rings.r[b][m] = nsa_state.mtp_window_ring(m);
    }
    nsa_state.select_slot(saved_slot);
    if (!im.seed_model) return cudaErrorNotReady;
    SeedNormTable norms{};
    for (int m = 0; m < NUM_MTP_LAYERS; ++m)
        norms.w[m] = im.seed_model->layers[NUM_LAYERS + m].attn.kv_norm;
    dim3 grid(n_items, NUM_MTP_LAYERS);
    k_norm_rope_fp8_scatter_ring<<<grid, 256, 0, s>>>(
        scratch, im.d_seed_items, n_items, M_total, rings, norms, im.d_rope, RMS_NORM_EPS);
    return cudaGetLastError();
}

cudaError_t DSparkTp3Drafter::push_provisional_rings(int anchor_pos, NsaMhcState& nsa_state, cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    __nv_bfloat16* r0 = nsa_state.mtp_window_ring(0);
    __nv_bfloat16* r1 = nsa_state.mtp_window_ring(1);
    __nv_bfloat16* r2 = nsa_state.mtp_window_ring(2);
    if (!r0 || !r1 || !r2) return cudaErrorInvalidValue;
    const int rows = impl_->last_rows;
    impl_->prov_rows = rows;
    k_push_pop_provisional_ring<<<dim3(NUM_MTP_LAYERS, rows), 256, 0, s>>>(
        r0, r1, r2, impl_->d_kv, impl_->d_saved_ring, anchor_pos + 1, 0, rows);
    return cudaGetLastError();
}

cudaError_t DSparkTp3Drafter::pop_provisional_rings(int anchor_pos, NsaMhcState& nsa_state, cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    __nv_bfloat16* r0 = nsa_state.mtp_window_ring(0);
    __nv_bfloat16* r1 = nsa_state.mtp_window_ring(1);
    __nv_bfloat16* r2 = nsa_state.mtp_window_ring(2);
    if (!r0 || !r1 || !r2) return cudaErrorInvalidValue;
    const int rows = impl_->prov_rows;
    k_push_pop_provisional_ring<<<dim3(NUM_MTP_LAYERS, rows), 256, 0, s>>>(
        r0, r1, r2, impl_->d_kv, impl_->d_saved_ring, anchor_pos + 1, 1, rows);
    return cudaGetLastError();
}


cudaError_t DSparkTp3Drafter::query_pctree_markov(int n_queries,
                                                  const int32_t* rows,
                                                  const int32_t* parent_toks,
                                                  int32_t* out_top1,
                                                  float* out_gap,
                                                  int32_t* out_top2,
                                                  float* out_top1_logit,
                                                  Tp3RdmaComm& comm,
                                                  cudaStream_t s) {
    if (!impl_ || n_queries < 1 || n_queries > 8 || !rows || !parent_toks)
        return cudaErrorInvalidValue;
    Impl& im = *impl_;
    if (!im.d_base_logits || !im.d_markov_head_scale || !im.d_gemv_partials ||
        !im.d_blk_done || !im.d_allgather_top2 || !im.cap_model)
        return cudaErrorNotReady;
    PctreeQueryBatch qb{};
    qb.n = n_queries;
    for (int i = 0; i < n_queries; ++i) {
        if (rows[i] < 0 || rows[i] >= im.last_rows ||
            parent_toks[i] < 0 || parent_toks[i] >= VOCAB_SIZE)
            return cudaErrorInvalidValue;
        qb.row[i] = rows[i];
        qb.parent[i] = parent_toks[i];
    }
    const int blocks = markov_gemv_blocks();
    const float temp = im.h_args_pinned ? im.h_args_pinned->temperature : 0.f;
    const bool use_packed = (im.d_markov_packed != nullptr);
    const uint8_t* head = use_packed ? im.d_markov_packed : im.d_markov_head_fp8;
    if (!head) return cudaErrorNotReady;
    if (use_packed) {
        k_pctree_markov_batch_w66<true><<<blocks, 256, 0, s>>>(
            qb, temp, im.d_gumbel, im.d_base_logits, im.vocab_shard,
            im.cap_model->dspark.markov_embed, head, im.d_markov_head_scale,
            im.tp_rank, im.tp_size, im.valid_rows_shard, im.vocab_offset,
            im.d_gemv_partials, im.d_blk_done, im.d_allgather_top2);
    } else {
        k_pctree_markov_batch_w66<false><<<blocks, 256, 0, s>>>(
            qb, temp, im.d_gumbel, im.d_base_logits, im.vocab_shard,
            im.cap_model->dspark.markov_embed, head, im.d_markov_head_scale,
            im.tp_rank, im.tp_size, im.valid_rows_shard, im.vocab_offset,
            im.d_gemv_partials, im.d_blk_done, im.d_allgather_top2);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    const int nf = n_queries * 4 * im.tp_size;
    if (im.v2_ring) {
        im.v2_ring->allreduce_f32(im.d_allgather_top2, im.d_allgather_top2, nf, s);
        e = cudaGetLastError();
    } else {
        e = comm.allreduce_f32_inplace(im.d_allgather_top2, nf, s);
    }
    if (e != cudaSuccess) return e;
    float h_buf[8 * 4 * MAX_TP_WORLD] = {};
    e = cudaMemcpyAsync(h_buf, im.d_allgather_top2, (size_t)nf * sizeof(float),
                        cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    for (int i = 0; i < n_queries; ++i) {
        int32_t t1 = -1, t2 = -1;
        float l1 = -1e30f, l2 = -1e30f;
        const float* base = h_buf + i * 4 * im.tp_size;
        for (int r = 0; r < im.tp_size; ++r) {
            auto push = [&](float lg, int32_t id) {
                if (id < 0 || id >= VOCAB_SIZE) return;
                if (lg > l1 || (lg == l1 && id < t1)) { l2 = l1; t2 = t1; l1 = lg; t1 = id; }
                else if (id != t1 && (lg > l2 || (lg == l2 && id < t2))) { l2 = lg; t2 = id; }
            };
            push(base[4 * r + 0], int32_t(base[4 * r + 1]));
            push(base[4 * r + 2], int32_t(base[4 * r + 3]));
        }
        if (out_top1) out_top1[i] = t1;
        if (out_top2) out_top2[i] = t2;
        if (out_gap) out_gap[i] = (t2 >= 0) ? (l1 - l2) : 10.f;
        if (out_top1_logit) out_top1_logit[i] = l1;
    }
    return cudaSuccess;
}

} // namespace aldrise_dsv41
