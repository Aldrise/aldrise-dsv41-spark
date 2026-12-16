// ALDRISE Engine DSV41 — Module 7b: CUDA-Graph TP=3 DSpark Drafter
// Implements DSparkTp3Drafter (include/dsv41_aldrise.cuh Section 11).
//
// Exact DeepSeek-V4.1-Flash-1214 DSpark speculative drafting path:
//   * seed_rings: backbone taps -> main_proj/main_norm -> per-MTP-layer wkv/kv_norm ->
//     standard RoPE (compress_ratio 0, theta 10000, last 64 dims) -> UE8M0 block-32 FP8
//     grid rounding -> 128-slot MTP KV ring write.
//   * draft_block5: one persistent device-argument-driven CUDA graph containing:
//       Step A: seed anchor tap into MTP 0..2 rings at anchor_pos % 128 (RoPE at anchor_pos)
//       Step B: embed [anchor, noise x4] -> 4 HCA copies + identity pre_mix
//       Step C: MTP layers 40,41,42 (mHC attn -> DSparkAttention TP=3 -> mHC ffn -> TP=3 MoE)
//       Step D: forward_head (unnormed hc_pre for confidence, normed fp8 lm_head,
//               fused Markov GEMV+bias+local Top-1 argmax, comm allmax_top1,
//               confidence_proj + sigmoid) -> single 40-byte D2H copy.

#include "dsv41_aldrise.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace aldrise_dsv41 {

namespace {

static constexpr int DSPARK_ROWS = DSPARK_BLOCK_SIZE; // 5
static constexpr int MARKOV_GEMV_BLOCKS = 128;
static constexpr int MARKOV_WARPS_PER_BLOCK = 8;
static constexpr int MARKOV_PARTIALS = MARKOV_GEMV_BLOCKS * MARKOV_WARPS_PER_BLOCK; // 1024

struct alignas(16) DraftArgs {
    const __nv_bfloat16* anchor_tap; // [15360]
    int32_t anchor_token;
    int32_t anchor_pos;
    int32_t pad;
};

struct DraftOut {
    int32_t toks[DSPARK_ROWS];
    float   conf[DSPARK_ROWS];
    int32_t top2_toks[DSPARK_ROWS];
    float   top2_gap[DSPARK_ROWS];
    int32_t top2_next[DSPARK_ROWS];
};
static_assert(sizeof(DraftOut) == DSPARK_ROWS * 20, "DraftOut must pack DSPARK_ROWS tokens + conf + top2");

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
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = __bfloat162float(srow[i]);
        sum += v * v;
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
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            drow[i] = __float2bfloat16_rn(__bfloat162float(srow[i]) * inv_rms * __bfloat162float(weight[i]));
        }
        return;
    }
    for (int i = threadIdx.x; i < HEAD_DIM; i += blockDim.x) {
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
                                            int first_pos, int is_pop) {
    const int mtp = blockIdx.x; // 0..2
    const int r   = blockIdx.y; // 0..DSPARK_ROWS-1
    if (mtp >= NUM_MTP_LAYERS || r >= DSPARK_ROWS) return;
    __nv_bfloat16* ring = (mtp == 0) ? ring0 : ((mtp == 1) ? ring1 : ring2);
    const int slot = (first_pos + r) & (WINDOW_SIZE - 1);
    const size_t flat = ((size_t)mtp * DSPARK_ROWS + r) * HEAD_DIM;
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
    const int tok = (row == 0) ? args->anchor_token : DSPARK_NOISE_TOKEN;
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
        for (int i = 1; i <= DSPARK_ROWS; ++i) tok_ids[i] = 0;
    }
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
                                     int heads, float scale) {
    const int r = blockIdx.x / heads;
    const int h = blockIdx.x - r * heads;
    if (r >= DSPARK_ROWS) return;

    const int anchor_pos = dyn_pos ? dyn_pos[0] : 0;
    int n_valid = anchor_pos + 1;
    if (n_valid > WINDOW_SIZE) n_valid = WINDOW_SIZE;
    if (n_valid < 0) n_valid = 0;
    const int draft_vis = (r < 5 && DSPARK_ROWS > 5) ? 5 : DSPARK_ROWS;
    const int total_kv = n_valid + draft_vis;

    __shared__ float s_q[HEAD_DIM];
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        s_q[d] = __bfloat162float(q[((size_t)r * heads + h) * HEAD_DIM + d]);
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
        float kv[16];
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const float v = __bfloat162float(krow[lane * 16 + d]);
            kv[d] = v;
            dot += qv[d] * v;
        }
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
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        float num = 0.0f;
        for (int w = 0; w < nwarps; ++w) num += s_acc[w][d] * s_w[w];
        orow[d] = __float2bfloat16_rn(num / denom);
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
__global__ __launch_bounds__(256)
void k_markov_gemv_argmax(const float* __restrict__ base_row,
                          const __nv_bfloat16* __restrict__ markov_embed,
                          const uint8_t* __restrict__ markov_head_fp8,
                          const float* __restrict__ markov_head_scale,
                          int32_t* __restrict__ tok_ids,
                          int step_i, int tp_rank, int tp_size,
                          int valid_rows, int vocab_offset,
                          __nv_bfloat16* __restrict__ save_emb,
                          Top1Pair* __restrict__ partials2,
                          int* __restrict__ blk_done,
                          float* __restrict__ allgather_buf,
                          DraftOut* __restrict__ out) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int blk32 = lane >> 2;
    const int wid = tid >> 5;
    const int gwarp = blockIdx.x * MARKOV_WARPS_PER_BLOCK + wid;
    const int total_warps = gridDim.x * MARKOV_WARPS_PER_BLOCK;

    __shared__ float s_emb[8][32];
    __shared__ int s_tok;
    if (tid == 0) {
        int32_t tok = 0;
        if (step_i == 0) {
            tok = tok_ids[0];
        } else {
            int32_t tok2 = 0;
            float gap = 1e9f;
            tok = decode_global_top2(allgather_buf, tp_size, &tok2, &gap);
            if (blockIdx.x == 0) {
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
        if (blockIdx.x == 0) save_emb[tid] = erow[tid];
    }
    __syncthreads();

    const float e0 = s_emb[0][lane], e1 = s_emb[1][lane], e2 = s_emb[2][lane], e3 = s_emb[3][lane];
    const float e4 = s_emb[4][lane], e5 = s_emb[5][lane], e6 = s_emb[6][lane], e7 = s_emb[7][lane];

    Top1Pair best1{-INFINITY, 0x7fffffff};
    Top1Pair best2{-INFINITY, 0x7fffffff};

    for (int v = gwarp; v < valid_rows; v += total_warps) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(
            markov_head_fp8 + (size_t)v * DSPARK_MARKOV_RANK + lane * 8));
        const __nv_fp8_storage_t b0 = static_cast<__nv_fp8_storage_t>(qv.x & 0xffu);
        const __nv_fp8_storage_t b1 = static_cast<__nv_fp8_storage_t>((qv.x >> 8) & 0xffu);
        const __nv_fp8_storage_t b2 = static_cast<__nv_fp8_storage_t>((qv.x >> 16) & 0xffu);
        const __nv_fp8_storage_t b3 = static_cast<__nv_fp8_storage_t>((qv.x >> 24) & 0xffu);
        const __nv_fp8_storage_t b4 = static_cast<__nv_fp8_storage_t>(qv.y & 0xffu);
        const __nv_fp8_storage_t b5 = static_cast<__nv_fp8_storage_t>((qv.y >> 8) & 0xffu);
        const __nv_fp8_storage_t b6 = static_cast<__nv_fp8_storage_t>((qv.y >> 16) & 0xffu);
        const __nv_fp8_storage_t b7 = static_cast<__nv_fp8_storage_t>((qv.y >> 24) & 0xffu);
        float dot = 0.0f;
        dot += __half2float(__half(__nv_cvt_fp8_to_halfraw(b0, __NV_E4M3))) * e0;
        dot += __half2float(__half(__nv_cvt_fp8_to_halfraw(b1, __NV_E4M3))) * e1;
        dot += __half2float(__half(__nv_cvt_fp8_to_halfraw(b2, __NV_E4M3))) * e2;
        dot += __half2float(__half(__nv_cvt_fp8_to_halfraw(b3, __NV_E4M3))) * e3;
        dot += __half2float(__half(__nv_cvt_fp8_to_halfraw(b4, __NV_E4M3))) * e4;
        dot += __half2float(__half(__nv_cvt_fp8_to_halfraw(b5, __NV_E4M3))) * e5;
        dot += __half2float(__half(__nv_cvt_fp8_to_halfraw(b6, __NV_E4M3))) * e6;
        dot += __half2float(__half(__nv_cvt_fp8_to_halfraw(b7, __NV_E4M3))) * e7;
        dot *= __ldg(markov_head_scale + (size_t)v * 8 + blk32);
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            Top1Pair c{base_row[v] + dot, vocab_offset + v};
            push_top2(best1, best2, c);
        }
    }
    if (lane == 0) {
        partials2[2 * gwarp + 0] = best1;
        partials2[2 * gwarp + 1] = best2;
    }
    __syncthreads();
    __threadfence();

    __shared__ int s_is_last;
    if (tid == 0) {
        s_is_last = (atomicAdd(blk_done, 1) == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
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

static constexpr int DSPARK_BRANCH_SLOTS = 2;

__global__ void k_confidence(const __nv_bfloat16* __restrict__ x_unnorm,
                             const __nv_bfloat16* __restrict__ markov_embeds,
                             const __nv_bfloat16* __restrict__ proj,
                             const float* __restrict__ allgather_buf,
                             int32_t* __restrict__ tok_ids,
                             int tp_size,
                             DraftOut* __restrict__ out, int rows) {
    const int row = blockIdx.x;
    if (row == 0 && threadIdx.x == 0) {
        int32_t tok2 = 0;
        float gap = 1e9f;
        const int32_t tok1 = decode_global_top2(allgather_buf, tp_size, &tok2, &gap);
        const int last = rows - 1;
        tok_ids[rows] = tok1;
        out->toks[last] = tok1;
        out->top2_toks[last] = tok2;
        out->top2_gap[last] = gap;
    }
    if (row >= rows) return;
    float sum = 0.0f;
    const __nv_bfloat16* xr = x_unnorm + (size_t)row * HIDDEN_DIM;
    for (int d = threadIdx.x; d < HIDDEN_DIM; d += blockDim.x) {
        sum += __bfloat162float(xr[d]) * __bfloat162float(proj[d]);
    }
    const __nv_bfloat16* mr = markov_embeds + (size_t)row * DSPARK_MARKOV_RANK;
    if (threadIdx.x < DSPARK_MARKOV_RANK) {
        sum += __bfloat162float(mr[threadIdx.x]) *
               __bfloat162float(proj[HIDDEN_DIM + threadIdx.x]);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    __shared__ float smem[32];
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) out->conf[row] = 1.0f / (1.0f + expf(-v));
    }
}

} // namespace

// ----------------------------------------------------------------------------
// Impl
// ----------------------------------------------------------------------------
struct DSparkTp3Drafter::Impl {
    int tp_rank = 0;
    int tp_size = 3;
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
    float* d_rope = nullptr; // [rope_rows, 64] cos[32], sin[32]

    // seed_rings scratch (up to 128 rows)
    __nv_bfloat16* d_seed_main_x = nullptr; // [128, 5120]
    __nv_bfloat16* d_seed_kv = nullptr;     // [128, 512]

    // graph scratch
    __nv_bfloat16* d_fetch_tap = nullptr;     // [15360]
    __nv_bfloat16* d_anchor_main_x = nullptr; // [5120]
    __nv_bfloat16* d_anchor_kv = nullptr;     // [512]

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
    float* d_base_logits = nullptr;           // [5, VOCAB_TP_SHARD]
    __nv_bfloat16* d_markov_embeds = nullptr; // [7, 256]
    int32_t* d_tok_ids = nullptr;             // [8]
    Top1Pair* d_gemv_partials = nullptr;      // [max(2, DSPARK_BRANCH_SLOTS) * MARKOV_PARTIALS]
    float* d_allgather_top2 = nullptr;        // [4 * MAX_TP_WORLD]
    int*   d_blk_done = nullptr;              // [1] atomic CTA barrier counter for fused Top-2 reduction
    Top1Pair* d_local_top1 = nullptr;         // [DSPARK_ROWS]
    Top1Pair* d_global_top1 = nullptr;        // [DSPARK_ROWS]

    // Drafter-only L2-resident row-scaled FP8 Markov head (11.03 MB < 24 MB GB10 L2!)
    uint8_t* d_markov_head_fp8 = nullptr;     // [VOCAB_TP_SHARD, 256]
    float*   d_markov_head_scale = nullptr;   // [VOCAB_TP_SHARD]
    const __nv_bfloat16* quantized_markov_src = nullptr;

    // Secondary stream for SplitLaggedMHC overlap behind RoCE allreduce
    cudaStream_t mhc_stream = nullptr;
    cudaEvent_t  ev_mhc_fork = nullptr;
    cudaEvent_t  ev_mhc_join = nullptr;

    // captured graph
    const ResidentModelWeights* cap_model = nullptr;
    NsaMhcState* cap_nsa = nullptr;
    Fp8GemmWorkspace* cap_fp8 = nullptr;
    Mxfp4MoeWorkspace* cap_moe = nullptr;
    Tp3RdmaComm* cap_comm = nullptr;
    __nv_bfloat16* cap_ring[NUM_MTP_LAYERS] = {nullptr, nullptr, nullptr};
    cudaGraphExec_t graph_exec = nullptr;
    bool graph_ready = false;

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
        if (graph_exec) {
            cudaGraphExecDestroy(graph_exec);
            graph_exec = nullptr;
        }
        graph_ready = false;
    }

    void free_all();

    cudaError_t ensure_markov_fp8(const ResidentModelWeights& model, cudaStream_t s);

    cudaError_t run_mtp_attention_local(int mtp_idx, const LayerWeights& lw,
                                        NsaMhcState& nsa_state,
                                        Fp8GemmWorkspace& fp8_ws,
                                        cudaStream_t s);

    cudaError_t launch_body(const ResidentModelWeights& model,
                            NsaMhcState& nsa_state,
                            Fp8GemmWorkspace& fp8_ws,
                            Mxfp4MoeWorkspace& moe_ws,
                            Tp3RdmaComm& comm,
                            cudaStream_t s);

    cudaError_t build_graph(const ResidentModelWeights& model,
                            NsaMhcState& nsa_state,
                            Fp8GemmWorkspace& fp8_ws,
                            Mxfp4MoeWorkspace& moe_ws,
                            Tp3RdmaComm& comm,
                            cudaStream_t s);
};

void DSparkTp3Drafter::Impl::free_all() {
    destroy_graph();
    free_ptr(d_args);
    free_ptr(d_out);
    free_ptr(d_rope);
    free_ptr(d_seed_main_x);
    free_ptr(d_seed_kv);
    free_ptr(d_fetch_tap);
    free_ptr(d_anchor_main_x);
    free_ptr(d_anchor_kv);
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
    free_ptr(d_base_logits);
    free_ptr(d_markov_embeds);
    free_ptr(d_tok_ids);
    free_ptr(d_gemv_partials);
    free_ptr(d_allgather_top2);
    free_ptr(d_blk_done);
    free_ptr(d_local_top1);
    free_ptr(d_global_top1);
    free_ptr(d_markov_head_fp8);
    free_ptr(d_markov_head_scale);
    quantized_markov_src = nullptr;
    if (ev_mhc_fork) { cudaEventDestroy(ev_mhc_fork); ev_mhc_fork = nullptr; }
    if (ev_mhc_join) { cudaEventDestroy(ev_mhc_join); ev_mhc_join = nullptr; }
    if (mhc_stream)  { cudaStreamDestroy(mhc_stream); mhc_stream = nullptr; }
    if (h_args_pinned) { cudaFreeHost(h_args_pinned); h_args_pinned = nullptr; }
    if (h_out_pinned)  { cudaFreeHost(h_out_pinned);  h_out_pinned = nullptr;  }
}

cudaError_t DSparkTp3Drafter::Impl::ensure_markov_fp8(
    const ResidentModelWeights& model, cudaStream_t s) {
    if (!model.dspark.markov_head_tp) return cudaErrorInvalidValue;
    if (quantized_markov_src == model.dspark.markov_head_tp) return cudaSuccess;
    if (valid_rows_shard > 0) {
        k_quantize_markov_head_fp8<<<valid_rows_shard, 32, 0, s>>>(
            model.dspark.markov_head_tp, d_markov_head_fp8, d_markov_head_scale,
            valid_rows_shard);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    quantized_markov_src = model.dspark.markov_head_tp;
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::Impl::run_mtp_attention_local(
    int mtp_idx, const LayerWeights& lw,
    NsaMhcState& nsa_state, Fp8GemmWorkspace& fp8_ws, cudaStream_t s) {
    cudaError_t e;
    const int M = DSPARK_ROWS;
    const int q_cols = heads_local * HEAD_DIM;
    __nv_bfloat16* layer_kv = d_kv + (size_t)mtp_idx * M * HEAD_DIM;

    const int32_t* dyn_pos = &d_args->anchor_pos;
    if (lw.attn.wqkv_a.weight) {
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
    e = fp8_ws.gemm_bf16_out(d_qr, lw.attn.wq_b, d_q, M, s);
    if (e != cudaSuccess) return e;

    const int q_blocks = (M * heads_local * 32 + 255) / 256;
    k_rope_last64_bf16<<<q_blocks, 256, 0, s>>>(d_q, d_rope, M, heads_local, HEAD_DIM,
                                                 0, dyn_pos, 1, 0);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    __nv_bfloat16* ring = nsa_state.mtp_window_ring(mtp_idx);
    if (!ring) return cudaErrorInvalidValue;

    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));
    k_dspark_sparse_attn<<<M * heads_local, 256, 0, s>>>(
        d_q, ring, layer_kv, lw.attn.attn_sink, d_attn_out, dyn_pos, heads_local, scale);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // Fused inverse RoPE on o[..., -64:] + direct block-32 E4M3(UE8M0) activation quant into fp8_ws
    {
        const long long total_blk = (long long)M * heads_local * (HEAD_DIM / 32);
        k_inv_rope_to_fp8_dspark<<<(int)((total_blk + 7) / 8), 256, 0, s>>>(
            d_attn_out, fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(), d_rope, dyn_pos, M, heads_local);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    (void)q_cols;

    // grouped wo_a -> [M, groups_local * 1024] (prequantized!)
    e = fp8_ws.grouped_woa_prequant_bf16(lw.attn.wo_a, d_o_lora, M, groups_local, s);
    if (e != cudaSuccess) return e;
    // wo_b -> local partial [M, 5120]
    e = fp8_ws.gemm_bf16_out(d_o_lora, lw.attn.wo_b, d_attn_partial, M, s);
    if (e != cudaSuccess) return e;
    return cudaGetLastError();
}

cudaError_t DSparkTp3Drafter::Impl::launch_body(
    const ResidentModelWeights& model, NsaMhcState& nsa_state,
    Fp8GemmWorkspace& fp8_ws, Mxfp4MoeWorkspace& moe_ws, Tp3RdmaComm& comm,
    cudaStream_t s) {
    cudaError_t e;
    const int M = DSPARK_ROWS;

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
        e = run_mtp_attention_local(mtp_idx, lw, nsa_state, fp8_ws, s);
        if (e != cudaSuccess) return e;

        // Overlap mhc_compute_coeffs(attn) on mhc_stream behind RoCE allreduce_bf16
        e = cudaEventRecord(ev_mhc_fork, s);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
        if (e != cudaSuccess) return e;

        e = comm.allreduce_bf16(d_attn_partial, d_attn_allred, M * HIDDEN_DIM, s);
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

        // FFN local forward
        e = moe_ws.forward_tp3(d_x_norm, lw.moe, fp8_ws, d_ffn_partial, M, s);
        if (e != cudaSuccess) return e;

        // Overlap mhc_compute_coeffs(ffn) on mhc_stream behind RoCE allreduce_f32_to_bf16
        e = cudaEventRecord(ev_mhc_fork, s);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
        if (e != cudaSuccess) return e;

        e = comm.allreduce_f32_to_bf16(d_ffn_partial, d_ffn_allred, M * HIDDEN_DIM, s);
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
    k_rmsnorm_rows_bf16<<<M, 256, 0, s>>>(d_x_unnorm, model.dspark.final_norm,
                                          d_x_final_norm, M, HIDDEN_DIM, RMS_NORM_EPS);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    e = fp8_ws.gemm_f32_out(d_x_final_norm, model.lm_head_tp, d_base_logits, M, s);
    if (e != cudaSuccess) return e;

    // DSPARK_ROWS sequential Markov steps (L2-resident FP8 Markov head, fused last-CTA Top-2 + prev-step decode).
    for (int i = 0; i < DSPARK_ROWS; ++i) {
        k_markov_gemv_argmax<<<MARKOV_GEMV_BLOCKS, 256, 0, s>>>(
            d_base_logits + (size_t)i * vocab_shard,
            model.dspark.markov_embed,
            d_markov_head_fp8,
            d_markov_head_scale,
            d_tok_ids,
            i, tp_rank, tp_size,
            valid_rows_shard, vocab_offset,
            d_markov_embeds + (size_t)i * DSPARK_MARKOV_RANK,
            d_gemv_partials,
            d_blk_done,
            d_allgather_top2,
            d_out);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = comm.allreduce_f32_inplace(d_allgather_top2, 4 * tp_size, s);
        if (e != cudaSuccess) return e;
    }

    // Final-slot Top-2 decode + Confidence: sigmoid([x_unnorm, markov_embed] @ confidence_proj^T)
    k_confidence<<<M, 256, 0, s>>>(d_x_unnorm, d_markov_embeds,
                                   model.dspark.confidence_proj,
                                   d_allgather_top2, d_tok_ids, tp_size,
                                   d_out, M);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::Impl::build_graph(
    const ResidentModelWeights& model, NsaMhcState& nsa_state,
    Fp8GemmWorkspace& fp8_ws, Mxfp4MoeWorkspace& moe_ws, Tp3RdmaComm& comm,
    cudaStream_t s) {
    destroy_graph();
    cudaError_t e = ensure_markov_fp8(model, s);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    e = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    if (e != cudaSuccess) return e;

    cudaError_t body_err = launch_body(model, nsa_state, fp8_ws, moe_ws, comm, s);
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
    cudaGraphExec_t exec = nullptr;
    cudaError_t inst_err = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
    cudaGraphDestroy(g);
    if (inst_err != cudaSuccess) return inst_err;
    graph_exec = exec;
    graph_ready = true;
    cap_model = &model;
    cap_nsa = &nsa_state;
    cap_fp8 = &fp8_ws;
    cap_moe = &moe_ws;
    cap_comm = &comm;
    for (int i = 0; i < NUM_MTP_LAYERS; ++i) cap_ring[i] = nsa_state.mtp_window_ring(i);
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

cudaError_t DSparkTp3Drafter::init(int tp_rank, int max_seq_len, int tp_size) {
    if (!impl_) return cudaErrorInvalidValue;
    if ((tp_size != 3 && tp_size != 4) || tp_rank < 0 || tp_rank >= tp_size) return cudaErrorInvalidValue;
    Impl& im = *impl_;
    if (im.d_args != nullptr) {
        // re-init: release previous allocations
        im.free_all();
    }
    im.tp_rank = tp_rank;
    im.tp_size = tp_size;
    im.vocab_shard = tp_vocab_shard(tp_size);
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
    if (e != cudaSuccess) { im.free_all(); return e; }

    e = im.alloc(&im.d_fetch_tap, 15360, "d_fetch_tap");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_anchor_main_x, HIDDEN_DIM, "d_anchor_main_x");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_anchor_kv, HEAD_DIM, "d_anchor_kv");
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
    e = im.alloc(&im.d_base_logits, (size_t)DSPARK_ROWS * im.vocab_shard, "d_base_logits");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_markov_embeds, (size_t)DSPARK_ROWS * DSPARK_MARKOV_RANK, "d_markov_embeds");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_tok_ids, DSPARK_ROWS + 1, "d_tok_ids");
    if (e != cudaSuccess) { im.free_all(); return e; }
    const size_t n_partials = (size_t)std::max(2, DSPARK_BRANCH_SLOTS) * MARKOV_PARTIALS;
    e = im.alloc(&im.d_gemv_partials, n_partials, "d_gemv_partials");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_allgather_top2, 4 * MAX_TP_WORLD, "d_allgather_top2");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_blk_done, 1, "d_blk_done");
    if (e != cudaSuccess) { im.free_all(); return e; }
    cudaMemset(im.d_blk_done, 0, sizeof(int));
    e = im.alloc(&im.d_local_top1, DSPARK_ROWS, "d_local_top1");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_global_top1, DSPARK_ROWS, "d_global_top1");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_markov_head_fp8, (size_t)im.vocab_shard * DSPARK_MARKOV_RANK, "d_markov_head_fp8");
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = im.alloc(&im.d_markov_head_scale, (size_t)im.vocab_shard * 8, "d_markov_head_scale");
    if (e != cudaSuccess) { im.free_all(); return e; }
    im.quantized_markov_src = nullptr;

    int least_prio = 0, greatest_prio = 0;
    cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    e = cudaStreamCreateWithPriority(&im.mhc_stream, cudaStreamNonBlocking, least_prio);
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = cudaEventCreateWithFlags(&im.ev_mhc_fork, cudaEventDisableTiming);
    if (e != cudaSuccess) { im.free_all(); return e; }
    e = cudaEventCreateWithFlags(&im.ev_mhc_join, cudaEventDisableTiming);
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
    // Reset only the tiny output buffer; the captured graph itself remains valid across resets.
    cudaError_t e = cudaMemsetAsync(im.d_out, 0, sizeof(DraftOut), s);
    if (e != cudaSuccess) return e;
    if (im.d_blk_done) {
        e = cudaMemsetAsync(im.d_blk_done, 0, sizeof(int), s);
        if (e != cudaSuccess) return e;
    }
    return cudaMemsetAsync(im.d_tok_ids, 0, (DSPARK_ROWS + 1) * sizeof(int32_t), s);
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

    cudaError_t e = fp8_ws.gemm_bf16_out(taps, model.dspark.main_proj,
                                         im.d_seed_main_x, kept, s);
    if (e != cudaSuccess) return e;
    k_rmsnorm_rows_bf16<<<kept, 256, 0, s>>>(im.d_seed_main_x, model.dspark.main_norm,
                                             im.d_seed_main_x, kept, HIDDEN_DIM,
                                             RMS_NORM_EPS);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    for (int mtp_idx = 0; mtp_idx < NUM_MTP_LAYERS; ++mtp_idx) {
        const int layer_id = NUM_LAYERS + mtp_idx;
        const LayerWeights& lw = model.layers[layer_id];
        __nv_bfloat16* ring = nsa_state.mtp_window_ring(mtp_idx);
        if (!ring) return cudaErrorInvalidValue;
        e = (mtp_idx == 0)
            ? fp8_ws.gemm_bf16_out(im.d_seed_main_x, lw.attn.wkv, im.d_seed_kv, kept, s)
            : fp8_ws.gemm_bf16_out_reuse(lw.attn.wkv, im.d_seed_kv, kept, s);
        if (e != cudaSuccess) return e;
        k_norm_rope_fp8_store_ring<<<kept, 256, 0, s>>>(
            im.d_seed_kv, lw.attn.kv_norm, im.d_rope, ring, kept, start_pos + first, RMS_NORM_EPS);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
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
                                           int32_t out_tokens[DSPARK_BLOCK_SIZE],
                                           float out_conf[DSPARK_BLOCK_SIZE],
                                           cudaStream_t s,
                                           int32_t* out_top2_tokens,
                                           float* out_top2_gap,
                                           int32_t* out_top2_next) {
    if (!impl_) return cudaErrorInvalidValue;
    if (anchor_pos < 1) return cudaErrorInvalidValue;
    if (!anchor_tap_15360 || !out_tokens || !out_conf) return cudaErrorInvalidValue;
    if (anchor_pos + DSPARK_ROWS >= impl_->rope_rows) return cudaErrorInvalidValue;
    Impl& im = *impl_;
    static const bool eager_mode = []() {
        const char* e = std::getenv("DSV41_DSPARK_EAGER");
        return e && std::atoi(e) != 0;
    }();

    if (!eager_mode) {
        bool need_build = !im.graph_ready ||
                          im.cap_model != &model || im.cap_nsa != &nsa_state ||
                          im.cap_fp8 != &fp8_ws || im.cap_moe != &moe_ws ||
                          im.cap_comm != &comm;
        if (!need_build) {
            for (int i = 0; i < NUM_MTP_LAYERS; ++i) {
                if (im.cap_ring[i] != nsa_state.mtp_window_ring(i)) {
                    need_build = true;
                    break;
                }
            }
        }
        if (need_build) {
            cudaError_t e = im.build_graph(model, nsa_state, fp8_ws, moe_ws, comm, s);
            if (e != cudaSuccess) return e;
        }
    }

    im.h_args_pinned->anchor_tap = anchor_tap_15360;
    im.h_args_pinned->anchor_token = anchor_token;
    im.h_args_pinned->anchor_pos = anchor_pos;
    im.h_args_pinned->pad = 0;
    cudaError_t e = cudaMemcpyAsync(im.d_args, im.h_args_pinned, sizeof(DraftArgs),
                                    cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;

    if (eager_mode) {
        e = im.ensure_markov_fp8(model, s);
        if (e != cudaSuccess) return e;
        e = im.launch_body(model, nsa_state, fp8_ws, moe_ws, comm, s);
    } else {
        e = cudaGraphLaunch(im.graph_exec, s);
    }
    if (e != cudaSuccess) return e;

    e = cudaMemcpyAsync(im.h_out_pinned, im.d_out, sizeof(DraftOut),
                        cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;

    std::memcpy(out_tokens, im.h_out_pinned->toks, DSPARK_ROWS * sizeof(int32_t));
    std::memcpy(out_conf, im.h_out_pinned->conf, DSPARK_ROWS * sizeof(float));
    if (out_top2_tokens) std::memcpy(out_top2_tokens, im.h_out_pinned->top2_toks, DSPARK_ROWS * sizeof(int32_t));
    if (out_top2_gap)    std::memcpy(out_top2_gap,    im.h_out_pinned->top2_gap,  DSPARK_ROWS * sizeof(float));
    if (out_top2_next)   std::memcpy(out_top2_next,   im.h_out_pinned->top2_next, DSPARK_ROWS * sizeof(int32_t));
    return cudaSuccess;
}

cudaError_t DSparkTp3Drafter::push_provisional_rings(int anchor_pos, NsaMhcState& nsa_state, cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    __nv_bfloat16* r0 = nsa_state.mtp_window_ring(0);
    __nv_bfloat16* r1 = nsa_state.mtp_window_ring(1);
    __nv_bfloat16* r2 = nsa_state.mtp_window_ring(2);
    if (!r0 || !r1 || !r2) return cudaErrorInvalidValue;
    k_push_pop_provisional_ring<<<dim3(NUM_MTP_LAYERS, DSPARK_ROWS), 256, 0, s>>>(
        r0, r1, r2, impl_->d_kv, impl_->d_saved_ring, anchor_pos + 1, 0);
    return cudaGetLastError();
}

cudaError_t DSparkTp3Drafter::pop_provisional_rings(int anchor_pos, NsaMhcState& nsa_state, cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    __nv_bfloat16* r0 = nsa_state.mtp_window_ring(0);
    __nv_bfloat16* r1 = nsa_state.mtp_window_ring(1);
    __nv_bfloat16* r2 = nsa_state.mtp_window_ring(2);
    if (!r0 || !r1 || !r2) return cudaErrorInvalidValue;
    k_push_pop_provisional_ring<<<dim3(NUM_MTP_LAYERS, DSPARK_ROWS), 256, 0, s>>>(
        r0, r1, r2, impl_->d_kv, impl_->d_saved_ring, anchor_pos + 1, 1);
    return cudaGetLastError();
}

} // namespace aldrise_dsv41
