#include "dsv41_aldrise.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace aldrise_dsv41 {

namespace {

static inline double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

static inline bool cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "[dsv41-engine] CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

static void debug_dump_bf16(int rank, const char* tag, int layer, const __nv_bfloat16* d_ptr, int row, int cols, cudaStream_t s) {
    if (rank != 0) return;
    static int en = -1;
    if (en < 0) { const char* v = std::getenv("DSV41_DEBUG_TRACE"); en = (v && *v == '1') ? 1 : 0; }
    if (!en || layer > 3) return;
    cudaStreamSynchronize(s);
    std::vector<__nv_bfloat16> h(cols);
    cudaMemcpy(h.data(), d_ptr + (size_t)row * cols, (size_t)cols * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    double sq = 0.0;
    for (int i = 0; i < cols; ++i) { float f = __bfloat162float(h[i]); sq += (double)f * f; }
    double rms = std::sqrt(sq / cols);
    fprintf(stderr, "[TRACE L%d %s r=%d] rms=%.6f v=[%.5f, %.5f, %.5f, %.5f]\n",
            layer, tag, row, rms,
            __bfloat162float(h[0]), __bfloat162float(h[1]),
            __bfloat162float(h[2]), __bfloat162float(h[3]));
}

static void debug_dump_f32(int rank, const char* tag, int layer, const float* d_ptr, int row, int cols, cudaStream_t s) {
    static int en = -1;
    if (en < 0) { const char* v = std::getenv("DSV41_DEBUG_TRACE"); en = (v && *v == '1') ? 1 : 0; }
    if (!en || layer > 3) return;
    if (rank != 0 && std::strcmp(tag, "ffn_partial") != 0) return;
    cudaStreamSynchronize(s);
    std::vector<float> h(cols);
    cudaMemcpy(h.data(), d_ptr + (size_t)row * cols, (size_t)cols * sizeof(float), cudaMemcpyDeviceToHost);
    double sq = 0.0;
    for (int i = 0; i < cols; ++i) sq += (double)h[i] * h[i];
    fprintf(stderr, "[TRACE R%d L%d %s r=%d] rms=%.6f v=[%.6f, %.6f, %.6f, %.6f]\n",
            rank, layer, tag, row, std::sqrt(sq / cols), h[0], h[1], h[2], h[3]);
    if (cols == 5120) {
        for (int b = 0; b < 5120; b += 640) {
            double csq = 0.0;
            for (int i = b; i < b + 640; ++i) csq += (double)h[i] * h[i];
            fprintf(stderr, "  [R%d %s %d:%d] rms=%.6f v0=%.5f\n", rank, tag, b, b + 640, std::sqrt(csq / 640.0), h[b]);
        }
    }
}

// ----------------------------------------------------------------------------
// Small geometry kernels (embedding -> hc_mult copies; CUDA-graph step prep)
// ----------------------------------------------------------------------------
static constexpr int EMBED_ROW_UINT4 = (HIDDEN_DIM * 2) / 16; // 5120 bf16 == 640 uint4

__global__ void k_embed_expand_prefill(const __nv_bfloat16* __restrict__ embed,
                                       const int32_t* __restrict__ tokens,
                                       __nv_bfloat16* __restrict__ out_h,
                                       int M) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tok = tokens[row];
    const uint4* src = reinterpret_cast<const uint4*>(embed + (size_t)tok * HIDDEN_DIM);
    for (int c = 0; c < HC_MULT; ++c) {
        uint4* dst = reinterpret_cast<uint4*>(
            out_h + ((size_t)row * HC_MULT + c) * HIDDEN_DIM);
        for (int i = threadIdx.x; i < EMBED_ROW_UINT4; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void k_prepare_verify_step(const __nv_bfloat16* __restrict__ embed,
                                      const DeviceStepState* __restrict__ step,
                                      const __nv_bfloat16* __restrict__ l0_rms_weight,
                                      __nv_bfloat16* __restrict__ out_h,
                                      __nv_bfloat16* __restrict__ out_x_norm,
                                      float* __restrict__ pre_mix) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int M = step->rows;
    if (row >= M) return;
    const int tok = step->tokens[row];
    const __nv_bfloat16* erow = embed + (size_t)tok * HIDDEN_DIM;
    float y[HIDDEN_DIM / 256];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < HIDDEN_DIM / 256; ++i) {
        const int d = tid + i * 256;
        const __nv_bfloat16 eb = erow[d];
        #pragma unroll
        for (int c = 0; c < HC_MULT; ++c) {
            out_h[((size_t)row * HC_MULT + c) * HIDDEN_DIM + d] = eb;
        }
        const float v = __bfloat162float(eb);
        y[i] = v;
        sum_sq += v * v;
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
        pre_mix[(size_t)row * HC_MULT + tid] = (tid == 0) ? 1.0f : 0.0f;
    }
}

__global__ void k_gather_accepted_taps(const __nv_bfloat16* __restrict__ src_taps,
                                       __nv_bfloat16* __restrict__ dst_taps,
                                       const int32_t* __restrict__ row_ids,
                                       int count) {
    const int i = blockIdx.x;
    if (i >= count) return;
    const int r = row_ids[i];
    const uint4* s = reinterpret_cast<const uint4*>(src_taps + (size_t)r * 15360);
    uint4* d = reinterpret_cast<uint4*>(dst_taps + (size_t)i * 15360);
    for (int k = threadIdx.x; k < (15360 * 2) / 16; k += blockDim.x) {
        d[k] = s[k];
    }
}

} // namespace

// ----------------------------------------------------------------------------
// Engine implementation
// ----------------------------------------------------------------------------
struct AldriseDsv41Engine::Impl {
    Config cfg;

    Tp3RdmaComm        comm;
    Tp3WeightLoader    loader;
    ResidentModelWeights weights;
    Fp8GemmWorkspace   fp8_ws;
    Mxfp4MoeWorkspace  moe_ws;
    NsaMhcState        nsa_state;
    EngramTp3Runtime   engram;
    DSparkTp3Drafter   dspark;
    DualSamDrafter     dual_sam;

    cudaStream_t stream = nullptr;
    cudaStream_t mhc_stream = nullptr;
    cudaEvent_t ev_mhc_fork = nullptr;
    cudaEvent_t ev_mhc_join = nullptr;
    bool initialized = false;
    bool weights_loaded = false;
    bool dspark_active = false;

    int max_rows = 0;
    int chunk_size = 0;
    int vocab_offset = 0;
    int valid_rows_shard = 0;

    // Persistent prefill / verify device buffers
    __nv_bfloat16* h_buf_a = nullptr;       // [max_rows, 4, 5120]
    __nv_bfloat16* h_buf_b = nullptr;       // [max_rows, 4, 5120]
    __nv_bfloat16* x_norm = nullptr;        // [max_rows, 5120]
    __nv_bfloat16* attn_partial = nullptr;  // [max_rows, 5120]
    __nv_bfloat16* attn_allred = nullptr;   // [max_rows, 5120]
    float*         ffn_partial = nullptr;   // [max_rows, 5120] f32
    __nv_bfloat16* ffn_allred = nullptr;    // [max_rows, 5120]
    __nv_bfloat16* final_normed = nullptr;  // [MAX_VERIFY_ROWS, 5120]
    float*         pre_buf0 = nullptr;      // [max_rows, 4]
    float*         pre_buf1 = nullptr;
    float*         pre_buf2 = nullptr;
    float*         post_buf = nullptr;      // [max_rows, 4]
    float*         comb_buf = nullptr;      // [max_rows, 4, 4]
    int32_t*       d_prefill_tokens = nullptr; // [max_rows]

    // DSpark taps
    __nv_bfloat16* d_verify_taps = nullptr; // [MAX_VERIFY_ROWS, 15360]
    __nv_bfloat16* d_tail_taps = nullptr;   // [132, 15360]
    __nv_bfloat16* d_anchor_tap = nullptr;  // [15360]

    // Step / head scratch
    DeviceStepState* d_step = nullptr;
    int32_t*         d_accepted_rows = nullptr;
    Top1Pair*        d_local_top1 = nullptr;
    Top1Pair*        d_global_top1 = nullptr;
    float*           logits_scratch = nullptr;

    alignas(64) Top1Pair h_global_top1[MAX_VERIFY_ROWS];
    alignas(16) Top1Pair h_anchor_pair;

    cudaGraphExec_t graph_exec[MAX_VERIFY_ROWS + 1];

    std::vector<int32_t> host_seq; // committed tokens positions [0, host_seq.size())
    int32_t anchor_token = -1;
    size_t  bytes = 0;

    template <typename T>
    bool alloc_dev(T** out, size_t count, const char* name) {
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(out), count * sizeof(T));
        if (e != cudaSuccess) {
            fprintf(stderr, "[dsv41-engine] cudaMalloc %s (%zu bytes) failed: %s\n",
                    name, count * sizeof(T), cudaGetErrorString(e));
            *out = nullptr;
            return false;
        }
        bytes += count * sizeof(T);
        return true;
    }

    template <typename T>
    void free_dev(T*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    }

    bool reset_state() {
        if (!stream) return false;
        if (!cuda_ok(nsa_state.reset(stream), "nsa_state.reset")) return false;
        engram.reset();
        if (dspark_active) {
            if (!cuda_ok(dspark.reset(stream), "dspark.reset")) return false;
        }
        dual_sam.reset();
        host_seq.clear();
        anchor_token = -1;
        if (!cuda_ok(cudaStreamSynchronize(stream), "reset sync")) return false;
        return true;
    }

    // ------------------------------------------------------------------------
    // Eager prefill chunk (all ranks run in lockstep; collectives inside)
    // ------------------------------------------------------------------------
    bool run_prefill_chunk(int chunk_start, const int32_t* host_tokens, int M, bool last_chunk) {
        if (M <= 0) return true;
        if (M > max_rows) {
            fprintf(stderr, "[dsv41-engine] prefill chunk M=%d exceeds max_rows=%d\n", M, max_rows);
            return false;
        }

        if (!cuda_ok(engram.prefill_record_tokens(host_tokens, chunk_start, M, stream),
                     "engram.prefill_record_tokens")) return false;

        if (!cuda_ok(cudaMemcpyAsync(d_prefill_tokens, host_tokens, (size_t)M * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream), "prefill tokens H2D")) return false;

        int embed_threads = 256;
        k_embed_expand_prefill<<<M, embed_threads, 0, stream>>>(
            weights.embed, d_prefill_tokens, h_buf_a, M);
        if (!cuda_ok(cudaGetLastError(), "embed_expand_prefill")) return false;

        if (!cuda_ok(nsa_state.init_identity_pre_mix(pre_buf0, M, stream),
                     "init_identity_pre_mix")) return false;

        int tail_start = 0;
        int tail_rows = 0;
        if (dspark_active) {
            tail_start = std::max(0, M - 128);
            tail_rows = M - tail_start;
        }

        float* pre_cur = pre_buf0;
        float* pre_attn = pre_buf1;
        float* pre_ffn = pre_buf2;

        const __nv_bfloat16* h_final = h_buf_a;

        for (int l = 0; l < cfg.num_layers; ++l) {
            const LayerWeights& lw = weights.layers[l];

            if (lw.engram.active) {
                int slot = layer_engram_slot(l);
                if (!cuda_ok(engram.forward_engram_prefill(slot, lw.engram, fp8_ws, comm,
                                                           chunk_start, M, h_buf_a, stream),
                             "engram.forward_engram_prefill")) {
                    return false;
                }
                debug_dump_bf16(cfg.tp_rank, "after_engram", l, h_buf_a, M - 1, HC_FLAT_DIM, stream);
            }

            if (dspark_active && (l == 37 || l == 38 || l == 39) && tail_rows > 0) {
                if (!cuda_ok(nsa_state.extract_dspark_tap(
                                 h_buf_a + (size_t)tail_start * HC_FLAT_DIM,
                                 d_tail_taps, l - 37, tail_rows, stream),
                             "extract_dspark_tap(prefill)")) {
                    return false;
                }
            }

            // --- Attention sublayer ---
            debug_dump_bf16(cfg.tp_rank, "h_in", l, h_buf_a, M - 1, HC_FLAT_DIM, stream);
            if (l == 0 || lw.engram.active) {
                if (!cuda_ok(nsa_state.mhc_collapse_rmsnorm(
                                 h_buf_a, pre_cur, lw.attn_norm, x_norm, M, stream),
                             "mhc_collapse_rmsnorm(attn)")) return false;
            }
            debug_dump_bf16(cfg.tp_rank, "x_norm_attn", l, x_norm, M - 1, HIDDEN_DIM, stream);
            if (!cuda_ok(nsa_state.attention_prefill(
                             l, x_norm, lw.attn, fp8_ws, chunk_start, M, attn_partial, stream),
                         "attention_prefill")) return false;

            if (!cuda_ok(cudaEventRecord(ev_mhc_fork, stream), "ev_mhc_fork(prefill attn)")) return false;
            if (!cuda_ok(cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0), "wait_fork(prefill attn)")) return false;
            if (!cuda_ok(comm.allreduce_bf16(attn_partial, attn_allred,
                                             M * HIDDEN_DIM, stream),
                         "allreduce_bf16(attn)")) return false;
            if (!cuda_ok(nsa_state.mhc_compute_coeffs(
                             h_buf_a, lw.mhc.hc_attn_fn, lw.mhc.hc_attn_scale, lw.mhc.hc_attn_base,
                             pre_attn, post_buf, comb_buf, M, mhc_stream),
                         "mhc_compute_coeffs(attn)")) return false;
            if (!cuda_ok(cudaEventRecord(ev_mhc_join, mhc_stream), "ev_mhc_join(prefill attn)")) return false;
            if (!cuda_ok(cudaStreamWaitEvent(stream, ev_mhc_join, 0), "wait_join(prefill attn)")) return false;
            debug_dump_f32(cfg.tp_rank, "pre_attn", l, pre_attn, M - 1, 4, stream);
            debug_dump_f32(cfg.tp_rank, "post_attn", l, post_buf, M - 1, 4, stream);
            debug_dump_bf16(cfg.tp_rank, "attn_allred", l, attn_allred, M - 1, HIDDEN_DIM, stream);
            if (!cuda_ok(nsa_state.mhc_post_and_next_collapse(
                             attn_allred, h_buf_a, post_buf, comb_buf, h_buf_b,
                             pre_attn, lw.ffn_norm, x_norm, nullptr, -1, M, stream),
                         "mhc_post_and_next_collapse(attn)")) return false;
            debug_dump_bf16(cfg.tp_rank, "h_after_attn", l, h_buf_b, M - 1, HC_FLAT_DIM, stream);

            // --- FFN (MoE) sublayer ---
            debug_dump_bf16(cfg.tp_rank, "x_norm_ffn", l, x_norm, M - 1, HIDDEN_DIM, stream);
            if (!cuda_ok(moe_ws.forward_tp3(
                             x_norm, lw.moe, fp8_ws, ffn_partial, M, stream),
                         "moe.forward_tp3(prefill)")) return false;
            debug_dump_f32(cfg.tp_rank, "ffn_partial", l, ffn_partial, M - 1, HIDDEN_DIM, stream);
            if (!cuda_ok(cudaEventRecord(ev_mhc_fork, stream), "ev_mhc_fork(prefill ffn)")) return false;
            if (!cuda_ok(cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0), "wait_fork(prefill ffn)")) return false;
            if (!cuda_ok(comm.allreduce_f32_to_bf16(ffn_partial, ffn_allred,
                                                    M * HIDDEN_DIM, stream),
                         "allreduce_f32_to_bf16(ffn)")) return false;
            if (!cuda_ok(nsa_state.mhc_compute_coeffs(
                             h_buf_b, lw.mhc.hc_ffn_fn, lw.mhc.hc_ffn_scale, lw.mhc.hc_ffn_base,
                             pre_ffn, post_buf, comb_buf, M, mhc_stream),
                         "mhc_compute_coeffs(ffn)")) return false;
            if (!cuda_ok(cudaEventRecord(ev_mhc_join, mhc_stream), "ev_mhc_join(prefill ffn)")) return false;
            if (!cuda_ok(cudaStreamWaitEvent(stream, ev_mhc_join, 0), "wait_join(prefill ffn)")) return false;
            debug_dump_bf16(cfg.tp_rank, "ffn_allred", l, ffn_allred, M - 1, HIDDEN_DIM, stream);
            const int next_l = l + 1;
            if (next_l < cfg.num_layers && !weights.layers[next_l].engram.active) {
                if (!cuda_ok(nsa_state.mhc_post_and_next_collapse(
                                 ffn_allred, h_buf_b, post_buf, comb_buf, h_buf_a,
                                 pre_ffn, weights.layers[next_l].attn_norm, x_norm,
                                 nullptr, -1, M, stream),
                             "mhc_post_and_next_collapse(ffn)")) return false;
            } else {
                if (!cuda_ok(nsa_state.mhc_post_expand(
                                 ffn_allred, h_buf_b, post_buf, comb_buf, h_buf_a, M, stream),
                             "mhc_post_expand(ffn)")) return false;
            }
            debug_dump_bf16(cfg.tp_rank, "h_after_ffn", l, h_buf_a, M - 1, HC_FLAT_DIM, stream);

            // Rotate pre_mix buffers (ffn_pre becomes next layer's pre_mix)
            float* old_cur = pre_cur;
            float* old_attn = pre_attn;
            pre_cur = pre_ffn;
            pre_attn = old_cur;
            pre_ffn = old_attn;
        }

        h_final = h_buf_a;

        // DSpark ring seeding from the backbone tap tail (includes final anchor_pos = P - 1!)
        if (dspark_active && tail_rows > 0) {
            if (!cuda_ok(dspark.seed_rings(d_tail_taps, weights, nsa_state, fp8_ws,
                                           chunk_start + tail_start, tail_rows, stream),
                         "dspark.seed_rings")) return false;
        }

        // Final norm + LM head on last token of the final chunk
        if (last_chunk) {
            if (!cuda_ok(nsa_state.mhc_collapse_rmsnorm(
                             h_final + (size_t)(M - 1) * HC_FLAT_DIM,
                             pre_cur + (size_t)(M - 1) * HC_MULT,
                             weights.final_norm, final_normed, 1, stream),
                         "mhc_collapse_rmsnorm(final)")) return false;
            cudaError_t head_err = weights.lm_head_bf16_tp
                ? head_top1_bf16(final_normed, weights.lm_head_bf16_tp, tp_vocab_shard(cfg.tp_size),
                                 logits_scratch, d_local_top1, 1, vocab_offset,
                                 valid_rows_shard, stream)
                : fp8_ws.head_top1(final_normed, weights.lm_head_tp, logits_scratch,
                                   d_local_top1, 1, vocab_offset, valid_rows_shard, stream);
            if (!cuda_ok(head_err, "head_top1(prefill)")) return false;
            if (!cuda_ok(comm.allmax_top1(d_local_top1, d_global_top1, 1, stream),
                         "allmax_top1(prefill)")) return false;
            if (!cuda_ok(cudaMemcpyAsync(&h_anchor_pair, d_global_top1, sizeof(Top1Pair),
                                         cudaMemcpyDeviceToHost, stream),
                         "top1 D2H(prefill)")) return false;
        }

        if (!cuda_ok(cudaStreamSynchronize(stream), "prefill chunk sync")) return false;

        if (last_chunk) {
            anchor_token = h_anchor_pair.token_id;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Capture one persistent CUDA graph for verify width M (1..9)
    // ------------------------------------------------------------------------
    cudaError_t build_verify_graph(int M) {
        if (M <= 0 || M > MAX_VERIFY_ROWS) return cudaErrorInvalidValue;
        if (!cuda_ok(cudaStreamSynchronize(stream), "pre-capture sync")) return cudaGetLastError();

        cudaError_t cap_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        if (cap_err != cudaSuccess) return cap_err;

        auto body = [&]() -> cudaError_t {
            const __nv_bfloat16* embed = weights.embed;
            const __nv_bfloat16* l0_norm =
                (cfg.num_layers > 0 && !weights.layers[0].engram.active)
                    ? weights.layers[0].attn_norm
                    : nullptr;

            k_prepare_verify_step<<<M, 256, 0, stream>>>(
                embed, d_step, l0_norm, h_buf_a, x_norm, pre_buf0);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) return e;

            float* pre_cur = pre_buf0;
            float* pre_attn = pre_buf1;
            float* pre_ffn = pre_buf2;

            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& lw = weights.layers[l];

                if (lw.engram.active) {
                    int slot = layer_engram_slot(l);
                    e = engram.forward_engram_graph(slot, lw.engram, fp8_ws, comm,
                                                    d_step, M, h_buf_a, stream);
                    if (e != cudaSuccess) return e;
                    if (dspark_active && (l == 37 || l == 38 || l == 39)) {
                        e = nsa_state.extract_dspark_tap(h_buf_a, d_verify_taps, l - 37, M, stream);
                        if (e != cudaSuccess) return e;
                    }
                    e = nsa_state.mhc_collapse_rmsnorm(
                        h_buf_a, pre_cur, lw.attn_norm, x_norm, M, stream);
                    if (e != cudaSuccess) return e;
                } else if (l == 0 && dspark_active && (l == 37 || l == 38 || l == 39)) {
                    e = nsa_state.extract_dspark_tap(h_buf_a, d_verify_taps, l - 37, M, stream);
                    if (e != cudaSuccess) return e;
                }

                // Attention local forward (x_norm is already ready!)
                e = nsa_state.attention_decode_graph(
                    l, x_norm, lw.attn, fp8_ws, d_step, M, attn_partial, stream);
                if (e != cudaSuccess) return e;

                // 2-Stream SplitLaggedMHC: overlap mhc_compute_coeffs(attn) behind RoCE allreduce_bf16
                e = cudaEventRecord(ev_mhc_fork, stream);
                if (e != cudaSuccess) return e;
                e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
                if (e != cudaSuccess) return e;

                e = comm.allreduce_bf16(attn_partial, attn_allred, M * HIDDEN_DIM, stream);
                if (e != cudaSuccess) return e;

                e = nsa_state.mhc_compute_coeffs(
                    h_buf_a, lw.mhc.hc_attn_fn, lw.mhc.hc_attn_scale, lw.mhc.hc_attn_base,
                    pre_attn, post_buf, comb_buf, M, mhc_stream);
                if (e != cudaSuccess) return e;

                e = cudaEventRecord(ev_mhc_join, mhc_stream);
                if (e != cudaSuccess) return e;
                e = cudaStreamWaitEvent(stream, ev_mhc_join, 0);
                if (e != cudaSuccess) return e;

                // Fused Attention mhc_post_expand + FFN mhc_collapse_rmsnorm
                e = nsa_state.mhc_post_and_next_collapse(
                    attn_allred, h_buf_a, post_buf, comb_buf, h_buf_b,
                    pre_attn, lw.ffn_norm, x_norm, nullptr, -1, M, stream);
                if (e != cudaSuccess) return e;

                // FFN local forward (x_norm is already ready!)
                e = moe_ws.forward_tp3(x_norm, lw.moe, fp8_ws, ffn_partial, M, stream);
                if (e != cudaSuccess) return e;

                // 2-Stream SplitLaggedMHC: overlap mhc_compute_coeffs(ffn) behind RoCE allreduce_f32_to_bf16
                e = cudaEventRecord(ev_mhc_fork, stream);
                if (e != cudaSuccess) return e;
                e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
                if (e != cudaSuccess) return e;

                e = comm.allreduce_f32_to_bf16(ffn_partial, ffn_allred, M * HIDDEN_DIM, stream);
                if (e != cudaSuccess) return e;

                e = nsa_state.mhc_compute_coeffs(
                    h_buf_b, lw.mhc.hc_ffn_fn, lw.mhc.hc_ffn_scale, lw.mhc.hc_ffn_base,
                    pre_ffn, post_buf, comb_buf, M, mhc_stream);
                if (e != cudaSuccess) return e;

                e = cudaEventRecord(ev_mhc_join, mhc_stream);
                if (e != cudaSuccess) return e;
                e = cudaStreamWaitEvent(stream, ev_mhc_join, 0);
                if (e != cudaSuccess) return e;

                // Fused FFN mhc_post_expand + next sublayer collapse (+ DSpark tap on L37..39 / Final Norm on L39)
                const int next_l = l + 1;
                if (next_l < cfg.num_layers && !weights.layers[next_l].engram.active) {
                    const int tap_slot =
                        (dspark_active && (next_l == 37 || next_l == 38 || next_l == 39))
                            ? (next_l - 37)
                            : -1;
                    e = nsa_state.mhc_post_and_next_collapse(
                        ffn_allred, h_buf_b, post_buf, comb_buf, h_buf_a,
                        pre_ffn, weights.layers[next_l].attn_norm, x_norm,
                        (tap_slot >= 0) ? d_verify_taps : nullptr, tap_slot, M, stream);
                } else if (next_l == cfg.num_layers) {
                    e = nsa_state.mhc_post_and_next_collapse(
                        ffn_allred, h_buf_b, post_buf, comb_buf, h_buf_a,
                        pre_ffn, weights.final_norm, final_normed,
                        nullptr, -1, M, stream);
                } else {
                    e = nsa_state.mhc_post_expand(
                        ffn_allred, h_buf_b, post_buf, comb_buf, h_buf_a, M, stream);
                }
                if (e != cudaSuccess) return e;

                float* old_cur = pre_cur;
                float* old_attn = pre_attn;
                pre_cur = pre_ffn;
                pre_attn = old_cur;
                pre_ffn = old_attn;
            }

            if (cfg.num_layers == 0) {
                e = nsa_state.mhc_collapse_rmsnorm(
                    h_buf_a, pre_cur, weights.final_norm, final_normed, M, stream);
                if (e != cudaSuccess) return e;
            }

            if (weights.lm_head_bf16_tp) {
                e = head_top1_bf16(
                    final_normed, weights.lm_head_bf16_tp, tp_vocab_shard(cfg.tp_size),
                    logits_scratch, d_local_top1, M, vocab_offset,
                    valid_rows_shard, stream);
            } else {
                e = fp8_ws.head_top1(
                    final_normed, weights.lm_head_tp, logits_scratch,
                    d_local_top1, M, vocab_offset, valid_rows_shard, stream);
            }
            if (e != cudaSuccess) return e;

            e = comm.allmax_top1(d_local_top1, d_global_top1, M, stream);
            if (e != cudaSuccess) return e;

            return cudaSuccess;
        };

        cudaError_t body_err = body();
        cudaGraph_t g = nullptr;
        cudaError_t end_err = cudaStreamEndCapture(stream, &g);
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
        graph_exec[M] = exec;
        return cudaSuccess;
    }

    // ------------------------------------------------------------------------
    // Autonomous lockstep decode loop (identical control flow on all 3 ranks)
    // ------------------------------------------------------------------------
    bool decode_loop(const GenerationParams& params,
                     int32_t anchor,
                     int32_t anchor_pos,
                     std::vector<int32_t>* out_ids,
                     GenerationMetrics* metrics,
                     void (*on_token)(int32_t, void*),
                     void* user_ctx) {
        double t_decode_start = now_ms();
        if (params.max_tokens <= 0) return true;
        int output_count = 0;
        int32_t pos = anchor_pos + 1; // position of the current anchor token
        const int max_draft = std::max(0, std::min({params.max_draft, 15, MAX_VERIFY_ROWS - 1}));
        const int min_draft = std::max(0, std::min(params.min_draft, max_draft));

        dual_sam.sync_history(host_seq.data(), (int)host_seq.size());

        std::vector<int32_t> sam_hist;
        sam_hist.reserve(host_seq.size() + (size_t)params.max_tokens + 32);
        while (true) {
            if (metrics) metrics->decode_rounds++;
            if (!params.ignore_eos && anchor == params.eos_token_id) break;
            if (output_count >= params.max_tokens) break;

            DeviceStepState hs;
            std::memset(&hs, 0, sizeof(hs));
            hs.start_pos = pos;
            hs.tokens[0] = anchor;
            hs.positions[0] = pos;
            hs.parent[0] = -1;
            hs.anc_mask[0] = 1u;
            int M = 1;
            auto add_tree_child = [&](int parent_r, int32_t tok) -> int {
                if (M >= MAX_VERIFY_ROWS || M >= 16 || parent_r < 0 || parent_r >= M) return -1;
                // Avoid duplicate sibling tokens under the same parent
                for (int c = parent_r + 1; c < M; ++c) {
                    if (hs.parent[c] == parent_r && hs.tokens[c] == tok) return c;
                }
                int r = M++;
                hs.tokens[r] = tok;
                hs.positions[r] = hs.positions[parent_r] + 1;
                hs.parent[r] = parent_r;
                hs.anc_mask[r] = hs.anc_mask[parent_r] | (1u << r);
                return r;
            };

            bool sam_used = false;

            // 1. Dual-SAM n-gram draft (CPU, deterministic across all ranks)
            if (params.use_dual_sam && max_draft > 0) {
                sam_hist.assign(host_seq.begin(), host_seq.end());
                sam_hist.push_back(anchor);
                int32_t sam_buf[24];
                int k_sam = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                             sam_buf, max_draft);
                if (k_sam > 0) {
                    int k = std::min(k_sam, std::min(max_draft, 15));
                    int cur_p = 0;
                    for (int i = 0; i < k; ++i) {
                        cur_p = add_tree_child(cur_p, sam_buf[i]);
                        if (cur_p < 0) break;
                    }
                    sam_used = true;
                    if (metrics) metrics->sam_hits++;
                }
            }

            // 2. Single-pass DSpark-7 TP=3 MTP block draft + Top-2 Markov Speculative Tree + Dual-SAM extension
            if (!sam_used && params.use_dspark && dspark_active && max_draft > 0) {
                int32_t dsp[DSPARK_BLOCK_SIZE] = {0};
                float   cf[DSPARK_BLOCK_SIZE] = {0.f};
                int32_t top2_tok[DSPARK_BLOCK_SIZE] = {0};
                float   top2_gap[DSPARK_BLOCK_SIZE] = {0.f};
                int32_t top2_next[DSPARK_BLOCK_SIZE] = {0};
                double td = now_ms();
                cudaError_t e = dspark.draft_block5(
                    anchor, anchor_pos, d_anchor_tap, weights, nsa_state, fp8_ws, moe_ws,
                    comm, dsp, cf, stream, top2_tok, top2_gap, top2_next);
                if (!cuda_ok(e, "dspark.draft_block5")) return false;

                int k_dsp = 0;
                int maxk1 = std::min(max_draft, DSPARK_BLOCK_SIZE);
                // GB10 f(M) hardware-optimal marginal throughput break-even ramp:
                // Each extra verify row streams ~4.3 ms of routed MXFP4 experts on 273 GB/s LPDDR5X.
                // High-confidence C++/UE5 bursts (cf >= 0.55) draft all 7 tokens unhindered, while high-entropy
                // thinking/JSON steps prune doomed low-survival tail slots 2..6 instead of burning dead MoE DRAM!
                static constexpr float kSlotRamp[8] = {0.00f, 0.00f, 0.03f, 0.07f, 0.11f, 0.15f, 0.19f, 0.23f};
                float cum_surv = 1.0f;
                const float min_cum = params.confidence_threshold * 0.42f;
                for (int i = 0; i < maxk1; ++i) {
                    cum_surv *= cf[i];
                    const float th_i = params.confidence_threshold + kSlotRamp[i < 8 ? i : 7];
                    if (i < min_draft || (cf[i] >= th_i && (i < 2 || cum_surv >= min_cum))) {
                        k_dsp = i + 1;
                    } else {
                        break;
                    }
                }
                int cur_p = 0;
                for (int i = 0; i < k_dsp; ++i) {
                    cur_p = add_tree_child(cur_p, dsp[i]);
                    if (cur_p < 0) break;
                }
                int k_primary = M - 1;

                // Zero-cost Dual-SAM tail extension on primary DSpark chain (full up to 15 draft tokens = M<=16!)
                bool sam_extended = false;
                const int tree_cap = std::min(16, MAX_VERIFY_ROWS);
                if (params.use_dual_sam && k_primary >= 2 && M < tree_cap) {
                    sam_hist.assign(host_seq.begin(), host_seq.end());
                    for (int i = 0; i <= k_primary; ++i) sam_hist.push_back(hs.tokens[i]);
                    int32_t sam_ext[24];
                    int room_ext = std::min(max_draft - k_primary, tree_cap - M);
                    if (room_ext > 0) {
                        int k_ext = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                                     sam_ext, room_ext);
                        if (k_ext > 0) {
                            int take = std::min(k_ext, room_ext);
                            for (int i = 0; i < take; ++i) {
                                cur_p = add_tree_child(cur_p, sam_ext[i]);
                                if (cur_p < 0) break;
                            }
                            sam_extended = true;
                            if (metrics) metrics->sam_hits++;
                        } else if (k_primary >= 3 && M <= 7 && cf[k_primary - 1] < 0.55f) {
                            // Cap mutually-exclusive Dual-SAM rescue branch to 1 token so we never burn 5 dead MoE rows!
                            sam_hist.pop_back();
                            int k_alt = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                                         sam_ext, 2);
                            if (k_alt >= 2 && sam_ext[0] != hs.tokens[k_primary]) {
                                add_tree_child(k_primary - 1, sam_ext[0]);
                                sam_extended = true;
                                if (metrics) metrics->sam_hits++;
                            }
                        }
                    }
                }

                // Precision 1-row Top-2 Markov rescue node:
                // Attach AT MOST ONE 1-token Top-2 alternative (+1 verify row) at the earliest true 2-way split
                // in slots 0..3 where prefix confidence >= 0.68, slot confidence < 0.62, and logit gap < 1.25!
                const int branch_tree_cap = std::min(11, MAX_VERIFY_ROWS);
                if (!sam_extended && max_draft >= 4 && M < branch_tree_cap) {
                    const int cand_lim = std::min({maxk1, k_dsp + 1, 4, DSPARK_BLOCK_SIZE});
                    for (int b = 0; b < cand_lim; ++b) {
                        if (b > 0 && cf[b - 1] < 0.68f) break;
                        if (cf[b] >= 0.62f) continue;
                        if (top2_tok[b] < 0 || top2_tok[b] >= VOCAB_SIZE) continue;
                        if (b < k_dsp && top2_tok[b] == dsp[b]) continue;
                        if (top2_gap[b] >= 1.25f) continue;
                        if (b == k_dsp && M + 1 < branch_tree_cap) {
                            add_tree_child(b, dsp[b]);
                        }
                        add_tree_child(b, top2_tok[b]);
                        break;
                    }
                }
                (void)top2_next;

                if (metrics) metrics->draft_ms += now_ms() - td;
            }

            hs.rows = M;
            const int drafted = M - 1;
            if (metrics) metrics->drafted_tokens += drafted;

            // 3. Target verify through captured graph (100% stock BF16 LM head + exact tree attention/compressor/engram)
            if (!engram.prepare_step_patch_tree(hs, stream)) return false;
            if (!cuda_ok(cudaMemcpyAsync(d_step, &hs, sizeof(hs), cudaMemcpyHostToDevice, stream),
                         "step state H2D")) return false;

            if (!graph_exec[M]) {
                cudaError_t ge = build_verify_graph(M);
                if (!cuda_ok(ge, "build_verify_graph")) return false;
            }

            double tv = now_ms();
            if (!cuda_ok(cudaGraphLaunch(graph_exec[M], stream), "cudaGraphLaunch")) return false;
            if (!cuda_ok(cudaMemcpyAsync(h_global_top1, d_global_top1,
                                         (size_t)M * sizeof(Top1Pair),
                                         cudaMemcpyDeviceToHost, stream),
                         "top1 D2H(verify)")) return false;
            if (!cuda_ok(cudaStreamSynchronize(stream), "verify sync")) return false;
            if (metrics) metrics->verify_ms += now_ms() - tv;

            // 4. Exact greedy tree acceptance walk (100% deterministic & identical across all 3 ranks)
            int32_t accepted_row_ids[MAX_VERIFY_ROWS];
            int32_t accepted_toks[MAX_VERIFY_ROWS];
            int accepted_rows = 0;
            int cur_row = 0;
            accepted_row_ids[accepted_rows] = 0;
            accepted_toks[accepted_rows] = hs.tokens[0];
            ++accepted_rows;
            while (true) {
                const int32_t target_tok = h_global_top1[cur_row].token_id;
                int next_row = -1;
                for (int c = cur_row + 1; c < M; ++c) {
                    if (hs.parent[c] == cur_row && hs.tokens[c] == target_tok) {
                        next_row = c;
                        break;
                    }
                }
                if (next_row < 0) break;
                cur_row = next_row;
                accepted_row_ids[accepted_rows] = cur_row;
                accepted_toks[accepted_rows] = hs.tokens[cur_row];
                ++accepted_rows;
            }
            const int a = accepted_rows - 1;
            const int32_t new_anchor = h_global_top1[cur_row].token_id;

            // 5. Commit accepted path state into window rings, compressed KV/Indexer banks, Engram, and DSpark rings
            if (!cuda_ok(nsa_state.commit_verified_tree(pos, accepted_row_ids, accepted_rows, stream),
                         "commit_verified_tree")) return false;
            engram.commit_tokens_host(accepted_toks, pos, accepted_rows, stream);

            for (int i = 0; i < accepted_rows; ++i) host_seq.push_back(accepted_toks[i]);

            if (dspark_active) {
                bool is_contiguous_prefix = (cur_row == a);
                for (int i = 0; i < accepted_rows && is_contiguous_prefix; ++i) {
                    if (accepted_row_ids[i] != i) is_contiguous_prefix = false;
                }
                const __nv_bfloat16* seed_src = d_verify_taps;
                if (!is_contiguous_prefix) {
                    if (!cuda_ok(cudaMemcpyAsync(d_accepted_rows, accepted_row_ids,
                                                 (size_t)accepted_rows * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream),
                                 "accepted_rows H2D")) return false;
                    k_gather_accepted_taps<<<accepted_rows, 256, 0, stream>>>(
                        d_verify_taps, d_tail_taps, d_accepted_rows, accepted_rows);
                    if (!cuda_ok(cudaGetLastError(), "k_gather_accepted_taps")) return false;
                    seed_src = d_tail_taps;
                }
                if (!cuda_ok(dspark.seed_rings(seed_src, weights, nsa_state, fp8_ws,
                                               pos, accepted_rows, stream),
                             "seed_rings(verify)")) return false;
            }
            dual_sam.sync_history(host_seq.data(), (int)host_seq.size());

            if (metrics) {
                metrics->accepted_tokens += a;
            }

            // 6. Emit newly committed tokens accepted_toks[0..a]
            bool stop = false;
            for (int i = 0; i < accepted_rows; ++i) {
                int32_t tok = accepted_toks[i];
                if (!params.ignore_eos && tok == params.eos_token_id) {
                    stop = true;
                    break;
                }
                if (out_ids) out_ids->push_back(tok);
                if (on_token) on_token(tok, user_ctx);
                output_count++;
                if (output_count >= params.max_tokens) {
                    stop = true;
                    break;
                }
            }
            if (stop) break;

            if (!params.ignore_eos && new_anchor == params.eos_token_id) break;

            anchor = new_anchor;
            pos += accepted_rows;
            anchor_pos = pos - 1;
        }

        if (metrics) {
            metrics->output_tokens = output_count;
            double elapsed = now_ms() - t_decode_start;
            metrics->decode_ms += elapsed;
        }
        return true;
    }
};

// ----------------------------------------------------------------------------
// AldriseDsv41Engine public API
// ----------------------------------------------------------------------------
AldriseDsv41Engine::AldriseDsv41Engine() : impl_(new Impl()) {}

AldriseDsv41Engine::~AldriseDsv41Engine() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool AldriseDsv41Engine::init(const Config& cfg) {
    if (!impl_) return false;
    Impl& im = *impl_;
    if (im.initialized) return true;

    if ((cfg.tp_size != 3 && cfg.tp_size != 4) || cfg.tp_rank < 0 || cfg.tp_rank >= cfg.tp_size) {
        fprintf(stderr, "[dsv41-engine] invalid rank %d for tp_size %d\n", cfg.tp_rank, cfg.tp_size);
        return false;
    }
    if (cfg.model_dir.empty()) {
        fprintf(stderr, "[dsv41-engine] model_dir is empty\n");
        return false;
    }
    im.cfg = cfg;
    const int vocab_shard = tp_vocab_shard(cfg.tp_size);
    im.max_rows = std::max(MAX_VERIFY_ROWS,
                           std::min(cfg.prefill_chunk > 0 ? cfg.prefill_chunk : 4096,
                                    MAX_PREFILL_CHUNK));
    im.chunk_size = std::max(1, std::min(cfg.prefill_chunk > 0 ? cfg.prefill_chunk : 4096,
                                         MAX_PREFILL_CHUNK));
    im.vocab_offset = cfg.tp_rank * vocab_shard;
    int valid = VOCAB_SIZE - im.vocab_offset;
    im.valid_rows_shard = std::max(0, std::min(valid, vocab_shard));
    im.dspark_active = cfg.enable_dspark && cfg.num_layers >= NUM_LAYERS;

    for (int i = 0; i <= MAX_VERIFY_ROWS; ++i) im.graph_exec[i] = nullptr;

    if (!cuda_ok(cudaSetDevice(0), "cudaSetDevice")) return false;
    int least_prio = 0, greatest_prio = 0;
    cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    if (!cuda_ok(cudaStreamCreateWithPriority(&im.stream, cudaStreamNonBlocking, greatest_prio),
                 "stream create"))
        return false;
    if (!cuda_ok(cudaStreamCreateWithPriority(&im.mhc_stream, cudaStreamNonBlocking, least_prio),
                 "mhc_stream create"))
        return false;
    if (!cuda_ok(cudaEventCreateWithFlags(&im.ev_mhc_fork, cudaEventDisableTiming), "ev_mhc_fork create"))
        return false;
    if (!cuda_ok(cudaEventCreateWithFlags(&im.ev_mhc_join, cudaEventDisableTiming), "ev_mhc_join create"))
        return false;

    if (!im.comm.init(cfg.tp_rank, cfg.head_ip.c_str(), cfg.rdma_tcp_port, cfg.sim_loopback, cfg.tp_size)) {
        fprintf(stderr, "[dsv41-engine] Tp3RdmaComm::init failed\n");
        return false;
    }
    if (!cuda_ok(im.fp8_ws.init(im.max_rows, 15360, 32768), "fp8_ws.init")) return false;
    if (!cuda_ok(im.moe_ws.init(im.max_rows, cfg.tp_size), "moe_ws.init")) return false;
    if (!cuda_ok(im.nsa_state.init(cfg.tp_rank, cfg.max_seq_len, im.max_rows, cfg.tp_size),
                 "nsa_state.init")) return false;
    if (!im.engram.init(cfg.tp_rank, cfg.packed_engram_dir.c_str(), cfg.tokmap_path.c_str(),
                        cfg.max_seq_len, cfg.engram_hot_mib, cfg.tp_size)) {
        fprintf(stderr, "[dsv41-engine] EngramTp3Runtime::init failed\n");
        return false;
    }
    if (im.dspark_active) {
        if (!cuda_ok(im.dspark.init(cfg.tp_rank, cfg.max_seq_len, cfg.tp_size), "dspark.init")) return false;
    }

    if (!im.loader.load(cfg.model_dir.c_str(), cfg.tp_rank, &im.weights, im.stream,
                        cfg.num_layers, im.dspark_active, 10.0, cfg.tp_size)) {
        fprintf(stderr, "[dsv41-engine] Tp3WeightLoader::load failed\n");
        return false;
    }
    im.weights_loaded = true;

    size_t mr = (size_t)im.max_rows;
    bool ok = true;
    ok &= im.alloc_dev(&im.h_buf_a, mr * HC_FLAT_DIM, "h_buf_a");
    ok &= im.alloc_dev(&im.h_buf_b, mr * HC_FLAT_DIM, "h_buf_b");
    ok &= im.alloc_dev(&im.x_norm, mr * HIDDEN_DIM, "x_norm");
    ok &= im.alloc_dev(&im.attn_partial, mr * HIDDEN_DIM, "attn_partial");
    ok &= im.alloc_dev(&im.attn_allred, mr * HIDDEN_DIM, "attn_allred");
    ok &= im.alloc_dev(&im.ffn_partial, mr * HIDDEN_DIM, "ffn_partial_f32");
    ok &= im.alloc_dev(&im.ffn_allred, mr * HIDDEN_DIM, "ffn_allred");
    ok &= im.alloc_dev(&im.final_normed, (size_t)MAX_VERIFY_ROWS * HIDDEN_DIM, "final_normed");
    ok &= im.alloc_dev(&im.pre_buf0, mr * HC_MULT, "pre_buf0");
    ok &= im.alloc_dev(&im.pre_buf1, mr * HC_MULT, "pre_buf1");
    ok &= im.alloc_dev(&im.pre_buf2, mr * HC_MULT, "pre_buf2");
    ok &= im.alloc_dev(&im.post_buf, mr * HC_MULT, "post_buf");
    ok &= im.alloc_dev(&im.comb_buf, mr * HC_MULT * HC_MULT, "comb_buf");
    ok &= im.alloc_dev(&im.d_prefill_tokens, mr, "d_prefill_tokens");
    ok &= im.alloc_dev(&im.d_verify_taps, (size_t)MAX_VERIFY_ROWS * 15360, "d_verify_taps");
    ok &= im.alloc_dev(&im.d_tail_taps, (size_t)132 * 15360, "d_tail_taps");
    ok &= im.alloc_dev(&im.d_anchor_tap, (size_t)15360, "d_anchor_tap");
    ok &= im.alloc_dev(&im.d_local_top1, (size_t)MAX_VERIFY_ROWS, "d_local_top1");
    ok &= im.alloc_dev(&im.d_global_top1, (size_t)MAX_VERIFY_ROWS, "d_global_top1");
    ok &= im.alloc_dev(&im.d_accepted_rows, (size_t)MAX_VERIFY_ROWS, "d_accepted_rows");
    ok &= im.alloc_dev(&im.logits_scratch, (size_t)MAX_VERIFY_ROWS * vocab_shard,
                       "logits_scratch");
    if (ok) {
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&im.d_step), sizeof(DeviceStepState));
        if (e != cudaSuccess) {
            fprintf(stderr, "[dsv41-engine] cudaMalloc d_step failed: %s\n", cudaGetErrorString(e));
            ok = false;
        } else {
            im.bytes += sizeof(DeviceStepState);
        }
    }
    if (!ok) {
        fprintf(stderr, "[dsv41-engine] buffer allocation failed\n");
        return false;
    }

    if (!cuda_ok(cudaMemsetAsync(im.d_step, 0, sizeof(DeviceStepState), im.stream),
                 "memset d_step")) return false;
    if (!im.reset_state()) return false;

    // Pre-capture & instantiate verify CUDA graphs M = 1..16 at startup so first user requests pay 0 ms capture overhead!
    for (int m = 1; m <= std::min(16, MAX_VERIFY_ROWS); ++m) {
        if (!cuda_ok(im.build_verify_graph(m), "prebuild_verify_graph")) return false;
    }
    if (!im.reset_state()) return false;

    im.initialized = true;
    return true;
}

void AldriseDsv41Engine::shutdown() {
    if (!impl_) return;
    Impl& im = *impl_;
    if (im.initialized && im.cfg.tp_rank == 0) {
        StepControlCmd stop_cmd;
        std::memset(&stop_cmd, 0, sizeof(stop_cmd));
        stop_cmd.op = 0;
        im.comm.broadcast_cmd(&stop_cmd);
    }
    if (im.stream) {
        cudaStreamSynchronize(im.stream);
    }
    for (int i = 0; i <= MAX_VERIFY_ROWS; ++i) {
        if (im.graph_exec[i]) {
            cudaGraphExecDestroy(im.graph_exec[i]);
            im.graph_exec[i] = nullptr;
        }
    }
    im.free_dev(im.h_buf_a);
    im.free_dev(im.h_buf_b);
    im.free_dev(im.x_norm);
    im.free_dev(im.attn_partial);
    im.free_dev(im.attn_allred);
    im.free_dev(im.ffn_partial);
    im.free_dev(im.ffn_allred);
    im.free_dev(im.final_normed);
    im.free_dev(im.pre_buf0);
    im.free_dev(im.pre_buf1);
    im.free_dev(im.pre_buf2);
    im.free_dev(im.post_buf);
    im.free_dev(im.comb_buf);
    im.free_dev(im.d_prefill_tokens);
    im.free_dev(im.d_verify_taps);
    im.free_dev(im.d_tail_taps);
    im.free_dev(im.d_anchor_tap);
    im.free_dev(im.d_local_top1);
    im.free_dev(im.d_global_top1);
    im.free_dev(im.d_accepted_rows);
    im.free_dev(im.logits_scratch);
    im.free_dev(im.d_step);

    if (im.initialized) {
        if (im.dspark_active) im.dspark.shutdown();
        im.engram.shutdown();
        im.nsa_state.shutdown();
        im.moe_ws.shutdown();
        im.fp8_ws.shutdown();
        if (im.weights_loaded) {
            im.loader.free_all();
            im.weights_loaded = false;
        }
        im.comm.shutdown();
        im.initialized = false;
    }
    if (im.ev_mhc_fork) {
        cudaEventDestroy(im.ev_mhc_fork);
        im.ev_mhc_fork = nullptr;
    }
    if (im.ev_mhc_join) {
        cudaEventDestroy(im.ev_mhc_join);
        im.ev_mhc_join = nullptr;
    }
    if (im.mhc_stream) {
        cudaStreamDestroy(im.mhc_stream);
        im.mhc_stream = nullptr;
    }
    if (im.stream) {
        cudaStreamDestroy(im.stream);
        im.stream = nullptr;
    }
}

void AldriseDsv41Engine::run_worker_loop() {
    if (!impl_ || !impl_->initialized) return;
    Impl& im = *impl_;
    if (im.cfg.tp_rank == 0) return;

    while (true) {
        StepControlCmd cmd;
        std::memset(&cmd, 0, sizeof(cmd));
        if (!im.comm.broadcast_cmd(&cmd)) break;
        if (cmd.op == 0) break;
        if (cmd.op == 1) {
            im.reset_state();
            continue;
        }
        if (cmd.op == 2) {
            int M = cmd.rows;
            if (M <= 0) continue;
            std::vector<int32_t> toks((size_t)M);
            if (!im.comm.broadcast_prefill_tokens(toks.data(), M)) break;
            bool last = (cmd.flags & 1) != 0;
            if (!im.run_prefill_chunk(cmd.start_pos, toks.data(), M, last)) break;
            for (int i = 0; i < M; ++i) im.host_seq.push_back(toks[i]);
            continue;
        }
        if (cmd.op == 3) {
            GenerationParams p;
            p.max_tokens = cmd.rows;
            p.use_dspark = (cmd.flags & 1) != 0;
            p.use_dual_sam = (cmd.flags & 2) != 0;
            p.ignore_eos = (cmd.flags & 4) != 0;
            p.min_draft = cmd.tokens[2];
            p.max_draft = cmd.tokens[3];
            float th = 0.45f;
            std::memcpy(&th, &cmd.tokens[4], sizeof(float));
            p.confidence_threshold = th;
            p.eos_token_id = cmd.tokens[5];
            int32_t anchor = cmd.tokens[0];
            int32_t anchor_pos = cmd.tokens[1];
            if (!im.decode_loop(p, anchor, anchor_pos, nullptr, nullptr, nullptr, nullptr)) break;
            continue;
        }
    }
}

int AldriseDsv41Engine::max_seq_len() const {
    return (impl_ && impl_->initialized) ? impl_->cfg.max_seq_len : 0;
}

bool AldriseDsv41Engine::generate(const std::vector<int32_t>& prompt_ids,
                                  const GenerationParams& params,
                                  std::vector<int32_t>* out_ids,
                                  GenerationMetrics* out_metrics,
                                  void (*on_token)(int32_t tok, void* user),
                                  void* user_ctx) {
    if (!impl_ || !impl_->initialized) return false;
    Impl& im = *impl_;
    if (im.cfg.tp_rank != 0) return false;
    if (prompt_ids.empty()) return false;
    if ((int)prompt_ids.size() > im.cfg.max_seq_len) {
        fprintf(stderr, "[dsv41-engine] prompt length %zu exceeds max_seq_len %d\n",
                prompt_ids.size(), im.cfg.max_seq_len);
        return false;
    }

    if (out_ids) out_ids->clear();
    if (out_metrics) *out_metrics = GenerationMetrics{};

    // Reset remote state in lockstep
    StepControlCmd reset_cmd;
    std::memset(&reset_cmd, 0, sizeof(reset_cmd));
    reset_cmd.op = 1;
    if (!im.comm.broadcast_cmd(&reset_cmd)) return false;
    if (!im.reset_state()) return false;

    GenerationParams eff = params;
    int room = im.cfg.max_seq_len - (int)prompt_ids.size();
    if (room < 0) room = 0;
    if (eff.max_tokens > room) eff.max_tokens = room;

    if (out_metrics) {
        out_metrics->prompt_tokens = (int)prompt_ids.size();
        out_metrics->decode_rounds = 0;
        out_metrics->drafted_tokens = 0;
        out_metrics->accepted_tokens = 0;
        out_metrics->sam_hits = 0;
    }

    // ---------------- Prefill (chunked, eager) ----------------
    double t_prefill = now_ms();
    int P = (int)prompt_ids.size();
    for (int chunk_start = 0; chunk_start < P; chunk_start += im.chunk_size) {
        int M = std::min(im.chunk_size, P - chunk_start);
        bool last = (chunk_start + M == P);

        StepControlCmd c;
        std::memset(&c, 0, sizeof(c));
        c.op = 2;
        c.start_pos = chunk_start;
        c.rows = M;
        c.flags = last ? 1 : 0;
        if (!im.comm.broadcast_cmd(&c)) return false;
        if (!im.comm.broadcast_prefill_tokens(
                const_cast<int32_t*>(prompt_ids.data() + chunk_start), M)) return false;

        if (!im.run_prefill_chunk(chunk_start, prompt_ids.data() + chunk_start, M, last))
            return false;
        for (int i = 0; i < M; ++i) im.host_seq.push_back(prompt_ids[chunk_start + i]);
    }
    if (out_metrics) out_metrics->prefill_ms = now_ms() - t_prefill;

    // ---------------- Decode/Verify (autonomous lockstep after this one cmd) ----
    StepControlCmd gcmd;
    std::memset(&gcmd, 0, sizeof(gcmd));
    gcmd.op = 3;
    gcmd.start_pos = P - 1; // anchor_pos (tap position)
    gcmd.rows = eff.max_tokens;
    gcmd.flags = (eff.use_dspark ? 1 : 0) | (eff.use_dual_sam ? 2 : 0) |
                 (eff.ignore_eos ? 4 : 0);
    gcmd.tokens[0] = im.anchor_token;
    gcmd.tokens[1] = P - 1;
    gcmd.tokens[2] = eff.min_draft;
    gcmd.tokens[3] = eff.max_draft;
    float th = eff.confidence_threshold;
    std::memcpy(&gcmd.tokens[4], &th, sizeof(float));
    gcmd.tokens[5] = eff.eos_token_id;
    if (!im.comm.broadcast_cmd(&gcmd)) return false;

    if (!im.decode_loop(eff, im.anchor_token, P - 1, out_ids, out_metrics, on_token, user_ctx))
        return false;
    return true;
}

} // namespace aldrise_dsv41
