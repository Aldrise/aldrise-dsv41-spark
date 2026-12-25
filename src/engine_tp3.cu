#ifdef DSV41_NSA_PREFIX_VIEW
// Host-only accessor compiled with the existing NSA implementation. Avoid
// duplicating its private layout or assuming offsets between allocations.
#include "kernels_nsa_mhc.cu"
namespace aldrise_dsv41 {
NsaMhcState::PrefixBuffers NsaMhcState::prefix_buffers() {
    if (!impl_) return {};
    return {impl_->cur_window_rings(), impl_->cur_kv_tail(), impl_->cur_score_tail()};
}
NsaMhcState::FullPrefixBuffers NsaMhcState::prefix_full_buffers() {
    NsaMhcState::FullPrefixBuffers b;
    if (!impl_) return b;
    b.windows = impl_->cur_window_rings();
    b.kv_tail = impl_->cur_kv_tail();
    b.score_tail = impl_->cur_score_tail();
    for (int i = 0; i < 4; ++i) {
        b.comp_kv[i] = impl_->cur_comp_kv(i);
        b.comp_kv_fp4[i] = impl_->cur_comp_kv_fp4(i);
        b.index_k[i] = impl_->cur_index_k(i);
    }
    return b;
}
}
#else
#include "dsv41_aldrise.cuh"
#include "v2_fp8x.cuh"
#include "v2_fp8h.cuh"
#include "v2_router_bf16x.cuh"
#include "v2_dspark16_pool.cuh"
#include "v2_packed_cache_flags.h"
#include "v2_packed_anchor.cuh"
#include "shared_gumbel.cuh"
#include "prefill_plan.h"
#include "head_screen.cuh"
#include "v2_w72_decode_opt.cuh"
#include "v2_l2_lmhead.cuh"
#include "draft_width.h"
#include "copy_sam_w11.h"
#include "prefill_rows.h"
#include "engram_layout.h"
#include "v2_packed_cache.h"
#include "v2_tma_moe.cuh"
#include "v2_w72_mega_mhc_fp8.cuh"
#include "v2_decode_moe.cuh"
#include "v2_decode_moe_tc.cuh"
#include "v2_decode_plan.cuh"
#include "v2_mxfp4_index.cuh"
#include "v2_lean_rdma.cuh"
#include "v2_top1_cand.cuh"
#include "v2_prefill_kernels.cuh"
#include "v2_decode_tma.cuh"
#include "v2_tma_moe_fp4.cuh"
#include "v2_dec_fp4.cuh"
#include "v2_pf_dense_fp4.cuh"
#include "cf_mlp_w12.h"
#include "v2_prefix_pool.h"
#include "v2_mem_log.h"
#include "v2_prompt_logprobs.cuh"
#include "v2_slot_sam.h"
#include "v2_tree_spec.h"
#include "v2_dp_tree_spec.h"
#include <memory>

#include <sys/stat.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace aldrise_dsv41 {

bool matching_engram_samples(const char* model_dir, const char* filename, int layer, int rank, int parts);

static inline bool l2_lmhead_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_L2_LMHEAD");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}

static inline bool tree_spec_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_V2_TREE_SPEC");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}

static inline bool w57_head_gmax() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W57_HEAD_GMAX");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

static inline bool w60_head_pca() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W60_HEAD_PCA");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

static inline bool w60_head_pca_glb() {
    static const bool on = []() {
        if (!w60_head_pca()) return false;
        const char* v = std::getenv("DSV41_W60_HEAD_PCA_GLB");
        return !(v && v[0] == '0' && !v[1]);
    }();
    return on;
}

// Wave 70 cross-TU hooks (defined in kernels_nsa_mhc.cu / dspark_drafter.cu).
extern thread_local bool dsv41_w70_seed_use_fp4;
void w70_clear_bf16x_attn();
void w70_register_bf16x_attn(const __nv_bfloat16* raw, const v2_router_bf16x::RouterMat* mat);
cudaError_t w70_v2_packed_attn_kv_ring_vec(NsaMhcState& st, int layer_id, int nslots,
        const int* banks, const int* L, const int* Gs, const int* lp, cudaStream_t s);
cudaError_t w70_v2_packed_attn_sparse_vec(NsaMhcState& st, int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int nslots, const int* banks, const int* lv, const int* Js,
        const int* Gs, cudaStream_t s);
cudaError_t w70_v2_packed_comp_state_only(NsaMhcState& st, int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int M, cudaStream_t s);
cudaError_t w70_v2_packed_attn_dense_off(NsaMhcState& st, int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int tp_rank, int nslots, const int* slot_J, const int* slot_lv,
        const int* slot_start, int total_rows, const __nv_bfloat16* x_all, cudaStream_t s);
cudaError_t w70_v2_packed_attn_sparse_off(NsaMhcState& st, int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int lv, int Js, int chunk_start, cudaStream_t s);

static inline bool w70_fp8h_sw2_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W70_FP8H_SW2");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
static inline bool w70_fp8h_extra_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W70_FP8H_EXTRA");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}
static inline bool w70_par192_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W70_PAR192");
        if (v && *v) return std::atoi(v) != 0;
        const char* v67 = std::getenv("DSV41_W67_TOPK_PAR");
        if (v67 && *v67) return std::atoi(v67) != 0;
        return true;
    }();
    return on;
}
static inline bool w70_pctree_adapt_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W70_PCTREE_ADAPT");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
static inline bool w70_b1_cal_guard_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W70_B1_CAL_GUARD");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}

static inline bool w57_spin_sync() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W57_SPIN_SYNC");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

static inline bool w57_rdma_cancel() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W57_RDMA_CANCEL");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

static inline bool w57_sam_price() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W57_SAM_PRICE");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// Wave 65-A: fused AllReduce-wait + mHC-post + next-collapse + RMSNorm.
// Opt-in only (DSV41_W65_FUSED_AR_MHC=1): live 4-Spark RoCE measurements showed
// separate v2.ring->allreduce + W55 mhc_post_and_next_collapse is 2.9-4.0 ms/step
// faster across M=1..64.
static inline bool w65_fused_ar_mhc() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W65_FUSED_AR_MHC");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}
static inline int w65_fused_ar_mhc_min_m() {
    static const int mm = []() {
        const char* v = std::getenv("DSV41_W65_FUSED_AR_MHC_MIN_M");
        return (v && v[0]) ? std::atoi(v) : 17;
    }();
    return mm;
}

// Wave 65-A: lockless 2-hop RoCE bcast_host for op=4 cancel (3.2 us vs 45-300 us).
// Default ON when v2.ring->bcast_host_ready() (set DSV41_W65_BCAST_HOST=0 to disable).
static inline bool w65_bcast_host() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W65_BCAST_HOST");
        return !(v && v[0] == '0' && !v[1]);
    }();
    return on;
}

// Wave 65-B: hardware persisting L2 pinning for TP4 Markov FP8 head.
// On GB10 (24 MiB L2), PTX evict_last/evict_first already preserves Markov with
// 0% cold-stream overhead while reserving 8+ MiB hurts cold streaming (-0.7 ms/step);
// auto-enable only on large-L2 GPUs (L2 >= 64 MiB, e.g. RTX PRO 6000 128 MiB L2),
// or override explicitly with DSV41_W65_L2_PIN=1 / 0.
static inline int w65_l2_pin_mode() {
    static const int mode = []() {
        const char* v = std::getenv("DSV41_W65_L2_PIN");
        if (!v || !*v) return -1; // auto
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    return mode;
}

namespace {

__global__ void k_w57_signal_host(uint32_t* __restrict__ d_flag, uint32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(d_flag), "r"(val) : "memory");
    }
}

__global__ void k_w57_set_cancel(float* __restrict__ d_buf, float val) {
    if (threadIdx.x < 4 && blockIdx.x == 0) {
        d_buf[threadIdx.x] = (threadIdx.x == 0) ? val : 0.0f;
    }
}

static inline double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

// Wave 45: compact per-layer MoE plan stats (profiling only). Writes
// {U, maxc, tiles, hot, cold} into out[0..4].
__global__ void w45_moe_stats_scalar_k(const v2_decode_moe::Plan* p, int* out) {
    if (blockIdx.x || threadIdx.x) return;
    const int tiles = p->tile_count;
    int maxc = 0;
    for (int i = 0; i < tiles; ++i)
        if (p->groups[i].count > maxc) maxc = p->groups[i].count;
    out[0] = p->active;
    out[1] = maxc;
    out[2] = tiles;
    out[3] = 0;
    out[4] = p->active;
}
__global__ void w45_moe_stats_tc_k(const v2_decode_moe_tc::HybridPlan* hp, int* out) {
    if (blockIdx.x || threadIdx.x) return;
    int maxc = 0;
    for (int i = 0; i < hp->hot_count; ++i)
        if (hp->hot_count_rows[i] > maxc) maxc = hp->hot_count_rows[i];
    for (int i = 0; i < hp->cold.tile_count; ++i)
        if (hp->cold.groups[i].count > maxc) maxc = hp->cold.groups[i].count;
    out[0] = hp->hot_count + hp->cold.active;
    out[1] = maxc;
    out[2] = hp->cold.tile_count + hp->hot_count;
    out[3] = hp->hot_count;
    out[4] = hp->cold.active;
}

static inline bool cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "[dsv41-engine] CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

// Wave 28 + Wave 65-C: fast-boot packed cache transfer callbacks (pinned staging, RAII TLS stream).
struct PackedCacheTlsStream {
    cudaStream_t s = nullptr;
    ~PackedCacheTlsStream() {
        if (s) cudaStreamDestroy(s);
    }
    cudaStream_t get() {
        if (!s && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
        return s;
    }
};
static bool packed_cache_d2h(void* dst_host, const void* src_dev, size_t n, void* user) {
    (void)user;
    static thread_local PackedCacheTlsStream tls;
    cudaStream_t s = tls.get();
    if (!s) return false;
    if (cudaMemcpyAsync(dst_host, src_dev, n, cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
    return cudaStreamSynchronize(s) == cudaSuccess;
}
static bool packed_cache_h2d(void* dst_dev, const void* src_host, size_t n, void* user) {
    (void)user;
    static thread_local PackedCacheTlsStream tls;
    cudaStream_t s = tls.get();
    if (!s) return false;
    if (cudaMemcpyAsync(dst_dev, src_host, n, cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    return cudaStreamSynchronize(s) == cudaSuccess;
}
static void* packed_cache_alloc_host(size_t bytes, void* user) {
    (void)user;
    void* p = nullptr;
    if (cudaMallocHost(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}
static void packed_cache_free_host(void* p, void* user) {
    (void)user;
    if (p) cudaFreeHost(p);
}
static v2pc::Callbacks packed_cache_callbacks() {
    v2pc::Callbacks cb;
    cb.copy_from_dev = packed_cache_d2h;
    cb.copy_to_dev = packed_cache_h2d;
    cb.alloc_host_buffer = packed_cache_alloc_host;
    cb.free_host_buffer = packed_cache_free_host;
    cb.user = nullptr;
    return cb;
}
static v2pc::WriterOptions packed_cache_writer_options() {
    v2pc::WriterOptions o;
    o.threads = 8;
    if (const char* te = std::getenv("DSV41_PACKED_CACHE_THREADS")) {
        const int v = std::atoi(te);
        if (v > 0) o.threads = std::min(v, 32);
    }
    o.chunk_bytes = v2pc::kDefaultChunkBytes;
    o.min_free_bytes = 8ULL << 30;
    o.free_bytes_override = -1;
    o.verbose = true;
    return o;
}
// Wave 14-B: DSV41_DRAFT_HEAD4=1 enables full-vocab MXFP4 head4 in the drafter.
static bool w14_head4_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_DRAFT_HEAD4");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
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
                                       int M, int first=0, int step=1) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tok = tokens[first+row*step];
    const uint4* src = reinterpret_cast<const uint4*>(embed + (size_t)tok * HIDDEN_DIM);
    for (int c = 0; c < HC_MULT; ++c) {
        uint4* dst = reinterpret_cast<uint4*>(
            out_h + ((size_t)row * HC_MULT + c) * HIDDEN_DIM);
        for (int i = threadIdx.x; i < EMBED_ROW_UINT4; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void k_embed_expand_prefill_map(const __nv_bfloat16* __restrict__ embed,
                                           const int32_t* __restrict__ tokens,
                                           __nv_bfloat16* __restrict__ out_h,
                                           int local_valid, int rank,
                                           aldrise_dsv41::V2RankMap rmap) {
    int row = blockIdx.x;
    if (row >= local_valid) return;
    int g = rmap.local_to_global(rank, row);
    int tok = tokens[g];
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
    // Keep the L0 identity collapse and RMS reduction identical to eager
    // prefill. Each thread owns eight consecutive BF16 embedding values.
    static_assert(HIDDEN_DIM == 640 * 8);
    auto bytes = reinterpret_cast<const uint4*>(erow)[tid];
    #pragma unroll
    for (int c = 0; c < HC_MULT; ++c)
        reinterpret_cast<uint4*>(out_h + ((size_t)row * HC_MULT + c) * HIDDEN_DIM)[tid] = bytes;
    if (l0_rms_weight && out_x_norm) {
        const auto* pair = reinterpret_cast<const __nv_bfloat162*>(&bytes);
        float sum = 0.f;
        float2 values[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[i] = __bfloat1622float2(pair[i]);
            sum += values[i].x * values[i].x + values[i].y * values[i].y;
        }
        __shared__ float sh[20];
        #pragma unroll
        for (int off = 16; off; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if ((tid & 31) == 0) sh[tid >> 5] = sum;
        __syncthreads();
        if (tid < 32) {
            float t = tid < 20 ? sh[tid] : 0.f;
            #pragma unroll
            for (int off = 16; off; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
            if (tid == 0) sh[0] = rsqrtf(t / float(HIDDEN_DIM) + 1e-20f);
        }
        __syncthreads();
        uint4 result;
        auto* pairs = reinterpret_cast<__nv_bfloat162*>(&result);
        const auto w = reinterpret_cast<const uint4*>(l0_rms_weight)[tid];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            auto f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&w)[i]);
            pairs[i] = __floats2bfloat162_rn(values[i].x * sh[0] * f.x, values[i].y * sh[0] * f.y);
        }
        reinterpret_cast<uint4*>(out_x_norm + size_t(row) * HIDDEN_DIM)[tid] = result;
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

// Wave 24/26: prefill-backed ultra-wide CopySam verification.
static constexpr int WIDE_VERIFY_ROWS = 4096; // max verified rows M (anchor + copies)
static constexpr int WIDE_K_MAX = WIDE_VERIFY_ROWS - 1;
static constexpr int WIDE_LOGITS_CHUNK = 1024; // lm_head logits scratch rows (132 MiB)
static constexpr size_t WIDE_RING_BYTES =
    size_t(TOTAL_LAYERS) * WINDOW_SIZE * HEAD_DIM * sizeof(__nv_bfloat16);
static constexpr size_t WIDE_TAIL_BYTES = size_t(3) * 2 * HEAD_DIM * sizeof(float);
static bool copy_prefill_verify_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_COPY_PREFILL_VERIFY");
        return !v || std::atoi(v) != 0;
    }();
    return on;
}

__global__ void k_wide_restore_rings(__nv_bfloat16* __restrict__ rings,
                                     const __nv_bfloat16* __restrict__ saved_kv,
                                     int start_pos, int accepted, int saved_cap, int layers) {
    const int l = blockIdx.x;
    if (l >= layers) return;
    const int kept = accepted < WINDOW_SIZE ? accepted : WINDOW_SIZE;
    const int r0 = accepted - kept;
    const __nv_bfloat16* src_l = saved_kv + (size_t)l * saved_cap * HEAD_DIM;
    __nv_bfloat16* ring = rings + (size_t)l * WINDOW_SIZE * HEAD_DIM;
    const int total = kept * HEAD_DIM;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        const int r = i / HEAD_DIM;
        const int d = i - r * HEAD_DIM;
        const int pos = start_pos + r0 + r;
        const int slot = pos & (WINDOW_SIZE - 1);
        ring[(size_t)slot * HEAD_DIM + d] = src_l[(size_t)(r0 + r) * HEAD_DIM + d];
    }
}

__global__ void k_wide_restore_tails(float* __restrict__ kv_tail,
                                     float* __restrict__ sc_tail,
                                     const float* __restrict__ saved_cval,
                                     const float* __restrict__ saved_cgate,
                                     int end_pos, int accepted, int saved_cap) {
    const int bank = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (bank >= 3 || d >= HEAD_DIM) return;
    float* kt = kv_tail + (size_t)bank * 2 * HEAD_DIM;
    float* st = sc_tail + (size_t)bank * 2 * HEAD_DIM;
    if ((end_pos & 1) == 0) {
        kt[d] = 0.f;
        kt[HEAD_DIM + d] = 0.f;
        st[d] = -1e30f;
        st[HEAD_DIM + d] = -1e30f;
    } else {
        int r = accepted - 1;
        if (r < 0) r = 0;
        const size_t off = ((size_t)bank * saved_cap + (size_t)r) * HEAD_DIM + d;
        kt[d] = saved_cval[off];
        kt[HEAD_DIM + d] = 0.f;
        st[d] = saved_cgate[off];
        st[HEAD_DIM + d] = -1e30f;
    }
}

// Wave 62: promote slot 1 (saved P-1 ratio=2 compressor tail) -> slot 0 when
// resuming a multi-turn chat prompt rolled back by 1 token (e.g. stripped <think>).
__global__ void k_promote_tail_slot1(float* __restrict__ kv_tail,
                                     float* __restrict__ sc_tail) {
    const int bank = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (bank >= 3 || d >= HEAD_DIM) return;
    float* kt = kv_tail + (size_t)bank * 2 * HEAD_DIM;
    float* st = sc_tail + (size_t)bank * 2 * HEAD_DIM;
    kt[d] = kt[HEAD_DIM + d];
    st[d] = st[HEAD_DIM + d];
    kt[HEAD_DIM + d] = 0.f;
    st[HEAD_DIM + d] = -1e30f;
}

// Only these arrays wrap or get overwritten. Compressed KV, index banks and
// Engram's mapped token history are append-only below the committed position.
struct PrefixSnapshot {
    static constexpr size_t rings = size_t(TOTAL_LAYERS) * WINDOW_SIZE * HEAD_DIM * sizeof(__nv_bfloat16);
    static constexpr size_t tail = 3 * 2 * HEAD_DIM * sizeof(float);
    static constexpr size_t norm = HIDDEN_DIM * sizeof(__nv_bfloat16);
    static constexpr size_t bytes = rings + 2 * tail + norm;
    uint8_t* data = nullptr;
    int length = 0;

    bool transfer(NsaMhcState& state, __nv_bfloat16* final_row, bool save, cudaStream_t stream) {
        auto copy = [&](void* live, size_t offset, size_t size) {
            void* saved = data + offset;
            return cuda_ok(cudaMemcpyAsync(save ? saved : live, save ? live : saved,
                                          size, cudaMemcpyDeviceToDevice, stream), "prefix copy");
        };
        auto view = state.prefix_buffers();
        return data && copy(view.windows, 0, rings) && copy(view.kv_tail, rings, tail) &&
               copy(view.score_tail, rings + tail, tail) && copy(final_row, rings + 2*tail, norm);
    }
};

namespace prefix {
constexpr int minimum = 256;
enum Source { cold = 0, earlier = 1, prompt = 2, live = 3, saved_live = 4 };
enum Chunk { segment_end = 1, save_earlier = 2, save_prompt = 4, sample = 8 };
constexpr int interruptible = 16; // DECODE flag
static_assert(sizeof(StepControlCmd) == 64);

bool assistant_boundary(const std::vector<int32_t>& ids, int end) {
    // DSV41 chat template: <｜Assistant｜> followed by <think> or </think>.
    return end >= 2 && ids[end-2] == 128804 && (ids[end-1] == 128821 || ids[end-1] == 128822);
}

// A cache hit must reproduce the *cold* GEMM widths, SP ownership, bound
// calculations and small-row arithmetic. Derive cuts from the input alone,
// including on a per-request bypass. Never splice a shorter suffix into an
// otherwise single, wider launch. Each segment ends with complete live rings.
std::vector<int> segments(const std::vector<int32_t>& ids, bool enabled) {
    const int n = int(ids.size());
    std::vector<int> ends;
    if (enabled && n >= minimum) {
        bool assistant = false;
        for (int i = minimum; i <= n; ++i) {
            if (assistant_boundary(ids, i)) {
                if (ends.empty() && i % minimum) ends.push_back(i / minimum * minimum);
                ends.push_back(i);
                assistant = true;
            } else if (i < n && assistant && ids[i] == EOS_TOKEN_ID) {
                // The response excludes EOS. The next user span includes it.
                ends.push_back(i);
                assistant = false;
            } else if (i < n && ends.empty() && ids[i] == 128803) {
                ends.push_back(i); // system content before the first <｜User｜>
            }
        }
        // Also allow a common repository prefix with a different short tail.
        if (ends.empty()) ends.push_back(n / minimum * minimum);
    }
    if (ends.empty() || ends.back() != n) ends.push_back(n);
    return ends;
}

struct Match { int keep = 0; Source source = cold; int slot = -1; bool save_old = false; };

[[maybe_unused]] Match match(const std::vector<int32_t>& cached, const std::vector<int>& previous,
            const std::vector<int32_t>& ids, const std::vector<int>& current,
            int earlier_len, int prompt_len, int live_len) {
    const int lcp = int(std::mismatch(cached.begin(), cached.end(), ids.begin(), ids.end()).first - cached.begin());
    Match best;
    for (size_t i = 0; i < std::min(previous.size(), current.size()); ++i) {
        const int pos = current[i];
        if (previous[i] != pos || pos > lcp) break;
        if (pos == live_len) best = {pos, live};
        else if (pos == prompt_len) best = {pos, prompt};
        else if (pos == earlier_len) best = {pos, earlier};
    }
    return best;
}
} // namespace prefix

} // namespace

// ----------------------------------------------------------------------------
// Engine implementation
// ----------------------------------------------------------------------------
#include "sample.inl"
struct AldriseDsv41Engine::Impl {
    // Wave 35 (BUG 2): verify CUDA graphs embed per-bank NsaMhcState/Engram
    // pointers captured at build time. Key every exec array by active bank so
    // a B=1 decode on Bank 1..7 never launches a Bank-0 graph.
    cudaGraphExec_t noisy_graph[batch::kMaxBatch][MAX_VERIFY_ROWS+1]{};
    cudaGraphExec_t no_head_graph[batch::kMaxBatch][MAX_VERIFY_ROWS+1]{};
    cudaGraphExec_t prefix_graph[batch::kMaxBatch][17]{};
    cudaGraphExec_t suffix_graph[batch::kMaxBatch][2][17]{};
    float temperature=0;
    float top_p_=1.0f;
    int   top_k_=0;
    uint64_t seed=0;
    coupled::Pick* draws=nullptr;
    float* ballot=nullptr;
    // Wave 63: lazy scratch buffers for exact TP4 top_p / top_k sampling (0 bytes when unused).
    float*    d_top64_buf_ = nullptr;
    float*    h_top64_buf_ = nullptr;
    float*    d_row_inv_t_ = nullptr;
    int*      d_fb_rows_   = nullptr;
    float*    d_fb_max_l_  = nullptr;
    float*    d_fb_inv_t_  = nullptr;
    float*    d_fb_tau_    = nullptr;
    float*    d_fb_cnt_    = nullptr;
    uint64_t* d_fb_seeds_  = nullptr;
    unsigned* d_fb_pos_    = nullptr;
    float*    d_fb_temps_  = nullptr;
    Top1Pair* d_fb_top1_   = nullptr;
    int       top64_cap_   = 0;

    bool is_filtered_sampling(float t, float tp, int tk) const {
        return t > 0.0f && ((tp > 0.0f && tp < 1.0f) || tk > 0);
    }

    cudaError_t ensure_top64_scratch(int rows) {
        if (top64_cap_ >= rows && d_top64_buf_ && h_top64_buf_) return cudaSuccess;
        const int cap = std::max(rows, MAX_VERIFY_ROWS);
        auto free_all = [&]() {
            if (d_top64_buf_) { cudaFree(d_top64_buf_); d_top64_buf_ = nullptr; }
            if (h_top64_buf_) { cudaFreeHost(h_top64_buf_); h_top64_buf_ = nullptr; }
            if (d_row_inv_t_) { cudaFree(d_row_inv_t_); d_row_inv_t_ = nullptr; }
            if (d_fb_rows_)   { cudaFree(d_fb_rows_);   d_fb_rows_   = nullptr; }
            if (d_fb_max_l_)  { cudaFree(d_fb_max_l_);  d_fb_max_l_  = nullptr; }
            if (d_fb_inv_t_)  { cudaFree(d_fb_inv_t_);  d_fb_inv_t_  = nullptr; }
            if (d_fb_tau_)    { cudaFree(d_fb_tau_);    d_fb_tau_    = nullptr; }
            if (d_fb_cnt_)    { cudaFree(d_fb_cnt_);    d_fb_cnt_    = nullptr; }
            if (d_fb_seeds_)  { cudaFree(d_fb_seeds_);  d_fb_seeds_  = nullptr; }
            if (d_fb_pos_)    { cudaFree(d_fb_pos_);    d_fb_pos_    = nullptr; }
            if (d_fb_temps_)  { cudaFree(d_fb_temps_);  d_fb_temps_  = nullptr; }
            if (d_fb_top1_)   { cudaFree(d_fb_top1_);   d_fb_top1_   = nullptr; }
            top64_cap_ = 0;
        };
        free_all();
        const size_t t64_bytes = (size_t)cap * (size_t)cfg.tp_size * coupled::kTop64Stride * sizeof(float);
        cudaError_t e = cudaMalloc(&d_top64_buf_, t64_bytes);
        if (e == cudaSuccess) e = cudaHostAlloc(&h_top64_buf_, t64_bytes, cudaHostAllocDefault);
        if (e == cudaSuccess) e = cudaMalloc(&d_row_inv_t_, (size_t)cap * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&d_fb_rows_,   (size_t)cap * sizeof(int));
        if (e == cudaSuccess) e = cudaMalloc(&d_fb_max_l_,  (size_t)cap * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&d_fb_inv_t_,  (size_t)cap * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&d_fb_tau_,    (size_t)cap * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&d_fb_cnt_,    (size_t)cap * 4 * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&d_fb_seeds_,  (size_t)cap * sizeof(uint64_t));
        if (e == cudaSuccess) e = cudaMalloc(&d_fb_pos_,    (size_t)cap * sizeof(unsigned));
        if (e == cudaSuccess) e = cudaMalloc(&d_fb_temps_,  (size_t)cap * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&d_fb_top1_,   (size_t)cap * sizeof(Top1Pair));
        if (e != cudaSuccess) { free_all(); return e; }
        top64_cap_ = cap;
        return cudaSuccess;
    }

    // Exact TP4 Top-K / Top-P Coupled Gumbel-Max sampling directly into h_global_top1[0..count-1].
    // All TP ranks receive identical allreduced buffers and produce bitwise-identical picks.
    cudaError_t sample_head_filtered(int count,
                                     const uint64_t* seeds,
                                     const uint32_t* pos_plus1,
                                     const float* temps,
                                     const float* top_ps,
                                     const int* top_ks) {
        if (!weights.lm_head_bf16_tp) return cudaErrorNotSupported;
        if (count <= 0 || count > MAX_VERIFY_ROWS) return cudaErrorInvalidValue;
        cudaError_t e = ensure_top64_scratch(count);
        if (e != cudaSuccess) return e;
        const int vocab = tp_vocab_shard(cfg.tp_size);
        const int tp = cfg.tp_size;

        for (int i = 0; i < count; i += 16) {
            e = head_gemm_bf16_f32(final_normed + (size_t)i * HIDDEN_DIM, weights.lm_head_bf16_tp,
                                   vocab, logits_scratch + (size_t)i * vocab,
                                   std::min(count - i, 16), stream);
            if (e != cudaSuccess) return e;
        }
        float h_inv_t[MAX_VERIFY_ROWS];
        for (int m = 0; m < count; ++m) {
            h_inv_t[m] = (temps[m] > 0.0f) ? (1.0f / temps[m]) : 0.0f;
        }
        e = cudaMemcpyAsync(d_row_inv_t_, h_inv_t, (size_t)count * sizeof(float),
                            cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
        coupled::k_top64_stats<<<count, 256, 0, stream>>>(
            logits_scratch, vocab, valid_rows_shard, vocab_offset,
            d_row_inv_t_, cfg.tp_rank, tp, d_top64_buf_);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;

        const int nf = count * tp * coupled::kTop64Stride;
        auto do_allreduce = [&](float* buf, int nfloats) -> cudaError_t {
            if (v2_enabled && v2.ring && !(nfloats & 3)) {
                try {
                    v2.ring->allreduce_f32(buf, buf, nfloats, stream);
                    return cudaGetLastError();
                } catch (const std::exception& ex) {
                    fprintf(stderr, "[dsv41-v2] sample_head_filtered allreduce_f32: %s\n", ex.what());
                    return cudaErrorUnknown;
                }
            }
            return comm.allreduce_f32_inplace(buf, nfloats, stream);
        };
        e = do_allreduce(d_top64_buf_, nf);
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(h_top64_buf_, d_top64_buf_, (size_t)nf * sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) return e;
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return e;

        struct Cand { float val; int id; };
        struct FbRow {
            int row = 0;
            float max_l = 0.f;
            float inv_t = 0.f;
            float lo = -1e30f;
            float hi = 0.f;
            float tau = -INFINITY;
            double Z = 1.0;
            float top_p = 1.0f;
            int top_k = 0;
            bool need_bisect = false;
        };
        std::vector<FbRow> fb;
        Cand cands[MAX_TP_WORLD * coupled::kTop64K];

        for (int m = 0; m < count; ++m) {
            float gmax = -INFINITY, gmin = INFINITY, floor64 = -INFINITY;
            float rmax[MAX_TP_WORLD]{}, rsum[MAX_TP_WORLD]{};
            int nc = 0;
            for (int r = 0; r < tp; ++r) {
                const float* s = h_top64_buf_ + ((size_t)m * tp + r) * coupled::kTop64Stride;
                rmax[r] = s[0];
                rsum[r] = s[1];
                if (rmax[r] > gmax) gmax = rmax[r];
                if (s[130] < gmin) gmin = s[130];
                for (int j = 0; j < coupled::kTop64K; ++j) {
                    const int gid = int(s[2 + 2 * j + 1]);
                    if (gid >= 0) {
                        cands[nc++] = {s[2 + 2 * j], gid};
                    }
                }
                const int last_id = int(s[2 + 2 * (coupled::kTop64K - 1) + 1]);
                if (last_id >= 0) {
                    const float v64 = s[2 + 2 * (coupled::kTop64K - 1)];
                    if (v64 > floor64) floor64 = v64;
                }
            }
            std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
                return (a.val > b.val) || (a.val == b.val && a.id < b.id);
            });
            if (nc == 0) {
                h_global_top1[m] = {-INFINITY, 0};
                continue;
            }
            const float T = temps[m];
            const float tp_val = (top_ps[m] > 0.0f && top_ps[m] < 1.0f) ? top_ps[m] : 1.0f;
            const int   tk_val = (top_ks[m] > 0) ? top_ks[m] : 0;

            if (T <= 0.0f) {
                h_global_top1[m] = {cands[0].val, cands[0].id};
                continue;
            }
            if (tp_val >= 1.0f && tk_val <= 0) {
                // Unrestricted T>0 row inside a mixed batch: sample full vocab on GPU.
                FbRow fr;
                fr.row = m;
                fr.max_l = gmax;
                fr.inv_t = h_inv_t[m];
                fr.tau = -INFINITY;
                fr.need_bisect = false;
                fb.push_back(fr);
                continue;
            }

            const double inv_t = 1.0 / double(T);
            double Z = 0.0;
            for (int r = 0; r < tp; ++r) {
                Z += double(rsum[r]) * std::exp((double(rmax[r]) - double(gmax)) * inv_t);
            }
            if (!(Z > 0.0) || !std::isfinite(Z)) Z = 1.0;

            int strict_cnt = 0;
            while (strict_cnt < nc && cands[strict_cnt].val > floor64) ++strict_cnt;

            int keep_n = 0;
            bool exact_cpu = false;
            if (tk_val == 1) {
                keep_n = 1;
                exact_cpu = true;
            } else if (tk_val > 0 && tk_val <= strict_cnt) {
                // Exact Top-K is completely inside strict_cnt: renormalize over Top-K if top_p < 1.
                if (tp_val < 1.0f) {
                    double Zk = 0.0;
                    for (int i = 0; i < tk_val; ++i)
                        Zk += std::exp((double(cands[i].val) - double(gmax)) * inv_t);
                    double cum = 0.0;
                    keep_n = tk_val;
                    for (int i = 0; i < tk_val; ++i) {
                        cum += std::exp((double(cands[i].val) - double(gmax)) * inv_t);
                        if (cum >= double(tp_val) * Zk) { keep_n = i + 1; break; }
                    }
                } else {
                    keep_n = tk_val;
                }
                exact_cpu = true;
            } else if (tp_val < 1.0f) {
                // Check if Top-P nucleus finishes strictly above floor64.
                double cum = 0.0;
                for (int i = 0; i < strict_cnt; ++i) {
                    cum += std::exp((double(cands[i].val) - double(gmax)) * inv_t);
                    if (cum >= double(tp_val) * Z) {
                        keep_n = (tk_val > 0) ? std::min(i + 1, tk_val) : (i + 1);
                        exact_cpu = true;
                        break;
                    }
                }
            }

            if (exact_cpu && keep_n > 0) {
                double best_z = -INFINITY;
                int best_id = 0x7fffffff;
                const uint64_t sd = seeds[m];
                const unsigned pp1 = pos_plus1[m];
                const double td = double(T);
                for (int i = 0; i < keep_n; ++i) {
                    const int id = cands[i].id;
                    const double z = double(cands[i].val) + td * coupled::noise_host(sd, pp1, unsigned(id));
                    if (z > best_z || (z == best_z && id < best_id)) {
                        best_z = z;
                        best_id = id;
                    }
                }
                h_global_top1[m] = {float(best_z), best_id};
            } else {
                FbRow fr;
                fr.row = m;
                fr.max_l = gmax;
                fr.inv_t = h_inv_t[m];
                fr.lo = gmin;
                fr.hi = std::isfinite(floor64) ? floor64 : gmax;
                if (fr.lo > fr.hi) fr.lo = fr.hi;
                fr.tau = fr.lo;
                fr.Z = Z;
                fr.top_p = tp_val;
                fr.top_k = tk_val;
                fr.need_bisect = true;
                fb.push_back(fr);
            }
        }

        if (!fb.empty()) {
            const int n_fb = int(fb.size());
            int h_fb_rows[MAX_VERIFY_ROWS];
            float h_fb_max_l[MAX_VERIFY_ROWS];
            float h_fb_inv_t[MAX_VERIFY_ROWS];
            float h_fb_tau[MAX_VERIFY_ROWS];
            float h_fb_cnt[MAX_VERIFY_ROWS * 4];
            uint64_t h_fb_seeds[MAX_VERIFY_ROWS];
            unsigned h_fb_pos[MAX_VERIFY_ROWS];
            float h_fb_temps[MAX_VERIFY_ROWS];

            bool any_bisect = false;
            for (int fi = 0; fi < n_fb; ++fi) {
                const int r = fb[fi].row;
                h_fb_rows[fi]  = r;
                h_fb_max_l[fi] = fb[fi].max_l;
                h_fb_inv_t[fi] = fb[fi].inv_t;
                h_fb_seeds[fi] = seeds[r];
                h_fb_pos[fi]   = pos_plus1[r];
                h_fb_temps[fi] = temps[r];
                if (fb[fi].need_bisect) any_bisect = true;
            }
            e = cudaMemcpyAsync(d_fb_rows_, h_fb_rows, (size_t)n_fb * sizeof(int), cudaMemcpyHostToDevice, stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(d_fb_max_l_, h_fb_max_l, (size_t)n_fb * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(d_fb_inv_t_, h_fb_inv_t, (size_t)n_fb * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return e;

            if (any_bisect) {
                for (int it = 0; it < 24; ++it) {
                    bool moved = false;
                    for (int fi = 0; fi < n_fb; ++fi) {
                        if (fb[fi].need_bisect) {
                            const float mid = 0.5f * (fb[fi].lo + fb[fi].hi);
                            h_fb_tau[fi] = mid;
                            if (mid > fb[fi].lo && mid < fb[fi].hi) moved = true;
                        } else {
                            h_fb_tau[fi] = -INFINITY;
                        }
                    }
                    if (!moved && it > 0) break;
                    e = cudaMemcpyAsync(d_fb_tau_, h_fb_tau, (size_t)n_fb * sizeof(float), cudaMemcpyHostToDevice, stream);
                    if (e != cudaSuccess) return e;
                    coupled::k_count_mass_above_tau<<<n_fb, 256, 0, stream>>>(
                        logits_scratch, vocab, valid_rows_shard,
                        d_fb_rows_, d_fb_max_l_, d_fb_inv_t_, d_fb_tau_, d_fb_cnt_);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) return e;
                    e = do_allreduce(d_fb_cnt_, n_fb * 4);
                    if (e != cudaSuccess) return e;
                    e = cudaMemcpyAsync(h_fb_cnt, d_fb_cnt_, (size_t)n_fb * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream);
                    if (e != cudaSuccess) return e;
                    e = cudaStreamSynchronize(stream);
                    if (e != cudaSuccess) return e;
                    for (int fi = 0; fi < n_fb; ++fi) {
                        if (!fb[fi].need_bisect) continue;
                        const double cnt_ge  = double(h_fb_cnt[fi * 4 + 0]) + double(h_fb_cnt[fi * 4 + 2]);
                        const double mass_ge = double(h_fb_cnt[fi * 4 + 1]) + double(h_fb_cnt[fi * 4 + 3]);
                        const bool ok_k = (fb[fi].top_k > 0) && (cnt_ge >= double(fb[fi].top_k));
                        const bool ok_p = (fb[fi].top_p < 1.0f) && (mass_ge >= double(fb[fi].top_p) * fb[fi].Z);
                        if (ok_k || ok_p) fb[fi].lo = h_fb_tau[fi];
                        else fb[fi].hi = h_fb_tau[fi];
                    }
                }
                for (int fi = 0; fi < n_fb; ++fi) {
                    if (fb[fi].need_bisect) fb[fi].tau = fb[fi].lo;
                }
            }

            for (int fi = 0; fi < n_fb; ++fi) h_fb_tau[fi] = fb[fi].tau;
            e = cudaMemcpyAsync(d_fb_tau_,   h_fb_tau,   (size_t)n_fb * sizeof(float),    cudaMemcpyHostToDevice, stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(d_fb_seeds_, h_fb_seeds, (size_t)n_fb * sizeof(uint64_t), cudaMemcpyHostToDevice, stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(d_fb_pos_,   h_fb_pos,   (size_t)n_fb * sizeof(unsigned), cudaMemcpyHostToDevice, stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(d_fb_temps_, h_fb_temps, (size_t)n_fb * sizeof(float),    cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return e;
            coupled::k_gumbel_masked<<<dim3(coupled::panels, n_fb), 256, 0, stream>>>(
                logits_scratch, vocab, valid_rows_shard, vocab_offset,
                d_fb_rows_, d_fb_seeds_, d_fb_pos_, d_fb_temps_, d_fb_tau_, draws);
            coupled::wire<<<n_fb, 256, 0, stream>>>(draws, ballot, cfg.tp_rank, tp);
            e = do_allreduce(ballot, n_fb * 5 * tp);
            if (e != cudaSuccess) return e;
            coupled::finish<<<n_fb, 1, 0, stream>>>(ballot, tp, d_fb_top1_);
            Top1Pair h_fb_top1[MAX_VERIFY_ROWS];
            e = cudaMemcpyAsync(h_fb_top1, d_fb_top1_, (size_t)n_fb * sizeof(Top1Pair),
                                cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess) return e;
            e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) return e;
            for (int fi = 0; fi < n_fb; ++fi) {
                h_global_top1[fb[fi].row] = h_fb_top1[fi];
            }
        }
        return cudaSuccess;
    }
    cudaError_t sample_head(int count){
        if(!weights.lm_head_bf16_tp)return cudaErrorNotSupported;
        if(count<=0 || count>MAX_VERIFY_ROWS)return cudaErrorInvalidValue;
        const int vocab=tp_vocab_shard(cfg.tp_size);
        cudaError_t e=cudaSuccess;
        if(cfg.head_screen && head_screen.w60_active() && v2_enabled && v2.ring){
            for(int off=0; off<count; off+=64){
                const int rows=std::min(64, count-off);
                e=head_screen.screen_gumbel_tighten(
                    final_normed+(size_t)off*HIDDEN_DIM,
                    d_step, nullptr, nullptr, nullptr, off,
                    d_local_top1+off, rows, stream);
                if(e!=cudaSuccess)return e;
                e=v2_allmax_top1(d_local_top1+off, d_global_top1+off, rows, stream);
                if(e!=cudaSuccess)return e;
                e=head_screen.collect_refine_gumbel(
                    final_normed+(size_t)off*HIDDEN_DIM,
                    d_global_top1+off,
                    ballot+(size_t)off*5*cfg.tp_size,
                    cfg.tp_rank, cfg.tp_size, rows, stream);
                if(e!=cudaSuccess)return e;
            }
        } else {
            for(int i=0;i<count;i+=16){
                e=head_gemm_bf16_f32(final_normed+(size_t)i*HIDDEN_DIM,weights.lm_head_bf16_tp,
                                vocab,logits_scratch+(size_t)i*vocab,std::min(count-i,16),stream);
                if(e!=cudaSuccess)return e;
            }
            coupled::gumbel<<<dim3(coupled::panels,count),256,0,stream>>>(d_step,logits_scratch,
                             draws,vocab,valid_rows_shard,vocab_offset);
            coupled::wire<<<count,256,0,stream>>>(draws,ballot,cfg.tp_rank,cfg.tp_size);
        }
        const int nf=count*5*cfg.tp_size;
        if(v2_enabled && v2.ring && !(nf & 3)){
            try {
                v2.ring->allreduce_f32(ballot,ballot,nf,stream);
                e=cudaGetLastError();
            } catch(const std::exception& ex){
                fprintf(stderr,"[dsv41-v2] sample_head allreduce_f32: %s\n",ex.what());
                return cudaErrorUnknown;
            }
        } else {
            e=comm.allreduce_f32_inplace(ballot,nf,stream);
        }
        if(e!=cudaSuccess)return e;
        coupled::finish<<<count,1,0,stream>>>(ballot,cfg.tp_size,d_global_top1);
        return cudaGetLastError();
    }
    cudaError_t sample_head_batch(int count){
        if(!weights.lm_head_bf16_tp)return cudaErrorNotSupported;
        if(count<=0 || count>MAX_VERIFY_ROWS)return cudaErrorInvalidValue;
        const int vocab=tp_vocab_shard(cfg.tp_size);
        cudaError_t e=cudaSuccess;
        if(cfg.head_screen && head_screen.w60_active() && v2_enabled && v2.ring){
            for(int off=0; off<count; off+=64){
                const int rows=std::min(64, count-off);
                e=head_screen.screen_gumbel_tighten(
                    final_normed+(size_t)off*HIDDEN_DIM,
                    nullptr, d_batch_steps_, d_batch_row_slot_, d_batch_row_local_, off,
                    d_local_top1+off, rows, stream);
                if(e!=cudaSuccess)return e;
                e=v2_allmax_top1(d_local_top1+off, d_global_top1+off, rows, stream);
                if(e!=cudaSuccess)return e;
                e=head_screen.collect_refine_gumbel(
                    final_normed+(size_t)off*HIDDEN_DIM,
                    d_global_top1+off,
                    ballot+(size_t)off*5*cfg.tp_size,
                    cfg.tp_rank, cfg.tp_size, rows, stream);
                if(e!=cudaSuccess)return e;
            }
        } else {
            for(int i=0;i<count;i+=16){
                e=head_gemm_bf16_f32(final_normed+(size_t)i*HIDDEN_DIM,weights.lm_head_bf16_tp,
                                vocab,logits_scratch+(size_t)i*vocab,std::min(count-i,16),stream);
                if(e!=cudaSuccess)return e;
            }
            coupled::gumbel_batch<<<dim3(coupled::panels,count),256,0,stream>>>(
                d_batch_steps_,d_batch_row_slot_,d_batch_row_local_,
                logits_scratch,draws,vocab,valid_rows_shard,vocab_offset);
            coupled::wire<<<count,256,0,stream>>>(draws,ballot,cfg.tp_rank,cfg.tp_size);
        }
        const int nf=count*5*cfg.tp_size;
        if(v2_enabled && v2.ring && !(nf & 3)){
            try {
                v2.ring->allreduce_f32(ballot,ballot,nf,stream);
                e=cudaGetLastError();
            } catch(const std::exception& ex){
                fprintf(stderr,"[dsv41-v2] sample_head_batch allreduce_f32: %s\n",ex.what());
                return cudaErrorUnknown;
            }
        } else {
            e=comm.allreduce_f32_inplace(ballot,nf,stream);
        }
        if(e!=cudaSuccess)return e;
        coupled::finish<<<count,1,0,stream>>>(ballot,cfg.tp_size,d_global_top1);
        return cudaGetLastError();
    }
    Config cfg;

    Tp3RdmaComm        comm;
    Tp3WeightLoader    loader;
    ResidentModelWeights weights;
    Fp8GemmWorkspace   fp8_ws;
    HeadScreen        head_screen;
    w43lm::L2LmHead   l2_head_screen;
    Mxfp4MoeWorkspace  moe_ws;
    NsaMhcState        nsa_state;
    EngramTp3Runtime   engram;
    DSparkTp3Drafter   dspark;
    DualSamDrafter     dual_sam;
    // Keep solo vocabulary independent of rank-zero batch initialization.
    std::unique_ptr<slot_sam::Corpus> b1_corpus;
    // Wave 44: lexical Slot-SAM corpus/session for the hybrid verify tree.
    slot_sam::Corpus   sam_corpus;
    slot_sam::Session  sam_session;
    bool               sam_ready = false;
    std::function<std::string(int)> slot_sam_decode_fn;
    // Wave 46: per-bank DualSAM + lexical Slot-SAM state for the water-filling
    // batched drafter (Rank 0 only).
    DualSamDrafter     batch_dual_sam_[batch::kMaxBatch];
    slot_sam::Session  batch_slot_sam_[batch::kMaxBatch];

    // Wave 38: DSpark16 MXFP4 specialist pool + deterministic online router.
    DSpark16Pool dspark16_;
    bool dspark16_active_ = false;
    std::array<SpecialistRouter, batch::kMaxBatch> bank_router_{};
    std::array<int, batch::kMaxBatch> bank_domain_{};
    SpecialistRouter router_template_;
    int32_t* d_dspark16_tok_in_ = nullptr;   // [kMaxBatch, 256] device token staging
    int32_t* h_dspark16_tok_in_ = nullptr;   // pinned mirror
    int32_t* d_dspark16_out_tok_ = nullptr;  // [kMaxBatch, 15]
    int32_t* d_dspark16_out_top2_ = nullptr; // [kMaxBatch, 15]
    float*   d_dspark16_out_conf_ = nullptr; // [kMaxBatch, 15]
    int prefill_tail_base_pos_ = 0;
    int prefill_tail_rows_ = 0;

    // Wave 28: local pre-packed rank weight cache session.
    v2pc::PackedCacheSession packed_cache_;
    bool packed_cache_enabled_ = false;
    bool packed_cache_load_ = false;
    std::string packed_cache_dir_;
    uint8_t packed_fp_[32]{};

    cudaStream_t stream = nullptr;
    cudaStream_t mhc_stream = nullptr;
    cudaStream_t shared_stream = nullptr;   // P2: side stream for replicated shared expert
    cudaStream_t pf_shared_stream = nullptr; // Wave 73-r29: low-prio prefill shared stream (0 decode impact)
    cudaStream_t pf_mhc_stream = nullptr;    // Wave 73-r29: low-prio prefill mHC-B stream
    cudaEvent_t ev_shared_fork = nullptr;
    cudaEvent_t ev_shared_done = nullptr;
    cudaStream_t tc_gu_stream = nullptr;    // Wave 70: side stream for 2-stream tc_gate_up
    cudaEvent_t ev_tc_gu_fork = nullptr;
    cudaEvent_t ev_tc_gu_done = nullptr;
    cudaEvent_t ev_mhc_fork = nullptr;
    cudaEvent_t ev_mhc_join = nullptr;
    cudaEvent_t ev_half0_done = nullptr;    // Wave 73-r29: dedicated Early Half-0 gather completion event
    bool initialized = false;
    CheckpointWorkspace checkpoint;
    bool trace_last_row = false, first_request = true;
    bool v2_route_mma_suffix = false;
    bool weights_loaded = false;
    bool dspark_active = false;
    std::string mtp_overlay_;
    int dspark_block_size_ = DSPARK_BLOCK_SIZE;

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
    __nv_bfloat16* ep_shared = nullptr;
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
    __nv_bfloat16* d_tail_taps = nullptr;   // [132 or WIDE_VERIFY_ROWS, 15360]
    // Wave 24/26: prefill-backed ultra-wide verify buffers.
    __nv_bfloat16* wide_normed = nullptr;      // [WIDE_VERIFY_ROWS, HIDDEN_DIM]
    float*         wide_logits = nullptr;      // [WIDE_LOGITS_CHUNK, vocab_shard]
    Top1Pair*      d_wide_top1_local = nullptr;
    Top1Pair*      d_wide_top1_global = nullptr;
    __nv_bfloat16* v2save_kv = nullptr;        // [NUM_LAYERS, WIDE_VERIFY_ROWS, HEAD_DIM]
    float*         v2save_cval = nullptr;      // [3, WIDE_VERIFY_ROWS, HEAD_DIM]
    float*         v2save_cgate = nullptr;     // [3, WIDE_VERIFY_ROWS, HEAD_DIM]
    uint8_t*       v2ring_snap = nullptr;      // rings + kv_tail + score_tail
    alignas(64) Top1Pair h_wide_top1[WIDE_VERIFY_ROWS];

    // Step / head scratch
    DeviceStepState* d_step = nullptr;
    // Wave 57: zero-copy host spin-sync flag and CX-7 RDMA cancel scratch
    uint32_t*      h_w57_spin_flag = nullptr;
    uint32_t*      d_w57_spin_flag = nullptr;
    uint32_t       w57_spin_seq = 0;
    float*         d_w57_cancel = nullptr;
    float*         h_w57_cancel = nullptr;

    bool ensure_w57_sync() {
        if (h_w57_spin_flag && d_w57_spin_flag && d_w57_cancel && h_w57_cancel) return true;
        if (!h_w57_spin_flag) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_w57_spin_flag), 64,
                              cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_w57_spin_flag),
                                         h_w57_spin_flag, 0) != cudaSuccess) {
                h_w57_spin_flag = nullptr;
                d_w57_spin_flag = nullptr;
                return false;
            }
            *h_w57_spin_flag = 0;
            w57_spin_seq = 0;
        }
        if (!d_w57_cancel) {
            if (cudaMalloc(reinterpret_cast<void**>(&d_w57_cancel), 16 * sizeof(float)) != cudaSuccess) {
                d_w57_cancel = nullptr;
                return false;
            }
        }
        if (!h_w57_cancel) {
            if (cudaMallocHost(reinterpret_cast<void**>(&h_w57_cancel), 16 * sizeof(float)) != cudaSuccess) {
                h_w57_cancel = nullptr;
                return false;
            }
        }
        return true;
    }

    cudaError_t w57_spin_wait_stream(cudaStream_t s) {
        const uint32_t target = ++w57_spin_seq;
        k_w57_signal_host<<<1, 1, 0, s>>>(d_w57_spin_flag, target);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        uint32_t spins = 0;
        while (__atomic_load_n(h_w57_spin_flag, __ATOMIC_ACQUIRE) != target) {
            if (!(++spins & 4095u)) {
                if (!comm.check_health()) return cudaErrorUnknown;
            }
        }
        return cudaSuccess;
    }
    int32_t*         d_accepted_rows = nullptr;
    Top1Pair*        d_local_top1 = nullptr;
    Top1Pair*        d_global_top1 = nullptr;
    float*           logits_scratch = nullptr;

    alignas(64) Top1Pair h_global_top1[MAX_VERIFY_ROWS];
    alignas(16) Top1Pair h_anchor_pair;

    cudaGraphExec_t graph_exec[batch::kMaxBatch][MAX_VERIFY_ROWS + 1]{};
    cudaGraphExec_t graph_exec_long[batch::kMaxBatch][MAX_VERIFY_ROWS + 1]{};
    // Verify graphs held by build_verify_graph, with the time of their last launch.
    std::unordered_map<cudaGraphExec_t*, uint64_t> solo_graph_use_;
    uint64_t graph_clock_ = 0;
    void touch_graph(cudaGraphExec_t* cell) { solo_graph_use_[cell] = ++graph_clock_; }

    // Call right before a capture, with the stream synchronized. A graph costs
    // about 27 MiB and there is one per bank, width and kind, so without this
    // varied traffic uses up all free memory. While memory is above the floor
    // nothing is freed and every graph is kept.
    void reclaim_graphs() {
        static constexpr size_t kKeep = 96;
        const long floor = graph_free_floor_mib();
        if (floor <= 0) return;
        const long before = mem_available_mib();
        if (before < 0 || before >= floor) return;
        int freed = 0;
        while (freed < 2 && solo_graph_use_.size() + batch_graphs_.size() > kKeep) {
            auto solo = solo_graph_use_.end();
            for (auto it = solo_graph_use_.begin(); it != solo_graph_use_.end(); ++it)
                if (solo == solo_graph_use_.end() || it->second < solo->second) solo = it;
            auto wide = batch_graphs_.end();
            for (auto it = batch_graphs_.begin(); it != batch_graphs_.end(); ++it)
                if (wide == batch_graphs_.end() || it->last_use < wide->last_use) wide = it;
            if (wide != batch_graphs_.end() &&
                (solo == solo_graph_use_.end() || wide->last_use < solo->second)) {
                if (wide->exec) cudaGraphExecDestroy(wide->exec);
                batch_graphs_.erase(wide);
            } else {
                if (*solo->first) cudaGraphExecDestroy(*solo->first);
                *solo->first = nullptr;
                solo_graph_use_.erase(solo);
            }
            ++freed;
        }
        fprintf(stderr, "[dsv41-mem] below the %ld MiB floor: freed %d graphs, kept %zu+%zu, available=%ld MiB (%+ld)\n",
                floor, freed, solo_graph_use_.size(), batch_graphs_.size(),
                mem_available_mib(), mem_available_mib() - before);
    }

    std::vector<int32_t> host_seq; // committed tokens positions [0, host_seq.size())
    int32_t anchor_token = -1;
    size_t  bytes = 0;

    // Wave 31: exact prompt_logprobs host accumulator (rank 0 only).
    std::vector<float> prompt_lp_host;
    int prompt_lp_len = 0;

    // Wave 61-B: opt-in exact first-token chat top_logprobs (zero overhead when -1).
    int chat_top_lp_k_ = -1;
    FirstTokenLogprobs first_lp_host_;
    bool excl_save_warm_b0_req_ = false; // rank 0 request flag for lockstep Bank 0 warm save
    bool excl_save_warm_b0_ = false;     // broadcast to all ranks via BEGIN tokens[11]

    // ------------------------------------------------------------------
    // Wave 30: B = 1..8 continuous batching state (DSV41_MAX_BATCH)
    // ------------------------------------------------------------------
    AldriseDsv41Engine* owner = nullptr; // FIX A: exclusive generate() dispatch
    bool batch_mode_ = false;
    int  batch_max_ = 1;
    int  batch_bound_bank_ = -1;
    int  batch_prefill_bank_ = -1;
    int  batch_pause_reason_ = 0;
    bool batch_resume_valid_ = false;
    int32_t batch_resume_anchor_ = -1;
    int  batch_resume_pos_ = 0;
    std::atomic<bool>* batch_stop_ = nullptr;
    std::shared_ptr<batch::RequestQueue> batch_queue_;
    struct BatchBankCtx {
        std::vector<int32_t> host_seq;
        int32_t anchor = -1;
        int anchor_pos = 0;
        int pos = 0;
        int live_length = 0;
        bool active = false;
        bool prefill_done = false;
        bool first_decode_done = false;
        int prompt_len = 0;
        int output_count = 0;
        bool anchor_emitted = false;
        float temperature = 0.f;
        float top_p = 1.0f;
        int   top_k = 0;
        uint64_t seed = 0;
        uint64_t req_id = 0;
        int rounds = 0;
        int64_t last_round_ms = 0;
        bool starts_in_think = false;
        int  max_think_tokens = 0;
        ThinkGuardState think_st;
        batch::RequestPtr request; // rank 0 only
        batch::BatchMetrics metrics;
    };
    std::vector<BatchBankCtx> batch_ctx_;
    struct BatchInterruptCtx { Impl* im = nullptr; int bank = -1; };
    struct BatchSingleTokenCtx { Impl* im = nullptr; int bank = -1; bool skip_first = false; };
    struct BatchGraphEntry {
        uint64_t sig = 0;
        uint64_t last_use = 0;
        cudaGraphExec_t exec = nullptr;
        int n_slots = 0;
        int total_rows = 0;
        std::vector<int> banks, rows, row_offsets;
    };
    std::vector<BatchGraphEntry> batch_graphs_;
    std::vector<std::array<int32_t, batch::kMaxDraftPerSlot>> batch_draft_buf_;
    std::vector<std::array<float, batch::kMaxDraftPerSlot>> batch_draft_gap_buf_;

    void batch_sam_reset_bank(int bank) {
        if (cfg.tp_rank != 0 || bank < 0 || bank >= batch::kMaxBatch) return;
        batch_dual_sam_[bank].reset();
        batch_slot_sam_[bank].reset();
    }
    void batch_sam_commit_bank(int bank, const std::vector<int32_t>& seq, const char* source = nullptr) {
        if (cfg.tp_rank != 0 || bank < 0 || bank >= batch::kMaxBatch) return;
        if (seq.empty()) {
            batch_dual_sam_[bank].reset();
            batch_slot_sam_[bank].reset();
            return;
        }
        batch_dual_sam_[bank].sync_history(seq.data(), (int)seq.size());
        if (sam_corpus.vocab.size() > 0) {
            batch_slot_sam_[bank].sync_history(sam_corpus, seq.data(), (int)seq.size());
        }
        if (source && cfg.tp_rank == 0) {
            const char* trace = std::getenv("DSV41_WF_TRACE");
            if (trace && std::atoi(trace))
                fprintf(stderr, "[SAM_PROMPT] path=%s bank=%d dual_sync=%zu slot_history=%zu\n",
                        source, bank, seq.size(), batch_slot_sam_[bank].history.size());
        }
    }
    // FIX C: per-bank end-of-prompt live snapshots (rings + tails + last
    // normalized hidden row) for sub-20 ms exact warm replay in batch mode.
    PrefixSnapshot batch_warm_snap_[batch::kMaxBatch];
    std::vector<int32_t> batch_warm_tokens_[batch::kMaxBatch];
    std::string batch_warm_salt_[batch::kMaxBatch];
    bool batch_warm_valid_[batch::kMaxBatch] = {};
    // Wave 62: per-bank end-of-turn live prefix metadata (Rank 0 matching;
    // inactive banks keep exact live rings/tails/KV/Engram at host_seq.size()).
    std::vector<int32_t> batch_live_tokens_[batch::kMaxBatch];
    std::string batch_live_salt_[batch::kMaxBatch];
    bool batch_live_valid_[batch::kMaxBatch] = {};
    bool batch_prefill_save_ = false;
    DeviceStepState* d_batch_steps_ = nullptr;   // [batch_max_] indexed by bank
    int32_t* d_batch_row_slot_ = nullptr;        // [kMaxPackedRows]
    int32_t* d_batch_row_local_ = nullptr;       // [kMaxPackedRows]

    // Wave 45: env-gated inside-graph per-phase profiler (eager, rank 0 only).
    // DSV41_BATCH_LAYER_PROF=1 + DSV41_BATCH_NO_GRAPH=1. Off => zero overhead.
    struct W45Prof {
        bool enabled = false;
        bool ready = false;
        bool body_active = false;
        cudaEvent_t ev_layer[520] = {};
        cudaEvent_t ev_moe[400] = {};
        cudaEvent_t ev_shared[100] = {};
        int n_layer = 0, n_moe = 0, n_shared = 0, n_layers = 0;
        double acc[16] = {};
        double acc_moe[8] = {};
        double acc_shared = 0;
        double acc_core[16] = {};
        int acc_fired[3] = {};
        double st_u = 0, st_maxc = 0, st_tiles = 0, st_hot = 0, st_cold = 0;
        int calls = 0;
        // Only eager solo calls contribute. Do not pool distinct verify widths.
        int b1_count[MAX_VERIFY_ROWS + 1] = {};
        double b1_sum[MAX_VERIFY_ROWS + 1][18] = {};
    };
    W45Prof w45p;
    int32_t* d_w45_moe_stats_ = nullptr;
    int w45_every_ = 4;

    bool w45_prof_setup() {
        if (w45p.ready) return w45p.enabled;
        bool ok = true;
        for (auto& e : w45p.ev_layer)
            if (ok && cudaEventCreate(&e) != cudaSuccess) ok = false;
        for (auto& e : w45p.ev_moe)
            if (ok && cudaEventCreate(&e) != cudaSuccess) ok = false;
        for (auto& e : w45p.ev_shared)
            if (ok && cudaEventCreate(&e) != cudaSuccess) ok = false;
        if (ok && !d_w45_moe_stats_)
            ok = cudaMalloc(reinterpret_cast<void**>(&d_w45_moe_stats_),
                            64 * 8 * sizeof(int32_t)) == cudaSuccess;
        w45p.ready = true;
        w45p.enabled = ok;
        return ok;
    }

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

    int dspark16_cur_bank() const {
        return (batch_mode_ && batch_bound_bank_ >= 0 && batch_bound_bank_ < batch::kMaxBatch)
                   ? batch_bound_bank_ : 0;
    }

    void dspark16_router_reset(int bank) {
        if (!dspark16_active_ || bank < 0 || bank >= batch::kMaxBatch) return;
        bank_router_[size_t(bank)].reset();
        bank_domain_[size_t(bank)] = bank_router_[size_t(bank)].current_domain();
    }

    void dspark16_router_observe(int bank, const int32_t* ids, int n) {
        if (!dspark16_active_ || bank < 0 || bank >= batch::kMaxBatch || !ids || n <= 0) return;
        SpecialistRouter& r = bank_router_[size_t(bank)];
        for (int i = 0; i < n; ++i) r.observe_token(ids[i]);
        bank_domain_[size_t(bank)] = r.current_domain();
    }

    bool dspark16_reset_for_request(int bank, cudaStream_t s) {
        if (!dspark16_active_) return true;
        if (bank < 0 || bank >= batch::kMaxBatch) return false;
        dspark16_router_reset(bank);
        return cuda_ok(dspark16_.reset_bank(bank, s), "dspark16.reset_bank");
    }

    bool dspark16_seed_with_tokens(int bank, int domain,
                                   const __nv_bfloat16* d_taps,
                                   const int32_t* host_tokens,
                                   int start_pos, int n_rows,
                                   int tok_slot) {
        if (!dspark16_active_ || n_rows <= 0) return true;
        if (!d_taps || !host_tokens || start_pos < 0) return false;
        int cut = 0;
        if (n_rows > 256) cut = n_rows - 256;
        start_pos += cut;
        d_taps += (size_t)cut * 15360;
        host_tokens += cut;
        n_rows -= cut;
        if (tok_slot < 0 || tok_slot >= batch::kMaxBatch) tok_slot = 0;
        int32_t* hp = h_dspark16_tok_in_ + (size_t)tok_slot * 256;
        int32_t* dp = d_dspark16_tok_in_ + (size_t)tok_slot * 256;
        std::memcpy(hp, host_tokens, (size_t)n_rows * sizeof(int32_t));
        cudaError_t e = cudaMemcpyAsync(dp, hp, (size_t)n_rows * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream);
        if (!cuda_ok(e, "dspark16 token H2D")) return false;
        e = dspark16_.seed_anchors(bank, domain, d_taps, dp, start_pos, n_rows, stream);
        return cuda_ok(e, "dspark16.seed_anchors");
    }

    bool dspark16_on_prefill_last(int bank) {
        if (!dspark16_active_) return true;
        if (!cuda_ok(dspark16_.reset_bank(bank, stream), "dspark16 reset prefill")) return false;
        dspark16_router_reset(bank);
        dspark16_router_observe(bank, host_seq.data(), (int)host_seq.size());
        const int tail_rows = prefill_tail_rows_;
        const int base = prefill_tail_base_pos_;
        if (tail_rows > 0 && base >= 0 && base + tail_rows <= (int)host_seq.size()) {
            if (!dspark16_seed_with_tokens(bank, bank_domain_[size_t(bank)], d_tail_taps,
                                           host_seq.data() + base, base, tail_rows, bank))
                return false;
        }
        return true;
    }

    void dspark16_init_router_template() {
        SpecialistRouter base;
        base.init(VOCAB_SIZE);
        base.set_think_token_ids(128822, 128821); // open, close
        std::string tokpath = cfg.tokenizer_path.empty()
            ? (cfg.model_dir + "/tokenizer.json") : cfg.tokenizer_path;
        int seeded = 0;
        BpeTokenizer tok;
        if (tok.load(tokpath.c_str())) {
            const int vs = std::min(tok.vocab_size(), VOCAB_SIZE);
            for (int id = 0; id < vs; ++id) {
                std::string piece = tok.decode_token(id);
                if (!piece.empty()) {
                    base.seed_token_piece(id, piece.data(), (int)piece.size());
                    ++seeded;
                }
            }
        } else {
            fprintf(stderr, "[dspark16] rank=%d WARN tokenizer %s unavailable; "
                            "router uses chat think markers only\n", cfg.tp_rank, tokpath.c_str());
        }
        router_template_ = std::move(base);
        for (int b = 0; b < batch::kMaxBatch; ++b) {
            bank_router_[size_t(b)] = router_template_;
            bank_router_[size_t(b)].reset();
            bank_domain_[size_t(b)] = 0;
        }
        fprintf(stderr, "[dspark16] rank=%d router vocab seeded: %d/%d token pieces\n",
                cfg.tp_rank, seeded, VOCAB_SIZE);
    }

    bool cache_enabled = false;
    int slice_size = 0;
    // Wave 28: multi-slot LRU prefix cache pool. Persistent slots 0..N-1 are
    // mirrored on every TP rank; index N is the ephemeral bypass slot.
    struct PrefixSlotRuntime {
        PrefixSnapshot earlier_snapshot, prompt_snapshot, live_snapshot;
        std::vector<int32_t> tokens;    // committed prefix tokens (all ranks)
        std::vector<int32_t> engram_hist;
        uint8_t* append_state = nullptr; // compressed KV + fp4 shadow + index K
        size_t append_bytes = 0;
        int append_len = 0;
        int saved_live_len = 0;
        bool has_live_snap = false;
        bool storage_ready = false;
    };
    std::vector<PrefixSlotRuntime> slots_;
    int num_persistent_slots_ = 0;
    int ephemeral_slot_ = 0;
    int active_slot_ = -1;
    int live_length = 0;
    uint64_t prefix_clock_ = 0;
    prefix_pool::Pool pool_;
    size_t slot_append_bytes_ = 0;
    size_t slot_off_kv_ = 0, slot_off_fp4_ = 0, slot_off_idx_ = 0;
    bool save_comp_kv_fp4_ = false;
    std::vector<int32_t> cached_tokens_;  // rank zero scratch for slot commit
    std::vector<int> cached_segments;

    // ------------------------------------------------------------------
    // ALDRISE DSV41 V2: TP4 token-owner SP-64 + TMA Direct-MR prefill
    // ------------------------------------------------------------------
    bool v2_enabled = false;
    struct V2State {
        V2RankMap rank_map{};
        std::unique_ptr<dsv41_v2::Ring> ring;
        std::vector<v2_moe::W13Maps> w13;
        std::vector<uint8_t> w13_ready;
        std::vector<v2_moe_fp4::W13Fp4Maps> w13_fp4;
        std::vector<uint8_t> w13_fp4_ready;
        bool pf_moe_fp4 = false;
        std::vector<v2_dec_fp4::DecFp4DenseLayer> dec_fp4;
        std::vector<v2_pf_dense::PfDenseFp4Layer> pf_dense_fp4;
        std::vector<uint8_t*> extra_allocs; // Wave 50: post-load allocations (wo_b contig, shared FP4)
        v2_fp8x::Fp8xSlab fp8x_slab;        // Wave 65-E: lossless FP8X-Bit6-Inline29 dense weight slab
        std::vector<v2_fp8x::Fp8xMat> fp8x_mats;
        v2_fp8h::Fp8hSlab fp8h_slab;        // Wave 66: lossless FP8H-P2144 zero-SMEM entropy slab
        std::vector<v2_fp8h::Fp8hMat> fp8h_mats;
        std::vector<v2_router_bf16x::RouterMat> router_bf16x_mats; // Wave 66: lossless BF16X-A5 routers
        struct DecodeLayerScales { uint8_t* z13 = nullptr; int s13 = 0; uint8_t* z2 = nullptr; int s2 = 0; };
        std::vector<DecodeLayerScales> dscale;
        std::vector<uint8_t> decode_ready;
        bool weights_packed = false;
        int cap = 0, local_cap = 0, max_tiles = 0;
        size_t alloc_bytes = 0;
        size_t saved_bytes = 0;
        uint8_t *fp8_local = nullptr, *qfp8 = nullptr, *qsc = nullptr;
        uint8_t *routes_local = nullptr, *fp8_full = nullptr;
        CUtensorMap fp8_x_map{};
        bool fp8_x_map_ready = false;
        // W6: contiguous 48-byte per-row compact routes (786 KiB at 16K) so
        // k_count_experts/k_scatter_pairs avoid strided 5328-byte reads.
        uint8_t *routes_full = nullptr;
        uint8_t *x_fp8 = nullptr, *x_scale = nullptr;
        uint8_t *y = nullptr, *ys = nullptr;
        float *shared = nullptr, *tmp = nullptr;
        // P2: replicated full shared expert output on this rank's owned local rows.
        __nv_bfloat16 *shared_local = nullptr;
        // P4: absolute-indexed mHC coeff ping-pong buffers (A = attn sublayer,
        // B = ffn sublayer), local rows only.
        float *post_a = nullptr, *comb_a = nullptr, *post_b = nullptr, *comb_b = nullptr;
        int32_t *tokens = nullptr, *pair = nullptr;
        float *weights = nullptr;
        v2_moe::Tile *tiles = nullptr;
        v2_moe::Tile *tiles_w13 = nullptr;
        int32_t *counts = nullptr, *offsets = nullptr, *cursor = nullptr;
        int32_t *tile_offsets = nullptr, *nt_dev = nullptr;
        __nv_bfloat16 *taps = nullptr;
        int32_t *nt_host = nullptr;
        v2_decode_moe::Plan* decode_plan = nullptr;
        // Wave 44: Hybrid TC decode MoE scratch (plan + FP32 accumulators).
        v2_decode_moe_tc::HybridPlan* tc_plan = nullptr;
        float *tc_cold_out = nullptr, *tc_hot_out = nullptr;
        uint8_t *decode_routes = nullptr, *dec_qfp8 = nullptr, *dec_qsc = nullptr;
        dsv41_v2::Candidate *amax_local = nullptr, *amax_global = nullptr;
        bool mxfp4_idx = true;
        bool profile = false;
        struct ProfEv { cudaEvent_t a = nullptr, b = nullptr; int stage = 0; };
        std::vector<ProfEv> prof;
        int prof_base = 0;
        enum ProfStage {
            P_ATTN = 0, P_KV, P_FP8, P_TMA, P_RS, P_ENGRAM, P_IDX,
            P_ATTN_PREP, P_ATTN_STATE, P_ATTN_APPLY, P_MHC_ATTN,
            P_ROUTE_PACK, P_W13, P_W2, P_MHC_FFN, P_TOTAL
        };
        // Indexer scratch (65536-key MXFP4 layout).
        uint8_t *idx_raw = nullptr;
        uint4 *idx_pk = nullptr;
        uint32_t *idx_ks = nullptr, *idx_sq = nullptr, *idx_thr = nullptr;
        tp4fast::PageEnvelope *idx_env = nullptr;
        uint4 *idx_pq = nullptr;
        uint8_t *idx_reject = nullptr;
        int idx_tile_cap = 0;
        // Wave 31: long-context (262K..1M) indexer global fallback scratch.
        uint32_t *idx_bits = nullptr, *idx_bkey = nullptr;
        size_t idx_bits_words = 0, idx_bkey_words = 0;
        // Cached W2 TMA descriptors per (layer, M_pad).
        struct W2CacheEntry { int layer = -1, m = 0; v2_moe::W2Maps maps{}; };
        std::vector<W2CacheEntry> w2_cache;
        struct W2Fp4CacheEntry { int layer = -1, m = 0; v2_moe_fp4::W2Fp4Maps maps{}; };
        std::vector<W2Fp4CacheEntry> w2_fp4_cache;
        // Decode TMA W2 descriptors (layer, rows_pad), built before capture.
        std::vector<W2CacheEntry> dec_w2_cache;
        // Minimum verify width that captures the TMA W13+flatW2 decode MoE path.
        int dec_tma_min_m = 12;
    } v2;

    bool save_prefix(PrefixSnapshot& snap, int length) {
        if (!snap.data && !alloc_dev(&snap.data, PrefixSnapshot::bytes, "prefix snapshot")) return false;
        if (!snap.transfer(nsa_state, final_normed, true, stream)) return false;
        snap.length = length;
        return true;
    }

    bool ensure_slot_storage(int slot) {
        if (slot < 0 || slot >= num_persistent_slots_) return false;
        auto& s = slots_[size_t(slot)];
        if (s.storage_ready) return true;
        bool ok = true;
        ok &= s.earlier_snapshot.data != nullptr ||
              alloc_dev(&s.earlier_snapshot.data, PrefixSnapshot::bytes, "prefix earlier snapshot");
        ok &= s.prompt_snapshot.data != nullptr ||
              alloc_dev(&s.prompt_snapshot.data, PrefixSnapshot::bytes, "prefix prompt snapshot");
        ok &= s.live_snapshot.data != nullptr ||
              alloc_dev(&s.live_snapshot.data, PrefixSnapshot::bytes, "prefix live snapshot");
        if (slot_append_bytes_)
            ok &= s.append_state != nullptr ||
                  alloc_dev(&s.append_state, slot_append_bytes_, "prefix append state");
        if (!ok) return false;
        s.append_bytes = slot_append_bytes_;
        s.storage_ready = true;
        return true;
    }

    // Copy the append-only persistent attention state (compressed KV banks,
    // NVFP4 shadows, index K banks) between live NsaMhcState and a slot.
    bool full_state_transfer(PrefixSlotRuntime& sl, int length, bool save) {
        if (!sl.storage_ready || !sl.append_state || length < 0 || length > cfg.max_seq_len)
            return false;
        auto fb = nsa_state.prefix_full_buffers();
        const size_t n = size_t(cfg.max_seq_len);
        const size_t cap_r2 = (n + 1) / 2;
        const size_t bank_r2_rv = cap_r2 * HEAD_DIM * 2;
        const size_t bank_r2_f4 = cap_r2 * 288;
        const size_t rows_r2 = (size_t(length) + 1) / 2;
        const size_t rows_r1 = size_t(length);
        auto rows_for = [&](int b) { return b == 3 ? rows_r1 : rows_r2; };
        auto copy = [&](void* live, size_t snap_off, size_t bytes, const char* what) -> bool {
            if (bytes == 0) return true;
            void* saved = sl.append_state + snap_off;
            return cuda_ok(cudaMemcpyAsync(save ? saved : live, save ? live : saved,
                                          bytes, cudaMemcpyDeviceToDevice, stream), what);
        };
        for (int b = 0; b < 4; ++b) {
            if (!fb.comp_kv[b]) return false;
            const size_t bank_off = (b < 3) ? size_t(b) * bank_r2_rv
                                            : 3 * bank_r2_rv;
            const size_t bytes = rows_for(b) * HEAD_DIM * 2;
            if (!copy(fb.comp_kv[b], slot_off_kv_ + bank_off, bytes, "prefix kv restore")) return false;
        }
        if (save_comp_kv_fp4_) {
            for (int b = 0; b < 4; ++b) {
                if (!fb.comp_kv_fp4[b]) return false;
                const size_t bank_off = (b < 3) ? size_t(b) * bank_r2_f4
                                                : 3 * bank_r2_f4;
                const size_t bytes = rows_for(b) * 288;
                if (!copy(fb.comp_kv_fp4[b], slot_off_fp4_ + bank_off, bytes,
                          "prefix kv fp4 restore")) return false;
            }
        }
        for (int b = 0; b < 4; ++b) {
            if (!fb.index_k[b]) return false;
            const size_t bank_r2_ix = cap_r2 * INDEX_HEAD_DIM * 2;
            const size_t bank_off = (b < 3) ? size_t(b) * bank_r2_ix
                                            : 3 * bank_r2_ix;
            const size_t bytes = rows_for(b) * INDEX_HEAD_DIM * 2;
            if (!copy(fb.index_k[b], slot_off_idx_ + bank_off, bytes,
                      "prefix index restore")) return false;
        }
        if (save) sl.append_len = length;
        return true;
    }

    bool save_full_state(PrefixSlotRuntime& sl, int length) {
        if (!full_state_transfer(sl, length, true)) return false;
        return engram.prefix_export(sl.engram_hist, length);
    }

    bool restore_full_state(PrefixSlotRuntime& sl, int length) {
        if (!sl.storage_ready || length > sl.append_len) return false;
        if (!full_state_transfer(sl, length, false)) return false;
        if (!cuda_ok(nsa_state.repack_index_k_fp4(length, stream),
                     "prefix index fp4 repack")) return false;
        return cuda_ok(engram.prefix_import(sl.engram_hist, length, stream),
                       "prefix engram import");
    }

    // All ranks execute the same BEGIN before any suffix collective. A new
    // BEGIN is also the recovery path after cancellation between chunks.
    // tokens[4] carries the broadcast slot id; tokens[5] requests saving the
    // outgoing active slot's live state before a switch.
    bool begin_request(const StepControlCmd& cmd) {
        if (cmd.flags & batch::kCmdFlagBatchBegin) {
            if (!batch_mode_) return false;
            const int bank = cmd.tokens[4];
            if (bank < 0 || bank >= batch_max_) return false;
            const int src = cmd.flags & ~batch::kCmdFlagBatchBegin;
            const int keep = cmd.start_pos;
            if (cmd.rows <= 0 || cmd.rows > cfg.max_seq_len || keep < 0 || keep >= cmd.rows)
                return false;
            std::memcpy(&seed, cmd.tokens, sizeof(seed));
            std::memcpy(&temperature, cmd.tokens + 2, sizeof(temperature));
            float tp_in = 0.0f;
            std::memcpy(&tp_in, cmd.tokens + 3, sizeof(tp_in));
            top_p_ = (tp_in > 0.0f && tp_in <= 1.0f) ? tp_in : 1.0f;
            top_k_ = std::max(0, cmd.tokens[5]);
            auto& bc = batch_ctx_[size_t(bank)];
            auto keep_req = bc.request; // rank 0 scheduler request survives reset
            std::vector<int32_t> keep_seq;
            bool rollback_prompt_one = false;
            if (src == prefix::live) {
                const int live_len = int(bc.host_seq.size());
                const bool exact_l = (keep == live_len);
                const bool back_one_l = w70_think_cache_fix_enabled() && (keep == live_len - 1);
                if (keep < prefix::minimum || (!exact_l && !back_one_l)) return false;
                rollback_prompt_one = back_one_l;
                keep_seq.assign(bc.host_seq.begin(), bc.host_seq.begin() + keep);
            } else if (src == prefix::prompt) {
                const int snap_len = batch_warm_snap_[bank].length;
                const bool exact_p = (keep == snap_len);
                const bool back_one = (keep == snap_len - 1);
                if (keep < prefix::minimum || !batch_warm_valid_[bank] ||
                    !batch_warm_snap_[bank].data || (!exact_p && !back_one) ||
                    int(batch_warm_tokens_[bank].size()) != snap_len)
                    return false;
                rollback_prompt_one = back_one;
                keep_seq.assign(batch_warm_tokens_[bank].begin(),
                                batch_warm_tokens_[bank].begin() + keep);
            } else if (src != prefix::cold || keep != 0) {
                return false;
            }
            bc = BatchBankCtx{};
            bc.request = keep_req;
            bc.host_seq = std::move(keep_seq);
            bc.temperature = temperature;
            bc.top_p = top_p_;
            bc.top_k = top_k_;
            bc.seed = seed;
            bc.active = true;
            bc.starts_in_think = (cmd.tokens[8] != 0);
            bc.max_think_tokens = cmd.tokens[9];
            bc.think_st.reset(bc.starts_in_think);
            chat_top_lp_k_ = -1;
            first_lp_host_ = FirstTokenLogprobs{};
            // Starting a new request on `bank` invalidates prior live/warm
            // metadata (warm snapshot is refreshed on the final chunk).
            batch_warm_valid_[bank] = false;
            batch_warm_tokens_[bank].clear();
            batch_warm_salt_[bank].clear();
            batch_live_valid_[bank] = false;
            batch_live_tokens_[bank].clear();
            batch_live_salt_[bank].clear();
            batch_prefill_save_ = cmd.tokens[11] != 0;
            batch_bind_bank(bank);
            anchor_token = -1;
            live_length = 0;
            if (src == prefix::cold) {
                host_seq.clear();
                if (!cuda_ok(nsa_state.reset_slot(bank, stream), "batch nsa reset_slot")) {
                    batch_unbind_bank(bank);
                    return false;
                }
                engram.select_slot(bank);
                if (!cuda_ok(engram.reset_slot_history(bank, stream), "batch engram reset")) {
                    batch_unbind_bank(bank);
                    return false;
                }
            } else {
                // Partial-prefix reuse (`prefix::prompt` or `prefix::live`):
                // append-only comp_kv/index_k/engram comp_hist[0..keep) stay
                // intact on `bank`. `prefix::prompt` restores rings+tails.
                if (src == prefix::prompt) {
                    if (!batch_warm_snap_[bank].transfer(nsa_state, final_normed, false, stream)) {
                        batch_unbind_bank(bank);
                        return false;
                    }
                }
                if (rollback_prompt_one) {
                    auto pb = nsa_state.prefix_buffers();
                    k_promote_tail_slot1<<<dim3(3, (HEAD_DIM + 255) / 256), 256, 0, stream>>>(
                        pb.kv_tail, pb.score_tail);
                    if (!cuda_ok(cudaGetLastError(), "batch prefix promote tail slot1")) {
                        batch_unbind_bank(bank);
                        return false;
                    }
                }
                engram.select_slot(bank);
                engram.reset();
            }
            if (dspark_active && !cuda_ok(dspark.reset(stream), "batch dspark reset")) {
                batch_unbind_bank(bank);
                return false;
            }
            if (dspark16_active_) {
                if (!cuda_ok(dspark16_.reset_bank(bank, stream), "batch dspark16 reset")) {
                    batch_unbind_bank(bank);
                    return false;
                }
                dspark16_router_reset(bank);
                if (!host_seq.empty())
                    dspark16_router_observe(bank, host_seq.data(), int(host_seq.size()));
            }
            if (src != prefix::cold) {
                if (!cuda_ok(cudaStreamSynchronize(stream), "batch prefix restore sync")) {
                    batch_unbind_bank(bank);
                    return false;
                }
            }
            dual_sam.reset();
            sam_session.reset();
            batch_sam_reset_bank(bank);
            active_slot_ = bank;
            batch_prefill_bank_ = bank;
            // Stay bound for the immediately following op=2 prefill chunks;
            // process_chunk() unbinds after every chunk.
            return true;
        }
        const int keep = cmd.start_pos;
        const int slot = cmd.tokens[4];
        if (cmd.rows <= 0 || cmd.rows > cfg.max_seq_len || keep < 0 ||
            keep > cmd.rows || slot < 0 || slot >= int(slots_.size())) return false;
        std::memcpy(&seed, cmd.tokens, sizeof(seed));
        std::memcpy(&temperature, cmd.tokens+2, sizeof(temperature));
        {
            float tp_in = 0.0f;
            std::memcpy(&tp_in, cmd.tokens + 8, sizeof(tp_in));
            top_p_ = (tp_in > 0.0f && tp_in <= 1.0f) ? tp_in : 1.0f;
            top_k_ = std::max(0, cmd.tokens[9]);
        }
        chat_top_lp_k_ = (cmd.tokens[7] > 0) ? std::min(20, cmd.tokens[7] - 1) : -1;
        first_lp_host_ = FirstTokenLogprobs{};
        excl_save_warm_b0_ = (batch_mode_ && cmd.tokens[11] != 0);
        const bool from_other = (slot != active_slot_);

        // 1. When leaving a persistent conversation, snapshot its live rings,
        // append-only state and Engram history so it can be restored later.
        if (from_other && active_slot_ >= 0 && cmd.tokens[5] &&
            active_slot_ < num_persistent_slots_ && live_length > 0) {
            auto& old = slots_[size_t(active_slot_)];
            const bool live_ok = cmd.tokens[6] != 0;
            bool ok = ensure_slot_storage(active_slot_) &&
                      int(host_seq.size()) >= live_length &&
                      save_full_state(old, live_length);
            if (ok) {
                old.tokens.assign(host_seq.begin(), host_seq.begin() + live_length);
                if (live_ok && save_prefix(old.live_snapshot, live_length)) {
                    old.saved_live_len = live_length;
                    old.has_live_snap = true;
                    if (cfg.tp_rank == 0) pool_.mark_switched_away(active_slot_, live_length);
                } else {
                    old.saved_live_len = 0;
                    old.has_live_snap = false;
                    if (cfg.tp_rank == 0) {
                        auto& pm = pool_.mutable_slot(active_slot_);
                        pm.has_live_snapshot = false;
                    }
                }
            } else {
                old.saved_live_len = 0;
                old.has_live_snap = false;
                if (cfg.tp_rank == 0) {
                    auto& pm = pool_.mutable_slot(active_slot_);
                    pm.has_live_snapshot = false;
                    pm.valid = false;
                }
                fprintf(stderr, "[dsv41-prefix] rank=%d failed to save slot %d state (%d tokens)\n",
                        cfg.tp_rank, active_slot_, live_length);
            }
        }

        const bool persistent_target = slot < num_persistent_slots_;
        if (persistent_target && cache_enabled && !ensure_slot_storage(slot)) {
            fprintf(stderr, "[dsv41-prefix] rank=%d slot %d storage allocation failed\n",
                    cfg.tp_rank, slot);
            return false;
        }
        auto& ts = slots_[size_t(slot)];
        if (cmd.flags == prefix::cold) {
            if (keep || !reset_state()) return false;
            ts.earlier_snapshot.length = ts.prompt_snapshot.length = ts.live_snapshot.length = 0;
            ts.append_len = 0;
            ts.saved_live_len = 0;
            ts.has_live_snap = false;
            ts.tokens.clear();
            ts.engram_hist.clear();
            if (cfg.tp_rank == 0 && persistent_target) pool_.invalidate(slot);
        } else {
            if (keep < prefix::minimum) return false;
            bool restore_full = false;
            if (cmd.flags == prefix::live) {
                if (slot != active_slot_ || keep != live_length ||
                    keep != int(host_seq.size())) return false;
            } else if (cmd.flags == prefix::saved_live) {
                if (!ts.live_snapshot.data || keep != ts.live_snapshot.length ||
                    ts.live_snapshot.length <= 0 ||
                    !ts.live_snapshot.transfer(nsa_state, final_normed, false, stream))
                    return false;
                restore_full = true;
            } else {
                if (cmd.flags != prefix::earlier && cmd.flags != prefix::prompt) return false;
                auto& snap = cmd.flags == prefix::prompt ? ts.prompt_snapshot : ts.earlier_snapshot;
                if (!snap.data || keep != snap.length ||
                    !snap.transfer(nsa_state, final_normed, false, stream)) return false;
                // Same-slot rollback keeps the live append-only arrays below
                // keep (they are append-only and exact). A cross-slot restore
                // must reload the compressed KV / index / Engram histories.
                restore_full = from_other;
            }
            if (ts.prompt_snapshot.length > keep) ts.prompt_snapshot.length = 0;
            if (ts.earlier_snapshot.length > keep) ts.earlier_snapshot.length = 0;
            if (ts.live_snapshot.length > keep) ts.live_snapshot.length = 0;
            // Engram reset drains pending reads but preserves comp_hist and
            // d_comp_hist[0..keep). record_tokens only appends at start_pos.
            engram.reset();
            if (restore_full && !restore_full_state(ts, keep)) return false;
            if (dspark_active && !cuda_ok(dspark.reset(stream), "prefix dspark reset")) return false;
            // A shorter repeat can end on the previous checkpoint, and
            // a continuation can promote the live turn to that checkpoint.
            // Swap ownership when possible instead of copying another ring.
            const bool live_like = (cmd.flags == prefix::live || cmd.flags == prefix::saved_live);
            if (keep == cmd.rows && cmd.flags != prefix::prompt) {
                if (cmd.flags == prefix::earlier)
                    std::swap(ts.prompt_snapshot, ts.earlier_snapshot);
                else if (!save_prefix(ts.prompt_snapshot, keep)) return false;
            } else if (cmd.tokens[3]) {
                if (cmd.flags == prefix::prompt)
                    std::swap(ts.prompt_snapshot, ts.earlier_snapshot);
                else if (live_like && !save_prefix(ts.earlier_snapshot, keep)) return false;
            }
            // Drain any previous commit before reusing Engram's pinned suffix.
            if (!cuda_ok(cudaStreamSynchronize(stream), "prefix restore")) return false;
            if (from_other) {
                if (int(ts.tokens.size()) < keep) return false;
                host_seq.assign(ts.tokens.begin(), ts.tokens.begin() + keep);
            } else {
                if (int(host_seq.size()) < keep) return false;
                host_seq.resize(keep);
            }
            dual_sam.reset();
            sam_session.reset();
            anchor_token = -1;
        }
        if (dspark16_active_) {
            const int b16 = (batch_mode_ && batch_bound_bank_ >= 0 && batch_bound_bank_ < batch::kMaxBatch)
                                ? batch_bound_bank_ : 0;
            if (!dspark16_reset_for_request(b16, stream)) return false;
            dspark16_router_observe(b16, host_seq.data(), (int)host_seq.size());
        }
        active_slot_ = slot;
        live_length = 0;
        if (keep == cmd.rows) {
            if (batch_mode_ && excl_save_warm_b0_ && keep >= prefix::minimum) {
                if (save_prefix(batch_warm_snap_[0], keep)) {
                    batch_warm_tokens_[0] = host_seq;
                    batch_warm_valid_[0] = true;
                } else {
                    batch_warm_valid_[0] = false;
                }
                excl_save_warm_b0_ = false;
            }
            return evaluate_anchor(keep);
        }
        return true;
    }

    bool process_chunk(const StepControlCmd& cmd, const int32_t* ids,
                       const int32_t* next_ids = nullptr, int next_start = 0, int next_rows = 0) {
        const int at = cmd.start_pos, rows = cmd.rows;
        const bool last = cmd.flags & prefix::segment_end;
        if (batch_mode_ && batch_prefill_bank_ >= 0) {
            const int bank = batch_prefill_bank_;
            if (batch_bound_bank_ != bank) batch_bind_bank(bank);
            if (at != int(host_seq.size()) || rows <= 0 || rows > chunk_size ||
                at > cfg.max_seq_len - rows) {
                batch_unbind_bank(bank);
                return false;
            }
            if (next_ids && next_rows < 0) { batch_unbind_bank(bank); return false; }
            if (!run_prefill_chunk(at, ids, rows, last, cmd.tokens[0], cmd.tokens[1],
                                   next_ids, next_start, next_rows)) {
                batch_unbind_bank(bank);
                return false;
            }
            host_seq.insert(host_seq.end(), ids, ids + rows);
            if (last && dspark16_active_) {
                if (!dspark16_on_prefill_last(bank)) {
                    batch_unbind_bank(bank);
                    return false;
                }
            }
            if (last) live_length = at + rows;
            const bool ok = (cmd.flags & prefix::sample)
                ? evaluate_anchor(at + rows)
                : cuda_ok(cudaStreamSynchronize(stream), "prefill chunk sync") && comm.check_health();
            comm.set_prefill_rows(0);
            auto& bc = batch_ctx_[size_t(bank)];
            bc.prompt_len = at + rows;
            bc.output_count = 0;
            if (last) {
                bc.pos = at + rows;
                bc.anchor_pos = bc.pos - 1;
                bc.live_length = live_length;
                bc.prefill_done = true;
                bc.active = true;
                bc.req_id = bc.request ? bc.request->id : bc.req_id;
                // FIX C: end-of-prompt live snapshot at pos = prompt_len
                // (rings + compressor tails + last normed hidden row).
                if (batch_prefill_save_ && at + rows >= prefix::minimum) {
                    if (save_prefix(batch_warm_snap_[bank], at + rows)) {
                        batch_warm_tokens_[bank] = host_seq;
                        batch_warm_salt_[bank] = bc.request ? bc.request->cfg.cache_salt : std::string();
                        batch_warm_valid_[bank] = true;
                    } else {
                        batch_warm_valid_[bank] = false;
                        batch_warm_salt_[bank].clear();
                    }
                }
            }
            // Unbind moves the working host_seq / sampled anchor into bc.
            batch_unbind_bank(bank);
            if (last) batch_prefill_bank_ = -1;
            return ok;
        }
        if (at != int(host_seq.size()) || rows <= 0 || rows > chunk_size ||
            at > cfg.max_seq_len - rows || (!last && cmd.flags)) return false;
        const bool echo_lp = cmd.tokens[2] == 1;
        const int lp_boundary = cmd.tokens[3];
        if (!run_prefill_chunk(at, ids, rows, last, cmd.tokens[0], cmd.tokens[1],
                               next_ids, next_start, next_rows, echo_lp, lp_boundary)) return false;
        if (echo_lp && cfg.tp_rank == 0) {
            if (!wide_normed) return false;
            const float* lp_src = w31::prompt_lp_chunk_out(wide_normed);
            if (!cuda_ok(cudaStreamSynchronize(stream), "prompt logprobs sync")) return false;
            std::vector<float> chunk_lp((size_t)rows);
            if (!cuda_ok(cudaMemcpyAsync(chunk_lp.data(), lp_src,
                                         (size_t)rows * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream),
                         "prompt logprobs D2H")) return false;
            if (!cuda_ok(cudaStreamSynchronize(stream), "prompt logprobs D2H sync")) return false;
            for (int r = 0; r < rows; ++r) {
                const int pos = at + r + 1;
                if (pos >= prompt_lp_len) break;
                prompt_lp_host[(size_t)pos] = chunk_lp[(size_t)r];
            }
        }
        host_seq.insert(host_seq.end(), ids, ids + rows);
        if (last && dspark16_active_) {
            const int b16 = (batch_mode_ && batch_bound_bank_ >= 0 &&
                             batch_bound_bank_ < batch::kMaxBatch) ? batch_bound_bank_ : 0;
            if (!dspark16_on_prefill_last(b16)) return false;
        }
        if (cmd.flags & (prefix::save_prompt | prefix::save_earlier)) {
            auto& ts = slots_[size_t(active_slot_)];
            auto& snap = (cmd.flags & prefix::save_prompt) ? ts.prompt_snapshot : ts.earlier_snapshot;
            if (!save_prefix(snap, at + rows)) return false;
        }
        if (batch_mode_ && last && excl_save_warm_b0_ && at + rows >= prefix::minimum) {
            if (save_prefix(batch_warm_snap_[0], at + rows)) {
                batch_warm_tokens_[0] = host_seq;
                batch_warm_valid_[0] = true;
            } else {
                batch_warm_valid_[0] = false;
            }
            excl_save_warm_b0_ = false;
        }
        if (last) live_length = at + rows;
        const bool ok = (cmd.flags & prefix::sample)
            ? evaluate_anchor(at + rows)
            : cuda_ok(cudaStreamSynchronize(stream), "prefill chunk sync") && comm.check_health();
        comm.set_prefill_rows(0);
        return ok;
    }

    bool prefill(const std::vector<int32_t>& ids, const std::vector<int>& ends,
                 prefix::Match hit, bool save, const GenerationParams& params,
                 void* user, bool preparing_reply = false) {
        const int n = int(ids.size());
        auto cancelled = [&] { return params.cancelled && params.cancelled(user); };
        StepControlCmd begin{};
        begin.op = 1;
        begin.start_pos = hit.keep;
        begin.rows = n;
        begin.flags = hit.source;
        std::memcpy(begin.tokens, &params.seed, sizeof(params.seed));
        std::memcpy(begin.tokens+2, &params.temperature, sizeof(params.temperature));
        begin.tokens[3] = save && ends.size() > 1 && hit.keep == ends[ends.size()-2];
        begin.tokens[4] = hit.slot;
        begin.tokens[5] = hit.save_old ? 1 : 0;
        if (hit.save_old) {
            const bool live_ok = int(host_seq.size()) == live_length;
            begin.tokens[6] = live_ok ? 1 : 0;
        }
        const int chat_lp_k = (!preparing_reply && params.chat_top_logprobs >= 0)
            ? std::min(20, params.chat_top_logprobs) : -1;
        begin.tokens[7] = chat_lp_k + 1; // 0 = off, 1..21 = top_k 0..20
        const float tp_send = (params.top_p > 0.0f && params.top_p <= 1.0f) ? params.top_p : 1.0f;
        std::memcpy(begin.tokens + 8, &tp_send, sizeof(tp_send));
        begin.tokens[9] = std::max(0, params.top_k);
        begin.tokens[11] = (batch_mode_ && !preparing_reply && excl_save_warm_b0_req_) ? 1 : 0;
        if (cancelled() || !comm.broadcast_cmd(&begin) || !begin_request(begin)) return false;
        int start = hit.keep;
        for (size_t i = 0; i < ends.size(); ++i) {
            const int end = ends[i];
            if (end <= start) continue;
            const int base = start;
            while (start < end) {
                // All peers are idle in broadcast_cmd here. No partial
                // collective or token payload can be abandoned.
                if (cancelled()) return false;
                StepControlCmd cmd{};
                cmd.op = 2;
                cmd.start_pos = start;
                cmd.rows = prefill_plan::next(slice_size, end - base, start - base, params.prefix_cache);
                const int remaining = end - start - cmd.rows;
                if (!remaining) {
                    cmd.flags = prefix::segment_end;
                    if (end == n && !preparing_reply) cmd.flags |= prefix::sample;
                    if (save && end == n) cmd.flags |= prefix::save_prompt;
                    if (save && i + 2 == ends.size()) cmd.flags |= prefix::save_earlier;
                }
                static_assert(NUM_LAYERS == prefill_rows::layers && CANDIDATE_SOURCE_L == prefill_rows::last_source &&
                              WINDOW_SIZE == prefill_rows::window);
                // Bound only within a complete segment. Exporting a state
                // from an earlier, truncated layer would lose ring entries.
                const bool echo_lp = params.echo_logprobs;
                if (echo_lp) {
                    cmd.tokens[2] = 1;
                    cmd.tokens[3] = (start + cmd.rows < n) ? ids[start + cmd.rows] : -1;
                }
                static const bool w72_no_bounded_rows = [] {
                    const char* v = std::getenv("DSV41_W72_NO_BOUNDED_ROWS");
                    return v && v[0] == '1' && !v[1];
                }();
                if (!echo_lp && !w72_no_bounded_rows && (cfg.bounded_prefill || cfg.bounded_rows) &&
                    cfg.num_layers == NUM_LAYERS && !std::getenv("DSV41_DEBUG_TRACE")) {
                    cmd.tokens[0] = prefill_rows::omit(remaining);
                    cmd.tokens[1] = cfg.bounded_rows ? end : 0;
                }
                auto* tokens = const_cast<int32_t*>(ids.data() + start);
                const int next_start = start + cmd.rows;
                int next_rows = 0;
                const int32_t* next_tokens = nullptr;
                if (next_start < end) {
                    next_rows = prefill_plan::next(slice_size, end - base, next_start - base,
                                                   params.prefix_cache);
                    next_tokens = ids.data() + next_start;
                }
                if (!comm.broadcast_cmd(&cmd) || !comm.broadcast_prefill_tokens(tokens, cmd.rows) ||
                    !process_chunk(cmd, tokens, next_tokens, next_start, next_rows)) return false;
                start += cmd.rows;
            }
        }
        return !cancelled();
    }

    bool reset_state() {
        if (!stream) return false;
        if (batch_mode_) {
            // Wave 30/FIX A: exclusive single-stream requests own Bank 0; only
            // zero that bank (resetting all 8 banks at 1M context would touch
            // ~8 GiB unnecessarily) and drop its warm replay snapshot.
            batch_warm_valid_[0] = false;
            batch_warm_tokens_[0].clear();
            batch_warm_salt_[0].clear();
            nsa_state.select_slot(0);
            engram.select_slot(0);
            if (!cuda_ok(nsa_state.reset_slot(0, stream), "nsa_state.reset_slot")) return false;
        } else if (!cuda_ok(nsa_state.reset(stream), "nsa_state.reset")) {
            return false;
        }
        engram.reset();
        if (dspark_active) {
            if (!cuda_ok(dspark.reset(stream), "dspark.reset")) return false;
        }
        if (dspark16_active_) {
            if (!dspark16_reset_for_request(0, stream)) return false;
        }
        dual_sam.reset();
        sam_session.reset();
        host_seq.clear();
        anchor_token = -1;
        if (!cuda_ok(cudaStreamSynchronize(stream), "reset sync")) return false;
        return true;
    }

    // ------------------------------------------------------------------------
    // Eager prefill chunk (all ranks run in lockstep; collectives inside)
    // ------------------------------------------------------------------------
    #include "sp_prefill.inl"
    #include "v2_prefill.inl"

    bool run_prefill_chunk(int chunk_start, const int32_t* host_tokens, int M, bool last_chunk,
                           int omit, int prompt_rows, const int32_t* next_tokens = nullptr,
                           int next_start = 0, int next_rows = 0,
                           bool echo_logprobs = false, int boundary_target = -1) {
        if (M <= 0) return true;
        if (echo_logprobs && (!v2_enabled || omit != 0 || prompt_rows != 0)) return false;
        if (prompt_rows) {
            if (cfg.num_layers != NUM_LAYERS || chunk_start < 0 || prompt_rows < chunk_start ||
                M > prompt_rows - chunk_start) return false;
            const int remaining = prompt_rows - chunk_start - M;
            if (last_chunk != (remaining == 0) || omit != prefill_rows::omit(remaining)) return false;
        }
        if (M > max_rows) {
            fprintf(stderr, "[dsv41-engine] prefill chunk M=%d exceeds max_rows=%d\n", M, max_rows);
            return false;
        }

        comm.set_prefill_rows(M);
        if (!cuda_ok(engram.prefill_record_tokens(host_tokens, chunk_start, M, stream),
                     "engram.prefill_record_tokens")) return false;
        // Wave 73-r46: On last_chunk (identical on all TP ranks via segment_end),
        // next_rows is always 0; skip the blocking management-LAN TCP collective
        // and 64 KiB recv_next allocation.
        if (!last_chunk) {
            int got_start = 0, got_rows = 0;
            std::vector<int32_t> recv_next;
            if (!next_tokens) recv_next.resize((size_t)chunk_size);
            if (!comm.broadcast_prefetch_tokens(next_tokens, next_start, next_rows,
                                                next_tokens ? nullptr : recv_next.data(),
                                                chunk_size, &got_start, &got_rows))
                return false;
            if (got_rows > 0) {
                const int32_t* ptr = next_tokens ? next_tokens : recv_next.data();
                engram.prefetch_next_chunk_nvme(ptr, got_start, got_rows);
            }
        }

        if (!cuda_ok(cudaMemcpyAsync(d_prefill_tokens, host_tokens, (size_t)M * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream), "prefill tokens H2D")) return false;

        int tail_start = 0;
        int tail_rows = 0;
        if (omit < 0 || omit > NUM_LAYERS - 1 - CANDIDATE_SOURCE_L || (last_chunk && omit)) return false;
        const bool distributed=comm.sp4() && M>=prefill_rows::sp_min_rows;
        // If even one layer is omitted, at least a complete MTP ring is
        // still to come. Nothing seeded by this chunk would survive.
        prefill_tail_base_pos_ = 0;
        prefill_tail_rows_ = 0;
        if ((dspark_active || dspark16_active_) && omit == 0) {
            const bool can_256 = dspark16_active_ &&
                (!v2_enabled || v2.rank_map.balanced);
            tail_start = std::max(0, M - (can_256 ? 256 : 128));
            tail_rows = M - tail_start;
            int tail_base = tail_start;
            if (v2_enabled)
                tail_base = v2.rank_map.balanced ? (tail_start / 4) * 4
                                                 : (tail_start / 128) * 128;
            else if (distributed)
                tail_base = (tail_start / 4) * 4;
            prefill_tail_base_pos_ = chunk_start + tail_base;
            prefill_tail_rows_ = M - tail_base;
        }

        CheckpointScope scope(checkpoint.coefficients && chunk_start==0 && last_chunk && M<=16
                              ? &checkpoint : nullptr);
        if (v2_enabled) {
            if (!prefill_v2(M, chunk_start, omit, prompt_rows, last_chunk, tail_start, tail_rows,
                            false, nullptr, echo_logprobs, boundary_target))
                return false;
        } else if (distributed) {
            const bool ok = sp.profile
                ? prefill_sp<true>(M,chunk_start,omit,prompt_rows,last_chunk,tail_start,tail_rows)
                : prefill_sp<false>(M,chunk_start,omit,prompt_rows,last_chunk,tail_start,tail_rows);
            if (!ok) return false;
        } else {
        int embed_threads = 256;
        k_embed_expand_prefill<<<M, embed_threads, 0, stream>>>(
            weights.embed, d_prefill_tokens, h_buf_a, M);
        if (!cuda_ok(cudaGetLastError(), "embed_expand_prefill")) return false;

        if (!cuda_ok(nsa_state.init_identity_pre_mix(pre_buf0, M, stream),
                     "init_identity_pre_mix")) return false;

        float* pre_cur = pre_buf0;
        float* pre_attn = pre_buf1;
        float* pre_ffn = pre_buf2;

        const __nv_bfloat16* h_final = h_buf_a;

        for (int l = 0; l < cfg.num_layers - omit; ++l) {
            // Inter-layer state keeps chunk coordinates. Per-layer scratch
            // (h_buf_b, attention, reductions and post/comb) starts at row 0.
            const int skip = prefill_rows::skip(l, prompt_rows, chunk_start, M);
            const int rows = M - skip;
            const int layer_start = chunk_start + skip;
            auto* layer_h = h_buf_a + size_t(skip) * HC_FLAT_DIM;
            auto* layer_x = x_norm + size_t(skip) * HIDDEN_DIM;
            auto* layer_ffn_pre = pre_ffn + size_t(skip) * HC_MULT;
            const LayerWeights& lw = weights.layers[l];

            if (lw.engram.active) {
                int slot = layer_engram_slot(l);
                if (!cuda_ok(engram.forward_engram_prefill(slot, lw.engram, fp8_ws, comm,
                                                           layer_start, rows, layer_h, stream),
                             "engram.forward_engram_prefill")) {
                    return false;
                }
                debug_dump_bf16(cfg.tp_rank, "after_engram", l, layer_h, rows - 1, HC_FLAT_DIM, stream);
            }

            if ((dspark_active || dspark16_active_) && (l == 37 || l == 38 || l == 39) &&
                tail_rows > 0) {
                if (!cuda_ok(nsa_state.extract_dspark_tap(
                                 h_buf_a + (size_t)tail_start * HC_FLAT_DIM,
                                 d_tail_taps, l - 37, tail_rows, stream),
                             "extract_dspark_tap(prefill)")) {
                    return false;
                }
            }

            // --- Attention sublayer ---
            debug_dump_bf16(cfg.tp_rank, "h_in", l, layer_h, rows - 1, HC_FLAT_DIM, stream);
            if (l == 0 || lw.engram.active) {
                if (!cuda_ok(nsa_state.mhc_collapse_rmsnorm(
                                 layer_h, pre_cur + size_t(skip) * HC_MULT, lw.attn_norm, layer_x, rows, stream),
                             "mhc_collapse_rmsnorm(attn)")) return false;
            }
            debug_dump_bf16(cfg.tp_rank, "x_norm_attn", l, layer_x, rows - 1, HIDDEN_DIM, stream);
            // The last retained layer in a nonfinal chunk has no consumer
            // of its output. Keep all surviving local and compressed keys.
            // MTP seeding uses the layer input collected above.
            const bool keys_only = prompt_rows && !last_chunk && l >= CANDIDATE_SOURCE_L &&
                                   l + 1 == cfg.num_layers - omit;
            // TP4 adds two ring hops per band. Use a single reduction on
            // short projections. Preserve the existing three-rank hub path.
            const bool early_attn = !keys_only && (cfg.tp_size == 3 || rows >= 8192) &&
                                    comm.can_pipeline_attn(rows);
            if (!cuda_ok(nsa_state.attention_prefill(
                             l, layer_x, lw.attn, fp8_ws, layer_start, rows, attn_partial, stream,
                             early_attn ? &comm : nullptr, skip, keys_only),
                         "attention_prefill")) return false;
            if (keys_only) break;

            if (!cuda_ok(cudaEventRecord(ev_mhc_fork, stream), "ev_mhc_fork(prefill attn)")) return false;
            if (!cuda_ok(cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0), "wait_fork(prefill attn)")) return false;
            const cudaError_t attn_status = early_attn
                ? comm.finish_attn(attn_allred, rows, stream)
                : comm.allreduce_bf16(attn_partial, attn_allred, rows * HIDDEN_DIM, stream);
            if (!cuda_ok(attn_status, "allreduce_bf16(attn)")) return false;
            if (!cuda_ok(nsa_state.mhc_compute_coeffs(
                             layer_h, lw.mhc.hc_attn_fn, lw.mhc.hc_attn_scale, lw.mhc.hc_attn_base,
                             pre_attn, post_buf, comb_buf, rows, mhc_stream),
                         "mhc_compute_coeffs(attn)")) return false;
            if (!cuda_ok(cudaEventRecord(ev_mhc_join, mhc_stream), "ev_mhc_join(prefill attn)")) return false;
            if (!cuda_ok(cudaStreamWaitEvent(stream, ev_mhc_join, 0), "wait_join(prefill attn)")) return false;
            debug_dump_f32(cfg.tp_rank, "pre_attn", l, pre_attn, rows - 1, 4, stream);
            debug_dump_f32(cfg.tp_rank, "post_attn", l, post_buf, rows - 1, 4, stream);
            debug_dump_bf16(cfg.tp_rank, "attn_allred", l, attn_allred, rows - 1, HIDDEN_DIM, stream);
            if (!cuda_ok(nsa_state.mhc_post_and_next_collapse(
                             attn_allred, layer_h, post_buf, comb_buf, h_buf_b,
                             pre_attn, lw.ffn_norm, layer_x, nullptr, -1, rows, stream),
                         "mhc_post_and_next_collapse(attn)")) return false;
            debug_dump_bf16(cfg.tp_rank, "h_after_attn", l, h_buf_b, rows - 1, HC_FLAT_DIM, stream);

            // --- FFN (MoE) sublayer ---
            debug_dump_bf16(cfg.tp_rank, "x_norm_ffn", l, layer_x, rows - 1, HIDDEN_DIM, stream);
            const bool early_w2 = !comm.sp4() && comm.can_pipeline_w2(rows);
            if (!cuda_ok(moe_ws.forward_tp3(
                             layer_x, lw.moe, fp8_ws, ffn_partial, rows, stream,
                             early_w2 ? &comm : nullptr, nullptr, M, skip,nullptr,nullptr,nullptr,ep_shared),
                         "moe.forward_tp3(prefill)")) return false;
            debug_dump_f32(cfg.tp_rank, "ffn_partial", l, ffn_partial, rows - 1, HIDDEN_DIM, stream);
            if (!cuda_ok(cudaEventRecord(ev_mhc_fork, stream), "ev_mhc_fork(prefill ffn)")) return false;
            if (!cuda_ok(cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0), "wait_fork(prefill ffn)")) return false;
            const cudaError_t reduce_status = early_w2
                ? comm.finish_w2(ffn_allred, rows, stream)
                : ep_shared ? comm.allreduce_rank_f32(ffn_partial, ffn_allred, rows * HIDDEN_DIM, stream, ep_shared)
                : comm.allreduce_f32_to_bf16(ffn_partial, ffn_allred, rows * HIDDEN_DIM, stream);
            if (!cuda_ok(reduce_status, "allreduce_f32_to_bf16(ffn)")) return false;
            if (!cuda_ok(nsa_state.mhc_compute_coeffs(
                             h_buf_b, lw.mhc.hc_ffn_fn, lw.mhc.hc_ffn_scale, lw.mhc.hc_ffn_base,
                             layer_ffn_pre, post_buf, comb_buf, rows, mhc_stream),
                         "mhc_compute_coeffs(ffn)")) return false;
            if (!cuda_ok(cudaEventRecord(ev_mhc_join, mhc_stream), "ev_mhc_join(prefill ffn)")) return false;
            if (!cuda_ok(cudaStreamWaitEvent(stream, ev_mhc_join, 0), "wait_join(prefill ffn)")) return false;
            debug_dump_bf16(cfg.tp_rank, "ffn_allred", l, ffn_allred, rows - 1, HIDDEN_DIM, stream);
            const int next_l = l + 1;
            if (next_l < cfg.num_layers && !weights.layers[next_l].engram.active) {
                if (!cuda_ok(nsa_state.mhc_post_and_next_collapse(
                                 ffn_allred, h_buf_b, post_buf, comb_buf, layer_h,
                                 layer_ffn_pre, weights.layers[next_l].attn_norm, layer_x,
                                 nullptr, -1, rows, stream),
                             "mhc_post_and_next_collapse(ffn)")) return false;
            } else {
                if (!cuda_ok(nsa_state.mhc_post_expand(
                                 ffn_allred, h_buf_b, post_buf, comb_buf, layer_h, rows, stream),
                             "mhc_post_expand(ffn)")) return false;
            }
            debug_dump_bf16(cfg.tp_rank, "h_after_ffn", l, layer_h, rows - 1, HC_FLAT_DIM, stream);
            if (trace_last_row) {
                std::vector<unsigned char> values(HC_FLAT_DIM * 2);
                if (!cuda_ok(cudaMemcpyAsync(values.data(), layer_h + size_t(rows - 1) * HC_FLAT_DIM,
                             values.size(), cudaMemcpyDeviceToHost, stream), "reference row") ||
                    !cuda_ok(cudaStreamSynchronize(stream), "reference sync")) return false;
                constexpr char hex[] = "0123456789abcdef";
                std::string encoded;
                encoded.reserve(values.size() * 2);
                for (auto v : values) {
                    encoded.push_back(hex[v >> 4]);
                    encoded.push_back(hex[v & 15]);
                }
                fprintf(stderr, "[reference L%d] %s\n", l, encoded.c_str());
            }

            // Rotate pre_mix buffers (ffn_pre becomes next layer's pre_mix)
            float* old_cur = pre_cur;
            float* old_attn = pre_attn;
            pre_cur = pre_ffn;
            pre_attn = old_cur;
            pre_ffn = old_attn;
        }

        h_final = h_buf_a;

        // DSpark ring seeding from the backbone tap tail (includes final anchor_pos = P - 1!)
        checkpoint_prefill=nullptr;
        if (dspark_active && tail_rows > 0) {
            if (!cuda_ok(dspark.seed_rings(d_tail_taps, weights, nsa_state, fp8_ws,
                                           chunk_start + tail_start, tail_rows, stream),
                         "dspark.seed_rings")) return false;
        }

        if (last_chunk) {
            if (!cuda_ok(nsa_state.mhc_collapse_rmsnorm(
                             h_final + (size_t)(M - 1) * HC_FLAT_DIM,
                             pre_cur + (size_t)(M - 1) * HC_MULT,
                             weights.final_norm, final_normed, 1, stream),
                         "mhc_collapse_rmsnorm(final)")) return false;
        }
        }
        return true;
    }

    // Module 4 allmax takes packed 8-byte Candidate rows while the engine's
    // head kernels emit 16-byte Top1Pair rows. Convert around the collective.
    cudaError_t v2_allmax_top1(const Top1Pair* local, Top1Pair* global, int rows,
                               cudaStream_t s) {
        if (!v2_enabled || !v2.ring) return cudaErrorInvalidValue;
        if (rows <= 0) return cudaSuccess;
        if (rows > MAX_VERIFY_ROWS || !v2.amax_local || !v2.amax_global)
            return cudaErrorInvalidValue;
        const int conv_blocks = (rows + 127) / 128;
        k_v2_top1_to_cand<<<conv_blocks, 128, 0, s>>>(local, v2.amax_local, rows);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        try {
            v2.ring->allmax<1>(v2.amax_local, v2.amax_global, rows, s);
            e = cudaGetLastError();
        } catch (const std::exception& ex) {
            fprintf(stderr, "[dsv41-v2] allmax_top1: %s\n", ex.what());
            return cudaErrorUnknown;
        }
        if (e != cudaSuccess) return e;
        k_v2_cand_to_top1<<<conv_blocks, 128, 0, s>>>(v2.amax_global, global, rows);
        return cudaGetLastError();
    }

    // Wave 61-B: opt-in exact first-token logprob + top-K (0..20) across all TP shards.
    // Reuses logits_scratch (zero extra persistent VRAM); never runs when chat_top_lp_k_ < 0.
    bool compute_first_token_logprobs(int32_t chosen_id, int top_k) {
        if (top_k < 0) return true;
        if (top_k > 20) top_k = 20;
        if (!final_normed || !logits_scratch) return false;
        const int vocab_shard = tp_vocab_shard(cfg.tp_size);
        cudaError_t e = cudaSuccess;
        if (weights.lm_head_bf16_tp) {
            e = head_gemm_bf16_f32(final_normed, weights.lm_head_bf16_tp,
                                   vocab_shard, logits_scratch, 1, stream);
        } else if (weights.lm_head_tp.weight) {
            e = fp8_ws.gemm_f32_out(final_normed, weights.lm_head_tp,
                                    logits_scratch, 1, stream);
        } else {
            return false;
        }
        if (!cuda_ok(e, "first_tok_lp gemm")) return false;

        auto* d_local = reinterpret_cast<w31::FirstTokShardLocal*>(logits_scratch + vocab_shard);
        e = w31::first_token_top21_from_logits(
            logits_scratch, valid_rows_shard, vocab_offset, chosen_id, d_local, stream);
        if (!cuda_ok(e, "first_tok_lp top21_local")) return false;

        w31::FirstTokShardLocal h_shards[MAX_TP_WORLD]{};
        int n_shards = 1;
        if (v2_enabled && v2.ring) {
            auto* d_gathered = reinterpret_cast<w31::FirstTokShardLocal*>(
                logits_scratch + vocab_shard + 256);
            try {
                v2.ring->allgather(d_local, d_gathered, 4, sizeof(w31::FirstTokShardLocal), stream);
                e = cudaGetLastError();
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] first_tok_lp allgather: %s\n", ex.what());
                return false;
            }
            if (!cuda_ok(e, "first_tok_lp ring allgather")) return false;
            n_shards = 4;
            if (cfg.tp_rank == 0) {
                if (!cuda_ok(cudaMemcpyAsync(h_shards, d_gathered,
                                             (size_t)n_shards * sizeof(w31::FirstTokShardLocal),
                                             cudaMemcpyDeviceToHost, stream),
                             "first_tok_lp D2H")) return false;
            }
            const auto st = cudaStreamSynchronize(stream);
            if (!comm.check_health() || !cuda_ok(st, "first_tok_lp sync")) return false;
        } else if (cfg.sim_loopback) {
            n_shards = 1;
            if (!cuda_ok(cudaMemcpyAsync(&h_shards[0], d_local,
                                         sizeof(w31::FirstTokShardLocal),
                                         cudaMemcpyDeviceToHost, stream),
                         "first_tok_lp D2H(sim)")) return false;
            const auto st = cudaStreamSynchronize(stream);
            if (!comm.check_health() || !cuda_ok(st, "first_tok_lp sync(sim)")) return false;
        } else {
            n_shards = cfg.tp_size;
            const int total_f = n_shards * w31::kFirstTokBallotFloatsPerRank;
            float* d_ballot = logits_scratch + vocab_shard + 256;
            w31::k_first_tok_pack_ballot<<<1, 128, 0, stream>>>(
                d_local, d_ballot, cfg.tp_rank, n_shards);
            if (!cuda_ok(cudaGetLastError(), "first_tok_lp pack_ballot")) return false;
            if (!cuda_ok(comm.allreduce_f32_inplace(d_ballot, total_f, stream),
                         "first_tok_lp allreduce_f32_inplace")) return false;
            float h_ballot[MAX_TP_WORLD * w31::kFirstTokBallotFloatsPerRank]{};
            if (cfg.tp_rank == 0) {
                if (!cuda_ok(cudaMemcpyAsync(h_ballot, d_ballot,
                                             (size_t)total_f * sizeof(float),
                                             cudaMemcpyDeviceToHost, stream),
                             "first_tok_lp ballot D2H")) return false;
            }
            const auto st = cudaStreamSynchronize(stream);
            if (!comm.check_health() || !cuda_ok(st, "first_tok_lp ballot sync")) return false;
            if (cfg.tp_rank == 0) {
                w31::unpack_first_tok_ballot(h_ballot, n_shards, h_shards);
            }
        }
        if (cfg.tp_rank == 0) {
            first_lp_host_ = w31::merge_first_token_logprobs(h_shards, n_shards, chosen_id, top_k);
        }
        return true;
    }

    // Re-run the head on a complete hit. A different temperature or seed
    // must use the saved normalized row, never a previous sampled token.
    bool evaluate_anchor(int length) {
        if (is_filtered_sampling(temperature, top_p_, top_k_)) {
            const uint64_t sd = seed;
            const uint32_t pp1 = uint32_t(length); // (length - 1) + 1
            const float t = temperature;
            const float tp = top_p_;
            const int tk = top_k_;
            if (!cuda_ok(sample_head_filtered(1, &sd, &pp1, &t, &tp, &tk), "anchor filtered sample"))
                return false;
            if (!comm.check_health()) return false;
            h_anchor_pair = h_global_top1[0];
            anchor_token = h_anchor_pair.token_id;
            if (chat_top_lp_k_ >= 0) {
                const int k = chat_top_lp_k_;
                chat_top_lp_k_ = -1;
                if (!compute_first_token_logprobs(anchor_token, k)) return false;
            }
            return true;
        }
        if (temperature > 0) {
            DeviceStepState first{};
            first.seed=seed;
            first.temperature=temperature;
            first.positions[0]=length-1;
            if(!cuda_ok(cudaMemcpyAsync(d_step,&first,sizeof(first),cudaMemcpyHostToDevice,stream),
                        "anchor sample args") || !cuda_ok(sample_head(1),"anchor sample"))return false;
        } else {
            cudaError_t head_err = cudaSuccess;
            if (cfg.head_screen && l2_head_screen.active()) {
                head_err = l2_head_screen.top1(final_normed, d_local_top1, 1, stream);
            } else if (cfg.head_screen) {
                if ((w57_head_gmax() || w60_head_pca_glb()) && v2_enabled && v2.ring) {
                    head_err = head_screen.screen_tighten(final_normed, d_local_top1, 1, stream);
                    if (head_err == cudaSuccess)
                        head_err = v2_allmax_top1(d_local_top1, d_global_top1, 1, stream);
                    if (head_err == cudaSuccess)
                        head_err = head_screen.collect_refine(final_normed, d_global_top1, d_local_top1, 1, stream);
                } else {
                    head_err = head_screen.top1(final_normed, d_local_top1, 1, stream);
                }
            } else if (weights.lm_head_bf16_tp) {
                head_err = head_top1_bf16(final_normed, weights.lm_head_bf16_tp, tp_vocab_shard(cfg.tp_size),
                                          logits_scratch, d_local_top1, 1, vocab_offset,
                                          valid_rows_shard, stream);
            } else {
                head_err = fp8_ws.head_top1(final_normed, weights.lm_head_tp, logits_scratch,
                                            d_local_top1, 1, vocab_offset, valid_rows_shard, stream);
            }
            if (!cuda_ok(head_err, "head_top1(prefill)")) return false;
            const cudaError_t top1_err = (v2_enabled && v2.ring)
                ? v2_allmax_top1(d_local_top1, d_global_top1, 1, stream)
                : comm.allmax_top1(d_local_top1, d_global_top1, 1, stream);
            if (!cuda_ok(top1_err, "allmax_top1(prefill)")) return false;
        }
        if (!cuda_ok(cudaMemcpyAsync(&h_anchor_pair, d_global_top1, sizeof(Top1Pair),
                                     cudaMemcpyDeviceToHost, stream),
                     "top1 D2H(prefill)")) return false;
        const auto status = cudaStreamSynchronize(stream);
        if (!comm.check_health() || !cuda_ok(status, "anchor sync")) return false;
        anchor_token = h_anchor_pair.token_id;
        if (chat_top_lp_k_ >= 0) {
            const int k = chat_top_lp_k_;
            chat_top_lp_k_ = -1;
            if (!compute_first_token_logprobs(anchor_token, k)) return false;
        }
        return true;
    }

    // Decode TMA W2 descriptor cache. Descriptors are host-only (no GPU
    // work), so a miss is valid outside or during graph capture. Prewarm
    // before capture keeps the capture path free of host driver calls.
    v2_moe::W2Maps* v2_dec_w2maps_for(int layer, const uint8_t* w2, int m) {
        for (auto& c : v2.dec_w2_cache)
            if (c.layer == layer && c.m == m) return &c.maps;
        V2State::W2CacheEntry ent;
        ent.layer = layer;
        ent.m = m;
        if (v2_moe::prepare_w2(ent.maps, v2.y, w2, m) != cudaSuccess) return nullptr;
        v2.dec_w2_cache.push_back(ent);
        return &v2.dec_w2_cache.back().maps;
    }

    // Delay either independent coefficient fork until its BF16 collective.
    // Retain the original post-reduction join and scratch lifetime.
    static int w48_mhc_mask() {
        static const int mask = [] {
            const char* v = std::getenv("DSV41_W48_MHC_AR");
            return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0] - '0' : 0;
        }();
        return mask;
    }

    // Unified decode MoE reading the single Module 1 packed weight copy and
    // Module 3's lossless decode scale tables. M <= 16 runs the scalar
    // decode tiles (near DRAM roof); M > 16 runs the TMA W13 + flat W2 path
    // so each expert's weights stream once for all 17..64 rows. Device-only
    // and CUDA graph capture safe: route -> Plan -> shared -> (W13 + W2).
    // Wave 73-r30 (Cut 1 & Cut 3): 4-band Direct-TX Streaming RDMA for MoE W2 & wo_b.
    // DSV41_W73_MOE_REDASYNC: 0=off (default), 1=legacy M=9..32, 2=C=8 M=25..48(64), 3=M=9..48(64).
    // DSV41_W73_WOB_REDASYNC: 0=off (default), 1=C=8 M=25..64, 2=M=12..64.
    static int w73_moe_redasync_mode() {
        static const int mode = []() {
            const char* v = std::getenv("DSV41_W73_MOE_REDASYNC");
            // 0=off; 1..3=legacy Direct-TX; 4=r38 L2-Band-Copy G=96 (M=4..48);
            // 5=r38 L2-Band-Copy G=144/160 (M=4..48); 6=r38 L2-Band-Copy G=96 (M=4..16 only);
            // 7=r38 L2-Band-Copy G=96 (M=9..48 only).
            return (v && *v) ? std::max(0, std::min(7, std::atoi(v))) : 0;
        }();
        return mode;
    }
    static bool w73_moe_redasync_enabled() { return w73_moe_redasync_mode() > 0; }
    static int w73_wob_redasync_mode() {
        static const int mode = []() {
            const char* v = std::getenv("DSV41_W73_WOB_REDASYNC");
            // 0=off; 1..2=legacy Direct-TX; 3=r38 L2-Band-Copy WN=8 G=48 (M=9..48);
            // 4=r38 L2-Band-Copy WN=4 G=96 (M=9..48); 5=r38 L2-Band-Copy WN=8 G=48 (M=9..24 only).
            return (v && *v) ? std::max(0, std::min(5, std::atoi(v))) : 0;
        }();
        return mode;
    }
    // Wave 73-r15 (Cut 2): Parity-Known Direct-TX + Last-CTA Doorbell (opt-in, default 0).
    // 1 = M<=15 (preserves Owner-AG at M>=16); 2 = M<=16 (also bypasses Owner-AG at M=16).
    static int w73_direct_tx_mode() {
        static const int m = []() {
            const char* v = std::getenv("DSV41_W73_DIRECT_TX");
            return (v && *v) ? std::max(0, std::min(2, std::atoi(v))) : 0;
        }();
        return m;
    }
    static int w73_direct_tx_max_m() {
        static const int lim = []() {
            const char* v = std::getenv("DSV41_W73_DIRECT_TX_MAX_M");
            if (v && *v) return std::max(1, std::min(32, std::atoi(v)));
            return (w73_direct_tx_mode() >= 2) ? 16 : 15;
        }();
        return lim;
    }
    static int resolve_v2_dec_tc_t(int M) {
        static const int tc_low_t = []() {
            const char* v = std::getenv("DSV41_W73_TC_LOW_T");
            int t = (v && *v) ? std::atoi(v) : 0;
            return t <= 0 ? 0 : (t < 2 ? 2 : (t > 8 ? 8 : t));
        }();
        if (tc_low_t > 0 && M <= 16) return tc_low_t;
        static const int tc_t_cfg = []() {
            const char* v = std::getenv("DSV41_DEC_TC_MOE_T");
            int t = (v && *v) ? std::atoi(v) : 0;
            return t <= 0 ? 0 : (t < 2 ? 2 : (t > 8 ? 8 : t));
        }();
        static const int tc_t_hi = []() {
            const char* v = std::getenv("DSV41_DEC_TC_MOE_T_HI");
            int t = (v && *v) ? std::atoi(v) : 2;
            return t < 2 ? 2 : (t > 8 ? 8 : t);
        }();
        static const int tc_t_cutoff = []() {
            const char* v = std::getenv("DSV41_DEC_TC_MOE_T_CUTOFF");
            int c = (v && *v) ? std::atoi(v) : 22;
            return c < 1 ? 22 : c;
        }();
        return tc_t_cfg > 0 ? tc_t_cfg : ((M <= tc_t_cutoff) ? 4 : tc_t_hi);
    }
    bool can_w73_wo_b_direct_tx(const LayerAttnWeights& attn, int M, uint32_t* out_ctas = nullptr) const {
        if (out_ctas) *out_ctas = 0u;
        if (w73_direct_tx_mode() <= 0 || !v2_enabled || !v2.ring || checkpoint_prefill)
            return false;
        if (attn.dec_fp4 && attn.dec_fp4->active) return false;
        if (!v2.ring->can_direct_tx(M, w73_direct_tx_max_m())) return false;
        const uint32_t ctas = fp8_ws.direct_tx_wo_b_ctas(attn.wo_b, M);
        if (ctas == 0u) return false;
        if (out_ctas) *out_ctas = ctas;
        return true;
    }
    bool can_w73_moe_direct_tx(int M, const __nv_bfloat16* local_out, uint32_t* out_ctas) const {
        if (out_ctas) *out_ctas = 0u;
        if (w73_direct_tx_mode() <= 0 || !v2_enabled || !v2.ring) return false;
        if (!v2.ring->can_direct_tx(M, w73_direct_tx_max_m())) return false;
        if (M >= v2.dec_tma_min_m) return false;
        static const int tc_min_m = []() {
            const char* v = std::getenv("DSV41_DEC_TC_MOE_MIN_M");
            return (v && *v) ? std::atoi(v) : 17;
        }();
        static const bool narrow = []() {
            const char* v = std::getenv("DSV41_W48_MOE_NARROW");
            return v && v[0] == '1' && !v[1];
        }();
        const int tc_t = resolve_v2_dec_tc_t(M);
        const bool tc_path = tc_min_m > 0 && M >= tc_min_m && M <= 64 &&
            v2.tc_plan != nullptr && v2.tc_cold_out != nullptr && v2.tc_hot_out != nullptr;
        if (tc_path) {
            const bool cold3 = narrow && tc_t <= 4;
            if (M >= 9 && M <= 16 && cold3 &&
                v2_decode_moe_tc::w52_moe_fast() &&
                v2_decode_moe_tc::w66_tc_moe_fused_mode() > 0 &&
                !(uintptr_t(local_out) & 7u) &&
                (!v2.shared || !(uintptr_t(v2.shared) & 15u))) {
                if (out_ctas) *out_ctas = uint32_t(HIDDEN_DIM / 32); // 160 CTAs
                return true;
            }
            return false;
        }
        const bool scalar4 = narrow && M <= 16;
        if (v2_decode_moe::w66_mx_moe_enabled() && scalar4 &&
            !v2_decode_moe::decode_moe_pdl_enabled() &&
            M >= v2_decode_moe::w66_mx_moe_min_m() && M <= 16 &&
            v2.y && v2.ys && !(uintptr_t(v2.y) & 3u) && !(uintptr_t(v2.ys) & 1u)) {
            if (out_ctas) *out_ctas = uint32_t(HIDDEN_DIM / 16); // 320 CTAs
            return true;
        }
        return false;
    }
    bool can_w73_wo_b_redasync(const LayerAttnWeights& attn, int M, uint32_t* out_cpb = nullptr) const {
        if (out_cpb) *out_cpb = 0u;
        const int mode = w73_wob_redasync_mode();
        if (mode <= 0 || !v2_enabled || !v2.ring || checkpoint_prefill) return false;
        const int min_m = (mode >= 3) ? 9 : ((mode == 1) ? 25 : 12);
        const int max_m = (mode == 5) ? 24 : ((mode >= 3) ? 48 : 64);
        if (M < min_m || M > max_m) return false;
        if (attn.dec_fp4 && attn.dec_fp4->active) return false;
        if (!v2.ring->can_decode_redasync(M)) return false;
        const uint32_t cpb = fp8_ws.band_tx_wo_b_ctas_per_band(attn.wo_b, M);
        if (cpb == 0u) return false;
        if (out_cpb) *out_cpb = cpb;
        return true;
    }
    bool can_v2_decode_moe_redasync(int M, const __nv_bfloat16* local_out) const {
        const int mode = w73_moe_redasync_mode();
        if (mode <= 0 || !v2_enabled || !v2.ring) return false;
        if (!v2.ring->can_decode_redasync(M)) return false;
        static const int tc_min_m = []() {
            const char* v = std::getenv("DSV41_DEC_TC_MOE_MIN_M");
            return (v && *v) ? std::atoi(v) : 17;
        }();
        const int tc_t = resolve_v2_dec_tc_t(M);
        static const bool narrow = [] {
            const char* v = std::getenv("DSV41_W48_MOE_NARROW");
            return v && v[0] == '1' && !v[1];
        }();
        const int w66_mode = v2_decode_moe_tc::w66_tc_moe_fused_mode();
        const int w66_max_m = (w66_mode >= 2) ? 64 : 48;
        if (mode >= 4) {
            // Wave 73-r38 L2-Band-Copy: covers BOTH scalar4 dn_w73_mx_pipe (M=4..16)
            // and TC down_fused_w66_zs (M=17..48, unless mode==6 restricts to M<=16).
            const int ra_min_m = (mode == 7) ? 9 : 4;
            if (M < ra_min_m || M >= v2.dec_tma_min_m) return false;
            const bool is_tc = tc_min_m > 0 && M >= tc_min_m && M <= 64 &&
                v2.tc_plan != nullptr && v2.tc_cold_out != nullptr && v2.tc_hot_out != nullptr;
            if (is_tc) {
                if (mode == 6 || M > w66_max_m) return false;
                return narrow && tc_t <= 4 && v2_decode_moe_tc::w52_moe_fast() &&
                       w66_mode > 0 && !(uintptr_t(local_out) & 7u) &&
                       (!v2.shared || !(uintptr_t(v2.shared) & 15u));
            }
            return narrow && M <= 16 && v2_decode_moe::w66_mx_moe_enabled() &&
                   !v2_decode_moe::decode_moe_pdl_enabled() &&
                   M >= v2_decode_moe::w66_mx_moe_min_m() &&
                   v2.y != nullptr && v2.ys != nullptr &&
                   !(uintptr_t(v2.y) & 3u) && !(uintptr_t(v2.ys) & 1u) &&
                   !(uintptr_t(local_out) & 15u);
        }
        const int ra_min_m = (mode == 2) ? 25 : 9;
        const int ra_max_m = (mode == 1) ? 32 : w66_max_m;
        return tc_min_m > 0 && M >= tc_min_m && M >= ra_min_m && M <= ra_max_m &&
               M < v2.dec_tma_min_m &&
               v2.tc_plan != nullptr && v2.tc_cold_out != nullptr && v2.tc_hot_out != nullptr &&
               narrow && tc_t <= 4 &&
               v2_decode_moe_tc::w52_moe_fast() &&
               w66_mode > 0 &&
               !(uintptr_t(local_out) & 7u) &&
               (!v2.shared || !(uintptr_t(v2.shared) & 15u));
    }
    bool can_w73_wo_b_owner_bandov(const LayerAttnWeights& attn, int M, uint32_t* out_cpb = nullptr) const {
        if (out_cpb) *out_cpb = 0u;
        const int mode = dsv41_v2::detail::w73_owner_bandov_mode();
        const bool want_wob = (mode == 2 || mode == 4 || mode == 5 || mode == 6);
        if (!want_wob || !v2_enabled || !v2.ring || checkpoint_prefill) return false;
        if (!v2.ring->can_owner_banded(M)) return false;
        if (attn.dec_fp4 && attn.dec_fp4->active) return false;
        const uint32_t cpb = fp8_ws.band_tx_wo_b_ctas_per_band(attn.wo_b, M);
        if (cpb == 0u) return false;
        if (out_cpb) *out_cpb = cpb;
        return true;
    }
    bool can_v2_decode_moe_owner_bandov(int M, const __nv_bfloat16* local_out) const {
        const int mode = dsv41_v2::detail::w73_owner_bandov_mode();
        const bool want_moe = (mode == 1 || mode == 2 || mode == 3 || mode == 4 || mode == 6);
        if (!want_moe || !v2_enabled || !v2.ring) return false;
        if (!v2.ring->can_owner_banded(M)) return false;
        if (M >= v2.dec_tma_min_m) return false;
        static const int tc_min_m = []() {
            const char* v = std::getenv("DSV41_DEC_TC_MOE_MIN_M");
            return (v && *v) ? std::atoi(v) : 17;
        }();
        const int tc_t = resolve_v2_dec_tc_t(M);
        static const bool narrow = [] {
            const char* v = std::getenv("DSV41_W48_MOE_NARROW");
            return v && v[0] == '1' && !v[1];
        }();
        const int w66_mode = v2_decode_moe_tc::w66_tc_moe_fused_mode();
        const int w66_max_m = (w66_mode >= 2) ? 64 : 48;
        const bool is_tc = tc_min_m > 0 && M >= tc_min_m && M <= 64 &&
            v2.tc_plan != nullptr && v2.tc_cold_out != nullptr && v2.tc_hot_out != nullptr;
        if (is_tc) {
            return M <= w66_max_m && narrow && tc_t <= 4 &&
                   v2_decode_moe_tc::w52_moe_fast() &&
                   w66_mode > 0 &&
                   !(uintptr_t(local_out) & 15u) &&
                   (!v2.shared || !(uintptr_t(v2.shared) & 15u));
        }
        // Wave 73-r42: scalar4 MXFP4 W2 Banded Owner-AG (M=8, 12, 16 via dn_w73_mx_pipe_bandov).
        return narrow && M <= 16 && v2_decode_moe::w66_mx_moe_enabled() &&
               !v2_decode_moe::decode_moe_pdl_enabled() &&
               M >= v2_decode_moe::w66_mx_moe_min_m() &&
               v2.y != nullptr && v2.ys != nullptr &&
               !(uintptr_t(v2.y) & 3u) && !(uintptr_t(v2.ys) & 1u) &&
               !(uintptr_t(local_out) & 15u);
    }

    cudaError_t v2_decode_moe_layer(int l, const LayerMoeWeights& moe,
                                    const __nv_bfloat16* x_norm_in, int M,
                                    __nv_bfloat16* local_out, cudaStream_t s,
                                    bool prequant_dec = false,
                                    const v2_decode_moe_tc::DecodeRedAsync* ra = nullptr,
                                    const DecodeDirectTx* dtx = nullptr) {
        if (!v2_enabled || M < 1 || M > v2_decode_moe::MaxM || l < 0 || l >= NUM_LAYERS)
            return cudaErrorInvalidValue;
        if ((size_t)l >= v2.dscale.size() || !v2.decode_ready[l])
            return cudaErrorInvalidValue;
        const auto& r = moe.routed;
        if (!r.w1_weight || !r.w3_weight || !r.w2_weight || !v2.decode_plan ||
            !v2.decode_routes || !v2.dec_qfp8 || !v2.dec_qsc || !v2.shared ||
            !v2.y || !v2.ys || !local_out)
            return cudaErrorInvalidValue;
        // Wave 45: env-gated per-layer MoE sub-phase marks (eager profiling).
        const bool w45m = w45p.enabled && w45p.ready && w45p.body_active &&
                          l < 40 && w45p.n_moe + 8 <= 400;
        auto w45m_mark = [&]() {
            if (w45m) cudaEventRecord(w45p.ev_moe[w45p.n_moe++], s);
        };
        w45m_mark(); // m0 start
        // W11-A: quantize first (so the shared expert can start at once),
        // then fork the shared expert onto shared_stream while the main
        // stream runs route_sp -> plan -> gate_up.  down (or flat W2) waits
        // for ev_shared_done before adding v2.shared.  Identical arithmetic;
        // only the stream schedule changes.
        cudaError_t e = prequant_dec
            ? cudaSuccess
            : v2_decode_moe::quantize_decode(
                  fp8_ws, x_norm_in, v2.dec_qfp8, v2.dec_qsc, M, HIDDEN_DIM, s);
        if (e != cudaSuccess) return e;
        w45m_mark(); // m1 after quant
        static const bool shared_serial = []() {
            const char* v = std::getenv("DSV41_DEC_SHARED_SERIAL");
            return v && *v && std::atoi(v) != 0;
        }();
        static const int shared_late_mode = []() {
            const char* v = std::getenv("DSV41_DEC_SHARED_LATE");
            // 0=always early, 1=always late, 2=auto late M>=12 (default),
            // 3=Wave 73-r24 auto late M>=25 (early fork before route_sp on B=1 & B=4 M<=24 -> shwait=0),
            // >=4=late when M>=mode (e.g. 33 or 65). 0-ULP bit-exact.
            return (v && *v) ? std::atoi(v) : 2;
        }();
        const bool overlap_shared = !shared_serial && shared_stream != nullptr &&
                                    ev_shared_fork && ev_shared_done;
        const bool late_shared = overlap_shared &&
                                 (shared_late_mode == 1 ||
                                  (shared_late_mode == 2 && M >= 12) ||
                                  (shared_late_mode == 3 && M >= 25) ||
                                  (shared_late_mode >= 4 && M >= shared_late_mode));
        if (overlap_shared && !late_shared) {
            e = cudaEventRecord(ev_shared_fork, s);
            if (e != cudaSuccess) return e;
            e = cudaStreamWaitEvent(shared_stream, ev_shared_fork, 0);
            if (e != cudaSuccess) return e;
            const bool sh_prof = w45m && w45p.n_shared + 2 <= 100;
            if (sh_prof) cudaEventRecord(w45p.ev_shared[w45p.n_shared], shared_stream);
            e = moe_ws.v2_shared_fp32(v2.dec_qfp8, v2.dec_qsc, moe, fp8_ws, v2.shared, M, shared_stream);
            if (e != cudaSuccess) return e;
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            if (sh_prof) {
                cudaEventRecord(w45p.ev_shared[w45p.n_shared + 1], shared_stream);
                w45p.n_shared += 2;
            }
            e = cudaEventRecord(ev_shared_done, shared_stream);
            if (e != cudaSuccess) return e;
        }
        w45m_mark(); // m2 after shared fork
        const bool tma_path = M >= v2.dec_tma_min_m;
        // Wave 44: Hybrid Blackwell TC decode MoE (device-side hot/cold split,
        // CUDA-graph safe). DSV41_DEC_TC_MOE_MIN_M=0 disables (kill switch).
        static const int tc_min_m = []() {
            const char* v = std::getenv("DSV41_DEC_TC_MOE_MIN_M");
            return (v && *v) ? std::atoi(v) : 17;
        }();
        const int tc_t = resolve_v2_dec_tc_t(M);
        static const int tc_bm = []() {
            const char* v = std::getenv("DSV41_DEC_TC_MOE_BM");
            int b = (v && *v) ? std::atoi(v) : 32;
            return (b == 8 || b == 16 || b == 32) ? b : 32;
        }();
        const bool tc_path = tc_min_m > 0 && M >= tc_min_m && M <= 64 &&
            v2.tc_plan != nullptr && v2.tc_cold_out != nullptr && v2.tc_hot_out != nullptr;
        static const bool narrow = [] {
            const char* v = std::getenv("DSV41_W48_MOE_NARROW");
            return v && v[0] == '1' && !v[1];
        }();
        // k_v2_build_decode_plan uses four rows through M=16.
        // k_build_hybrid_plan puts counts strictly below tc_t in cold.
        const bool scalar4 = narrow && M <= 16;
        const bool cold3 = narrow && tc_t <= 4;
        // Wave 67-A / Wave 70: Fuse router_topk + plan for both M<=16 (DecodePlan)
        // and M=17..48 (HybridPlan via par192 multi-CTA router_topk_hybrid_plan_par192_w70).
        const bool fuse_plan = w66_fuse_topk_plan_enabled() && !tc_path && !tma_path &&
            M >= 1 && M <= 16 && moe.num_experts == 384 && moe.topk == 6 && !v2_route_mma_suffix;
        const bool fuse_tc_plan = w70_par192_enabled() && tc_path && !tma_path &&
            M >= 1 && M <= 64 && tc_t >= 2 && tc_t <= 8 &&
            moe.num_experts == 384 && moe.topk == 6 && !v2_route_mma_suffix;
        // Wave 73-r15: DSV41_W73_MOE_TILE8=1 keeps M=5..8; =2 (or DSV41_W73_MOE_TILE8_MAX_M=16)
        // extends TileW=8 across M=5..16 (eliminating 2x..4x weight re-streaming on Structured!).
        static const int w73_tile8_max_m = []() {
            const char* mx = std::getenv("DSV41_W73_MOE_TILE8_MAX_M");
            if (mx && *mx) return std::max(0, std::min(16, std::atoi(mx)));
            const char* v = std::getenv("DSV41_W73_MOE_TILE8");
            if (!v || !*v) return 0;
            const int mode = std::atoi(v);
            if (mode >= 2) return 16;
            return mode != 0 ? 8 : 0;
        }();
        const bool use_tile8 = w73_tile8_max_m >= 5 && fuse_plan && scalar4 &&
            v2_decode_moe::w66_mx_moe_enabled() && !v2_decode_moe::decode_moe_pdl_enabled() &&
            M >= 5 && M <= w73_tile8_max_m;
        void* route_opt_plan = fuse_tc_plan ? static_cast<void*>(v2.tc_plan)
                             : (fuse_plan ? static_cast<void*>(v2.decode_plan) : nullptr);
        const int route_opt_w = fuse_tc_plan ? -tc_t : (use_tile8 ? 8 : 4);
        e = moe_ws.route_sp(x_norm_in, moe, v2.decode_routes, M, s, 0, v2_route_mma_suffix,
                            route_opt_plan, route_opt_w);
        if (e != cudaSuccess) return e;
        w45m_mark(); // m3 after route_sp
        v2_decode_moe_tc::TcParams tp{};
        if (tc_path) {
            tp.w1_packed = r.w1_weight;
            tp.w3_packed = r.w3_weight;
            tp.w2_packed = r.w2_weight;
            tp.z13 = {v2.dscale[l].z13, v2.dscale[l].s13};
            tp.z2 = {v2.dscale[l].z2, v2.dscale[l].s2};
            tp.plan = v2.tc_plan;
            tp.x = v2.dec_qfp8;
            tp.xs = v2.dec_qsc;
            tp.y = v2.y;
            tp.ys = v2.ys;
            tp.shared = v2.shared;
            tp.out = local_out;
            tp.cold_out = v2.tc_cold_out;
            tp.hot_out = v2.tc_hot_out;
            tp.m = M;
            const int w66_mode = v2_decode_moe_tc::w66_tc_moe_fused_mode();
            const int w66_max_m = (w66_mode >= 2) ? 64 : 48;
            if (ra && ra->active && cold3 &&
                v2_decode_moe_tc::w52_moe_fast() &&
                w66_mode > 0 &&
                M >= 9 && M <= w66_max_m) {
                tp.redasync = *ra;
            } else if (dtx && dtx->active() && cold3 &&
                v2_decode_moe_tc::w52_moe_fast() &&
                w66_mode > 0 &&
                M >= 9 && M <= 16) {
                tp.dtx = *dtx;
            }
            if (!fuse_tc_plan) {
                e = v2_decode_moe_tc::launch_build_hybrid_plan(
                    v2.tc_plan,
                    reinterpret_cast<const v2_decode_plan_detail::Route48*>(v2.decode_routes),
                    M, tc_t, s);
                if (e != cudaSuccess) return e;
            }
            if (w45m && d_w45_moe_stats_)
                w45_moe_stats_tc_k<<<1, 1, 0, s>>>(v2.tc_plan,
                    d_w45_moe_stats_ + (size_t)l * 8);
        } else if (tma_path) {
            if ((size_t)l >= v2.w13.size() || !v2.w13_ready[l] || !r.w2_scale ||
                !v2.tiles || !v2.tokens || !v2.weights || !v2.pair || !v2.nt_dev || !v2.tmp)
                return cudaErrorInvalidValue;
            v2_decode_tma::k_build_plan<<<1, 512, 0, s>>>(
                reinterpret_cast<const v2_decode_tma::Route48*>(v2.decode_routes), M,
                v2.tiles, v2.tokens, v2.weights, v2.pair, v2.nt_dev);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        } else {
            if (!fuse_plan) {
                k_v2_build_decode_plan<<<1, 512, 0, s>>>(
                    v2.decode_plan,
                    reinterpret_cast<const v2_decode_plan_detail::Route48*>(v2.decode_routes), M);
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            }
            if (w45m && d_w45_moe_stats_)
                w45_moe_stats_scalar_k<<<1, 1, 0, s>>>(v2.decode_plan,
                    d_w45_moe_stats_ + (size_t)l * 8);
        }
        if (late_shared) {
            e = cudaEventRecord(ev_shared_fork, s);
            if (e != cudaSuccess) return e;
            e = cudaStreamWaitEvent(shared_stream, ev_shared_fork, 0);
            if (e != cudaSuccess) return e;
            const bool sh_prof = w45m && w45p.n_shared + 2 <= 100;
            if (sh_prof) cudaEventRecord(w45p.ev_shared[w45p.n_shared], shared_stream);
            e = moe_ws.v2_shared_fp32(v2.dec_qfp8, v2.dec_qsc, moe, fp8_ws, v2.shared, M, shared_stream);
            if (e != cudaSuccess) return e;
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            if (sh_prof) {
                cudaEventRecord(w45p.ev_shared[w45p.n_shared + 1], shared_stream);
                w45p.n_shared += 2;
            }
            e = cudaEventRecord(ev_shared_done, shared_stream);
            if (e != cudaSuccess) return e;
        }
        if (!overlap_shared) {
            e = moe_ws.v2_shared_fp32(v2.dec_qfp8, v2.dec_qsc, moe, fp8_ws, v2.shared, M, s);
            if (e != cudaSuccess) return e;
        }
        w45m_mark(); // m4 after plan (+ serial/late shared fork)
        if (tc_path) {
            static const bool w73_tc_pdl = []() {
                const char* v = std::getenv("DSV41_W73_TC_MOE_PDL");
                return v && v[0] == '1' && !v[1];
            }();
            const bool use_tc_pdl = w73_tc_pdl && M >= 9 && M <= 20 && cold3 &&
                v2_decode_moe_tc::w52_moe_fast() && v2_decode_moe_tc::w66_tc_moe_fused_mode() > 0 &&
                !(uintptr_t(tp.out) & 7u) && (!tp.shared || !(uintptr_t(tp.shared) & 15u)) &&
                !(v2_decode_moe_tc::w70_tc_gu_2stream_enabled() &&
                  M >= v2_decode_moe_tc::w70_tc_gu_2stream_min_m() &&
                  tc_gu_stream && ev_tc_gu_fork && ev_tc_gu_done);
            if (use_tc_pdl) {
                const int eff_bm = v2_decode_moe_tc::tc_tile_size(tc_bm, M);
                v2_decode_moe::Params cp = v2_decode_moe_tc::make_cold_params(tp, true);
                e = v2_decode_moe::launch_v2_decode_moe_gate_up(cp, s, cold3);
                if (e != cudaSuccess) return e;
                if (overlap_shared) {
                    e = cudaStreamWaitEvent(s, ev_shared_done, 0);
                    if (e != cudaSuccess) return e;
                }
                tp.pdl = 1;
                e = (eff_bm == 8) ? v2_decode_moe_tc::launch_hot_gate_up<8>(tp, s)
                  : (eff_bm == 16) ? v2_decode_moe_tc::launch_hot_gate_up<16>(tp, s)
                  : v2_decode_moe_tc::launch_hot_gate_up<32>(tp, s);
                if (e != cudaSuccess) return e;
                w45m_mark(); // m5 after gate_up
                w45m_mark(); // m6 after shared wait
                e = v2_decode_moe_tc::launch_down_fused_w66_zs(tp, s);
                if (e != cudaSuccess) return e;
                w45m_mark(); // m7 after down
                return e;
            }
            e = v2_decode_moe_tc::launch_v2_decode_moe_tc_gate_up(
                tp, tc_bm, s, cold3, tc_gu_stream, ev_tc_gu_fork, ev_tc_gu_done);
            if (e != cudaSuccess) return e;
            w45m_mark(); // m5 after gate_up
            if (overlap_shared) {
                e = cudaStreamWaitEvent(s, ev_shared_done, 0);
                if (e != cudaSuccess) return e;
            }
            w45m_mark(); // m6 after shared wait
            e = v2_decode_moe_tc::launch_v2_decode_moe_tc_down(
                tp, tc_bm, s, cold3, shared_stream, ev_shared_fork, ev_shared_done);
            if (e != cudaSuccess) return e;
            w45m_mark(); // m7 after down
            return e;
        }
        if (tma_path) {
            const int rows_pad = (M + 3) & ~3;
            v2_moe::W2Maps* w2maps = v2_dec_w2maps_for(l, r.w2_weight, rows_pad);
            if (!w2maps) return cudaErrorInvalidValue;
            e = v2_moe::launch_v2_tma_w13_dev(
                v2.w13[l], v2.dec_qfp8, v2.dec_qsc, v2.tiles, v2.nt_dev, v2.tokens,
                v2.weights, v2.y, v2.ys, HIDDEN_DIM, HIDDEN_DIM / 32, 48, s);
            if (e != cudaSuccess) return e;
            w45m_mark(); // m5 after gate_up
            if (overlap_shared) {
                e = cudaStreamWaitEvent(s, ev_shared_done, 0);
                if (e != cudaSuccess) return e;
            }
            w45m_mark(); // m6 after shared wait
            e = v2_moe::launch_v2_flat_w2_dev(
                *w2maps, v2.ys, r.w2_scale, v2.tiles, v2.nt_dev, v2.pair, rows_pad,
                v2.shared, v2.tmp, local_out, 4, s);
            if (e != cudaSuccess) return e;
            w45m_mark(); // m7 after down
            return e;
        }
        v2_decode_moe::Params p{};
        p.w1_packed = r.w1_weight;
        p.w3_packed = r.w3_weight;
        p.w2_packed = r.w2_weight;
        p.z13 = {v2.dscale[l].z13, v2.dscale[l].s13};
        p.z2 = {v2.dscale[l].z2, v2.dscale[l].s2};
        p.plan = v2.decode_plan;
        p.x = v2.dec_qfp8;
        p.xs = v2.dec_qsc;
        p.y = v2.y;
        p.ys = v2.ys;
        p.shared = v2.shared;
        p.out = local_out;
        p.m = M;
        if (ra && ra->active && ra->mode >= 4 && scalar4 &&
            v2_decode_moe::w66_mx_moe_enabled() && !v2_decode_moe::decode_moe_pdl_enabled()) {
            p.btx.tx_s0 = ra->tx_s0;
            p.btx.tx_s1 = ra->tx_s1;
            p.btx.band_ready = ra->band_ready;
            p.btx.band_cnt = ra->band_cnt;
            p.btx.dflag_seq = ra->dflag_seq;
            p.btx.ctas_per_band = 80u;
            p.btx.mode = uint32_t(ra->mode);
            p.btx.out_buf = local_out;
            p.btx.rank = ra->rank;
        } else if (dtx && dtx->active()) {
            p.dtx = *dtx;
        }
        e = v2_decode_moe::launch_v2_decode_moe_gate_up(p, s, scalar4);
        if (e != cudaSuccess) return e;
        w45m_mark(); // m5 after gate_up
        if (overlap_shared) {
            e = cudaStreamWaitEvent(s, ev_shared_done, 0);
            if (e != cudaSuccess) return e;
        }
        w45m_mark(); // m6 after shared wait
        e = v2_decode_moe::launch_v2_decode_moe_down(p, s, scalar4);
        if (e != cudaSuccess) return e;
        w45m_mark(); // m7 after down
        return e;
    }

    // ------------------------------------------------------------------------
    // Capture one persistent CUDA graph for verify width M (1..9)
    // ------------------------------------------------------------------------
    // Wave 53: optional eager per-phase B=1 profiler (DSV41_B1_LAYER_PROF=1,
    // rank 0 only, zero overhead when off). Reuses w45p event arrays.
    struct SoloSeedOvState {
        cudaEvent_t ev_taps = nullptr;
        cudaEvent_t ev_done = nullptr;
        bool init_tried = false;
        bool ready = false;
    };
    SoloSeedOvState solo_seed_ov_{};
    static int w56_seed_ov_mode() {
        static const int v = [] {
            const char* e = std::getenv("DSV41_W56_SEED_OV");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        return v;
    }
    static bool w56_mhc2_q_enabled() {
        static const bool on = [] {
            const char* e = std::getenv("DSV41_W56_MHC2_Q");
            return e && e[0] == '1' && !e[1];
        }();
        return on;
    }
    // Wave 73-r42: optional max M for B=1 fused AR+mHC+RMSNorm+FP8 quant (default 8;
    // set 64 to unlock M=9..31 Struct/Chain2 matching batch_engine.inl, 0-BIT exact).
    static int w73_b1_mhc_q_max_m() {
        static const int lim = [] {
            const char* e = std::getenv("DSV41_W73_B1_MHC_Q_MAX_M");
            return (e && *e) ? std::max(0, std::min(64, std::atoi(e))) : 8;
        }();
        return lim;
    }

    cudaError_t build_verify_graph(int M, int part=0, bool eager_prof=false) {
        if (M <= 0 || M > MAX_VERIFY_ROWS) return cudaErrorInvalidValue;
        const int active_bank = (batch_mode_ && batch_bound_bank_ >= 0) ? batch_bound_bank_ : 0;
        if (batch_mode_) {
            nsa_state.select_slot(active_bank);
            engram.select_slot(active_bank);
        }
        if (!eager_prof && !cuda_ok(cudaStreamSynchronize(stream), "pre-capture sync"))
            return cudaGetLastError();
        if (!eager_prof) reclaim_graphs();
        const double build_start = now_ms();
        // Wave 56: initialize isolated solo seed_scratch workspace outside capture.
        const int seed_ov_mode = w56_seed_ov_mode();
        if (seed_ov_mode > 0 && part != 1 && temperature <= 0.f && M <= 16 &&
            dspark_active && !dspark16_active_ && !solo_seed_ov_.init_tried) {
            solo_seed_ov_.init_tried = true;
            if (dspark.ensure_seed_overlap_ready(MAX_VERIFY_ROWS) == cudaSuccess &&
                cudaEventCreateWithFlags(&solo_seed_ov_.ev_taps, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&solo_seed_ov_.ev_done, cudaEventDisableTiming) == cudaSuccess) {
                solo_seed_ov_.ready = true;
            }
        }
        const bool do_solo_seed_ov = seed_ov_mode > 0 && part != 1 && temperature <= 0.f &&
            M <= 16 && dspark_active && !dspark16_active_ && solo_seed_ov_.ready &&
            d_verify_taps && dspark.seed_scratch_buf() && dspark.seed_overlap_stream();
        // Pre-build host TMA W2 descriptors for the TMA decode MoE path so the
        // captured graph contains no host driver calls.
        if (v2_enabled && M >= v2.dec_tma_min_m && part != 2) {
            const int rows_pad = (M + 3) & ~3;
            for (int l = 0; l < cfg.num_layers && l < NUM_LAYERS; ++l) {
                const auto& r = weights.layers[l].moe.routed;
                if (l < (int)v2.decode_ready.size() && v2.decode_ready[l]) {
                    if (!v2_dec_w2maps_for(l, r.w2_weight, rows_pad)) return cudaErrorInvalidValue;
                }
            }
        }

        const bool bp = eager_prof && cfg.tp_rank == 0 && part == 0 && w45_prof_setup();
        if (bp) {
            w45p.n_layer = 0; w45p.n_moe = 0; w45p.n_shared = 0;
            w45p.n_layers = cfg.num_layers;
            w45p.body_active = true;
        }
        auto bp_mark = [&]() {
            if (bp && w45p.n_layer < 520) cudaEventRecord(w45p.ev_layer[w45p.n_layer++], stream);
        };

        v2_route_mma_suffix = (part == 2);
        if (!eager_prof) {
            cudaError_t cap_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            if (cap_err != cudaSuccess) { v2_route_mma_suffix = false; return cap_err; }
        }

        auto body = [&]() -> cudaError_t {
            bp_mark(); // 0: start
            const __nv_bfloat16* embed = weights.embed;
            const __nv_bfloat16* l0_norm =
                (cfg.num_layers > 0 && !weights.layers[0].engram.active)
                    ? weights.layers[0].attn_norm
                    : nullptr;

            if(part!=2) k_prepare_verify_step<<<M, 640, 0, stream>>>(
                embed, d_step, l0_norm, h_buf_a, x_norm, pre_buf0);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            bp_mark(); // 1: after prep

            float* pre_cur = pre_buf0;
            float* pre_attn = pre_buf1;
            float* pre_ffn = pre_buf2;

            // Buffer rotation has period three. After layers 0..20 it
            // returns to the initial ordering. Source index state is sealed.
            static_assert(CANDIDATE_SOURCE_L==20);
            const bool fuse_mhc_q = w56_mhc2_q_enabled() && M <= w73_b1_mhc_q_max_m();
            bool next_qkv_prequant = false;
            bool solo_seed_kicked = false;
            auto kick_solo_seed = [&]() -> cudaError_t {
                if (!do_solo_seed_ov || solo_seed_kicked) return cudaSuccess;
                solo_seed_kicked = true;
                cudaStream_t ss = dspark.seed_overlap_stream();
                cudaError_t se = cudaEventRecord(solo_seed_ov_.ev_taps, stream);
                if (se != cudaSuccess) return se;
                se = cudaStreamWaitEvent(ss, solo_seed_ov_.ev_taps, 0);
                if (se != cudaSuccess) return se;
                se = dspark.seed_scratch(d_verify_taps, weights, dspark.seed_scratch_buf(), M, ss);
                if (se != cudaSuccess) return se;
                return cudaEventRecord(solo_seed_ov_.ev_done, ss);
            };
            for (int l = part==2?21:0; l < (part==1?21:cfg.num_layers); ++l) {
                const LayerWeights& lw = weights.layers[l];

                if (lw.engram.active) {
                    int slot = layer_engram_slot(l);
                    e = engram.forward_engram_graph(slot, lw.engram, fp8_ws, comm,
                                                    d_step, M, h_buf_a, stream);
                    if (e != cudaSuccess) return e;
                    if ((dspark_active || dspark16_active_) && (l == 37 || l == 38 || l == 39)) {
                        e = nsa_state.extract_dspark_tap(h_buf_a, d_verify_taps, l - 37, M, stream);
                        if (e != cudaSuccess) return e;
                    }
                    e = nsa_state.mhc_collapse_rmsnorm(
                        h_buf_a, pre_cur, lw.attn_norm, x_norm, M, stream);
                    if (e != cudaSuccess) return e;
                } else if (l == 0 && (dspark_active || dspark16_active_) &&
                           (l == 37 || l == 38 || l == 39)) {
                    e = nsa_state.extract_dspark_tap(h_buf_a, d_verify_taps, l - 37, M, stream);
                    if (e != cudaSuccess) return e;
                }
                bp_mark(); // layer +0: after engram

                // Reuse the registered buffer on the communication stream.
                // Each previous collective has completed before the next write.
                // At one to three rows the existing single-block collective
                // costs less than a separate receive kernel.
                const bool v2_backbone = v2_enabled && v2.ring && l < NUM_LAYERS;
                auto* tx = (!(v2_enabled && v2.ring) && M >= 4) ? comm.verify_tx(M) : nullptr;
                // Wave 22-B Early SplitLaggedMHC: coefficients depend only on
                // the residual stream (h_buf_a), which is already final here,
                // not on the attention output. Fork them now so the full
                // 5120-FMA mHC chain + Sinkhorn hides behind the entire
                // attention sublayer instead of only the short RoCE allreduce.
                const bool defer_attn = v2_backbone && M >= 4 && (w48_mhc_mask() & 1);
                auto fork_attn = [&]() -> cudaError_t {
                    cudaError_t e = cudaEventRecord(ev_mhc_fork, stream);
                    if (e != cudaSuccess) return e;
                    e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
                    if (e != cudaSuccess) return e;
                    e = nsa_state.mhc_compute_coeffs(
                        h_buf_a, lw.mhc.hc_attn_fn, lw.mhc.hc_attn_scale, lw.mhc.hc_attn_base,
                        pre_attn, post_buf, comb_buf, M, mhc_stream);
                    if (e != cudaSuccess) return e;
                    e = cudaEventRecord(ev_mhc_join, mhc_stream);
                    if (e != cudaSuccess) return e;
                    return cudaSuccess;
                };
                if (!defer_attn && (e = fork_attn()) != cudaSuccess) return e;

                const bool use_fused_ar_mhc = w65_fused_ar_mhc() && v2_enabled && v2.ring &&
                                              v2.ring->fused_ar_mhc_ready() &&
                                              M >= w65_fused_ar_mhc_min_m() && M <= 64;
                uint32_t wo_dtx_ctas = 0u;
                const bool use_wo_dtx = use_fused_ar_mhc && !tx &&
                                        can_w73_wo_b_direct_tx(lw.attn, M, &wo_dtx_ctas);
                DecodeDirectTx wo_dtx{};
                if (use_wo_dtx) wo_dtx = v2.ring->make_direct_tx(M, wo_dtx_ctas);

                // Attention local forward (x_norm is already ready!)
                const bool use_preq_qkv = next_qkv_prequant && !lw.engram.active;
                next_qkv_prequant = false;
                e = nsa_state.attention_decode_graph(
                    l, x_norm, lw.attn, fp8_ws, d_step, M, tx ? tx : attn_partial, stream,
                    use_preq_qkv ? fp8_ws.act_fp8_buf() : nullptr,
                    use_preq_qkv ? fp8_ws.act_scale_buf() : nullptr,
                    use_wo_dtx ? &wo_dtx : nullptr);
                if (e != cudaSuccess) return e;
                bp_mark(); // layer +1: after attn

                const bool preq_moe = fuse_mhc_q && v2_backbone && v2.dec_qfp8 && v2.dec_qsc;
                if (use_fused_ar_mhc) {
                    bool owner_ag = false;
                    if (use_wo_dtx) {
                        if (defer_attn && (e = fork_attn()) != cudaSuccess) return e;
                    } else {
                        try {
                            if (defer_attn && (e = fork_attn()) != cudaSuccess) return e;
                            owner_ag = v2.ring->allreduce_stage_kick(attn_partial, M, stream);
                            e = cudaGetLastError();
                        } catch (const std::exception& ex) {
                            fprintf(stderr, "[dsv41-v2] allreduce_stage_kick(verify): %s\n", ex.what());
                            e = cudaErrorUnknown;
                        }
                        if (e != cudaSuccess) return e;
                    }
                    bp_mark(); // layer +2: after attnred kick

                    e = cudaStreamWaitEvent(stream, ev_mhc_join, 0);
                    if (e != cudaSuccess) return e;

                    e = v2.ring->allreduce_wait_mhc_post_collapse(
                        use_wo_dtx ? nullptr : attn_partial, h_buf_a, post_buf, comb_buf, h_buf_b,
                        pre_attn, lw.ffn_norm, x_norm, nullptr, -1, M, stream,
                        preq_moe ? v2.dec_qfp8 : nullptr,
                        preq_moe ? v2.dec_qsc : nullptr, owner_ag);
                    if (e != cudaSuccess) return e;
                    bp_mark(); // layer +3: after fused attnred+mhc1
                } else {
                    if (v2_enabled && v2.ring) {
                        // V2 lean ring BF16 AllReduce (14-24 us decode).
                        try {
                            if (defer_attn && (e = fork_attn()) != cudaSuccess) return e;
                            v2.ring->allreduce(attn_partial, attn_allred, M, stream);
                            e = cudaGetLastError();
                        } catch (const std::exception& ex) {
                            fprintf(stderr, "[dsv41-v2] allreduce(verify): %s\n", ex.what());
                            e = cudaErrorUnknown;
                        }
                    } else {
                        e = tx ? comm.finish_verify(attn_allred, M, stream)
                               : comm.allreduce_bf16(attn_partial, attn_allred, M * HIDDEN_DIM, stream);
                    }
                    if (e != cudaSuccess) return e;
                    bp_mark(); // layer +2: after attnred

                    e = cudaStreamWaitEvent(stream, ev_mhc_join, 0);
                    if (e != cudaSuccess) return e;

                    // Fused Attention mhc_post_expand + FFN mhc_collapse_rmsnorm
                    e = nsa_state.mhc_post_and_next_collapse(
                        attn_allred, h_buf_a, post_buf, comb_buf, h_buf_b,
                        pre_attn, lw.ffn_norm, x_norm, nullptr, -1, M, stream,
                        nullptr, preq_moe ? v2.dec_qfp8 : nullptr,
                        preq_moe ? v2.dec_qsc : nullptr);
                    if (e != cudaSuccess) return e;
                    bp_mark(); // layer +3: after mhc1
                }

                // h_buf_b is now final; fork FFN coefficients behind the whole
                // MoE sublayer + allreduce.
                const bool defer_ffn = v2_backbone && M >= 4 && (w48_mhc_mask() & 2);
                auto fork_ffn = [&]() -> cudaError_t {
                    cudaError_t e = cudaEventRecord(ev_mhc_fork, stream);
                    if (e != cudaSuccess) return e;
                    e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
                    if (e != cudaSuccess) return e;
                    e = nsa_state.mhc_compute_coeffs(
                        h_buf_b, lw.mhc.hc_ffn_fn, lw.mhc.hc_ffn_scale, lw.mhc.hc_ffn_base,
                        pre_ffn, post_buf, comb_buf, M, mhc_stream);
                    if (e != cudaSuccess) return e;
                    e = cudaEventRecord(ev_mhc_join, mhc_stream);
                    if (e != cudaSuccess) return e;
                    return cudaSuccess;
                };
                if (!defer_ffn && (e = fork_ffn()) != cudaSuccess) return e;

                const int next_l = l + 1;
                if (v2_backbone && use_fused_ar_mhc) {
                    const bool use_moe_ob = can_v2_decode_moe_owner_bandov(M, attn_partial);
                    const bool use_moe_ra = !use_moe_ob && can_v2_decode_moe_redasync(M, attn_partial);
                    uint32_t moe_dtx_ctas = 0u;
                    const bool use_moe_dtx = !use_moe_ob && !use_moe_ra &&
                                             can_w73_moe_direct_tx(M, attn_partial, &moe_dtx_ctas);
                    DecodeDirectTx moe_dtx{};
                    if (use_moe_dtx) moe_dtx = v2.ring->make_direct_tx(M, moe_dtx_ctas);
                    v2_decode_moe_tc::DecodeRedAsync ra{};
                    if (use_moe_ob || use_moe_ra) {
                        try {
                            auto rh = use_moe_ob ? v2.ring->begin_owner_banded(M, stream)
                                                 : v2.ring->begin_decode_redasync(M, stream);
                            ra.tx_s0 = rh.tx_s0;
                            ra.tx_s1 = rh.tx_s1;
                            ra.band_ready = rh.band_ready;
                            ra.band_cnt = rh.band_cnt;
                            ra.seq_ptr = rh.seq_ptr;
                            ra.token_ptr = rh.token_ptr;
                            ra.dflag_seq = rh.dflag_seq;
                            ra.active = 1;
                            ra.mode = use_moe_ob
                                ? ((dsv41_v2::detail::w73_owner_bandov_mode() == 6) ? 9 : 8)
                                : w73_moe_redasync_mode();
                            ra.rank = rh.rank;
                            e = cudaGetLastError();
                        } catch (const std::exception& ex) {
                            fprintf(stderr, "[dsv41-v2] begin_%s(verify): %s\n",
                                    use_moe_ob ? "owner_banded" : "decode_redasync", ex.what());
                            e = cudaErrorUnknown;
                        }
                        if (e != cudaSuccess) return e;
                    }
                    e = v2_decode_moe_layer(l, lw.moe, x_norm, M, attn_partial, stream,
                                            preq_moe, (use_moe_ob || use_moe_ra) ? &ra : nullptr,
                                            use_moe_dtx ? &moe_dtx : nullptr);
                    if (e != cudaSuccess) return e;
                    bp_mark(); // layer +4: after moe
                    bool owner_ag_ffn = false;
                    if (use_moe_ob) {
                        try {
                            if (defer_ffn && (e = fork_ffn()) != cudaSuccess) return e;
                            v2.ring->finish_owner_banded_reduce(attn_partial, M, stream);
                            owner_ag_ffn = true;
                            e = cudaGetLastError();
                        } catch (const std::exception& ex) {
                            fprintf(stderr, "[dsv41-v2] finish_owner_banded_reduce(verify ffn): %s\n", ex.what());
                            e = cudaErrorUnknown;
                        }
                        if (e != cudaSuccess) return e;
                    } else if (use_moe_ra || use_moe_dtx) {
                        if (defer_ffn && (e = fork_ffn()) != cudaSuccess) return e;
                    } else {
                        try {
                            if (defer_ffn && (e = fork_ffn()) != cudaSuccess) return e;
                            owner_ag_ffn = v2.ring->allreduce_stage_kick(attn_partial, M, stream);
                            e = cudaGetLastError();
                        } catch (const std::exception& ex) {
                            fprintf(stderr, "[dsv41-v2] allreduce_stage_kick(verify ffn): %s\n", ex.what());
                            e = cudaErrorUnknown;
                        }
                        if (e != cudaSuccess) return e;
                    }
                    bp_mark(); // layer +5: after ffnred kick

                    e = cudaStreamWaitEvent(stream, ev_mhc_join, 0);
                    if (e != cudaSuccess) return e;
                    const __nv_bfloat16* ffn_loc = use_moe_dtx ? nullptr : attn_partial;

                    if (next_l < cfg.num_layers && !weights.layers[next_l].engram.active) {
                        const int tap_slot =
                            ((dspark_active || dspark16_active_) &&
                             (next_l == 37 || next_l == 38 || next_l == 39))
                                ? (next_l - 37)
                                : -1;
                        const bool preq_next = fuse_mhc_q &&
                            weights.layers[next_l].attn.wqkv_a.weight != nullptr &&
                            !(weights.layers[next_l].attn.dec_fp4 &&
                              weights.layers[next_l].attn.dec_fp4->active) &&
                            fp8_ws.act_fp8_buf() && fp8_ws.act_scale_buf();
                        e = v2.ring->allreduce_wait_mhc_post_collapse(
                            ffn_loc, h_buf_b, post_buf, comb_buf, h_buf_a,
                            pre_ffn, weights.layers[next_l].attn_norm, x_norm,
                            (tap_slot >= 0) ? d_verify_taps : nullptr, tap_slot, M, stream,
                            preq_next ? fp8_ws.act_fp8_buf() : nullptr,
                            preq_next ? fp8_ws.act_scale_buf() : nullptr,
                            owner_ag_ffn, use_moe_ra);
                        if (e == cudaSuccess && preq_next) next_qkv_prequant = true;
                        if (e == cudaSuccess && seed_ov_mode >= 2 && next_l == 39)
                            e = kick_solo_seed();
                    } else if (next_l == cfg.num_layers) {
                        e = v2.ring->allreduce_wait_mhc_post_collapse(
                            ffn_loc, h_buf_b, post_buf, comb_buf, h_buf_a,
                            pre_ffn, weights.final_norm, final_normed,
                            nullptr, -1, M, stream, nullptr, nullptr,
                            owner_ag_ffn, use_moe_ra);
                    } else {
                        e = v2.ring->allreduce_wait_mhc_post_collapse(
                            ffn_loc, h_buf_b, post_buf, comb_buf, h_buf_a,
                            nullptr, nullptr, nullptr,
                            nullptr, -1, M, stream, nullptr, nullptr,
                            owner_ag_ffn, use_moe_ra);
                    }
                    if (e != cudaSuccess) return e;
                    bp_mark(); // layer +6: after fused ffnred+mhc2
                } else {
                    if (v2_backbone) {
                        // Unified Module 3 decode MoE on the single Module 1 weight copy,
                        // followed by Module 4 BF16 rank sum (no FP32 comm path).
                        e = v2_decode_moe_layer(l, lw.moe, x_norm, M, attn_partial, stream, preq_moe);
                        if (e != cudaSuccess) return e;
                        bp_mark(); // layer +4: after moe
                        try {
                            if (defer_ffn && (e = fork_ffn()) != cudaSuccess) return e;
                            v2.ring->allreduce(attn_partial, ffn_allred, M, stream);
                            e = cudaGetLastError();
                        } catch (const std::exception& ex) {
                            fprintf(stderr, "[dsv41-v2] allreduce(verify ffn): %s\n", ex.what());
                            e = cudaErrorUnknown;
                        }
                        if (e != cudaSuccess) return e;
                    } else {
                        // Only EP needs the shared expert added after the rank sum.
                        if (ep_shared) tx = nullptr;
                        e = moe_ws.forward_tp3(x_norm, lw.moe, fp8_ws, ffn_partial, M, stream, nullptr, tx,0,0,nullptr,nullptr,nullptr,ep_shared);
                        if (e != cudaSuccess) return e;
                        bp_mark(); // layer +4: after moe

                        e = tx ? comm.finish_verify(ffn_allred, M, stream)
                               : ep_shared ? comm.allreduce_rank_f32(ffn_partial, ffn_allred, M * HIDDEN_DIM, stream, ep_shared)
                               : comm.allreduce_f32_to_bf16(ffn_partial, ffn_allred, M * HIDDEN_DIM, stream);
                        if (e != cudaSuccess) return e;
                    }
                    bp_mark(); // layer +5: after ffnred

                    e = cudaStreamWaitEvent(stream, ev_mhc_join, 0);
                    if (e != cudaSuccess) return e;

                    // Fused FFN mhc_post_expand + next sublayer collapse (+ DSpark tap on L37..39 / Final Norm on L39)
                    if (next_l < cfg.num_layers && !weights.layers[next_l].engram.active) {
                        const int tap_slot =
                            ((dspark_active || dspark16_active_) &&
                             (next_l == 37 || next_l == 38 || next_l == 39))
                                ? (next_l - 37)
                                : -1;
                        const bool preq_next = fuse_mhc_q &&
                            weights.layers[next_l].attn.wqkv_a.weight != nullptr &&
                            !(weights.layers[next_l].attn.dec_fp4 &&
                              weights.layers[next_l].attn.dec_fp4->active) &&
                            fp8_ws.act_fp8_buf() && fp8_ws.act_scale_buf();
                        e = nsa_state.mhc_post_and_next_collapse(
                            ffn_allred, h_buf_b, post_buf, comb_buf, h_buf_a,
                            pre_ffn, weights.layers[next_l].attn_norm, x_norm,
                            (tap_slot >= 0) ? d_verify_taps : nullptr, tap_slot, M, stream,
                            nullptr, preq_next ? fp8_ws.act_fp8_buf() : nullptr,
                            preq_next ? fp8_ws.act_scale_buf() : nullptr);
                        if (e == cudaSuccess && preq_next) next_qkv_prequant = true;
                        if (e == cudaSuccess && seed_ov_mode >= 2 && next_l == 39)
                            e = kick_solo_seed();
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
                    bp_mark(); // layer +6: after mhc2
                }

                float* old_cur = pre_cur;
                float* old_attn = pre_attn;
                pre_cur = pre_ffn;
                pre_attn = old_cur;
                pre_ffn = old_attn;
            }

            if(part==1)return cudaSuccess;
            if (cfg.num_layers == 0) {
                e = nsa_state.mhc_collapse_rmsnorm(
                    h_buf_a, pre_cur, weights.final_norm, final_normed, M, stream);
                if (e != cudaSuccess) return e;
            }

            if(part==3)return cudaSuccess;
            if(temperature>0)return sample_head(M);
            if (do_solo_seed_ov && !solo_seed_kicked) {
                e = kick_solo_seed();
                if (e != cudaSuccess) return e;
            }
            // Wave 23: one wide stock-BF16 head GEMM for M>16 instead of
            // ceil(M/16) head_screen passes (each re-streams the INT8 screen)
            // or ceil(M/16) chunked BF16 passes. Exact same stock BF16 top-1
            // (0 token diffs on M=16..127 real weight parity); M<=16 keeps
            // the faster single 16-row screen.
            if (cfg.head_screen && l2_head_screen.active()) {
                // Wave 44: L2-resident 0-ULP head in one call for any M<=64
                // (chunked by 64 above that); graph-safe fixed grids.
                for (int offset = 0; offset < M; offset += 64) {
                    const int rows = std::min(64, M - offset);
                    e = l2_head_screen.top1(final_normed + (size_t)offset * HIDDEN_DIM,
                                            d_local_top1 + offset, rows, stream);
                    if (e != cudaSuccess) return e;
                }
            } else if (!cfg.head_screen && weights.lm_head_bf16_tp && M > 16) {
                e = head_top1_bf16(
                    final_normed, weights.lm_head_bf16_tp, tp_vocab_shard(cfg.tp_size),
                    logits_scratch, d_local_top1, M, vocab_offset,
                    valid_rows_shard, stream);
                if (e != cudaSuccess) return e;
            } else {
                // Reuse the exact small head and its scratch in stream order.
                // Wave 72-r12 (Block B1): W60 supports up to 64 rows in one call.
                const int head_chunk = cfg.head_screen ? 64 : 16;
                for (int offset = 0; offset < M; offset += head_chunk) {
                    const int rows = std::min(head_chunk, M - offset);
                    if (cfg.head_screen) {
                        if ((w57_head_gmax() || w60_head_pca_glb()) && v2_enabled && v2.ring) {
                            e = head_screen.screen_tighten(final_normed + offset * HIDDEN_DIM,
                                                           d_local_top1 + offset, rows, stream);
                            if (e == cudaSuccess)
                                e = v2_allmax_top1(d_local_top1 + offset, d_global_top1 + offset, rows, stream);
                            if (e == cudaSuccess)
                                e = head_screen.collect_refine(final_normed + offset * HIDDEN_DIM,
                                                               d_global_top1 + offset, d_local_top1 + offset, rows, stream);
                        } else {
                            e = head_screen.top1(final_normed + offset * HIDDEN_DIM, d_local_top1 + offset, rows, stream);
                        }
                    } else if (weights.lm_head_bf16_tp) {
                        e = head_top1_bf16(
                            final_normed + offset * HIDDEN_DIM, weights.lm_head_bf16_tp, tp_vocab_shard(cfg.tp_size),
                            logits_scratch, d_local_top1 + offset, rows, vocab_offset,
                            valid_rows_shard, stream);
                    } else {
                        e = fp8_ws.head_top1(
                            final_normed + offset * HIDDEN_DIM, weights.lm_head_tp, logits_scratch,
                            d_local_top1 + offset, rows, vocab_offset, valid_rows_shard, stream);
                    }
                    if (e != cudaSuccess) return e;
                }
            }
            bp_mark(); // after head_top1

            if (v2_enabled && v2.ring) {
                e = v2_allmax_top1(d_local_top1, d_global_top1, M, stream);
            } else {
                e = comm.allmax_top1(d_local_top1, d_global_top1, M, stream);
            }
            if (e != cudaSuccess) return e;
            if (solo_seed_kicked) {
                e = cudaStreamWaitEvent(stream, solo_seed_ov_.ev_done, 0);
                if (e != cudaSuccess) return e;
            }
            bp_mark(); // after head_allmax

            return cudaSuccess;
        };

        wide_verify_dispatch = M > 16;
        cudaError_t body_err = body();
        wide_verify_dispatch = false;
        v2_route_mma_suffix = false;
        if (bp) w45p.body_active = false;
        if (eager_prof) {
            if (body_err != cudaSuccess) return body_err;
            if (bp) {
                cudaError_t se = cudaStreamSynchronize(stream);
                if (se != cudaSuccess) return se;
                const int L = w45p.n_layers;
                auto dt = [&](int a, int b) -> double {
                    float ms = 0.f;
                    if (a < w45p.n_layer && b < w45p.n_layer &&
                        cudaEventElapsedTime(&ms, w45p.ev_layer[a], w45p.ev_layer[b]) == cudaSuccess)
                        return double(ms);
                    return 0.0;
                };
                double tot = dt(0, w45p.n_layer - 1);
                double prep = dt(0, 1), eng = 0, attn = 0, ared = 0, mhc1 = 0, moe = 0, fred = 0, mhc2 = 0;
                for (int l = 0; l < L; ++l) {
                    const int b = 1 + l * 7;
                    eng  += dt(b + 0, b + 1);
                    attn += dt(b + 1, b + 2);
                    ared += dt(b + 2, b + 3);
                    mhc1 += dt(b + 3, b + 4);
                    moe  += dt(b + 4, b + 5);
                    fred += dt(b + 5, b + 6);
                    mhc2 += dt(b + 6, b + 7);
                }
                const int tail = 1 + L * 7;
                double ht = dt(tail, tail + 1), hm = dt(tail + 1, tail + 2);
                double mq = 0, mr = 0, mp = 0, mgu = 0, msw = 0, mdn = 0, msh = 0;
                for (int g = 0; g + 8 <= w45p.n_moe; g += 8) {
                    auto md = [&](int a, int b) -> double {
                        float ms = 0.f;
                        return cudaEventElapsedTime(&ms, w45p.ev_moe[g + a], w45p.ev_moe[g + b]) == cudaSuccess ? double(ms) : 0.0;
                    };
                    mq += md(0, 1); mr += md(1, 3); mp += md(3, 4);
                    mgu += md(4, 5); msw += md(5, 6); mdn += md(6, 7);
                }
                for (int i = 0; i + 2 <= w45p.n_shared; i += 2) {
                    float ms = 0.f;
                    if (cudaEventElapsedTime(&ms, w45p.ev_shared[i], w45p.ev_shared[i + 1]) == cudaSuccess) msh += ms;
                }
                if (M < 1 || M > MAX_VERIFY_ROWS) return cudaErrorInvalidValue;
                int& bp_cnt = w45p.b1_count[M];
                double* s = w45p.b1_sum[M];
                double cur[18] = {tot, prep, eng, attn, ared, mhc1, moe, fred, mhc2, ht, hm, mq, mr, mp, mgu, msw, mdn, msh};
                for (int k = 0; k < 18; ++k) s[k] += cur[k];
                if (++bp_cnt == 8) {
                    bp_cnt = 0;
                    const double inv = 1.0 / 8.0;
                    fprintf(stderr,
                        "[B1_LAYER_PROF M=%d n=8 by_m=1] tot=%.2f prep=%.2f eng=%.2f attn=%.2f attnred=%.2f mhc1=%.2f moe=%.2f ffnred=%.2f mhc2=%.2f head=%.2f (ht=%.2f hm=%.2f)\n"
                        "[B1_MOE_PROF   M=%d n=8 by_m=1] q=%.2f route=%.2f plan=%.2f gu=%.2f shwait=%.2f dn=%.2f sh_gpu=%.2f\n",
                        M, s[0]*inv, s[1]*inv, s[2]*inv, s[3]*inv, s[4]*inv, s[5]*inv, s[6]*inv, s[7]*inv, s[8]*inv,
                        (s[9]+s[10])*inv, s[9]*inv, s[10]*inv,
                        M, s[11]*inv, s[12]*inv, s[13]*inv, s[14]*inv, s[15]*inv, s[16]*inv, s[17]*inv);
                    for (int k = 0; k < 18; ++k) s[k] = 0.0;
                }
            }
            return cudaSuccess;
        }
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
        const long mem_before = mem_available_mib();
        cudaError_t inst_err = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        if (inst_err != cudaSuccess) return inst_err;
        cudaGraphExec_t* cell = part==1 ? &prefix_graph[active_bank][M]
                              : part==2 ? &suffix_graph[active_bank][int(temperature>0)][M]
                              : part==3 ? &no_head_graph[active_bank][M]
                              : part==4 ? &graph_exec_long[active_bank][M]
                              : temperature>0 ? &noisy_graph[active_bank][M] : &graph_exec[active_bank][M];
        *cell = exec;
        touch_graph(cell);
        log_graph_memory("verify", 1, M, solo_graph_use_.size(), mem_before, now_ms() - build_start);
        return cudaSuccess;
    }

    // Wave 24: restore committed recurrent state after a prefill-backed wide
    // verification. Full acceptance keeps the prefill-written state intact.
    // A partial acceptance restores the pre-verify ring/tail snapshot, writes
    // the accepted per-layer KV rows back into the rings, restores the ratio-2
    // compressor tails, and reseeds the DSpark MTP rings from the accepted tap
    // rows. Compressed KV/index banks are append-only below the committed
    // boundary; the next step's provisional buffers replace speculative rows.
    bool v2_wide_commit_state(int start_pos, int M, int accepted) {
        if (!v2_enabled || !v2.ring || !v2ring_snap || !v2save_kv ||
            !v2save_cval || !v2save_cgate) return false;
        cudaStream_t s = stream;
        if (accepted < M) {
            auto pb = nsa_state.prefix_buffers();
            if (!pb.windows || !pb.kv_tail || !pb.score_tail) return false;
            if (!cuda_ok(cudaMemcpyAsync(pb.windows, v2ring_snap, WIDE_RING_BYTES,
                                         cudaMemcpyDeviceToDevice, s),
                         "wide ring restore")) return false;
            k_wide_restore_rings<<<NUM_LAYERS, 256, 0, s>>>(
                pb.windows, v2save_kv, start_pos, accepted, WIDE_VERIFY_ROWS, NUM_LAYERS);
            if (!cuda_ok(cudaGetLastError(), "wide ring restore rows")) return false;
            const dim3 grid(3, (HEAD_DIM + 127) / 128);
            k_wide_restore_tails<<<grid, 128, 0, s>>>(
                pb.kv_tail, pb.score_tail, v2save_cval, v2save_cgate,
                start_pos + accepted, accepted, WIDE_VERIFY_ROWS);
            if (!cuda_ok(cudaGetLastError(), "wide tail restore")) return false;
            if (dspark_active) {
                const int kept = std::min(accepted, WINDOW_SIZE);
                if (kept > 0) {
                    const int src_row = accepted - kept;
                    cudaError_t se = dspark.seed_rings(
                        d_tail_taps + (size_t)src_row * 15360, weights, nsa_state, fp8_ws,
                        start_pos + src_row, kept, s);
                    if (!cuda_ok(se, "dspark.seed_rings(wide restore)")) return false;
                }
            }
        }
        return true;
    }

    // Wave 50 Lever 3.4 & Lever 4: Unified B=1 cost model and exact breakeven gates
    // (100% deterministic across all TP ranks; zero rank-local timing inputs).
    struct UnifiedCostModel {
        float step_ms[MAX_VERIFY_ROWS + 1]{}; // fitted M=1..16
        float draft_ms = 2.80f;               // fitted fresh draft_block5 cost
        float fork_frac = 0.35f;              // same-position sibling cost fraction
        float fork_cont_frac = 0.65f;         // depth>=1 fork continuation fraction
    };
    static bool should_take_copy_fastpath(int k_sam, int match_len, bool is_wide_jump,
                                          double copy_hit_ema, double last_dspark_rate_incl_draft,
                                          const UnifiedCostModel& cm) {
        if (k_sam <= 0) return false;
        if (is_wide_jump && k_sam >= 32 && match_len >= 10) return true;
        static const int w72_copy_min_ml = []() {
            const char* v = std::getenv("DSV41_W72_COPY_MIN_ML");
            return (v && *v) ? std::max(2, std::min(32, std::atoi(v))) : 12;
        }();
        if (match_len < w72_copy_min_ml) return false;
        // copy_hit_ema tracks accepted_copy / copy_drafts_step (expected span
        // acceptance fraction), NOT per-position geometric survival.
        const double frac = std::clamp(copy_hit_ema, 0.25, 0.98);
        const double E = 1.0 + frac * double(k_sam);
        const int M = std::min(k_sam + 1, MAX_VERIFY_ROWS);
        // Diagnostic policy for uncapped runs. Preserve the explicit wide
        // jump above, but decline unpriced copies until measured costs exist.
        if (!(cm.step_ms[M] > 0.0f)) return false;
        const double copy_rate = E / std::max(1.0, (double)cm.step_ms[M]);
        return copy_rate > last_dspark_rate_incl_draft;
    }
    static bool should_take_carryover(int carry_n, const float* carry_cf, bool carry_cf_surv,
                                      double last_dspark_rate_incl_draft,
                                      const UnifiedCostModel& cm, int& out_k) {
        out_k = 0;
        if (carry_n <= 0 || !carry_cf_surv) return false;
        double best_rate = 0.0, E = 1.0;
        for (int n = 1; n <= carry_n && n < MAX_VERIFY_ROWS; ++n) {
            E += std::clamp((double)carry_cf[n - 1], 0.0, 1.0);
            const double r = E / std::max(1.0, (double)cm.step_ms[n + 1]);
            if (r > best_rate) { best_rate = r; out_k = n; }
        }
        return best_rate >= last_dspark_rate_incl_draft;
    }

    // ------------------------------------------------------------------------
    // Lockstep decode loop. Only HTTP requests poll between complete rounds.
    // ------------------------------------------------------------------------
    bool decode_loop(const GenerationParams& params,
                     int32_t anchor,
                     int32_t anchor_pos,
                     std::vector<int32_t>* out_ids,
                     GenerationMetrics* metrics,
                     void (*on_token)(int32_t, void*),
                     void* user_ctx, bool interruptible,
                     void (*on_tokens_batch)(const int32_t*, int, void*) = nullptr) {
        live_length = 0; // verification can mutate all rings, even on rejected extensions
        batch_resume_valid_ = false;
        const int active_bank = (batch_mode_ && batch_bound_bank_ >= 0) ? batch_bound_bank_ : 0;
        if (batch_mode_) {
            nsa_state.select_slot(active_bank);
            engram.select_slot(active_bank);
        }
        const bool use_dspark16_engine = dspark16_active_ && params.use_dspark &&
                                         temperature == 0.0f;
        double t_decode_start = now_ms();
        if (params.max_tokens <= 0) return true;
        int output_count = params.anchor_already_emitted ? 1 : 0;
        bool skip_preemitted = params.anchor_already_emitted;
        int32_t pos = anchor_pos + 1; // position of the current anchor token
        static const int w73_b1_max_draft_cap = []() {
            const char* v = std::getenv("DSV41_W73_B1_MAX_DRAFT");
            if (v && *v) return std::clamp(std::atoi(v), 15, 31);
            const char* dp = std::getenv("DSV41_B1_DP_TREE");
            const char* c2 = std::getenv("DSV41_W73_DRAFT_CHAIN2");
            return (dp && *dp && std::atoi(dp) != 0 && c2 && *c2 && std::atoi(c2) != 0) ? 23 : 15;
        }();
        const int max_draft = std::max(0, std::min({params.max_draft, w73_b1_max_draft_cap, MAX_VERIFY_ROWS - 1}));
        const int min_draft = std::max(0, std::min(params.min_draft, max_draft));
        const int B = dspark_active ? dspark.block_size() : DSPARK_BLOCK_SIZE;

        // Wave 61-B: opt-in thinking token budget & loop guard (zero overhead when off).
        const auto& think_env_cfg = dsv41_think_guard_env_cfg();
        int think_eff_cap = think_env_cfg.max_think_toks;
        if (params.max_think_tokens > 0) {
            think_eff_cap = (think_eff_cap > 0)
                ? std::min(think_eff_cap, params.max_think_tokens)
                : params.max_think_tokens;
        }
        const bool think_guard_active = (think_eff_cap > 0) || think_env_cfg.loop_break;
        const bool use_bank_think_st = batch_mode_ && batch_bound_bank_ >= 0 &&
                                       batch_bound_bank_ < batch::kMaxBatch;
        ThinkGuardState local_think_st{};
        if (think_guard_active && !use_bank_think_st) {
            local_think_st.reset(params.starts_in_think);
        }
        ThinkGuardState& think_st = use_bank_think_st
            ? batch_ctx_[size_t(active_bank)].think_st
            : local_think_st;
        const int think_gen_start = use_bank_think_st
            ? std::max(0, std::min(batch_ctx_[size_t(active_bank)].prompt_len, int(host_seq.size())))
            : int(host_seq.size());

        dual_sam.sync_history(host_seq.data(), (int)host_seq.size());

        std::vector<int32_t> sam_hist(host_seq.begin(), host_seq.end());
        sam_hist.reserve(host_seq.size() + (size_t)params.max_tokens + 64);
        // W11-A: adaptive copy-draft state machine, online fork calibration,
        // and multi-step DSpark carryover reuse.
        static const bool copy_sam_on = []() {
            const char* v = std::getenv("DSV41_COPY_SAM");
            return !v || std::atoi(v) != 0;
        }();
        static const double fork_min_p_floor = []() {
            const char* v = std::getenv("DSV41_FORK_MINP");
            return v ? std::atof(v) : 0.06;
        }();
        static const bool carry_on = []() {
            const char* v = std::getenv("DSV41_DRAFT_CARRY");
            return !v || std::atoi(v) != 0;
        }();
        static const bool copy_prefill_verify_on = copy_prefill_verify_enabled();
        // M=128 Dual-SAM and prefill verification use different reduction
        // paths from M=1. Limit the extension, never the committed prefix.
        // Set zero to opt back into the original wide-copy dispatch.
        static const int verify_limit = [] {
            const char* e = std::getenv("DSV41_W49_B1_MAX_ROWS");
            const int cap = e && *e ? std::atoi(e) : 16;
            return cap <= 0 ? WIDE_VERIFY_ROWS : std::clamp(cap, 16, WIDE_VERIFY_ROWS);
        }();
        const bool prefill_wide_ok = verify_limit > MAX_VERIFY_ROWS &&
            copy_prefill_verify_on && copy_sam_on &&
            params.use_dual_sam && params.adaptive_draft && temperature == 0.0f &&
            v2_enabled && v2.ring && cfg.num_layers == NUM_LAYERS && cfg.tp_size == 4 &&
            v2.rank_map.balanced && max_rows >= WIDE_VERIFY_ROWS &&
            weights.lm_head_bf16_tp && wide_normed && wide_logits &&
            d_wide_top1_local && d_wide_top1_global && v2save_kv && v2save_cval &&
            v2save_cgate && v2ring_snap && d_tail_taps;
        const char* copy_rows_env = std::getenv("DSV41_COPY_ROWS");
        const bool copy_rows_explicit = copy_rows_env && *copy_rows_env;
        w11_copy::CopyKnobsW11 copy_knobs = w11_copy::CopyKnobsW11::from_env();
        if (prefill_wide_ok) {
            copy_knobs.prefill_mode = 1;
            const int rows_cap = copy_rows_explicit
                ? std::min(copy_knobs.rows, WIDE_K_MAX)
                : std::max(copy_knobs.rows, std::min(WIDE_K_MAX, copy_knobs.wide_max));
            copy_knobs.rows = std::max(15, std::min(rows_cap, WIDE_K_MAX));
        } else {
            copy_knobs.rows = std::max(15, std::min(copy_knobs.rows, MAX_VERIFY_ROWS - 1));
        }
        w11_copy::CopySamW11 copy_sam(copy_knobs);
        copy_sam.reset();
        copy_sam.sync_history(host_seq.data(), (int)host_seq.size());
        if (dspark_active) {
            if (!cuda_ok(dspark.inject_pruned_oov(host_seq.data(), (int)host_seq.size(),
                                                  weights, comm, stream, true),
                         "dspark.inject_pruned_oov(prefill)")) return false;
        }
        // Wave 14-B: live CF-MLP survival calibration + ratio spec gate.
        // Wave 50: load once per process (no disk fopen/fread on every pause/resume!).
        static const decode_w12::CfMlpW12 cf_mlp_cached = []() {
            decode_w12::CfMlpW12 m;
            m.load_env();
            return m;
        }();
        static const decode_w12::CfMlpW12 cf_mlp_empty{};
        const bool b1 = cfg.tp_size == 4 && (B >= 7 && B <= DSPARK_MAX_DRAFT) && params.adaptive_draft;
        auto b1_opt = [b1](const char* key, int fallback = 0) {
            const char* v = b1 ? std::getenv(key) : nullptr;
            return (v && *v) ? std::atoi(v) : fallback;
        };
        const bool b1_trace = b1_opt("DSV41_B1_TRACE") && cfg.tp_rank == 0;
        const int b1_cal_raw = b1_opt("DSV41_B1_CAL");
        const bool fixed_spec_ms =
            (std::getenv("DSV41_SPEC_ROW_MS") != nullptr && std::getenv("DSV41_SPEC_ROW_MS")[0] != '\0') ||
            (std::getenv("DSGB10_SPEC_ROW_MS") != nullptr && std::getenv("DSGB10_SPEC_ROW_MS")[0] != '\0');
        const bool b1_cal = (b1_cal_raw == 2) ||
            (b1_cal_raw != 0 && !(w70_b1_cal_guard_enabled() && fixed_spec_ms && temperature == 0.0f));
        const bool b1_stride = b1_opt("DSV41_B1_GAP_STRIDE");
        const int b1_slot_rows = std::clamp(b1_opt("DSV41_B1_SLOT_ROWS", 3), 0, 15);
        static const bool b1_unified_env = []() {
            const char* v = std::getenv("DSV41_B1_UNIFIED");
            return v && std::atoi(v) != 0;
        }();
        const bool b1_unified = b1 && b1_unified_env;
        static const float b1_draft_ms_cfg = []() {
            const char* v = std::getenv("DSV41_B1_DRAFT_MS");
            float d = (v && *v) ? float(std::atof(v)) : 2.8f;
            return (d >= 0.0f && d < 50.0f) ? d : 2.8f;
        }();
        static const bool b1_server_trace_env = []() {
            const char* v = std::getenv("DSV41_B1_SERVER_TRACE");
            return v && std::atoi(v) != 0;
        }();
        const bool b1_server_trace = b1_server_trace_env && cfg.tp_rank == 0;
        // Gate off after pack selection for warm CF=0 A/B (same legacy fallback).
        const decode_w12::CfMlpW12& cf_mlp = b1_opt("DSV41_B1_CF_GATE", 1) ? cf_mlp_cached : cf_mlp_empty;
        if (b1_trace) fprintf(stderr, "[B1_BEGIN] pos=%d depth=%d cf=%08x\n",
                              pos, params.fork_depth, cf_mlp.hash);
        // Emit IDs once per traced request, outside graph capture/timing.
        std::string b1_ids;
        if (b1_trace && skip_preemitted) b1_ids = " " + std::to_string(anchor);
        float cf_step_ms[DSPARK_MAX_BLOCK];
        {
            static const float dflt[DSPARK_MAX_BLOCK] = {
                22.5f, 25.2f, 27.8f, 30.4f, 32.9f, 35.4f, 37.8f, 40.1f,
                42.4f, 44.7f, 47.0f, 49.3f, 51.6f, 53.9f, 56.2f, 58.5f};
            const char* e = std::getenv("DSV41_SPEC_ROW_MS");
            if (!e || !*e) e = std::getenv("DSGB10_SPEC_ROW_MS");
            bool parsed = false;
            if (e && *e) {
                parsed = decode_w12::CfMlpW12::parse_step_ms(e, cf_step_ms, DSPARK_MAX_BLOCK);
                if (!parsed) {
                    parsed = decode_w12::CfMlpW12::parse_step_ms(e, cf_step_ms, 8);
                    if (parsed) {
                        for (int i = 8; i < DSPARK_MAX_BLOCK; ++i)
                            cf_step_ms[i] = cf_step_ms[7] + float(i - 7) * 2.3f;
                    }
                }
            }
            if (!parsed) std::memcpy(cf_step_ms, dflt, sizeof(dflt));
        }
        if (cf_mlp.loaded) {
            fprintf(stderr, "[dsv41] rank=%d CF-MLP loaded (%s, hash=%08x) ratio-gate step_ms=[%.1f..%.1f]\n",
                    cfg.tp_rank, std::getenv("DSV41_CF_MLP") ? std::getenv("DSV41_CF_MLP")
                    : (std::getenv("DSGB10_CF_MLP") ? std::getenv("DSGB10_CF_MLP") : "?"),
                    cf_mlp.hash, cf_step_ms[0], cf_step_ms[DSPARK_MAX_BLOCK - 1]);
        }
        UnifiedCostModel unified_cm{};
        unified_cm.step_ms[0] = cf_step_ms[0];
        for (int m = 1; m <= MAX_VERIFY_ROWS && m <= DSPARK_MAX_BLOCK; ++m)
            unified_cm.step_ms[m] = cf_step_ms[m - 1];
        unified_cm.draft_ms = b1_draft_ms_cfg;
        double last_dspark_rate_incl_draft = 0.0;
        double w70_ema_accept = 3.0;
        double copy_hit_ema = 0.85;
        double fork_gain_scale = 1.0;
        static const bool fork_active_ema = []() {
            const char* v = std::getenv("DSV41_FORK_ACTIVE_EMA");
            return v && *v && std::atoi(v) != 0;
        }();
        double fork_pred_ema = 0.0;
        double fork_acc_ema = fork_active_ema ? 0.0 : 0.5;
        double fork_pred_step = 0.0;
        double last_plan_rate = 0.0, step_plan_rate = 0.0;
        int fork_acc_step = 0;
        // Wave 55: online per-request censored logistic bias calibration for CF-MLP.
        // Adapts per-step survival probabilities identically across all TP ranks
        // when drafter precision/overlay shifts acceptance (e.g. FP8 3L MTP on code).
        const bool w55_cf_cal = b1_opt("DSV41_W55_CF_CAL", 0);
        static const float w55_cf_cal_lr = []() {
            const char* v = std::getenv("DSV41_W55_CF_CAL_LR");
            float x = (v && *v) ? float(std::atof(v)) : 0.20f;
            return (x >= 0.0f && x <= 1.0f) ? x : 0.20f;
        }();
        static const float w55_cf_cal_init = []() {
            const char* v = std::getenv("DSV41_W55_CF_CAL_INIT");
            float x = (v && *v) ? float(std::atof(v)) : 0.0f;
            return std::clamp(x, -1.5f, 2.0f);
        }();
        float cf_logit_bias = w55_cf_cal_init;
        constexpr int W4_MAX_CHAIN = 2 * DSPARK_MAX_BLOCK;
        float step_cf_pstep[W4_MAX_CHAIN]{};
        float step_cf_lg[W4_MAX_CHAIN]{};
        int step_cf_nd = 0;
        static const bool cf_fit_trace_env = []() {
            const char* v = std::getenv("DSV41_CF_FIT_TRACE");
            return v && *v && std::atoi(v) != 0;
        }();
        const bool cf_fit_trace = cf_fit_trace_env && cfg.tp_rank == 0;
        constexpr int W4_FORK_DEPTH = 3;
        bool copy_used_step = false;
        int copy_drafts_step = 0;
        int step_slots_n = 0, step_primary = 0;
        bool step_used_dspark = false;
        bool step_cf_surv = false;
        int32_t step_dsp[W4_MAX_CHAIN]{};
        float step_cf[W4_MAX_CHAIN]{};
        int32_t step_top2[W4_MAX_CHAIN]{};
        float step_gap[W4_MAX_CHAIN]{};
        int32_t step_n1[W4_MAX_CHAIN]{}, step_n2[W4_MAX_CHAIN]{}, step_n3[W4_MAX_CHAIN]{};
        float step_fgaps[W4_FORK_DEPTH][DSPARK_MAX_BLOCK]{};
        bool carry_valid = false;
        bool carry_cf_surv = false;
        int carry_n = 0;
        int32_t carry_dsp[W4_MAX_CHAIN]{};
        float carry_cf[W4_MAX_CHAIN]{};
        int32_t carry_top2[W4_MAX_CHAIN]{};
        float carry_gap[W4_MAX_CHAIN]{};
        int32_t carry_n1[W4_MAX_CHAIN]{}, carry_n2[W4_MAX_CHAIN]{}, carry_n3[W4_MAX_CHAIN]{};
        float carry_fgaps[W4_FORK_DEPTH][DSPARK_MAX_BLOCK]{};
        // Wave 26: keep all 4096-row verification scratch off the stack.
        std::vector<int32_t> wide_toks_buf(WIDE_VERIFY_ROWS);
        std::vector<int32_t> sam_buf_buf(WIDE_VERIFY_ROWS);
        std::vector<int32_t> wide_probe_buf(WIDE_VERIFY_ROWS);
        std::vector<int32_t> accepted_row_ids_buf(WIDE_VERIFY_ROWS);
        std::vector<int32_t> accepted_toks_buf(WIDE_VERIFY_ROWS);
        std::vector<int32_t> tree_sam_hist(host_seq.begin(), host_seq.end());
        tree_sam_hist.reserve(host_seq.size() + (size_t)params.max_tokens + 64);
        std::vector<int32_t> emit_buf;
        emit_buf.reserve(WIDE_VERIFY_ROWS);
        int b1_gap_r = 0;
        double b1_gap_verify = 0.0, b1_gap_commit = 0.0, b1_gap_seed = 0.0;
        double b1_gap_emit = 0.0, b1_gap_op4 = 0.0, b1_gap_sam = 0.0;
        double b1_gap_draft = 0.0, b1_gap_wall = 0.0;
        int ctrl_round = 0;
        static const int interrupt_stride = [] {
            const char* e = std::getenv("DSV41_INTERRUPT_STRIDE");
            // Wave 50: 16 rounds keeps C4/C8 admission responsive while cutting
            // management-LAN op=4 broadcasts 4x. Set 0 to disable in solo decode.
            int v = (e && e[0]) ? std::atoi(e) : 16;
            return v >= 0 ? v : 16;
        }();
        // Wave 73-r46: When RDMA bcast_host (~15 us) is active in batch mode,
        // polling every B=1 round (stride=1) prevents Staggered C=4 Stream 1
        // from stalling behind 4 B=1 rounds (~145 ms) after Stream 0 finishes
        // prefill <1.000s (respects explicit DSV41_INTERRUPT_STRIDE=0).
        static const bool w73_fast_b1_interrupt = [] {
            const char* e = std::getenv("DSV41_W73_FAST_B1_INTERRUPT");
            return e && e[0] == '1' && !e[1];
        }();
        const int eff_interrupt_stride =
            (w73_fast_b1_interrupt && batch_mode_ && interrupt_stride > 1 &&
             w65_bcast_host() && v2_enabled && v2.ring && v2.ring->bcast_host_ready())
            ? 1 : interrupt_stride;
        while (true) {
            if (metrics) metrics->decode_rounds++;
            if (!params.ignore_eos && anchor == params.eos_token_id) break;
            if (output_count >= params.max_tokens) break;

            const double b1_wall_t0 = b1_server_trace ? now_ms() : 0.0;
            double b1_r_sam = 0.0, b1_r_draft = 0.0, b1_r_verify = 0.0;
            double b1_r_commit = 0.0, b1_r_seed = 0.0, b1_r_emit = 0.0, b1_r_op4 = 0.0;
            const double b1_start = b1_trace ? now_ms() : 0.;
            const int b1_out = output_count;
            int b1_rows = 0, b1_slot_added = 0, b1_dual = 0;
            bool b1_second = false, b1_capture = false;
            step_slots_n = 0;
            step_primary = 0;
            step_used_dspark = false;
            fork_pred_step = 0.0;
            fork_acc_step = 0;
            step_plan_rate = 0.0;
            copy_used_step = false;
            copy_drafts_step = 0;
            step_cf_surv = false;
            step_cf_nd = 0;

            DeviceStepState hs;
            std::memset(&hs, 0, sizeof(hs));
            hs.seed=seed; hs.temperature=temperature;
            hs.start_pos = pos;
            hs.tokens[0] = anchor;
            hs.positions[0] = pos;
            hs.parent[0] = -1;
            hs.anc_mask[0] = 1u;
            hs.anc_mask_hi[0] = 0u;
            int M = 1;
            auto add_tree_child = [&](int parent_r, int32_t tok) -> int {
                if (M >= MAX_VERIFY_ROWS || parent_r < 0 || parent_r >= M) return -1;
                // The fixed-width policy may propose past the last rotary row.
                if (hs.positions[parent_r] >= cfg.max_seq_len - 1) return -1;
                // Avoid duplicate sibling tokens under the same parent
                for (int c = parent_r + 1; c < M; ++c) {
                    if (hs.parent[c] == parent_r && hs.tokens[c] == tok) return c;
                }
                int r = M++;
                hs.tokens[r] = tok;
                hs.positions[r] = hs.positions[parent_r] + 1;
                hs.parent[r] = parent_r;
                hs.anc_mask[r] = hs.anc_mask[parent_r] | (r < 64 ? (1ull << r) : 0ull);
                hs.anc_mask_hi[r] = hs.anc_mask_hi[parent_r] | (r >= 64 ? (1ull << (r - 64)) : 0ull);
                return r;
            };

            // The final anchor still goes through the existing verifier. No suffix
            // or draft row needs to extend beyond the remaining output budget.
            const bool adaptive = params.adaptive_draft;
            int think_draft_cap = MAX_VERIFY_ROWS - 1;
            const bool clamp_think_draft = (think_eff_cap > 0 && think_st.in_think &&
                                            anchor != THINK_CLOSE_TOKEN_ID);
            if (clamp_think_draft) {
                const int rem_cur = std::max(0, think_eff_cap - think_st.toks_cur);
                const int rem_tot = std::max(0, think_eff_cap - think_st.toks_total);
                think_draft_cap = std::max(0, std::min(rem_cur, rem_tot) - 1);
            }
            const int limit_base = adaptive
                ? std::max(0, std::min({max_draft, params.max_tokens - output_count - 1,
                                        cfg.max_seq_len - pos - 1}))
                : max_draft;
            const int limit = clamp_think_draft ? std::min(limit_base, think_draft_cap) : limit_base;
            // Both direct and neural-prefix copies must fit the output,
            // context, workspace and the 64-bit ancestry mask.
            const int wide_cap_base = adaptive && max_rows >= MAX_VERIFY_ROWS * 16
                ? std::min({params.max_draft, verify_limit - 1, MAX_VERIFY_ROWS - 1,
                            params.max_tokens - output_count - 1, cfg.max_seq_len - pos - 1})
                : 0;
            const int wide_cap = clamp_think_draft ? std::min(wide_cap_base, think_draft_cap) : wide_cap_base;
            const int room_out = params.max_tokens - output_count - 1;
            const int room_seq = cfg.max_seq_len - pos - 1;
            // Wave 44: hybrid MTP + lexical Slot-SAM lossless verify tree.
            const bool w44_tree_step = tree_spec_enabled() && temperature == 0.0f &&
                params.use_dspark && dspark_active && !use_dspark16_engine &&
                anchor_pos >= 1 && limit > 0 && room_out > 0;
            const int prefill_cap_base = (prefill_wide_ok && room_out > 0 && room_seq > 0)
                ? std::min({copy_knobs.wide_max, verify_limit - 1, WIDE_K_MAX, room_out, room_seq, max_rows - 1})
                : 0;
            const int prefill_cap = clamp_think_draft ? std::min(prefill_cap_base, think_draft_cap) : prefill_cap_base;
            bool sam_used = false;
            bool wide_step = false;
            int wide_M = 0;
            int32_t* wide_toks = wide_toks_buf.data();
            int cut=0;
            // A row can be credited even if a lexical proposal already paid for it.
            // The mask selects initialized entries, including legitimate zeroes.
            uint64_t fork_mask = 0;
            double fork_pred_by_row[64];
            int fork_first_added = MAX_VERIFY_ROWS;
            int fork_new_wins = 0, fork_pruned = 0;

            // 1. Adaptive copy/SAM draft (CPU, deterministic across all ranks)
            const double b1_draft_t0 = b1_server_trace ? now_ms() : 0.0;
            if (params.use_dual_sam && limit > 0 && !w44_tree_step) {
                const double b1_sam_t0 = b1_server_trace ? now_ms() : 0.0;
                sam_hist.resize(host_seq.size());
                sam_hist.push_back(anchor);
                if (b1_server_trace) b1_r_sam += now_ms() - b1_sam_t0;
                int32_t* sam_buf = sam_buf_buf.data();
                int match = 0;
                int k_sam = 0;
                if (copy_sam_on) {
                    // W11-A: adaptive width/backoff/hysteresis copy state
                    // machine over prompt+committed history.
                    const double b1_sync_t0 = b1_server_trace ? now_ms() : 0.0;
                    copy_sam.sync_history(host_seq.data(), (int)host_seq.size());
                    if (b1_server_trace) b1_r_sam += now_ms() - b1_sync_t0;
                    const int cap = adaptive ? std::max(1, limit) : max_draft;
                    k_sam = copy_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                             sam_buf, cap, &match);
                    if (k_sam > 0 && adaptive) k_sam = std::min(k_sam, std::max(0, limit));
                    const int target_wide_cap = std::max(wide_cap, prefill_cap);
                    if (k_sam > 0 && target_wide_cap > k_sam && copy_sam.has_pending()) {
                        int32_t* buf = wide_probe_buf.data();
                        int ml = 0;
                        const int n = copy_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                                       buf, target_wide_cap, &ml);
                        if (n > k_sam && n <= WIDE_K_MAX) {
                            std::copy_n(buf, n, sam_buf);
                            k_sam = n;
                            match = ml;
                        }
                    }
                } else {
                    k_sam = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                             sam_buf, max_draft, &match);
                    if (adaptive) k_sam = draft_width::direct(k_sam, match, limit);
                    if (k_sam == 15 && wide_cap > 15) {
                        int32_t buf[MAX_VERIFY_ROWS];
                        int ml = 0;
                        int n = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(), buf, wide_cap, &ml);
                        if (ml >= 14 && n == wide_cap) {
                            std::copy_n(buf, n, sam_buf);
                            k_sam = n;
                        }
                    }
                }
                if (b1_unified && copy_sam_on && k_sam > 0 && last_dspark_rate_incl_draft > 0.0) {
                    const bool is_wide_jump = prefill_wide_ok && k_sam >= 32;
                    if (!should_take_copy_fastpath(k_sam, match, is_wide_jump, copy_hit_ema,
                                                   last_dspark_rate_incl_draft, unified_cm)) {
                        k_sam = 0;
                    }
                }
                if (k_sam > 0) {
                    if (prefill_wide_ok && k_sam >= MAX_VERIFY_ROWS) {
                        wide_step = true;
                        wide_M = k_sam + 1;
                        wide_toks[0] = anchor;
                        for (int i = 0; i < k_sam; ++i) wide_toks[i + 1] = sam_buf[i];
                    } else {
                        const int k = std::min(k_sam, MAX_VERIFY_ROWS - 1);
                        int cur_p = 0;
                        for (int i = 0; i < k; ++i) {
                            cur_p = add_tree_child(cur_p, sam_buf[i]);
                            if (cur_p < 0) break;
                        }
                        k_sam = k;
                    }
                    sam_used = true;
                    if (copy_sam_on) {
                        copy_used_step = true;
                        copy_drafts_step = k_sam;
                    }
                    if (metrics) metrics->sam_hits++;
                }
            }

            // 2. Single-pass DSpark-7 MTP block draft + Top-2 Markov Speculative Tree + Dual-SAM extension
            // Raw single-token prompts have anchor_pos zero. Verify the first token alone.
            const bool dspark16_bank_ready = use_dspark16_engine && dspark16_.initialized() &&
                active_bank >= 0 && active_bank < batch::kMaxBatch &&
                dspark16_.bank_anchor_pos(active_bank) == anchor_pos && anchor_pos >= 0;
            if (!sam_used && params.use_dspark && dspark16_bank_ready && limit > 0 && room_out > 0) {
                const int dom16 = bank_router_[size_t(active_bank)].current_domain();
                if (dom16 != bank_domain_[size_t(active_bank)]) {
                    if (!cuda_ok(dspark16_.rebuild_context_kv(active_bank, dom16, stream),
                                 "dspark16.rebuild_context_kv")) return false;
                    bank_domain_[size_t(active_bank)] = dom16;
                }
                DSpark16DraftOutputs dout16{};
                dout16.tok = d_dspark16_out_tok_ + (size_t)active_bank * 15;
                dout16.top2 = d_dspark16_out_top2_ + (size_t)active_bank * 15;
                dout16.conf = d_dspark16_out_conf_ + (size_t)active_bank * 15;
                const double td16 = now_ms();
                cudaError_t d16e = dspark16_.draft_block16(active_bank, dom16, dout16, stream);
                if (!cuda_ok(d16e, "dspark16.draft_block16")) return false;
                int32_t h16_tok[15] = {};
                float   h16_conf[15] = {};
                if (!cuda_ok(cudaMemcpyAsync(h16_tok, dout16.tok, sizeof(h16_tok),
                                             cudaMemcpyDeviceToHost, stream),
                             "dspark16 tok D2H")) return false;
                if (!cuda_ok(cudaMemcpyAsync(h16_conf, dout16.conf, sizeof(h16_conf),
                                             cudaMemcpyDeviceToHost, stream),
                             "dspark16 conf D2H")) return false;
                if (!cuda_ok(cudaStreamSynchronize(stream), "dspark16 draft sync")) return false;
                if (metrics) metrics->draft_ms += now_ms() - td16;
                const int room_seq16 = cfg.max_seq_len - pos - 1;
                const int k_max16 = std::max(0, std::min({14, limit, max_draft, room_out,
                                                          room_seq16 > 0 ? room_seq16 : 0}));
                static const int dspark16_width_env = [] {
                    const char* v = std::getenv("DSV41_DSPARK16_WIDTH");
                    return (v && *v) ? std::atoi(v) : 0;
                }();
                static const float dspark16_margin_env = [] {
                    const char* v = std::getenv("DSV41_DSPARK16_MARGIN");
                    return (v && *v) ? float(std::atof(v)) : 0.0f;
                }();
                int k16 = 0;
                if (dspark16_width_env > 0) {
                    k16 = std::min(k_max16, dspark16_width_env);
                    // Never propose an invalid token id in a fixed-width chain.
                    for (int j = 0; j < k16; ++j) {
                        if (h16_tok[j + 1] < 0 || h16_tok[j + 1] >= VOCAB_SIZE) {
                            k16 = j;
                            break;
                        }
                    }
                } else {
                    for (int j = 0; j < k_max16; ++j) {
                        const int32_t tok = h16_tok[j + 1];
                        if (tok < 0 || tok >= VOCAB_SIZE) break;
                        if (j >= min_draft && h16_conf[j + 1] < dspark16_margin_env) break;
                        k16 = j + 1;
                    }
                    const int min_ok = std::min(min_draft, k_max16);
                    if (k16 < min_ok) {
                        k16 = 0;
                        for (int j = 0; j < min_ok; ++j) {
                            if (h16_tok[j + 1] < 0 || h16_tok[j + 1] >= VOCAB_SIZE) break;
                            k16 = j + 1;
                        }
                    }
                }
                int cur_p = 0;
                for (int j = 0; j < k16; ++j) {
                    cur_p = add_tree_child(cur_p, h16_tok[j + 1]);
                    if (cur_p < 0) break;
                }
                // DSpark16 always verifies a linear chain M = 1 + k16.
                step_slots_n = 0;
                step_primary = M - 1;
                step_used_dspark = false;
                step_plan_rate = 0.0;
                carry_valid = false;
                carry_n = 0;
                carry_cf_surv = false;
            } else if (!sam_used && params.use_dspark && dspark_active && anchor_pos >= 1 && limit > 0) {
                bool tree_handled = false;
                if (w44_tree_step) {
                    int32_t td_dsp[W4_MAX_CHAIN] = {0};
                    float td_cf[W4_MAX_CHAIN] = {0.f};
                    int32_t td_top2[W4_MAX_CHAIN] = {0};
                    float td_gap[W4_MAX_CHAIN] = {0.f};
                    int32_t td_top2_next[W4_MAX_CHAIN] = {0};
                    int32_t td_next2[W4_MAX_CHAIN], td_next3[W4_MAX_CHAIN];
                    float td_top1_prob[W4_MAX_CHAIN] = {0.f}, td_top2_prob[W4_MAX_CHAIN] = {0.f};
                    for (int i = 0; i < W4_MAX_CHAIN; ++i) { td_next2[i] = -1; td_next3[i] = -1; }
                    float td_gaps[3 * DSPARK_MAX_BLOCK];
                    for (int i = 0; i < 3 * DSPARK_MAX_BLOCK; ++i) td_gaps[i] = 1e9f;
                    const double td = now_ms();
                    engram.prefetch_draft(anchor, pos);
                    cudaError_t e = dspark.draft_block5(
                        anchor, anchor_pos, nullptr, weights, nsa_state, fp8_ws, moe_ws,
                        comm, td_dsp, td_cf, stream, td_top2, td_gap, td_top2_next,
                        td_next2, td_next3, td_gaps, params.fork_depth, seed, temperature,
                        params.draft_svd, td_top1_prob, td_top2_prob);
                    if (!comm.check_health() || !cuda_ok(e, "dspark.draft_block5(tree)"))
                        return false;
                    int slots_n = std::min(B, DSPARK_MAX_BLOCK);
                    for (int i = 0; i < slots_n; ++i)
                        if (td_dsp[i] < 0 || td_dsp[i] >= VOCAB_SIZE) { slots_n = i; break; }
                    step_slots_n = slots_n;
                    step_used_dspark = false; // disable linear carryover on tree steps
                    step_primary = slots_n;
                    for (int i = 0; i < slots_n; ++i) {
                        step_dsp[i] = td_dsp[i];
                        step_cf[i] = td_cf[i];
                        step_top2[i] = td_top2[i];
                        step_gap[i] = td_gap[i];
                        step_n1[i] = td_top2_next[i];
                        step_n2[i] = td_next2[i];
                        step_n3[i] = td_next3[i];
                    }
                    for (int d = 0; d < W4_FORK_DEPTH; ++d)
                        for (int i = 0; i < B; ++i)
                            step_fgaps[d][i] = td_gaps[d * B + i];
                    tree_spec::MtpProposal mtp;
                    mtp.n = std::min(slots_n, tree_spec::kMaxMtpSlots);
                    for (int i = 0; i < mtp.n; ++i) {
                        auto& sl = mtp.slot[i];
                        sl.tok1 = td_dsp[i];
                        sl.tok2 = td_top2[i];
                        sl.conf = td_cf[i];
                        sl.gap = td_gap[i];
                        sl.alt_next[0] = td_top2_next[i];
                        sl.alt_next[1] = td_next2[i];
                        sl.alt_next[2] = td_next3[i];
                        sl.alt_gap[0] = td_gaps[0 * B + i];
                        sl.alt_gap[1] = td_gaps[1 * B + i];
                        sl.alt_gap[2] = td_gaps[2 * B + i];
                    }
                    static const int tree_max_nodes = []() {
                        const char* v = std::getenv("DSV41_TREE_MAX_NODES");
                        int n = (v && *v) ? std::atoi(v) : 12;
                        return std::max(1, std::min(n, tree_spec::kMaxTreeNodes));
                    }();
                    static const float tree_fork_frac = []() {
                        const char* v = std::getenv("DSV41_TREE_FORK_FRAC");
                        float x = (v && *v) ? float(std::atof(v)) : 0.30f;
                        return std::max(0.f, std::min(x, 1.0f));
                    }();
                    static const int tree_sam_take = []() {
                        const char* v = std::getenv("DSV41_TREE_SAM_MAX_TAKE");
                        int n = (v && *v) ? std::atoi(v) : 14;
                        return std::max(0, std::min(n, tree_spec::kMaxTreeNodes - 1));
                    }();
                    static const float tree_draft_ms = []() {
                        const char* v = std::getenv("DSV41_TREE_DRAFT_MS");
                        float x = (v && *v) ? float(std::atof(v)) : 2.35f;
                        return x > 0.f ? x : 2.35f;
                    }();
                    tree_spec::Config tcfg{};
                    tcfg.vocab = VOCAB_SIZE;
                    tcfg.eos_token = params.ignore_eos ? -1 : params.eos_token_id;
                    tcfg.anchor_token = anchor;
                    tcfg.max_nodes = std::max(1, std::min({tree_max_nodes, limit + 1,
                                                           tree_spec::kMaxTreeNodes}));
                    tcfg.max_depth = std::max(0, std::min(tree_spec::kMaxTreeNodes - 1,
                                                          cfg.max_seq_len - 1 - pos));
                    tcfg.sam_max_take = tree_sam_take;
                    tree_spec::CostModel tcost;
                    tcost.fork_cost_fraction = tree_fork_frac;
                    tcost.draft_ms = tree_draft_ms;
                    {
                        static float spec_curve[tree_spec::kMaxTreeNodes];
                        static bool spec_ok = false;
                        static bool spec_init = false;
                        if (!spec_init) {
                            spec_init = true;
                            float tmp[tree_spec::kMaxTreeNodes] = {};
                            const char* se = std::getenv("DSV41_SPEC_ROW_MS");
                            if (!se || !*se) se = std::getenv("DSGB10_SPEC_ROW_MS");
                            bool parsed = false;
                            if (se && *se) {
                                parsed = decode_w12::CfMlpW12::parse_step_ms(
                                    se, tmp, tree_spec::kMaxTreeNodes);
                                if (!parsed && decode_w12::CfMlpW12::parse_step_ms(se, tmp, 24)) {
                                    for (int i = 24; i < tree_spec::kMaxTreeNodes; ++i)
                                        tmp[i] = tmp[23] + float(i - 23) * 1.50f;
                                    parsed = true;
                                }
                                if (!parsed && decode_w12::CfMlpW12::parse_step_ms(se, tmp, 16)) {
                                    for (int i = 16; i < tree_spec::kMaxTreeNodes; ++i)
                                        tmp[i] = tmp[15] + float(i - 15) * 1.50f;
                                    parsed = true;
                                }
                                if (!parsed && decode_w12::CfMlpW12::parse_step_ms(se, tmp, 8)) {
                                    for (int i = 8; i < tree_spec::kMaxTreeNodes; ++i)
                                        tmp[i] = tmp[7] + float(i - 7) * 2.10f;
                                    parsed = true;
                                }
                            }
                            if (parsed) {
                                std::memcpy(spec_curve, tmp, sizeof(tmp));
                                spec_ok = true;
                            }
                        }
                        if (spec_ok)
                            for (int m = 1; m <= tree_spec::kMaxTreeNodes; ++m)
                                if (spec_curve[m - 1] > 0.f) tcost.verify_ms[m] = spec_curve[m - 1];
                    }
                    int32_t sam_cont[tree_spec::kMaxTreeNodes * 2];
                    int32_t sam_full[tree_spec::kMaxTreeNodes];
                    const int sam_take_max = tcfg.sam_max_take;
                    int sam_n = 0, sam_match = 0;
                    bool sam_unique = false, sam_intra = false;
                    if (sam_take_max > 0 && sam_ready) {
                        tree_sam_hist.resize(host_seq.size());
                        tree_sam_hist.push_back(anchor);
                        const int keep = std::min(slots_n, B);
                        const int cont_cap = std::max(1, sam_take_max - keep);
                        slot_sam::Hit hit = sam_session.query(
                            sam_corpus, tree_sam_hist.data(), (int)tree_sam_hist.size(),
                            keep > 0 ? td_dsp : nullptr, keep, 3, sam_cont, cont_cap);
                        if (hit.run > 0) {
                            for (int i = 0; i < keep && sam_n < sam_take_max; ++i)
                                sam_full[sam_n++] = td_dsp[i];
                            for (int i = 0; i < hit.run && sam_n < sam_take_max; ++i)
                                sam_full[sam_n++] = sam_cont[i];
                            sam_match = hit.length;
                            sam_unique = hit.unique;
                            sam_intra = (hit.source == 1);
                        }
                    }
                    if (sam_n == 0 && params.use_dual_sam && sam_take_max > 0) {
                        tree_sam_hist.resize(host_seq.size());
                        tree_sam_hist.push_back(anchor);
                        int match = 0;
                        const int kd = dual_sam.propose(
                            tree_sam_hist.data(), (int)tree_sam_hist.size(),
                            sam_full, sam_take_max, &match);
                        if (kd > 0) {
                            sam_n = std::min(kd, sam_take_max);
                            sam_match = match;
                            sam_unique = true;
                            sam_intra = false;
                        }
                    }
                    tree_spec::SamProposal sp{};
                    if (sam_n > 0) {
                        sp.tokens = sam_full;
                        sp.n = sam_n;
                        sp.match_len = sam_match;
                        sp.unique = sam_unique;
                        sp.intra = sam_intra;
                    }
                    tree_spec::Plan plan = tree_spec::build_plan(
                        mtp, sam_n > 0 ? &sp : nullptr, tcost, tcfg);
                    const char* pwhy = nullptr;
                    const bool plan_ok = tree_spec::validate_plan(
                        plan, tcfg, pos, anchor, &pwhy);
                    if (plan_ok) {
                        M = plan.n;
                        for (int i = 0; i < M; ++i) {
                            hs.tokens[i] = plan.tokens[i];
                            hs.parent[i] = plan.parent[i];
                            hs.positions[i] = pos + plan.positions_rel[i];
                            hs.anc_mask[i] = plan.anc_mask[i];
                            hs.anc_mask_hi[i] = plan.anc_mask_hi[i];
                        }
                        if (metrics) metrics->fork_rows += plan.num_forks;
                        if (plan.sam_used && metrics) metrics->sam_hits++;
                        if (plan.expected_tok_per_ms > 0.0f) {
                            last_plan_rate = plan.expected_tok_per_ms;
                            last_dspark_rate_incl_draft = last_dspark_rate_incl_draft > 0.0
                                ? 0.8 * last_dspark_rate_incl_draft + 0.2 * (double)plan.expected_tok_per_ms
                                : (double)plan.expected_tok_per_ms;
                        }
                    } else {
                        const int k_lin = std::max(0, std::min({slots_n, B, limit,
                                                                MAX_VERIFY_ROWS - 1}));
                        int cur_p = 0;
                        for (int i = 0; i < k_lin; ++i) {
                            cur_p = add_tree_child(cur_p, td_dsp[i]);
                            if (cur_p < 0) break;
                        }
                        step_primary = M - 1;
                    }
                    if (metrics) metrics->draft_ms += now_ms() - td;
                    tree_handled = true;
                }
                if (!tree_handled) {
                int32_t dsp[W4_MAX_CHAIN] = {0};
                float   cf[W4_MAX_CHAIN] = {0.f};
                int32_t top2_tok[W4_MAX_CHAIN] = {0};
                float   top2_gap[W4_MAX_CHAIN] = {0.f};
                int32_t top2_next[W4_MAX_CHAIN] = {0};
                int32_t next2[W4_MAX_CHAIN], next3[W4_MAX_CHAIN];
                for (int i = 0; i < W4_MAX_CHAIN; ++i) { next2[i] = -1; next3[i] = -1; }
                float gaps1[3*DSPARK_MAX_BLOCK], gaps2[3*DSPARK_MAX_BLOCK];
                for (int i = 0; i < 3 * DSPARK_MAX_BLOCK; ++i) gaps1[i] = 1e9f;
                float gaps_carry[3 * W4_MAX_CHAIN];
                bool used_carry = false;
                static const bool chain2_enabled = []() {
                    const char* v = std::getenv("DSV41_CHAIN2_ENABLE");
                    return !v || std::atoi(v) != 0;
                }();
                static const float chain2_thresh = []() {
                    const char* v = std::getenv("DSV41_CHAIN2_THRESH");
                    return v ? float(std::atof(v)) : 0.22f;
                }();
                static const float chain2_tail = []() {
                    const char* v = std::getenv("DSV41_CHAIN2_TAIL");
                    return v ? float(std::atof(v)) : 0.30f;
                }();
                static const int chain2_max_cfg = []() {
                    const char* v = std::getenv("DSV41_CHAIN2_MAX");
                    return v ? std::atoi(v) : 12;
                }();
                static const int chain2_min_r1_cfg = []() {
                    const char* v = std::getenv("DSV41_CHAIN2_MIN_R1");
                    return v ? std::atoi(v) : 6;
                }();
                // Wave 23: ultra-confident 2-block chain for the CF-MLP path.
                // Default OFF; live A/B with DSV41_DRAFT_CHAIN=1. All numeric
                // knobs have integer (scaled) forms so digit-only cluster env
                // forwarding works.
                static const bool draft_chain_enabled = []() {
                    const char* v = std::getenv("DSV41_DRAFT_CHAIN");
                    return v && *v && std::atoi(v) != 0;
                }();
                static const float draft_chain_thr = []() {
                    const char* pct = std::getenv("DSV41_DRAFT_CHAIN_THR_PCT");
                    if (pct && *pct)
                        return std::clamp(std::atoi(pct), 0, 100) / 100.0f;
                    const char* v = std::getenv("DSV41_DRAFT_CHAIN_THR");
                    return (v && *v) ? float(std::atof(v)) : 0.60f;
                }();
                static const int draft_chain_max_cfg = []() {
                    const char* v = std::getenv("DSV41_DRAFT_CHAIN_MAX");
                    return (v && *v) ? std::atoi(v) : 12;
                }();
                static const float draft_chain_row_ms = []() {
                    const char* x10 = std::getenv("DSV41_DRAFT_CHAIN_ROW_MS10");
                    if (x10 && *x10)
                        return std::clamp(std::atoi(x10), 1, 1000) / 10.0f;
                    const char* v = std::getenv("DSV41_DRAFT_CHAIN_ROW_MS");
                    return (v && *v) ? float(std::atof(v)) : 2.9f;
                }();
                static const float draft_chain_pass_ms = []() {
                    const char* x10 = std::getenv("DSV41_DRAFT_CHAIN_PASS_MS10");
                    if (x10 && *x10)
                        return std::clamp(std::atoi(x10), 1, 1000) / 10.0f;
                    const char* v = std::getenv("DSV41_DRAFT_CHAIN_PASS_MS");
                    return (v && *v) ? float(std::atof(v)) : 3.0f;
                }();
                // Wave 73-r15 (Cut 3): Adaptive 2-pass KV-conditioned MTP expansion
                // (works with both B=7 and B=15 + DSV41_DRAFT_ROWS=5..8, 100% lossless).
                static const bool w73_chain2_enabled = []() {
                    const char* v = std::getenv("DSV41_W73_DRAFT_CHAIN2");
                    return v && *v && std::atoi(v) != 0;
                }();
                static const float w73_chain2_p1 = []() {
                    const char* v = std::getenv("DSV41_W73_DRAFT_CHAIN2_P1");
                    return (v && *v) ? std::clamp(float(std::atof(v)), 0.0f, 1.0f) : 0.70f;
                }();
                static const float w73_chain2_tail = []() {
                    const char* v = std::getenv("DSV41_W73_DRAFT_CHAIN2_TAIL");
                    return (v && *v) ? std::clamp(float(std::atof(v)), 0.0f, 1.0f) : 0.25f;
                }();
                static const int w73_chain2_max_cfg = []() {
                    const char* v = std::getenv("DSV41_W73_DRAFT_CHAIN2_MAX");
                    if (v && *v) return std::clamp(std::atoi(v), 2, W4_MAX_CHAIN - 2);
                    const char* dp = std::getenv("DSV41_B1_DP_TREE");
                    return (dp && *dp && std::atoi(dp) != 0) ? 23 : DSPARK_MAX_DRAFT;
                }();
                static const int w73_chain2_min_s1 = []() {
                    const char* v = std::getenv("DSV41_W73_DRAFT_CHAIN2_MIN_S1");
                    if (v && *v) return std::clamp(std::atoi(v), 4, DSPARK_MAX_DRAFT);
                    const char* dt = std::getenv("DSV41_DRAFT_DYN_TIERS");
                    return (dt && *dt) ? 7 : 4;
                }();
                int chain1_len = 0;
                const int chain2_max = std::clamp(chain2_max_cfg, B + 1, 2 * B);
                const int chain2_min_r1 = std::clamp(chain2_min_r1_cfg, 1, B);
                const int draft_chain_slots =
                    std::clamp(draft_chain_max_cfg, B + 1, 2 * B);
                int slots_n = B;
                double td = now_ms();
                engram.prefetch_draft(anchor,pos);
                cudaError_t e = cudaSuccess;
                bool take_carry = false;
                int cf_gate_k = -1;
                float cf_gate_rate = 0.0f;
                bool cf_surv_step = false;
                if (carry_on && carry_valid && carry_n > 0) {
                    if (b1_unified && carry_cf_surv && last_dspark_rate_incl_draft > 0.0) {
                        // Wave 50 Lever 3.4: exact breakeven accounting for saved draft_ms!
                        int out_carry_k = 0;
                        if (should_take_carryover(carry_n, carry_cf, carry_cf_surv,
                                                  last_dspark_rate_incl_draft, unified_cm, out_carry_k) &&
                            out_carry_k >= 1) {
                            take_carry = true;
                        }
                    } else {
                        // W11-A carryover: the previous block's unverified tail
                        // already conditions on the confirmed prefix and the new
                        // anchor (target bonus == next draft token).  Reuse it
                        // only when its best expected-tokens/ms rate is close to
                        // the last fresh-draft plan rate (a very short carried
                        // tail on confident code is worse than a fresh 7-block).
                        const double ref = last_plan_rate > 0.0
                            ? last_plan_rate
                            : (1.0 / (draft_width::base_ms + draft_width::extra_ms[2]));
                        double carry_plan_rate;
                        if (carry_cf_surv) {
                            // Wave 20-B: carry_cf holds conditional survival
                            // probabilities; price the carried tail with the same
                            // CF-MLP ratio gate used for fresh plans instead of
                            // feeding survival into choose_n's confidence mapping.
                            const int nd = std::min(carry_n, B);
                            const int maxk_c = std::max(0, std::min({max_draft, carry_n, nd, B}));
                            carry_plan_rate = decode_w12::CfMlpW12::ratio_gate_rate(
                                carry_cf, nd, maxk_c, cf_step_ms);
                        } else {
                            const auto cshape = draft_width::choose_n(
                                carry_cf, carry_dsp, carry_top2, carry_gap, VOCAB_SIZE,
                                min_draft, std::min(limit, carry_n), carry_n);
                            carry_plan_rate = cshape.rate;
                        }
                        if (carry_n >= 1 && carry_plan_rate >= 0.92 * ref) take_carry = true;
                    }
                }
                if (take_carry) {
                    used_carry = true;
                    slots_n = carry_n;
                    for (int i = 0; i < carry_n; ++i) {
                        dsp[i] = carry_dsp[i];
                        cf[i] = carry_cf[i];
                        top2_tok[i] = carry_top2[i];
                        top2_gap[i] = carry_gap[i];
                        top2_next[i] = carry_n1[i];
                        next2[i] = carry_n2[i];
                        next3[i] = carry_n3[i];
                    }
                    for (int d = 0; d < W4_FORK_DEPTH; ++d)
                        for (int i = 0; i < carry_n; ++i)
                            gaps_carry[d * carry_n + i] = carry_fgaps[d][i];
                    for (int d = 0; d < W4_FORK_DEPTH; ++d)
                        for (int i = 0; i < B; ++i)
                            step_fgaps[d][i] = carry_fgaps[d][i];
                    const bool carry_surv_local = carry_cf_surv;
                    carry_valid = false;
                    carry_cf_surv = false;
                    if (carry_surv_local && carry_n > 0) {
                        const int nd = std::min(carry_n, B);
                        const int maxk = std::max(0, std::min({max_draft, slots_n, nd, B}));
                        cf_gate_k = decode_w12::CfMlpW12::ratio_gate_n(carry_cf, nd, maxk, cf_step_ms);
                        cf_gate_rate = decode_w12::CfMlpW12::ratio_gate_rate(carry_cf, nd, maxk, cf_step_ms);
                        cf_surv_step = true;
                    }
                } else {
                    carry_valid = false;
                    carry_cf_surv = false;
                    e = dspark.draft_block5(
                        anchor, anchor_pos, nullptr, weights, nsa_state, fp8_ws, moe_ws,
                        comm, dsp, cf, stream, top2_tok, top2_gap, top2_next,
                        next2,next3,gaps1,params.fork_depth,seed,temperature,params.draft_svd);
                    if (!comm.check_health() || !cuda_ok(e, "dspark.draft_block5")) return false;
                    // Wave 12-B DSV41_DRAFT_DYN: a 5-row dynamic pass leaves
                    // slots 5..6 invalid; trim the planner width to the valid
                    // prefix so adaptive/fork budgets only price real rows.
                    if (slots_n == B) {
                        for (int i = 0; i < B; ++i) {
                            if (dsp[i] < 0 || dsp[i] >= VOCAB_SIZE) { slots_n = i; break; }
                        }
                    }
                    b1_rows = slots_n;
                    // Wave 14-B: CF-MLP calibration + exact calibrated ratio gate
                    // argmax_n (1 + sum_{j<n} survival[j]) / step_ms[n].
                    if (cf_mlp.loaded && dspark.last_cf_nd() > 0) {
                        const int nd = std::min(dspark.last_cf_nd(), B);
                        const float* hlog = dspark.last_conf_logits();
                        const float* hrec = dspark.last_cf_records();
                        if (hlog && hrec && nd > 0) {
                            float grec[4 * DSPARK_MAX_BLOCK * 4] = {};
                            const int nranks = std::min(cfg.tp_size, 4);
                            for (int r = 0; r < nranks; ++r)
                                for (int j = 0; j < nd; ++j)
                                    for (int q = 0; q < 4; ++q)
                                        grec[(r * nd + j) * 4 + q] =
                                            hrec[(r * B + j) * 4 + q];
                            float shipped[DSPARK_MAX_BLOCK] = {};
                            // Wave 15-B: use the rank-0 confidence logits
                            // broadcast inside the single CF record allreduce
                            // so every rank feeds identical shipped logits to
                            // the MLP. Fall back to the local D2H view only if
                            // an older drafter lacks the tail.
                            static const float cf_shipped_bias = []() {
                                const char* v = std::getenv("DSV41_CF_SHIPPED_BIAS");
                                return (v && *v) ? float(std::atof(v)) : 0.0f;
                            }();
                            const float* hship = dspark.last_cf_conf_logits();
                            for (int j = 0; j < nd; ++j)
                                shipped[j] = (hship ? hship[j] : hlog[j]) + cf_shipped_bias;
                            float lg[DSPARK_MAX_BLOCK] = {}, surv[DSPARK_MAX_BLOCK] = {};
                            const bool coupled = temperature > 0.f;
                            if (cf_mlp.evaluate_records(grec, nranks, nd, shipped, lg, surv, coupled)) {
                                if (cf_fit_trace) {
                                    for (int j = 0; j < nd; ++j) step_cf_lg[j] = lg[j];
                                    step_cf_nd = nd;
                                }
                                if (w55_cf_cal) {
                                    float p_cum = 1.0f;
                                    for (int j = 0; j < nd; ++j) {
                                        const float pj = 1.0f / (1.0f + std::exp(-(lg[j] + cf_logit_bias)));
                                        step_cf_pstep[j] = pj;
                                        p_cum *= pj;
                                        surv[j] = p_cum;
                                    }
                                    step_cf_nd = nd;
                                } else {
                                    float prev_s = 1.0f;
                                    for (int j = 0; j < nd; ++j) {
                                        const float sj = std::clamp(surv[j], 0.0f, prev_s);
                                        step_cf_pstep[j] = prev_s > 1e-6f ? std::clamp(sj / prev_s, 0.0f, 1.0f) : 0.0f;
                                        prev_s = sj;
                                    }
                                    step_cf_nd = nd;
                                }
                                // Wave 66: exact draft_ms amortization (set DSV41_B1_SPEC_INCLUDES_DRAFT=0
                                // when passing pure verify_ms in DSV41_SPEC_ROW_MS).
                                static const bool spec_incl_draft = []() {
                                    const char* v = std::getenv("DSV41_B1_SPEC_INCLUDES_DRAFT");
                                    return !(v && *v && std::atoi(v) == 0);
                                }();
                                float cf_step_ms_gate[DSPARK_MAX_BLOCK];
                                const float d_add = (!spec_incl_draft && !used_carry) ? unified_cm.draft_ms : 0.0f;
                                for (int j = 0; j < DSPARK_MAX_BLOCK; ++j)
                                    cf_step_ms_gate[j] = cf_step_ms[j] + d_add;
                                const int maxk = std::max(0, std::min({max_draft, slots_n, nd, B}));
                                cf_gate_k = decode_w12::CfMlpW12::ratio_gate_n(surv, nd, maxk, cf_step_ms_gate);
                                cf_gate_rate = decode_w12::CfMlpW12::ratio_gate_rate(surv, nd, maxk, cf_step_ms_gate);
                                for (int j = 0; j < nd && j < W4_MAX_CHAIN; ++j) cf[j] = surv[j];
                                cf_surv_step = true;
                            }
                        }
                    }
                }

                // Wave 73-r15 (Cut 3): Adaptive 2-pass KV-conditioned tree expansion
                // Triggered ONLY when Pass 1's top-1 confidence p1 >= DSV41_W73_DRAFT_CHAIN2_P1
                // AND Pass 1 tail survival >= DSV41_W73_DRAFT_CHAIN2_TAIL. Works identically for
                // B=7 and B=15 + DSV41_DRAFT_ROWS=5..8 (uses actual Pass-1 rows `slots_n` and
                // dedicated DSPARK_MAX_BLOCK Pass-2 buffers so memcpy(active_B) never overflows!).
                const int w73_c2_cap = std::min({w73_chain2_max_cfg, limit, max_draft, W4_MAX_CHAIN - 2});
                const bool w73_c2_try = w73_chain2_enabled && !used_carry && slots_n >= w73_chain2_min_s1 &&
                    slots_n < w73_c2_cap && anchor_pos + slots_n + B < cfg.max_seq_len;
                bool w73_c2_ran = false;
                if (w73_c2_try) {
                    const float p1_est = (cf_surv_step && step_cf_nd > 0 && step_cf_pstep[0] > 0.f)
                        ? step_cf_pstep[0] : cf[0];
                    const float tail_est = cf[slots_n - 1];
                    static const float w73_chain2_p1_15 = []() {
                        const char* v = std::getenv("DSV41_W73_DRAFT_CHAIN2_P1_15");
                        return (v && *v) ? std::clamp(float(std::atof(v)), 0.0f, 1.0f) : 0.82f;
                    }();
                    static const float w73_chain2_tail_15 = []() {
                        const char* v = std::getenv("DSV41_W73_DRAFT_CHAIN2_TAIL15");
                        return (v && *v) ? std::clamp(float(std::atof(v)), 0.0f, 1.0f) : 0.05f;
                    }();
                    static const float w73_chain2_pstep_15 = []() {
                        const char* v = std::getenv("DSV41_W73_DRAFT_CHAIN2_PSTEP15");
                        return (v && *v) ? float(std::atof(v)) : 0.72f;
                    }();
                    const float eff_p1_thr = (slots_n >= 15) ? std::max(w73_chain2_p1, w73_chain2_p1_15) : w73_chain2_p1;
                    const float eff_tail_thr = (slots_n >= 15) ? w73_chain2_tail_15 : w73_chain2_tail;
                    const bool tail_pstep_ok = (slots_n >= 15 && cf_surv_step && step_cf_nd >= slots_n &&
                        tail_est >= 0.03f && step_cf_pstep[slots_n - 1] >= w73_chain2_pstep_15);
                    bool all_v1 = true;
                    for (int i = 0; i < slots_n; ++i)
                        if (dsp[i] < 0 || dsp[i] >= VOCAB_SIZE) { all_v1 = false; break; }
                    if (all_v1 && p1_est >= eff_p1_thr && (tail_est >= eff_tail_thr || tail_pstep_ok)) {
                        const int s1 = slots_n;
                        int32_t dsp2[DSPARK_MAX_BLOCK] = {};
                        float   cf2[DSPARK_MAX_BLOCK] = {};
                        int32_t t2_2[DSPARK_MAX_BLOCK] = {};
                        float   tg_2[DSPARK_MAX_BLOCK] = {};
                        int32_t n1_2[DSPARK_MAX_BLOCK] = {};
                        int32_t n2_2[DSPARK_MAX_BLOCK], n3_2[DSPARK_MAX_BLOCK];
                        for (int i = 0; i < DSPARK_MAX_BLOCK; ++i) {
                            dsp2[i] = -1; t2_2[i] = -1; n1_2[i] = -1; n2_2[i] = -1; n3_2[i] = -1;
                        }
                        b1_second = true;
                        cudaError_t psh = dspark.push_provisional_rings(anchor_pos, nsa_state, stream);
                        if (!cuda_ok(psh, "dspark.push_provisional_rings(w73_c2)")) return false;
                        cudaError_t e2 = dspark.draft_block5(
                            dsp[s1 - 1], anchor_pos + s1,
                            nullptr, weights, nsa_state, fp8_ws, moe_ws, comm,
                            dsp2, cf2, stream, t2_2, tg_2, n1_2, n2_2, n3_2,
                            gaps2, params.fork_depth, seed, temperature, params.draft_svd);
                        cudaError_t popr = dspark.pop_provisional_rings(anchor_pos, nsa_state, stream);
                        if (!comm.check_health() || !cuda_ok(e2, "dspark.draft_block5(w73_c2)")) return false;
                        if (!cuda_ok(popr, "dspark.pop_provisional_rings(w73_c2)")) return false;
                        int s2 = 0;
                        const int s2_lim = std::min({B, w73_c2_cap - s1, DSPARK_MAX_BLOCK});
                        for (int i = 0; i < s2_lim; ++i) {
                            if (dsp2[i] < 0 || dsp2[i] >= VOCAB_SIZE) break;
                            ++s2;
                        }
                        if (s2 > 0) {
                            bool have_surv2 = false;
                            float surv2[DSPARK_MAX_BLOCK] = {};
                            float pstep2[DSPARK_MAX_BLOCK] = {};
                            float lg2[DSPARK_MAX_BLOCK] = {};
                            if (cf_mlp.loaded && dspark.last_cf_nd() > 0) {
                                const int nd2 = std::min(dspark.last_cf_nd(), B);
                                const float* hlog2 = dspark.last_conf_logits();
                                const float* hrec2 = dspark.last_cf_records();
                                if (hlog2 && hrec2 && nd2 > 0) {
                                    float grec2[4 * DSPARK_MAX_BLOCK * 4] = {};
                                    const int nranks2 = std::min(cfg.tp_size, 4);
                                    for (int r = 0; r < nranks2; ++r)
                                        for (int j = 0; j < nd2; ++j)
                                            for (int q = 0; q < 4; ++q)
                                                grec2[(r * nd2 + j) * 4 + q] = hrec2[(r * B + j) * 4 + q];
                                    float shipped2[DSPARK_MAX_BLOCK] = {};
                                    const float* hship2 = dspark.last_cf_conf_logits();
                                    for (int j = 0; j < nd2; ++j)
                                        shipped2[j] = hship2 ? hship2[j] : hlog2[j];
                                    float surv2t[DSPARK_MAX_BLOCK] = {};
                                    if (cf_mlp.evaluate_records(grec2, nranks2, nd2, shipped2,
                                                                lg2, surv2t, temperature > 0.f)) {
                                        have_surv2 = true;
                                        float prev_s2 = 1.0f;
                                        for (int j = 0; j < nd2 && j < s2; ++j) {
                                            if (w55_cf_cal) {
                                                const float pj = 1.0f / (1.0f + std::exp(-(lg2[j] + cf_logit_bias)));
                                                pstep2[j] = pj;
                                                prev_s2 *= pj;
                                                surv2[j] = prev_s2;
                                            } else {
                                                const float sj = std::clamp(surv2t[j], 0.0f, prev_s2);
                                                pstep2[j] = prev_s2 > 1e-6f ? std::clamp(sj / prev_s2, 0.0f, 1.0f) : 0.0f;
                                                surv2[j] = sj;
                                                prev_s2 = sj;
                                            }
                                        }
                                    }
                                }
                            }
                            const int nd_tot = std::min(s1 + s2, W4_MAX_CHAIN);
                            const float base_surv = cf_surv_step ? cf[s1 - 1] : 1.0f;
                            for (int j = 0; j < s2 && (s1 + j) < nd_tot; ++j) {
                                const int idx = s1 + j;
                                dsp[idx] = dsp2[j];
                                top2_tok[idx] = t2_2[j];
                                top2_gap[idx] = tg_2[j];
                                top2_next[idx] = n1_2[j];
                                next2[idx] = n2_2[j];
                                next3[idx] = n3_2[j];
                                if (cf_surv_step && have_surv2) {
                                    cf[idx] = std::clamp(base_surv * surv2[j], 0.0f, 1.0f);
                                    if (idx < W4_MAX_CHAIN) {
                                        step_cf_pstep[idx] = pstep2[j];
                                        step_cf_lg[idx] = lg2[j];
                                    }
                                } else {
                                    cf[idx] = cf_surv_step
                                        ? std::clamp((idx > 0 ? cf[idx - 1] : 1.0f) * cf2[j], 0.0f, 1.0f)
                                        : cf2[j];
                                    if (idx < W4_MAX_CHAIN) step_cf_pstep[idx] = std::clamp(cf2[j], 0.0f, 1.0f);
                                }
                            }
                            if (cf_surv_step) {
                                step_cf_nd = std::max(step_cf_nd, std::min(nd_tot, W4_MAX_CHAIN));
                                static const bool w73_c2_incl_draft = []() {
                                    const char* v = std::getenv("DSV41_B1_SPEC_INCLUDES_DRAFT");
                                    return !(v && *v && std::atoi(v) == 0);
                                }();
                                const float d_add2 = (!w73_c2_incl_draft && !used_carry) ? unified_cm.draft_ms : 0.0f;
                                float ms_ext[W4_MAX_CHAIN + 1] = {};
                                for (int n = 0; n <= nd_tot; ++n) {
                                    const int ci = std::min(n, DSPARK_MAX_BLOCK - 1);
                                    float vm = cf_step_ms[ci] + d_add2;
                                    if (n > DSPARK_MAX_BLOCK - 1)
                                        vm += float(n - (DSPARK_MAX_BLOCK - 1)) * draft_chain_row_ms;
                                    if (n > s1) vm += draft_chain_pass_ms;
                                    ms_ext[n] = vm;
                                }
                                float ee = 1.0f;
                                float best_r = 1.0f / std::max(1.0f, ms_ext[0]);
                                int best_k = 0;
                                for (int n = 1; n <= nd_tot; ++n) {
                                    ee += cf[n - 1];
                                    const float rr = ee / std::max(1.0f, ms_ext[n]);
                                    if (rr > best_r) { best_r = rr; best_k = n; }
                                }
                                cf_gate_k = best_k;
                                cf_gate_rate = best_r;
                            }
                            chain1_len = s1;
                            slots_n = nd_tot;
                            w73_c2_ran = true;
                        }
                    }
                }

                // Conditional second DSPARK block: only when Round 1 produced
                // all valid proposals with high cumulative confidence and the
                // output/rope budget has room beyond the first block. The
                // provisional block-1 MTP KVs are pushed into the window rings
                // for Round 2 and restored before target verification, so the
                // target verifier and committed rings stay untouched.
                const bool cf_chain_room =
                    limit > B && max_draft > B &&
                    anchor_pos + 2 * B < cfg.max_seq_len;
                const bool legacy_chain2 = !w73_c2_ran && !used_carry && cf_gate_k < 0 && chain2_enabled &&
                    chain2_max > B && slots_n >= B && cf_chain_room;
                const bool cf_chain2 = !w73_c2_ran && draft_chain_enabled && !used_carry && cf_gate_k >= 0 &&
                    cf_surv_step && slots_n >= B && cf_chain_room;
                if (legacy_chain2 || cf_chain2) {
                    bool all_valid = true;
                    double prod = 1.0;
                    for (int i = 0; i < B; ++i) {
                        if (dsp[i] < 0 || dsp[i] >= VOCAB_SIZE) all_valid = false;
                        prod *= std::clamp(double(cf[i]), 0.01, 1.0);
                    }
                    bool conf_ok = (prod >= double(chain2_thresh)) ||
                                   (cf[B - 1] >= chain2_thresh);
                    // Round 1 must propose at least chain2_min_r1 slots (default 5).
                    bool r1_full = true;
                    if (cf_chain2) {
                        // Ultra-confident CF-MLP survival gate: require round 1
                        // to select all B slots (no wasted 2nd draft pass).
                        conf_ok = (cf_gate_k >= B) && (cf[B - 1] >= draft_chain_thr);
                        r1_full = true;
                    } else if (adaptive) {
                        const auto s1 = draft_width::choose_n(
                            cf, dsp, top2_tok, top2_gap, VOCAB_SIZE, min_draft,
                            std::min(limit, B), B);
                        r1_full = (s1.primary >= chain2_min_r1);
                        if (r1_full && s1.primary < B) {
                            const int prod_n = std::min(5, B);
                            double prod5 = 1.0;
                            for (int i = 0; i < prod_n; ++i)
                                prod5 *= std::clamp(double(cf[i]), 0.01, 1.0);
                            const double last_raw = std::clamp(
                                double(cf[std::max(0, s1.primary - 1)]), 0.0, 1.0);
                            const bool anchor_ok =
                                cf[B - 1] >= 0.20f ||
                                (s1.primary >= std::min(6, B) && cf[B - 2] >= 0.40f &&
                                 cf[B - 1] >= 0.30f);
                            conf_ok = anchor_ok &&
                                      ((last_raw >= double(chain2_tail) &&
                                        (prod5 >= double(chain2_thresh) ||
                                         cf[B - 1] >= chain2_thresh)) ||
                                       (prod5 >= 0.25 && cf[B - 1] >= 0.15f));
                        }
                    } else {
                        static constexpr float kRamp1[8] = {0.00f, 0.00f, 0.03f, 0.07f, 0.11f, 0.15f, 0.19f, 0.23f};
                        float cum_surv = 1.0f;
                        const float min_cum = params.confidence_threshold * 0.42f;
                        int k1 = 0;
                        for (int i = 0; i < B && i < max_draft; ++i) {
                            cum_surv *= cf[i];
                            const float ramp_i = i < 8 ? kRamp1[i] : (kRamp1[7] + 0.04f * float(i - 7));
                            const float th_i = params.confidence_threshold + ramp_i;
                            if (i < min_draft || (cf[i] >= th_i && (i < 2 || cum_surv >= min_cum)))
                                k1 = i + 1;
                            else
                                break;
                        }
                        r1_full = (k1 >= chain2_min_r1);
                    }
                    if (all_valid && conf_ok && r1_full) {
                        b1_second = true;
                        cudaError_t psh = dspark.push_provisional_rings(anchor_pos, nsa_state, stream);
                        if (!cuda_ok(psh, "dspark.push_provisional_rings")) return false;
                        cudaError_t e2 = dspark.draft_block5(
                            dsp[B - 1], anchor_pos + B,
                            nullptr, weights, nsa_state, fp8_ws, moe_ws, comm,
                            dsp + B, cf + B, stream,
                            top2_tok + B, top2_gap + B,
                            top2_next + B, next2 + B,
                            next3 + B, gaps2, params.fork_depth,
                            seed, temperature, params.draft_svd);
                        cudaError_t popr = dspark.pop_provisional_rings(anchor_pos, nsa_state, stream);
                        if (!comm.check_health() || !cuda_ok(e2, "dspark.draft_block5(chain2)")) return false;
                        if (!cuda_ok(popr, "dspark.pop_provisional_rings")) return false;
                        bool all_valid2 = true;
                        for (int i = 0; i < B; ++i)
                            if (dsp[B + i] < 0 ||
                                dsp[B + i] >= VOCAB_SIZE) all_valid2 = false;
                        if (all_valid2) {
                            if (cf_chain2) {
                                // Evaluate the real CF-MLP survival of block 2
                                // from the second pass's records, then combine
                                // S1[6] * S2[j] and price the extended verify
                                // rows with a linear ms table (block-2 draft
                                // pass included).
                                bool have_surv2 = false;
                                float surv2[DSPARK_MAX_BLOCK] = {};
                                if (cf_mlp.loaded && dspark.last_cf_nd() > 0) {
                                    const int nd2 = std::min(dspark.last_cf_nd(), B);
                                    const float* hlog2 = dspark.last_conf_logits();
                                    const float* hrec2 = dspark.last_cf_records();
                                    if (hlog2 && hrec2 && nd2 > 0) {
                                        float grec2[4 * DSPARK_MAX_BLOCK * 4] = {};
                                        const int nranks2 = std::min(cfg.tp_size, 4);
                                        for (int r = 0; r < nranks2; ++r)
                                            for (int j = 0; j < nd2; ++j)
                                                for (int q = 0; q < 4; ++q)
                                                    grec2[(r * nd2 + j) * 4 + q] =
                                                        hrec2[(r * B + j) * 4 + q];
                                        float shipped2[DSPARK_MAX_BLOCK] = {};
                                        const float* hship2 = dspark.last_cf_conf_logits();
                                        for (int j = 0; j < nd2; ++j)
                                            shipped2[j] = hship2 ? hship2[j] : hlog2[j];
                                        float lg2[DSPARK_MAX_BLOCK] = {};
                                        float surv2t[DSPARK_MAX_BLOCK] = {};
                                        const bool coupled2 = temperature > 0.f;
                                        if (cf_mlp.evaluate_records(grec2, nranks2, nd2, shipped2,
                                                                    lg2, surv2t, coupled2)) {
                                            have_surv2 = true;
                                            for (int j = 0; j < nd2 && j < B; ++j)
                                                surv2[j] = surv2t[j];
                                        }
                                    }
                                }
                                const int nd = std::min({draft_chain_slots, max_draft, W4_MAX_CHAIN});
                                float comb[W4_MAX_CHAIN] = {};
                                for (int j = 0; j < B && j < nd; ++j) comb[j] = cf[j];
                                for (int j = B; j < nd; ++j)
                                    comb[j] = have_surv2
                                        ? std::min(1.0f, cf[B - 1] * surv2[j - B])
                                        : 0.0f;
                                float ms_ext[W4_MAX_CHAIN + 1] = {};
                                for (int n = 0; n <= B && n <= nd; ++n)
                                    ms_ext[n] = cf_step_ms[std::min(n, DSPARK_MAX_BLOCK - 1)];
                                for (int n = B + 1; n <= nd; ++n)
                                    ms_ext[n] = cf_step_ms[std::min(B, DSPARK_MAX_BLOCK - 1)] +
                                                draft_chain_pass_ms +
                                                float(n - B) * draft_chain_row_ms;
                                float ee = 1.0f;
                                float best = 1.0f / ms_ext[0];
                                int bk = 0;
                                for (int n = 1; n <= nd; ++n) {
                                    ee += comb[n - 1];
                                    const float rr = ee / ms_ext[n];
                                    if (rr > best) { best = rr; bk = n; }
                                }
                                // A rejected chain still has conditional block-2 scores.
                                slots_n = (b1_cal && bk <= B) ? B : nd;
                                if (bk > B) {
                                    cf_gate_k = bk;
                                    cf_gate_rate = best;
                                    for (int j = 0; j < nd; ++j) cf[j] = comb[j];
                                }
                            } else {
                                slots_n = chain2_max;
                            }
                        }
                    }
                }
                float gaps_merged[3 * W4_MAX_CHAIN];
                for (int i = 0; i < 3 * W4_MAX_CHAIN; ++i) gaps_merged[i] = 1e9f;
                const float* gaps_all = used_carry ? gaps_carry : gaps1;
                const int merge_split = (chain1_len > 0) ? chain1_len : B;
                if (!used_carry && (chain1_len > 0 || slots_n > B)) {
                    for (int d = 0; d < 3; ++d)
                        for (int i = 0; i < slots_n; ++i)
                            gaps_merged[d * slots_n + i] =
                                i < merge_split ? gaps1[d * B + i]
                                                : gaps2[d * B + (i - merge_split)];
                    gaps_all = gaps_merged;
                }
                step_slots_n = slots_n;
                step_used_dspark = true;
                step_cf_surv = cf_surv_step;
                for (int i = 0; i < slots_n; ++i) {
                    step_dsp[i] = dsp[i];
                    step_cf[i] = cf[i];
                    step_top2[i] = top2_tok[i];
                    step_gap[i] = top2_gap[i];
                    step_n1[i] = top2_next[i];
                    step_n2[i] = next2[i];
                    step_n3[i] = next3[i];
                }
                if (!used_carry) {
                    for (int d = 0; d < W4_FORK_DEPTH; ++d)
                        for (int i = 0; i < B; ++i)
                            step_fgaps[d][i] = gaps1[d * B + i];
                }

                // CF contains cumulative survival, not per-row confidence.
                // Preserve the legacy conditional runner-up estimate, but bound
                // its mass by P(miss | reached) and never multiply survival twice.
                static const bool b1_dp_tree = []() {
                    const char* v = std::getenv("DSV41_B1_DP_TREE");
                    return v && *v && std::atoi(v) != 0;
                }();
                bool dp_tree_handled = false;
                if (b1_dp_tree && adaptive && !used_carry && step_used_dspark && slots_n > 0) {
                    // Wave 72-r12 (Block C3): Exact bottom-up tree-knapsack DP over unified
                    // MTP + PCTree fork continuations + Dual-SAM + Slot-SAM trie (0-ULP lossless).
                    const int n_mtp = std::min(slots_n, dp_tree::kMaxM);
                    float p_step_arr[dp_tree::kMaxM] = {};
                    {
                        float prev_s = 1.0f;
                        for (int j = 0; j < n_mtp; ++j) {
                            if (cf_surv_step && j < step_cf_nd && step_cf_pstep[j] > 0.f) {
                                p_step_arr[j] = std::clamp(step_cf_pstep[j], 0.0f, 1.0f);
                                prev_s *= p_step_arr[j];
                            } else if (cf_surv_step) {
                                const float sj = std::clamp(cf[j], 0.0f, prev_s);
                                p_step_arr[j] = prev_s > 1e-6f ? std::clamp(sj / prev_s, 0.0f, 1.0f) : 0.0f;
                                prev_s = sj;
                            } else {
                                p_step_arr[j] = std::clamp(cf[j], 0.0f, 1.0f);
                                prev_s *= p_step_arr[j];
                            }
                        }
                    }
                    // Run PCTree Markov continuations BEFORE DP tree selection so fork chains
                    // compete jointly with primary slots and SAM tails (no w70_ema_accept choke).
                    static const bool dp_pctree_on = []() {
                        const char* v = std::getenv("DSV41_PCTREE_ENABLE");
                        return v && *v && std::atoi(v) != 0;
                    }();
                    static const int dp_pctree_hops = []() {
                        const char* v = std::getenv("DSV41_PCTREE_MAX_HOPS");
                        return (v && *v) ? std::max(1, std::min(3, std::atoi(v))) : 2;
                    }();
                    static const double dp_pctree_min_p = []() {
                        const char* v = std::getenv("DSV41_PCTREE_MIN_P");
                        return (v && *v) ? std::atof(v) : 0.04;
                    }();
                    static const bool dp_k322_on = []() {
                        const char* v = std::getenv("DSV41_B1_DP_TREE_K322");
                        return !v || !*v || std::atoi(v) != 0;
                    }();
                    static const bool dp_k322_r3 = []() {
                        const char* v = std::getenv("DSV41_B1_DP_TREE_K322_R3");
                        return !v || !*v || std::atoi(v) != 0;
                    }();
                    static const float dp_pctree_hop_gap = []() {
                        const char* v = std::getenv("DSV41_DP_PCTREE_HOP_GAP");
                        if (v && *v) return float(std::atof(v));
                        return dp_k322_on ? 0.0f : 1.0f;
                    }();
                    int32_t dp_fork_alt2[dp_tree::kMaxM][tree_spec::kMaxForkChain];
                    float dp_fork_alt2_gap[dp_tree::kMaxM][tree_spec::kMaxForkChain];
                    int32_t dp_top3_tok[dp_tree::kMaxM];
                    float dp_top3_gap[dp_tree::kMaxM];
                    int32_t dp_top3_next[dp_tree::kMaxM][2];
                    float dp_top3_next_gap[dp_tree::kMaxM];
                    int32_t dp_fork_alt2_next[dp_tree::kMaxM][2];
                    float dp_fork_alt2_next_gap[dp_tree::kMaxM];
                    int32_t dp_top3_grand[2][2];
                    float dp_top3_grand_gap[2];
                    for (int i = 0; i < dp_tree::kMaxM; ++i) {
                        dp_top3_tok[i] = -1; dp_top3_gap[i] = 10.0f;
                        dp_top3_next[i][0] = -1; dp_top3_next[i][1] = -1; dp_top3_next_gap[i] = 10.0f;
                        dp_fork_alt2_next[i][0] = -1; dp_fork_alt2_next[i][1] = -1; dp_fork_alt2_next_gap[i] = 10.0f;
                        for (int h = 0; h < tree_spec::kMaxForkChain; ++h) {
                            dp_fork_alt2[i][h] = -1;
                            dp_fork_alt2_gap[i][h] = 10.0f;
                        }
                    }
                    for (int c = 0; c < 2; ++c) {
                        dp_top3_grand[c][0] = -1; dp_top3_grand[c][1] = -1; dp_top3_grand_gap[c] = 10.0f;
                    }
                    static const float dp_pctree_skip_p1 = []() {
                        const char* v = std::getenv("DSV41_B1_DP_PCTREE_SKIP_P1");
                        return (v && *v) ? float(std::atof(v)) : 0.92f;
                    }();
                    const bool dp_high_conf_burst = (dp_pctree_skip_p1 > 0.f && p_step_arr[0] >= dp_pctree_skip_p1 &&
                                                     (n_mtp < 2 || p_step_arr[1] >= dp_pctree_skip_p1 - 0.02f));
                    const int pctree_row_lim = std::min(slots_n, dspark.last_cf_nd());
                    if (dp_pctree_on && !b1_second && !dp_high_conf_burst && params.fork_depth > 0 && pctree_row_lim > 0) {
                        if (dp_k322_on) {
                            // Wave 73-K322: Batched 2-to-3-round PCTree Markov builder (<=8 queries/call,
                            // ~80 us/round) fixing FUSE1 alt2 skipping, og>=1.0f prose choke, missing
                            // top3_tok[0..1], and missing o2/top3 depth-2 grandchildren.
                            // Round 1: top3 extraction at slot 0 (& slot 1) + hop-0 top2 children (o1 AND o2!).
                            int32_t q_rows[8], q_par[8], q_kind[8], q_slot[8];
                            int nq = 0;
                            // kind 0: primary slot top3 extraction (row=slot, par=prev_primary)
                            // kind 1: top2_tok[slot] hop-0 children (row=slot+1, par=top2_tok[slot])
                            if (anchor >= 0 && anchor < VOCAB_SIZE && p_step_arr[0] < 0.94f && nq < 8) {
                                q_rows[nq] = 0; q_par[nq] = anchor; q_kind[nq] = 0; q_slot[nq] = 0; ++nq;
                            }
                            if (n_mtp >= 2 && 1 < pctree_row_lim && dsp[0] >= 0 && dsp[0] < VOCAB_SIZE &&
                                p_step_arr[0] >= 0.30f && p_step_arr[1] < 0.90f && nq < 8) {
                                q_rows[nq] = 1; q_par[nq] = dsp[0]; q_kind[nq] = 0; q_slot[nq] = 1; ++nq;
                            }
                            double r_pc = 1.0;
                            for (int i = 0; i < std::min({n_mtp, 4, pctree_row_lim - 1}) && nq < 8; ++i) {
                                const double qi = std::clamp(double(p_step_arr[i]), 0.01, 0.99);
                                const double g = std::clamp(double(top2_gap[i]), 0.0, 10.0);
                                const double run = 1.0 / (1.0 + std::exp(0.3907 - 0.6926 * std::log(qi / (1.0 - qi)) + 0.1561 * g));
                                const double pf = r_pc * (1.0 - qi) * run * fork_gain_scale;
                                // Always query even if FUSE1 set top2_next[i], so dp_fork_alt2[i][0] (o2) is filled!
                                if (top2_tok[i] >= 0 && top2_tok[i] < VOCAB_SIZE && top2_tok[i] != dsp[i] &&
                                    pf >= dp_pctree_min_p) {
                                    q_rows[nq] = i + 1; q_par[nq] = top2_tok[i]; q_kind[nq] = 1; q_slot[nq] = i; ++nq;
                                }
                                r_pc *= double(p_step_arr[i]);
                            }
                            if (nq > 0) {
                                int32_t o1[8], o2[8], o3[8]; float og[8], ol[8], og13[8];
                                if (!cuda_ok(dspark.query_pctree_markov(nq, q_rows, q_par, o1, og, o2, ol, comm, stream, o3, og13),
                                             "dspark.query_pctree_markov(dp_k322_r1)"))
                                    return false;
                                for (int k = 0; k < nq; ++k) {
                                    const int si = q_slot[k];
                                    if (q_kind[k] == 0) {
                                        if (o3[k] >= 0 && o3[k] < VOCAB_SIZE && o3[k] != dsp[si] && o3[k] != top2_tok[si]) {
                                            dp_top3_tok[si] = o3[k];
                                            dp_top3_gap[si] = og13[k];
                                        }
                                    } else {
                                        top2_next[si] = o1[k];
                                        if (si < B) gaps1[si] = og[k];
                                        if ((chain1_len > 0 || slots_n > B) && si < slots_n) gaps_merged[si] = og[k];
                                        if (o2[k] >= 0 && o2[k] < VOCAB_SIZE && o2[k] != o1[k]) {
                                            dp_fork_alt2[si][0] = o2[k];
                                            dp_fork_alt2_gap[si][0] = og[k];
                                        }
                                    }
                                }
                            }
                            // Round 2: top3[0..1] children + hop-1 continuations of BOTH o1 (top2_next) AND o2 (dp_fork_alt2[][0])!
                            // Skip Round 2 RoCE sync on already high-confidence Code/Struct steps (p1 >= 0.85).
                            if (dp_pctree_hops >= 2 && params.fork_depth >= 2 && p_step_arr[0] < 0.85f) {
                                int nq2 = 0;
                                // kind 2: top3_tok[si] -> top3_next[si][0..1] (row=si+1)
                                // kind 3: top2_next[si] -> next2[si] + dp_fork_alt2[si][1] (row=si+2)
                                // kind 4: dp_fork_alt2[si][0] -> fork_alt2_next[si][0..1] (row=si+2)
                                for (int si = 0; si < 2 && si + 1 < pctree_row_lim && nq2 < 8; ++si) {
                                    if (dp_top3_tok[si] >= 0 && dp_top3_tok[si] < VOCAB_SIZE) {
                                        q_rows[nq2] = si + 1; q_par[nq2] = dp_top3_tok[si]; q_kind[nq2] = 2; q_slot[nq2] = si; ++nq2;
                                    }
                                }
                                for (int si = 0; si < std::min({n_mtp, 3, pctree_row_lim - 2}) && nq2 < 8; ++si) {
                                    if (top2_next[si] >= 0 && top2_next[si] < VOCAB_SIZE &&
                                        gaps1[si] >= dp_pctree_hop_gap) {
                                        q_rows[nq2] = si + 2; q_par[nq2] = top2_next[si]; q_kind[nq2] = 3; q_slot[nq2] = si; ++nq2;
                                    }
                                    if (nq2 < 8 && dp_fork_alt2[si][0] >= 0 && dp_fork_alt2[si][0] < VOCAB_SIZE &&
                                        si <= 1) {
                                        q_rows[nq2] = si + 2; q_par[nq2] = dp_fork_alt2[si][0]; q_kind[nq2] = 4; q_slot[nq2] = si; ++nq2;
                                    }
                                }
                                if (nq2 > 0) {
                                    int32_t o1[8], o2[8]; float og[8], ol[8];
                                    if (!cuda_ok(dspark.query_pctree_markov(nq2, q_rows, q_par, o1, og, o2, ol, comm, stream),
                                                 "dspark.query_pctree_markov(dp_k322_r2)"))
                                        return false;
                                    for (int k = 0; k < nq2; ++k) {
                                        const int si = q_slot[k];
                                        if (q_kind[k] == 2) {
                                            dp_top3_next[si][0] = o1[k];
                                            dp_top3_next[si][1] = (o2[k] != o1[k]) ? o2[k] : -1;
                                            dp_top3_next_gap[si] = og[k];
                                        } else if (q_kind[k] == 3) {
                                            next2[si] = o1[k];
                                            if (si < B) gaps1[B + si] = og[k];
                                            if ((chain1_len > 0 || slots_n > B) && si < slots_n) gaps_merged[slots_n + si] = og[k];
                                            if (o2[k] >= 0 && o2[k] < VOCAB_SIZE && o2[k] != o1[k]) {
                                                dp_fork_alt2[si][1] = o2[k];
                                                dp_fork_alt2_gap[si][1] = og[k];
                                            }
                                        } else if (q_kind[k] == 4) {
                                            dp_fork_alt2_next[si][0] = o1[k];
                                            dp_fork_alt2_next[si][1] = (o2[k] != o1[k]) ? o2[k] : -1;
                                            dp_fork_alt2_next_gap[si] = og[k];
                                        }
                                    }
                                }
                            }
                            // Optional Round 3: depth-2 grandchildren under top3[0] + hop-3 under top2[0..1].
                            if (dp_k322_r3 && dp_pctree_hops >= 3 && params.fork_depth >= 3 && pctree_row_lim >= 3) {
                                int nq3 = 0;
                                // kind 5: top3_next[0][c] -> top3_grand[c][0..1] (row=2)
                                // kind 6: next2[si] -> next3[si] + dp_fork_alt2[si][2] (row=si+3)
                                for (int c = 0; c < 2 && nq3 < 8; ++c) {
                                    if (dp_top3_next[0][c] >= 0 && dp_top3_next[0][c] < VOCAB_SIZE) {
                                        q_rows[nq3] = 2; q_par[nq3] = dp_top3_next[0][c]; q_kind[nq3] = 5; q_slot[nq3] = c; ++nq3;
                                    }
                                }
                                for (int si = 0; si < std::min({n_mtp, 2, pctree_row_lim - 3}) && nq3 < 8; ++si) {
                                    if (next2[si] >= 0 && next2[si] < VOCAB_SIZE &&
                                        gaps1[B + si] >= dp_pctree_hop_gap) {
                                        q_rows[nq3] = si + 3; q_par[nq3] = next2[si]; q_kind[nq3] = 6; q_slot[nq3] = si; ++nq3;
                                    }
                                }
                                if (nq3 > 0) {
                                    int32_t o1[8], o2[8]; float og[8], ol[8];
                                    if (!cuda_ok(dspark.query_pctree_markov(nq3, q_rows, q_par, o1, og, o2, ol, comm, stream),
                                                 "dspark.query_pctree_markov(dp_k322_r3)"))
                                        return false;
                                    for (int k = 0; k < nq3; ++k) {
                                        const int si = q_slot[k];
                                        if (q_kind[k] == 5) {
                                            dp_top3_grand[si][0] = o1[k];
                                            dp_top3_grand[si][1] = (o2[k] != o1[k]) ? o2[k] : -1;
                                            dp_top3_grand_gap[si] = og[k];
                                        } else if (q_kind[k] == 6) {
                                            next3[si] = o1[k];
                                            if (si < B) gaps1[2 * B + si] = og[k];
                                            if ((chain1_len > 0 || slots_n > B) && si < slots_n) gaps_merged[2 * slots_n + si] = og[k];
                                            if (o2[k] >= 0 && o2[k] < VOCAB_SIZE && o2[k] != o1[k]) {
                                                dp_fork_alt2[si][2] = o2[k];
                                                dp_fork_alt2_gap[si][2] = og[k];
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            int32_t q_rows[8], q_par[8], q_slot[8];
                            int nq = 0, start_hop = 0;
                            double r_pc = 1.0;
                            for (int i = 0; i < std::min({n_mtp, 4, pctree_row_lim - 1}) && nq < 8; ++i) {
                                const double qi = std::clamp(double(p_step_arr[i]), 0.01, 0.99);
                                const double g = std::clamp(double(top2_gap[i]), 0.0, 10.0);
                                const double run = 1.0 / (1.0 + std::exp(0.3907 - 0.6926 * std::log(qi / (1.0 - qi)) + 0.1561 * g));
                                const double pf = r_pc * (1.0 - qi) * run * fork_gain_scale;
                                if (top2_tok[i] >= 0 && top2_tok[i] < VOCAB_SIZE && top2_tok[i] != dsp[i] &&
                                    top2_next[i] < 0 && pf >= dp_pctree_min_p && (i + 1) < pctree_row_lim) {
                                    q_rows[nq] = i + 1; q_par[nq] = top2_tok[i]; q_slot[nq] = i; ++nq;
                                }
                                r_pc *= double(p_step_arr[i]);
                            }
                            if (nq == 0 && dp_pctree_hops >= 2 && params.fork_depth >= 2) {
                                start_hop = 1;
                                for (int i = 0; i < std::min({n_mtp, 4, pctree_row_lim - 2}) && nq < 8; ++i) {
                                    if (top2_next[i] >= 0 && top2_next[i] < VOCAB_SIZE &&
                                        next2[i] < 0 && gaps1[i] >= dp_pctree_hop_gap) {
                                        q_rows[nq] = i + 2; q_par[nq] = top2_next[i]; q_slot[nq] = i; ++nq;
                                    }
                                }
                            }
                            int32_t* next_arr[3] = {top2_next, next2, next3};
                            for (int h = start_hop; h < dp_pctree_hops && h < params.fork_depth && nq > 0; ++h) {
                                int32_t o1[8], o2[8]; float og[8], ol[8];
                                if (!cuda_ok(dspark.query_pctree_markov(nq, q_rows, q_par, o1, og, o2, ol, comm, stream),
                                             "dspark.query_pctree_markov(dp)"))
                                    return false;
                                int nq_next = 0;
                                for (int k = 0; k < nq; ++k) {
                                    const int si = q_slot[k];
                                    next_arr[h][si] = o1[k];
                                    if (si >= 0 && si < dp_tree::kMaxM && h < tree_spec::kMaxForkChain &&
                                        o2[k] >= 0 && o2[k] < VOCAB_SIZE && o2[k] != o1[k]) {
                                        dp_fork_alt2[si][h] = o2[k];
                                        dp_fork_alt2_gap[si][h] = og[k];
                                    }
                                    if (si < B) gaps1[h * B + si] = og[k];
                                    if ((chain1_len > 0 || slots_n > B) && si < slots_n)
                                        gaps_merged[h * slots_n + si] = og[k];
                                    if (h + 1 < dp_pctree_hops && q_rows[k] + 1 < pctree_row_lim && og[k] >= dp_pctree_hop_gap && o1[k] >= 0 && nq_next < 8) {
                                        q_rows[nq_next] = q_rows[k] + 1;
                                        q_par[nq_next] = o1[k];
                                        q_slot[nq_next] = si;
                                        ++nq_next;
                                    }
                                }
                                nq = nq_next;
                            }
                        }
                    }

                    static const int dp_max_m_cfg = []() {
                        const char* v = std::getenv("DSV41_B1_DP_MAX_M");
                        if (v && *v) return std::clamp(std::atoi(v), 1, dp_tree::kMaxM);
                        const char* c2 = std::getenv("DSV41_W73_DRAFT_CHAIN2");
                        return (c2 && *c2 && std::atoi(c2) != 0) ? 30 : 16;
                    }();
                    dp_tree::DpInput dinp{};
                    dinp.anchor_token = anchor;
                    dinp.max_nodes = std::max(1, std::min({limit + 1, dp_max_m_cfg, dp_tree::kMaxM, MAX_VERIFY_ROWS}));
                    dinp.max_depth = std::max(0, std::min(dp_tree::kMaxM - 1, cfg.max_seq_len - 1 - pos));
                    dinp.vocab = VOCAB_SIZE;
                    dinp.eos_token = params.ignore_eos ? -1 : params.eos_token_id;
                    dinp.allow_eos = params.ignore_eos;
                    dinp.n_mtp = n_mtp;
                    dinp.fork_gain_scale = float(fork_gain_scale);
                    dinp.enable_forks = (params.fork_depth >= 1);
                    dinp.enable_fork_chain = (params.fork_depth >= 2);
                    const int gstride = (chain1_len > 0 || slots_n > B) ? slots_n : B;
                    for (int j = 0; j < dp_tree::kMaxM; ++j) {
                        dinp.top3_tok[j] = -1; dinp.top3_gap[j] = 10.0f;
                        dinp.top3_next[j][0] = -1; dinp.top3_next[j][1] = -1; dinp.top3_next_gap[j] = 10.0f;
                        dinp.fork_alt2_next[j][0] = -1; dinp.fork_alt2_next[j][1] = -1; dinp.fork_alt2_next_gap[j] = 10.0f;
                    }
                    for (int j = 0; j < n_mtp; ++j) {
                        dinp.dsp[j] = dsp[j];
                        dinp.p_step[j] = p_step_arr[j];
                        dinp.top2_tok[j] = top2_tok[j];
                        dinp.top2_gap[j] = top2_gap[j];
                        dinp.top3_tok[j] = dp_top3_tok[j];
                        dinp.top3_gap[j] = dp_top3_gap[j];
                        dinp.top3_next[j][0] = dp_top3_next[j][0];
                        dinp.top3_next[j][1] = dp_top3_next[j][1];
                        dinp.top3_next_gap[j] = dp_top3_next_gap[j];
                        dinp.fork_alt2_next[j][0] = dp_fork_alt2_next[j][0];
                        dinp.fork_alt2_next[j][1] = dp_fork_alt2_next[j][1];
                        dinp.fork_alt2_next_gap[j] = dp_fork_alt2_next_gap[j];
                        dinp.fork_next[j][0] = top2_next[j];
                        dinp.fork_next[j][1] = next2[j];
                        dinp.fork_next[j][2] = next3[j];
                        for (int d = 0; d < 3; ++d) {
                            dinp.fork_gap[j][d] = gaps_all[d * gstride + j];
                            dinp.fork_alt2[j][d] = dp_fork_alt2[j][d];
                            dinp.fork_alt2_gap[j][d] = dp_fork_alt2_gap[j][d];
                        }
                    }
                    for (int c = 0; c < 2; ++c) {
                        dinp.top3_grand[c][0] = dp_top3_grand[c][0];
                        dinp.top3_grand[c][1] = dp_top3_grand[c][1];
                        dinp.top3_grand_gap[c] = dp_top3_grand_gap[c];
                    }

                    int32_t dp_sam_buf[6][dp_tree::kMaxM];
                    int n_sc = 0;
                    const int sam_mid = (cf_gate_k >= 2 && cf_gate_k <= n_mtp)
                        ? cf_gate_k : std::min(n_mtp, 4);
                    if (params.use_dual_sam) {
                        sam_hist.resize(host_seq.size());
                        sam_hist.push_back(anchor);
                        int m0 = 0;
                        const int k0 = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                                        dp_sam_buf[n_sc], dp_tree::kMaxM - 1, &m0);
                        if (k0 > 0 && m0 >= 3 && n_sc < 6) {
                            dinp.sam_chains[n_sc] = {0, dp_sam_buf[n_sc], k0, m0, true, false};
                            ++n_sc;
                        }
                        if (sam_mid >= 2 && n_sc < 6) {
                            for (int j = 0; j < sam_mid; ++j) sam_hist.push_back(dsp[j]);
                            int m1 = 0;
                            const int k1 = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                                            dp_sam_buf[n_sc], dp_tree::kMaxM - 1, &m1);
                            if (k1 > 0 && m1 >= 3) {
                                dinp.sam_chains[n_sc] = {sam_mid, dp_sam_buf[n_sc], k1, m1, true, false};
                                ++n_sc;
                            }
                        }
                        const int a_len = std::min(n_mtp, 7);
                        if (a_len >= 2 && a_len != sam_mid && n_sc < 6) {
                            sam_hist.resize(host_seq.size());
                            sam_hist.push_back(anchor);
                            for (int j = 0; j < a_len; ++j) sam_hist.push_back(dsp[j]);
                            int m2 = 0;
                            const int k2 = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                                            dp_sam_buf[n_sc], dp_tree::kMaxM - 1, &m2);
                            if (k2 > 0 && m2 >= 3) {
                                dinp.sam_chains[n_sc] = {a_len, dp_sam_buf[n_sc], k2, m2, true, false};
                                ++n_sc;
                            }
                        }
                        const int b_len = std::min(n_mtp, 11);
                        if (b_len >= 9 && b_len != sam_mid && b_len != a_len && n_sc < 6) {
                            sam_hist.resize(host_seq.size());
                            sam_hist.push_back(anchor);
                            for (int j = 0; j < b_len; ++j) sam_hist.push_back(dsp[j]);
                            int m3 = 0;
                            const int k3 = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                                            dp_sam_buf[n_sc], dp_tree::kMaxM - 1, &m3);
                            if (k3 > 0 && m3 >= 3) {
                                dinp.sam_chains[n_sc] = {b_len, dp_sam_buf[n_sc], k3, m3, true, false};
                                ++n_sc;
                            }
                        }
                    }
                    const auto* dp_lex = tree_spec_enabled() && sam_ready ? &sam_corpus :
                        (b1 && params.use_dual_sam ? b1_corpus.get() : nullptr);
                    if (dp_lex && n_sc < 6) {
                        tree_sam_hist.resize(host_seq.size());
                        tree_sam_hist.push_back(anchor);
                        const int keep_p = std::min(n_mtp, sam_mid > 0 ? sam_mid : B);
                        if (keep_p > 0 && n_sc < 6) {
                            slot_sam::Hit h = sam_session.query(
                                *dp_lex, tree_sam_hist.data(), (int)tree_sam_hist.size(),
                                dsp, keep_p, 3, dp_sam_buf[n_sc], dp_tree::kMaxM - 1);
                            if (h.run > 0 && h.length >= 4) {
                                dinp.sam_chains[n_sc] = {keep_p, dp_sam_buf[n_sc], h.run, h.length, h.unique, h.source == 1};
                                ++n_sc;
                            }
                        }
                        if (n_sc < 6) {
                            slot_sam::Hit rh = sam_session.query(
                                *dp_lex, tree_sam_hist.data(), (int)tree_sam_hist.size(),
                                nullptr, 0, 4, dp_sam_buf[n_sc], 8);
                            if (rh.run >= 2 && (rh.unique || rh.length >= 5)) {
                                dinp.sam_chains[n_sc] = {0, dp_sam_buf[n_sc], rh.run, rh.length, rh.unique, rh.source == 1};
                                ++n_sc;
                            }
                        }
                    }
                    dinp.n_sam_chains = n_sc;
                    // Wave 73-v2 adaptive M cap: keep low-confidence Prose steps inside the
                    // TileW=8 single-tile MoE sweet spot (M <= DSV41_B1_DP_PROSE_MAX_M, default 8),
                    // while unlocking full M <= DSV41_B1_DP_MAX_M (default 16) on Code/Struct bursts!
                    static const int dp_prose_max_m_cfg = []() {
                        const char* v = std::getenv("DSV41_B1_DP_PROSE_MAX_M");
                        return (v && *v) ? std::clamp(std::atoi(v), 1, dp_tree::kMaxM) : 8;
                    }();
                    bool has_strong_sam = false;
                    bool has_ultra_sam = false;
                    for (int sc = 0; sc < n_sc; ++sc) {
                        if (dinp.sam_chains[sc].match_len >= 5 ||
                            (dinp.sam_chains[sc].unique && dinp.sam_chains[sc].match_len >= 4)) {
                            has_strong_sam = true;
                        }
                        if (dinp.sam_chains[sc].n >= 12 &&
                            (dinp.sam_chains[sc].match_len >= 6 ||
                             (dinp.sam_chains[sc].unique && dinp.sam_chains[sc].match_len >= 5))) {
                            has_ultra_sam = true;
                        }
                    }
                    const bool allow_burst_m = (cf_gate_k >= 5) || has_strong_sam || dp_high_conf_burst;
                    const bool allow_ultra_m = w73_c2_ran || has_ultra_sam ||
                        (p_step_arr[0] >= 0.93f && n_mtp >= 10 && cf_surv_step && cf[9] >= 0.35f);
                    if (!allow_burst_m) {
                        dinp.max_nodes = std::min(dinp.max_nodes, dp_prose_max_m_cfg);
                    } else if (!allow_ultra_m) {
                        dinp.max_nodes = std::min(dinp.max_nodes, 16);
                    }
                    static const float dp_alpha_sib = []() {
                        const char* v = std::getenv("DSV41_B1_DP_ALPHA_SIB");
                        return (v && *v) ? float(std::atof(v)) : 1.0f;
                    }();
                    static const float dp_top2_scale = []() {
                        const char* v = std::getenv("DSV41_B1_DP_TOP2_SCALE");
                        return (v && *v) ? std::clamp(float(std::atof(v)), 0.1f, 2.0f) : 0.60f;
                    }();
                    static const bool dp_spec_incl_draft = []() {
                        const char* v = std::getenv("DSV41_B1_SPEC_INCLUDES_DRAFT");
                        return !(v && *v && std::atoi(v) == 0);
                    }();
                    static const bool dp_row_ms_incl_draft = []() {
                        const char* v = std::getenv("DSV41_B1_DP_ROW_MS_INCL_DRAFT");
                        if (v && *v) return std::atoi(v) != 0;
                        const char* sv = std::getenv("DSV41_B1_SPEC_INCLUDES_DRAFT");
                        if (sv && *sv) return std::atoi(sv) != 0;
                        return false;
                    }();
                    const float base_draft_ms = (unified_cm.draft_ms > 0.f) ? unified_cm.draft_ms : 2.9f;
                    dinp.draft_ms = base_draft_ms + (b1_second ? draft_chain_pass_ms : 0.0f);
                    dinp.alpha_sib = dp_alpha_sib;
                    dinp.top2_scale = dp_top2_scale;
                    static const struct DpRowMsCfg {
                        bool custom = false;
                        int parsed_n = 0;
                        float ms[dp_tree::kMaxM] = {};
                        DpRowMsCfg() {
                            const char* e = std::getenv("DSV41_B1_DP_SPEC_ROW_MS");
                            if (e && *e) {
                                int n = 0;
                                const char* p = e;
                                bool ok = true;
                                while (n < dp_tree::kMaxM && *p) {
                                    char* end = nullptr;
                                    const float val = std::strtof(p, &end);
                                    if (end == p) { ok = false; break; }
                                    ms[n++] = val;
                                    if (*end == ',') p = end + 1;
                                    else if (*end == '\0') p = end;
                                    else { ok = false; break; }
                                }
                                if (ok && n >= 8) {
                                    custom = true;
                                    parsed_n = n;
                                    const float slope = (n >= 16) ? 0.90f : 2.10f;
                                    for (int i = n; i < dp_tree::kMaxM; ++i)
                                        ms[i] = ms[n - 1] + float(i - (n - 1)) * slope;
                                }
                            }
                        }
                    } dp_row_ms_cfg;
                    for (int m = 1; m <= dp_tree::kMaxM; ++m) {
                        float vm;
                        if (dp_row_ms_cfg.custom) {
                            vm = dp_row_ms_cfg.ms[m - 1];
                        } else {
                            const int ci = std::min(m - 1, DSPARK_MAX_BLOCK - 1);
                            vm = cf_step_ms[ci];
                            if (m - 1 > DSPARK_MAX_BLOCK - 1)
                                vm += float(m - 1 - (DSPARK_MAX_BLOCK - 1)) * 0.90f;
                        }
                        const bool sub_draft = dp_row_ms_cfg.custom ? dp_row_ms_incl_draft : dp_spec_incl_draft;
                        if (sub_draft && vm > base_draft_ms + 1.0f)
                            vm -= base_draft_ms;
                        dinp.verify_ms[m] = vm;
                    }

                    tree_spec::Plan dp_plan = dp_tree::build_optimal_dp_tree(dinp);
                    if (dp_plan.n >= 1 && dp_plan.n <= MAX_VERIFY_ROWS) {
                        M = dp_plan.n;
                        for (int i = 0; i < M; ++i) {
                            hs.tokens[i] = dp_plan.tokens[i];
                            hs.parent[i] = dp_plan.parent[i];
                            hs.positions[i] = pos + dp_plan.positions_rel[i];
                            hs.anc_mask[i] = dp_plan.anc_mask[i];
                            hs.anc_mask_hi[i] = dp_plan.anc_mask_hi[i];
                        }
                        step_primary = dp_plan.primary_len;
                        step_plan_rate = dp_plan.expected_tok_per_ms;
                        if (metrics) {
                            metrics->fork_rows += dp_plan.num_forks + dp_plan.num_fork_ext;
                            if (dp_plan.sam_used) metrics->sam_hits++;
                        }
                        dp_tree_handled = true;
                    }
                }
                const bool use_cal = b1_cal && cf_surv_step && slots_n <= 15;
                auto calibrate = [&](draft_width::Shape& s) {
                    double prev = 1.;
                    for (int j = 0; j < slots_n; ++j) {
                        const double surv = std::clamp(double(cf[j]), 0., prev);
                        const double q = prev > 0. ? surv / prev : 0.;
                        const double c = std::clamp(q, .01, .99);
                        const double g = std::clamp(double(top2_gap[j]), 0., 10.);
                        const double runner = s.branch_value[j] > 0. ?
                            .75 / (1. + std::exp(.3907 - .6926 * std::log(c/(1.-c)) + .1561 * g)) : 0.;
                        s.primary_prob[j] = q;
                        s.branch_value[j] = (1. - q) * runner;
                        prev = surv;
                    }
                };
                if (!dp_tree_handled) {
                if (adaptive) {
                    auto shape = draft_width::choose_n(
                        cf, dsp, top2_tok, top2_gap, VOCAB_SIZE, min_draft, limit,
                        std::min(slots_n, DSPARK_MAX_DRAFT));
                    if (cf_gate_k >= 0) {
                        const int cap = std::min({limit, slots_n, max_draft, draft_width::max_slots});
                        shape.primary = std::clamp(cf_gate_k, 0, cap);
                        shape.branch = -1;
                        shape.reach = use_cal && shape.primary ? cf[shape.primary - 1] : 1.;
                        if (cf_gate_rate > 0.0f) shape.rate = cf_gate_rate;
                        if (use_cal) calibrate(shape);
                        else for (int i = 0; i < draft_width::max_slots; ++i) {
                            shape.branch_value[i] = 0.0;
                            shape.primary_prob[i] = 0.0;
                        }
                    }
                    step_primary = shape.primary;
                    step_plan_rate = shape.rate;
                    for (int i = 0; i < shape.primary; ++i) add_tree_child(M - 1, dsp[i]);

                    const int room = limit - shape.primary - int(shape.branch >= 0);
                    // Wave 15-B: keep CopySam/Dual-SAM tail extension active
                    // when the CF-MLP ratio gate chooses the primary width so
                    // code/JSON repeated spans still reach 120-170+ tok/s.
                    if (params.use_dual_sam && shape.primary >= 2 && room > 0) {
                        const double b1_sam_t0 = b1_server_trace ? now_ms() : 0.0;
                        sam_hist.resize(host_seq.size());
                        sam_hist.insert(sam_hist.end(), hs.tokens, hs.tokens + M);
                        if (b1_server_trace) b1_r_sam += now_ms() - b1_sam_t0;
                        int32_t suffix[MAX_VERIFY_ROWS];
                        int match = 0;
                        const int n = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                                       suffix, max_draft - shape.primary, &match);
                        static_assert(DSPARK_MAX_BLOCK >= 16);
                        const float* sam_step_ms =
                            (w57_sam_price() && (use_cal || cf_gate_k >= 0)) ? cf_step_ms : nullptr;
                        int take = draft_width::extension_n(
                            n, match, room, shape, suffix, dsp, top2_tok, slots_n, sam_step_ms);
                        if (params.max_draft > 15) {
                            const int count = draft_width::copy_room(shape, match, take, wide_cap);
                            if (count > 0) {
                                int32_t copy[MAX_VERIFY_ROWS];
                                int matches = 0;
                                const int copied = dual_sam.propose(sam_hist.data(), (int)sam_hist.size(),
                                                                    copy, count, &matches);
                                if (copied == count && matches >= match) {
                                    std::copy_n(copy, count, suffix);
                                    take = count;
                                }
                            }
                        }
                        for (int i = 0; i < take; ++i) add_tree_child(M - 1, suffix[i]);
                        b1_dual = take;
                        if (take && metrics) metrics->sam_hits++;
                    }
                    // The parent of proposal i is row i, even after adding a suffix.
                    if (shape.branch >= 0) add_tree_child(shape.branch, top2_tok[shape.branch]);

                    // Calibrated low-cost extra Top-2 rescue leaf at uncertain
                    // early positions (0/1) when the chosen shape left that
                    // slot unbranched. Capped at two rows and gated to keep the
                    // prose tree wide enough for runner-up continuations.
                    static const bool fork2_enabled = []() {
                        const char* v = std::getenv("DSV41_FORK2_ENABLE");
                        return !v || std::atoi(v) != 0;
                    }();
                    if (fork2_enabled && cf_gate_k < 0 && params.fork_depth >= 1 && max_draft >= 3) {
                        int added = 0;
                        const int bmax = std::min(2, shape.primary);
                        for (int b = 0; b < bmax && added < 2; ++b) {
                            if (shape.branch == b) continue;
                            if (cf[b] < 0.30f || cf[b] > 0.72f) continue;
                            if (top2_tok[b] < 0 || top2_tok[b] >= VOCAB_SIZE) continue;
                            if (top2_tok[b] == dsp[b]) continue;
                            if (top2_gap[b] >= 1.5f) continue;
                            if (M >= std::min(10, MAX_VERIFY_ROWS)) break;
                            const int child = add_tree_child(b, top2_tok[b]);
                            if (child > b) ++added;
                        }
                    }
                } else {
                    int k_dsp = 0;
                    int maxk1 = std::min(limit, slots_n);
                    const int step_min_draft = std::min(min_draft, maxk1);
                    if (cf_gate_k >= 0) {
                        const int cap = std::min({maxk1, slots_n, limit, draft_width::max_slots});
                        k_dsp = std::clamp(cf_gate_k, 0, cap);
                    } else {
                        // GB10 f(M) hardware-optimal marginal throughput break-even ramp:
                        // Each extra verify row streams ~4.3 ms of routed MXFP4 experts on 273 GB/s LPDDR5X.
                        // High-confidence C++/UE5 bursts (cf >= 0.55) draft all 7 tokens unhindered, while high-entropy
                        // thinking/JSON steps prune doomed low-survival tail slots 2..6 instead of burning dead MoE DRAM!
                        static constexpr float kSlotRamp[8] = {0.00f, 0.00f, 0.03f, 0.07f, 0.11f, 0.15f, 0.19f, 0.23f};
                        float cum_surv = 1.0f;
                        const float min_cum = params.confidence_threshold * 0.42f;
                        for (int i = 0; i < maxk1; ++i) {
                            cum_surv *= cf[i];
                            const float ramp_i = i < 8 ? kSlotRamp[i] : (kSlotRamp[7] + 0.04f * float(i - 7));
                            const float th_i = params.confidence_threshold + ramp_i;
                            if (i < step_min_draft || (cf[i] >= th_i && (i < 2 || cum_surv >= min_cum))) {
                                k_dsp = i + 1;
                            } else {
                                break;
                            }
                        }
                    }
                    step_primary = k_dsp;
                    {
                        const auto kshape = draft_width::choose_n(
                            cf, dsp, top2_tok, top2_gap, VOCAB_SIZE, min_draft,
                            std::min(limit, slots_n), std::min(slots_n, DSPARK_MAX_DRAFT));
                        step_plan_rate = (cf_gate_k >= 0 && cf_gate_rate > 0.0f)
                                             ? (double)cf_gate_rate : kshape.rate;
                    }
                    int cur_p = 0;
                    for (int i = 0; i < k_dsp; ++i) {
                        cur_p = add_tree_child(cur_p, dsp[i]);
                        if (cur_p < 0) break;
                    }
                    int k_primary = M - 1;

                    // Zero-cost Dual-SAM tail extension on primary DSpark chain (full up to 15 draft tokens = M<=16!)
                    // Wave 15-B: stays active with the CF-MLP ratio gate.
                    bool sam_extended = false;
                    const int tree_cap = std::min(16, MAX_VERIFY_ROWS);
                    if (params.use_dual_sam && k_primary >= 2 && M < tree_cap) {
                        const double b1_sam_t0 = b1_server_trace ? now_ms() : 0.0;
                        sam_hist.resize(host_seq.size());
                        for (int i = 0; i <= k_primary; ++i) sam_hist.push_back(hs.tokens[i]);
                        if (b1_server_trace) b1_r_sam += now_ms() - b1_sam_t0;
                        int32_t sam_ext[24];
                        int room_ext = std::min(limit - k_primary, tree_cap - M);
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
                    if (!sam_extended && cf_gate_k < 0 && max_draft >= 4 && M < branch_tree_cap) {
                        const int cand_lim = std::min({maxk1, k_dsp + 1, 4, slots_n});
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
                }
                if(params.verify_cut && cfg.num_layers==NUM_LAYERS && temperature==0) {
                    // Only consult preceding *reached* proposals. A decision
                    // for j uses confidence / margin for positions 1..j-1,
                    // never j, a sibling's score, nor the outcome of verify.
                    const auto causal=draft_width::choose_n(cf,dsp,top2_tok,top2_gap,VOCAB_SIZE,0,slots_n,std::min(slots_n,DSPARK_MAX_DRAFT));
                    double prefix=1;
                    for(int j=1;j<M && j<=slots_n;++j){
                        if(j>=3 && prefix<.10){cut=j;break;}
                        if(hs.parent[j]!=j-1 || hs.tokens[j]!=dsp[j-1])break;
                        if (use_cal) prefix = cf[j-1];
                        else prefix*=causal.primary_prob[j-1];
                    }
                }
                // A batch-only sam_ready on rank zero must never enable solo grafts.
                const auto* lex = tree_spec_enabled() && sam_ready ? &sam_corpus :
                    (b1 && params.use_dual_sam ? b1_corpus.get() : nullptr);
                if (lex && M < MAX_VERIFY_ROWS) {
                    static const int slot_sam_merge = []() {
                        const char* v = std::getenv("DSV41_SLOT_SAM_MERGE");
                        return (v && *v) ? std::atoi(v) : 1;
                    }();
                    if (slot_sam_merge > 0) {
                        const int before_slot = M;
                        const int cap_sam = std::min({limit + 1, 16, MAX_VERIFY_ROWS,
                            tree_spec_enabled() ? 16 : M + b1_slot_rows});
                        tree_sam_hist.resize(host_seq.size());
                        tree_sam_hist.push_back(anchor);
                        int32_t sam_cont[16];
                        // 1) Try lexical Slot-SAM tail extension beyond the CF-MLP primary chain.
                        const int keep_pri = std::min(step_primary, B);
                        const int cont_cap = std::max(0, cap_sam - M);
                        if (cont_cap > 0 && keep_pri > 0) {
                            slot_sam::Hit hit = sam_session.query(
                                *lex, tree_sam_hist.data(), (int)tree_sam_hist.size(),
                                dsp, keep_pri, 3, sam_cont, cont_cap);
                            if (hit.run > 0 && hit.length >= 4) {
                                int cur_p = keep_pri;
                                if (cur_p < M && hs.positions[cur_p] == pos + keep_pri) {
                                    for (int j = 0; j < hit.run && M < cap_sam; ++j) {
                                        if (sam_cont[j] < 0 || sam_cont[j] >= VOCAB_SIZE) break;
                                        if (!params.ignore_eos && sam_cont[j] == params.eos_token_id) break;
                                        cur_p = add_tree_child(cur_p, sam_cont[j]);
                                        if (cur_p < 0) break;
                                    }
                                    if (metrics) metrics->sam_hits++;
                                }
                            }
                        }
                        // 2) Also try root-anchored lexical Slot-SAM (keep=0) for identifier-rebound
                        //    branches sharing prefix with MTP or providing a parallel branch.
                        if (M < cap_sam) {
                            slot_sam::Hit rhit = sam_session.query(
                                *lex, tree_sam_hist.data(), (int)tree_sam_hist.size(),
                                nullptr, 0, 4, sam_cont, std::min(6, cap_sam - M));
                            if (rhit.run >= 2 && (rhit.unique || rhit.length >= 6)) {
                                int cur_p = 0;
                                for (int j = 0; j < rhit.run && M < cap_sam; ++j) {
                                    if (sam_cont[j] < 0 || sam_cont[j] >= VOCAB_SIZE) break;
                                    if (!params.ignore_eos && sam_cont[j] == params.eos_token_id) break;
                                    cur_p = add_tree_child(cur_p, sam_cont[j]);
                                    if (cur_p < 0) break;
                                }
                                if (metrics) metrics->sam_hits++;
                            }
                        }
                        b1_slot_added = M - before_slot;
                    }
                }
                if(params.fork_depth>0) {
                    // Wave 66 PCTree: fill missing depth-1..2 continuations on demand
                    // when rows=5 ran active_paths=1 (62.3% of all steps in wave65_r4!).
                    static const bool pctree_on = []() {
                        const char* v = std::getenv("DSV41_PCTREE_ENABLE");
                        return v && *v && std::atoi(v) != 0;
                    }();
                    static const int pctree_hops = []() {
                        const char* v = std::getenv("DSV41_PCTREE_MAX_HOPS");
                        return (v && *v) ? std::max(1, std::min(3, std::atoi(v))) : 2;
                    }();
                    static const double pctree_min_p = []() {
                        const char* v = std::getenv("DSV41_PCTREE_MIN_P");
                        return (v && *v) ? std::atof(v) : 0.08;
                    }();
                    static const double w70_pc_low_ema = []() {
                        const char* v = std::getenv("DSV41_W70_PCTREE_LOW_EMA");
                        return (v && *v) ? std::atof(v) : 2.4;
                    }();
                    static const double w70_pc_mid_ema = []() {
                        const char* v = std::getenv("DSV41_W70_PCTREE_MID_EMA");
                        return (v && *v) ? std::atof(v) : 2.8;
                    }();
                    static const double w70_pc_hi_ema = []() {
                        const char* v = std::getenv("DSV41_W70_PCTREE_HI_EMA");
                        return (v && *v) ? std::atof(v) : 3.2;
                    }();
                    int eff_pctree_hops = pctree_hops;
                    if (w70_pctree_adapt_enabled()) {
                        const double conf0 = (slots_n > 0) ? double(cf[0]) : 0.0;
                        if (w70_ema_accept < w70_pc_low_ema || conf0 < 0.45) {
                            eff_pctree_hops = 0;
                        } else if (w70_ema_accept < w70_pc_mid_ema || conf0 < 0.55) {
                            eff_pctree_hops = std::min(pctree_hops, 1);
                        } else if (w70_ema_accept < w70_pc_hi_ema) {
                            eff_pctree_hops = std::min(pctree_hops, 2);
                        }
                    }
                    if (pctree_on && !b1_second && eff_pctree_hops > 0 && !used_carry && step_used_dspark && M < 16 &&
                        dspark.last_cf_nd() > 0) {
                        int32_t q_rows[8], q_par[8], q_slot[8];
                        int nq = 0;
                        int start_hop = 0;
                        double r_pc = 1.0;
                        for (int i = 0; i < std::min({step_primary, 4, slots_n - 1}) && nq < 8; ++i) {
                            const double surv_i = std::clamp(double(cf[i]), 0.0, r_pc);
                            const double qi = r_pc > 0.0 ? surv_i / r_pc : 0.0;
                            const double c = std::clamp(qi, 0.01, 0.99);
                            const double g = std::clamp(double(top2_gap[i]), 0.0, 10.0);
                            const double run = 1.0 / (1.0 + std::exp(0.3907 - 0.6926 * std::log(c / (1.0 - c)) + 0.1561 * g));
                            const double pf = r_pc * (1.0 - qi) * run * fork_gain_scale;
                            if (top2_tok[i] >= 0 && top2_tok[i] < VOCAB_SIZE && top2_tok[i] != dsp[i] &&
                                top2_next[i] < 0 && pf >= pctree_min_p && (i + 1) < slots_n) {
                                q_rows[nq] = i + 1; q_par[nq] = top2_tok[i]; q_slot[nq] = i; ++nq;
                            }
                            r_pc = surv_i;
                        }
                        if (nq == 0 && eff_pctree_hops >= 2 && params.fork_depth >= 2) {
                            // Wave 70: if DSV41_W70_PCTREE_FUSE1 already populated hop-1 top2_next
                            // inside draft_block5, advance directly to hop-2 queries.
                            start_hop = 1;
                            for (int i = 0; i < std::min({step_primary, 4, slots_n - 2}) && nq < 8; ++i) {
                                if (top2_next[i] >= 0 && top2_next[i] < VOCAB_SIZE &&
                                    next2[i] < 0 && gaps1[i] >= 1.2f) {
                                    q_rows[nq] = i + 2; q_par[nq] = top2_next[i]; q_slot[nq] = i; ++nq;
                                }
                            }
                        }
                        int32_t* next_arr[3] = {top2_next, next2, next3};
                        for (int h = start_hop; h < eff_pctree_hops && h < params.fork_depth && nq > 0; ++h) {
                            int32_t o1[8], o2[8]; float og[8], ol[8];
                            if (!cuda_ok(dspark.query_pctree_markov(nq, q_rows, q_par, o1, og, o2, ol, comm, stream),
                                         "dspark.query_pctree_markov"))
                                return false;
                            int nq_next = 0;
                            for (int k = 0; k < nq; ++k) {
                                const int si = q_slot[k];
                                next_arr[h][si] = o1[k];
                                if (!used_carry && si < B) gaps1[h * B + si] = og[k];
                                if (h + 1 < eff_pctree_hops && q_rows[k] + 1 < slots_n && og[k] >= 1.2f && o1[k] >= 0 && nq_next < 8) {
                                    q_rows[nq_next] = q_rows[k] + 1;
                                    q_par[nq_next] = o1[k];
                                    q_slot[nq_next] = si;
                                    ++nq_next;
                                }
                            }
                            nq = nq_next;
                        }
                    }
                    fork_first_added = M;
#include "fork.inl"
                    if (metrics) metrics->fork_rows += M - fork_first_added;
                }
                } // !dp_tree_handled

                if (step_plan_rate > 0.0) {
                    last_plan_rate = last_plan_rate > 0.0
                        ? 0.8 * last_plan_rate + 0.2 * step_plan_rate
                        : step_plan_rate;
                    if (!used_carry && step_used_dspark) {
                        const int mp = std::clamp(step_primary, 0, DSPARK_MAX_BLOCK - 1);
                        const double verify_ms_used = (cf_gate_k >= 0 || b1_cal)
                            ? (double)cf_step_ms[mp]
                            : (double)(draft_width::base_ms + draft_width::extra_ms[std::min(mp, draft_width::max_slots)]);
                        static const int spec_incl_draft_mode = []() {
                            const char* v = std::getenv("DSV41_B1_SPEC_INCLUDES_DRAFT");
                            if (!v || !*v) return -1; // unset: preserve exact W64 behavior
                            return std::atoi(v) == 0 ? 0 : 1;
                        }();
                        const double E_dspark = step_plan_rate * verify_ms_used;
                        const double denom_ms = (spec_incl_draft_mode == 1)
                            ? verify_ms_used
                            : ((double)unified_cm.draft_ms + verify_ms_used);
                        const double incl_rate = dp_tree_handled
                            ? step_plan_rate
                            : (E_dspark / std::max(1.0, denom_ms));
                        last_dspark_rate_incl_draft = last_dspark_rate_incl_draft > 0.0
                            ? 0.8 * last_dspark_rate_incl_draft + 0.2 * incl_rate
                            : incl_rate;
                    }
                }
                if (metrics) metrics->draft_ms += now_ms() - td;
                } // !tree_handled
            }

            if (b1_server_trace) b1_r_draft = now_ms() - b1_draft_t0;
            const int b1_m = wide_step ? wide_M : M;
            const double b1_verify_t0 = b1_server_trace ? now_ms() : 0.0;
            const double b1_verify = b1_trace ? now_ms() : 0.;
            if (wide_step) {
                if (metrics) metrics->drafted_tokens += wide_M - 1;
                const int Mw = wide_M;
                if (Mw > WIDE_VERIFY_ROWS || pos + Mw > cfg.max_seq_len) return false;
                const double tw = now_ms();
                if (!cuda_ok(engram.prefill_record_tokens(wide_toks, pos, Mw, stream),
                             "engram.prefill_record_tokens(wide)")) return false;
                if (!cuda_ok(cudaMemcpyAsync(d_prefill_tokens, wide_toks,
                                             (size_t)Mw * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream),
                             "wide tokens H2D")) return false;
                auto pbuf = nsa_state.prefix_buffers();
                if (!pbuf.windows || !pbuf.kv_tail || !pbuf.score_tail) return false;
                if (!cuda_ok(cudaMemcpyAsync(v2ring_snap, pbuf.windows, WIDE_RING_BYTES,
                                             cudaMemcpyDeviceToDevice, stream),
                             "wide ring snapshot")) return false;
                if (!cuda_ok(cudaMemcpyAsync(v2ring_snap + WIDE_RING_BYTES, pbuf.kv_tail,
                                             WIDE_TAIL_BYTES, cudaMemcpyDeviceToDevice, stream),
                             "wide kv tail snapshot")) return false;
                if (!cuda_ok(cudaMemcpyAsync(v2ring_snap + WIDE_RING_BYTES + WIDE_TAIL_BYTES,
                                             pbuf.score_tail, WIDE_TAIL_BYTES,
                                             cudaMemcpyDeviceToDevice, stream),
                             "wide score tail snapshot")) return false;
                nsa_state.v2_verify_set_save(v2save_kv, v2save_cval, v2save_cgate,
                                             WIDE_VERIFY_ROWS);
                const bool pv_ok = prefill_v2(Mw, pos, 0, 0, true, 0,
                                              (dspark_active || dspark16_active_) ? Mw : 0,
                                              true, wide_normed);
                nsa_state.v2_verify_set_save(nullptr, nullptr, nullptr, 0);
                if (!pv_ok) return false;
                // Wave 26: tile lm_head + local top-1 in balanced <=1024-row slices so
                // wide_logits stays [WIDE_LOGITS_CHUNK, vocab_shard]. Every slice is >16 rows
                // (wide M >= 129, balanced split) so all use the same cuBLAS BF16 GEMM path.
                cudaError_t e = cudaSuccess;
                const int n_chunks = (Mw + WIDE_LOGITS_CHUNK - 1) / WIDE_LOGITS_CHUNK;
                const int chunk_base = Mw / n_chunks;
                const int chunk_rem = Mw % n_chunks;
                int chunk_off = 0;
                for (int ci = 0; ci < n_chunks; ++ci) {
                    const int ch = chunk_base + (ci < chunk_rem ? 1 : 0);
                    e = head_top1_bf16(
                        wide_normed + (size_t)chunk_off * HIDDEN_DIM, weights.lm_head_bf16_tp,
                        tp_vocab_shard(cfg.tp_size), wide_logits,
                        d_wide_top1_local + chunk_off, ch, vocab_offset, valid_rows_shard, stream);
                    if (!cuda_ok(e, "head_top1_bf16(wide)")) return false;
                    chunk_off += ch;
                }
                for (int off = 0; off < Mw; off += MAX_VERIFY_ROWS) {
                    const int ch = std::min(MAX_VERIFY_ROWS, Mw - off);
                    e = v2_allmax_top1(d_wide_top1_local + off, d_wide_top1_global + off,
                                       ch, stream);
                    if (!cuda_ok(e, "v2 allmax(wide)")) return false;
                }
                if (!cuda_ok(cudaMemcpyAsync(h_wide_top1, d_wide_top1_global,
                                             (size_t)Mw * sizeof(Top1Pair),
                                             cudaMemcpyDeviceToHost, stream),
                             "wide top1 D2H")) return false;
                const auto wide_sync = cudaStreamSynchronize(stream);
                if (!comm.check_health() || !cuda_ok(wide_sync, "wide verify sync"))
                    return false;
                if (metrics) metrics->verify_ms += now_ms() - tw;
            } else {
                hs.rows = M;
                const int drafted = M - 1;
                if (metrics) metrics->drafted_tokens += drafted;

                // 3. Target verify through captured graph (100% stock BF16 LM head + exact tree attention/compressor/engram)
                if (!engram.prepare_step_patch_tree(hs, stream)) return false;
                if (!cuda_ok(cudaMemcpyAsync(d_step, &hs, sizeof(hs), cudaMemcpyHostToDevice, stream),
                             "step state H2D")) return false;

                // A late alternate can branch off before the confidence prefix.
                // Keep the entire tree if that prefix is not shared by every tail row.
                // TMA decode MoE (M >= dec_tma_min_m) differs bitwise from the
                // scalar path; keep verify_cut on widths whose full graph and suffix
                // graph share the same MoE arithmetic. Real-weight M=6..14 cut tests
                // confirm 0 row diffs for the scalar regime.
                const bool is_filtered = is_filtered_sampling(temperature, top_p_, top_k_);
                const bool cut_safe = !(v2_enabled && v2.ring && M >= v2.dec_tma_min_m);
                const bool split = !is_filtered && M>=6 && M<=16 && cut_safe && draft_width::causal_prefix(hs.parent,M,cut);
                double split_start=0;
                if(split){
                    b1_capture = !prefix_graph[active_bank][M];
                    if(!prefix_graph[active_bank][M] && !cuda_ok(build_verify_graph(M,1),"build verify to L20"))return false;
                    split_start=now_ms();
                    touch_graph(&prefix_graph[active_bank][M]);
                    if(!cuda_ok(cudaGraphLaunch(prefix_graph[active_bank][M],stream),"verify to L20"))return false;
                    // Every surviving node has all its ancestors in [0,cut).
                    // No row is reindexed. Never commit an abandoned row.
                    if(metrics)metrics->pruned_rows+=M-cut;
                    // Split verification keeps [0,cut), with 0 < cut < M <= 16.
                    // Censored rows must not become negative calibration examples.
                    const uint64_t kept_mask = (1ull << cut) - 1;
                    fork_pruned = __builtin_popcountll(fork_mask & ~kept_mask);
                    fork_mask &= kept_mask;
                    M=cut;
                    if(!cuda_ok(cudaMemcpyAsync(&d_step->rows,&cut,sizeof(cut),
                                       cudaMemcpyHostToDevice,stream),"short verify"))return false;
                }
                static const bool b1_layer_prof = [] {
                    const char* v = std::getenv("DSV41_B1_LAYER_PROF");
                    return v && *v && std::atoi(v) != 0;
                }();
                const double tv = split?split_start:now_ms();
                if (is_filtered) {
                    if (!no_head_graph[active_bank][M]) {
                        b1_capture = true;
                        cudaError_t ge = build_verify_graph(M, 3);
                        if (!cuda_ok(ge, "build_verify_graph(no_head)")) return false;
                    }
                    touch_graph(&no_head_graph[active_bank][M]);
                    if (!cuda_ok(cudaGraphLaunch(no_head_graph[active_bank][M], stream), "cudaGraphLaunch(no_head)")) return false;
                    uint64_t r_seeds[MAX_VERIFY_ROWS];
                    uint32_t r_pos1[MAX_VERIFY_ROWS];
                    float    r_temps[MAX_VERIFY_ROWS];
                    float    r_top_ps[MAX_VERIFY_ROWS];
                    int      r_top_ks[MAX_VERIFY_ROWS];
                    for (int r = 0; r < M; ++r) {
                        r_seeds[r]  = seed;
                        r_pos1[r]   = uint32_t(hs.positions[r] + 1);
                        r_temps[r]  = temperature;
                        r_top_ps[r] = top_p_;
                        r_top_ks[r] = top_k_;
                    }
                    if (!cuda_ok(sample_head_filtered(M, r_seeds, r_pos1, r_temps, r_top_ps, r_top_ks),
                                 "verify filtered sample")) return false;
                    if (!comm.check_health()) return false;
                    if (metrics) metrics->verify_ms += now_ms() - tv;
                } else {
                    const int b1_max_pos = hs.start_pos + M - 1;
                    if (b1_layer_prof && !split && temperature <= 0.f) {
                        nsa_state.set_par_topk_hint(b1_max_pos >= 8192 ? b1_max_pos : -1);
                        cudaError_t ge = build_verify_graph(M, 0, true);
                        nsa_state.set_par_topk_hint(-1);
                        if (!cuda_ok(ge, "build_verify_graph(eager_prof)")) return false;
                    } else {
                        static const int b1_par_min = [] {
                            const char* v = std::getenv("DSV41_W65_PAR_TOPK_MIN_VIS");
                            return (v && v[0]) ? std::atoi(v) : 8192;
                        }();
                        const bool use_long_g = !split && temperature <= 0.f && (b1_max_pos + 1) >= b1_par_min;
                        cudaGraphExec_t* graphs = split ? suffix_graph[active_bank][int(temperature > 0)]
                                                        : (temperature > 0 ? noisy_graph[active_bank]
                                                                           : (use_long_g ? graph_exec_long[active_bank]
                                                                                         : graph_exec[active_bank]));
                        if (!graphs[M]) {
                            b1_capture = true;
                            nsa_state.set_par_topk_hint(use_long_g ? b1_max_pos : -1);
                            cudaError_t ge = build_verify_graph(M, split ? 2 : (use_long_g ? 4 : 0));
                            nsa_state.set_par_topk_hint(-1);
                            if (!cuda_ok(ge, "build_verify_graph")) return false;
                        }
                        touch_graph(&graphs[M]);
                        if (!cuda_ok(cudaGraphLaunch(graphs[M], stream), "cudaGraphLaunch")) return false;
                    }
                    if (!cuda_ok(cudaMemcpyAsync(h_global_top1, d_global_top1,
                                                 (size_t)M * sizeof(Top1Pair),
                                                 cudaMemcpyDeviceToHost, stream),
                                 "top1 D2H(verify)")) return false;
                    const auto verify_sync = (w57_spin_sync() && ensure_w57_sync())
                        ? w57_spin_wait_stream(stream)
                        : cudaStreamSynchronize(stream);
                    if (!comm.check_health() || !cuda_ok(verify_sync, "verify sync")) return false;
                    if (metrics) metrics->verify_ms += now_ms() - tv;
                }
            }

            if (b1_server_trace) b1_r_verify = now_ms() - b1_verify_t0;
            const double b1_done = b1_trace ? now_ms() : 0.;
            // 4. Exact greedy tree acceptance walk (100% deterministic & identical across all 3 ranks)
            int32_t* accepted_row_ids = accepted_row_ids_buf.data();
            int32_t* accepted_toks = accepted_toks_buf.data();
            int accepted_rows = 0;
            int cur_row = 0;
            accepted_row_ids[accepted_rows] = 0;
            accepted_toks[accepted_rows] = wide_step ? wide_toks[0] : hs.tokens[0];
            ++accepted_rows;
            if (wide_step) {
                while (accepted_rows < wide_M &&
                       h_wide_top1[accepted_rows - 1].token_id == wide_toks[accepted_rows]) {
                    accepted_row_ids[accepted_rows] = accepted_rows;
                    accepted_toks[accepted_rows] = wide_toks[accepted_rows];
                    ++accepted_rows;
                }
                cur_row = accepted_rows - 1;
            } else {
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
                    // Normal tree verification can also process long copies.
                    // Fork planning itself is limited to the low 16 rows.
                    if (cur_row < 64 && (fork_mask & (1ull << cur_row))) {
                        ++fork_acc_step;  // All credited rows, including reused ones.
                        if (cur_row >= fork_first_added) {
                            ++fork_new_wins;
                            if (metrics) ++metrics->fork_accepts;
                        }
                    }
                    accepted_row_ids[accepted_rows] = cur_row;
                    accepted_toks[accepted_rows] = hs.tokens[cur_row];
                    ++accepted_rows;
                }
            }
            const int a = accepted_rows - 1;
            // Wave 12-B: feed the accepted-draft count to DSV41_DRAFT_DYN
            // (5-row + linear Markov after <2 accepted drafts, 7-row + forks after).
            if (dspark_active) dspark.set_accept_feedback(a);
            if (step_used_dspark)
                w70_ema_accept = 0.85 * w70_ema_accept + 0.15 * double(accepted_rows);
            const int32_t new_anchor = wide_step ? h_wide_top1[cur_row].token_id
                                                  : h_global_top1[cur_row].token_id;

            // Match predicted mass to exactly the rows eligible for fork_acc_step.
            for (uint64_t bits = fork_mask; bits; bits &= bits - 1)
                fork_pred_step += fork_pred_by_row[__builtin_ctzll(bits)];
            if (fork_active_ema) {
                if (fork_mask != 0) {
                    fork_pred_ema = 0.92 * fork_pred_ema + fork_pred_step;
                    fork_acc_ema = 0.92 * fork_acc_ema + fork_acc_step;
                    fork_gain_scale = std::clamp((fork_acc_ema + 1.0) / (fork_pred_ema + 1.0), 0.50, 1.50);
                }
            } else {
                fork_pred_ema = 0.9 * fork_pred_ema + fork_pred_step;
                fork_acc_ema = 0.9 * fork_acc_ema + fork_acc_step;
                fork_gain_scale = std::clamp((fork_acc_ema + 0.5) / (fork_pred_ema + 0.5), 0.35, 1.35);
            }
            if (cf_fit_trace && step_used_dspark && step_cf_surv && step_cf_nd > 0 && !copy_used_step) {
                int prim_acc = 0;
                for (int j = 0; j < step_primary && (j + 1) < accepted_rows; ++j) {
                    if (accepted_row_ids[j + 1] == j + 1) ++prim_acc;
                    else break;
                }
                int b_hit = -1;
                if (prim_acc == step_primary && step_primary < step_cf_nd &&
                    step_primary < step_slots_n && accepted_rows == step_primary + 1) {
                    b_hit = (new_anchor == step_dsp[step_primary]) ? 1 : 0;
                }
                fprintf(stderr, "[CF_FIT] T=%.2f prim=%d acc=%d bhit=%d nd=%d lg=",
                        temperature, step_primary, prim_acc, b_hit, step_cf_nd);
                for (int j = 0; j < step_cf_nd; ++j)
                    fprintf(stderr, "%s%.3f", j ? "," : "", step_cf_lg[j]);
                fprintf(stderr, "\n");
            }
            if (w55_cf_cal && step_used_dspark && step_cf_surv && step_cf_nd > 0 && !copy_used_step) {
                int prim_acc = 0;
                for (int j = 0; j < step_primary && (j + 1) < accepted_rows; ++j) {
                    if (accepted_row_ids[j + 1] == j + 1) ++prim_acc;
                    else break;
                }
                float grad = 0.0f;
                const int lim_p = std::min(step_primary, step_cf_nd);
                for (int j = 0; j < prim_acc && j < lim_p; ++j)
                    grad += (1.0f - step_cf_pstep[j]);
                if (prim_acc < lim_p) {
                    grad -= step_cf_pstep[prim_acc];
                } else if (prim_acc == step_primary && step_primary < step_cf_nd &&
                           step_primary < step_slots_n && accepted_rows == step_primary + 1) {
                    const float y_next = (new_anchor == step_dsp[step_primary]) ? 1.0f : 0.0f;
                    grad += (y_next - step_cf_pstep[step_primary]);
                }
                cf_logit_bias = std::clamp(cf_logit_bias + w55_cf_cal_lr * grad, -1.5f, 2.0f);
            }
            if (copy_sam_on) {
                int accepted_copy = 0;
                if (copy_used_step) {
                    bool contig = true;
                    for (int i = 0; i < accepted_rows && contig; ++i)
                        if (accepted_row_ids[i] != i) contig = false;
                    if (contig) accepted_copy = std::min(copy_drafts_step, std::max(0, accepted_rows - 1));
                }
                copy_sam.report_step(copy_used_step, copy_drafts_step, accepted_copy);
                if (copy_used_step && copy_drafts_step > 0) {
                    const double obs = double(accepted_copy) / double(copy_drafts_step);
                    copy_hit_ema = 0.8 * copy_hit_ema + 0.2 * obs;
                }
            }

            // W11-A carryover: if the target bonus matches the first
            // unverified token of this block's primary chain, keep the rest
            // of the block as next step's zero-draft-cost proposal.  The
            // target verifier is still the sole authority for every token.
            carry_valid = false;
            carry_n = 0;
            if (carry_on && step_used_dspark && !copy_used_step) {
                bool contig = true;
                for (int i = 0; i < accepted_rows && contig; ++i)
                    if (accepted_row_ids[i] != i) contig = false;
                if (contig && a == step_primary && a < step_slots_n &&
                    a < B && new_anchor == step_dsp[a]) {
                    const int start = a + 1;
                    const int end = std::min(step_slots_n, B);
                    if (start < end) {
                        carry_n = end - start;
                        // Wave 20-B: step_cf holds cumulative CF-MLP survival
                        // on the CF path, so convert the carried tail to
                        // conditional survival given the confirmed anchor
                        // (divide by S[a]); without this the carried tail is
                        // under-priced by S[a] and the CF gate picks too few
                        // carried drafts.
                        const float carry_div = step_cf_surv
                            ? std::max(step_cf[a], 1e-6f) : 1.0f;
                        for (int i = 0; i < carry_n; ++i) {
                            const int idx = start + i;
                            carry_dsp[i] = step_dsp[idx];
                            carry_cf[i] = step_cf_surv
                                ? std::min(1.0f, step_cf[idx] / carry_div)
                                : step_cf[idx];
                            carry_top2[i] = step_top2[idx];
                            carry_gap[i] = step_gap[idx];
                            carry_n1[i] = step_n1[idx];
                            carry_n2[i] = step_n2[idx];
                            carry_n3[i] = step_n3[idx];
                        }
                        for (int d = 0; d < W4_FORK_DEPTH; ++d)
                            for (int i = 0; i < B; ++i) {
                                const int old = start + i;
                                carry_fgaps[d][i] = old < B ? step_fgaps[d][old] : 1e9f;
                            }
                        carry_valid = true;
                        carry_cf_surv = step_cf_surv;
                    }
                }
            }

            // 5. Commit accepted path state into window rings, compressed KV/Indexer banks, Engram, and DSpark rings
            const double b1_commit_t0 = b1_server_trace ? now_ms() : 0.0;
            if (wide_step) {
                if (!v2_wide_commit_state(pos, wide_M, accepted_rows)) return false;
            } else {
                if (!cuda_ok(nsa_state.commit_verified_tree(pos, accepted_row_ids, accepted_rows, stream),
                             "commit_verified_tree")) return false;
            }
            engram.commit_tokens_host(accepted_toks, pos, accepted_rows, stream);

            const size_t prev_hist_sz = host_seq.size();
            for (int i = 0; i < accepted_rows; ++i) host_seq.push_back(accepted_toks[i]);
            {
                const double b1_sam_t0 = b1_server_trace ? now_ms() : 0.0;
                sam_hist.resize(prev_hist_sz);
                sam_hist.insert(sam_hist.end(), accepted_toks, accepted_toks + accepted_rows);
                tree_sam_hist.resize(prev_hist_sz);
                tree_sam_hist.insert(tree_sam_hist.end(), accepted_toks, accepted_toks + accepted_rows);
                if (b1_server_trace) b1_r_sam += now_ms() - b1_sam_t0;
            }
            if (b1_server_trace) b1_r_commit = now_ms() - b1_commit_t0;

            const double b1_seed_t0 = b1_server_trace ? now_ms() : 0.0;
            if (use_dspark16_engine) {
                const __nv_bfloat16* seed_src = wide_step ? d_tail_taps : d_verify_taps;
                if (!wide_step) {
                    bool is_contiguous_prefix = (cur_row == a);
                    for (int i = 0; i < accepted_rows && is_contiguous_prefix; ++i) {
                        if (accepted_row_ids[i] != i) is_contiguous_prefix = false;
                    }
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
                }
                dspark16_router_observe(active_bank, accepted_toks, accepted_rows);
                const int dom16 = bank_domain_[size_t(active_bank)];
                if (!dspark16_seed_with_tokens(active_bank, dom16, seed_src, accepted_toks,
                                               pos, accepted_rows, active_bank))
                    return false;
            } else if (dspark_active && !wide_step) {
                const bool use_solo_seed_ov = w56_seed_ov_mode() > 0 && temperature <= 0.f &&
                    M <= 16 && accepted_rows <= 16 && solo_seed_ov_.ready &&
                    dspark.seed_scratch_buf() && dspark.seed_overlap_stream();
                if (use_solo_seed_ov) {
                    DSparkTp3Drafter::SeedScatterItem items[16];
                    for (int i = 0; i < accepted_rows; ++i) {
                        items[i].row_idx = accepted_row_ids[i];
                        items[i].dst_pos = pos + i;
                        items[i].bank = active_bank;
                    }
                    cudaError_t seed_err = dspark.scatter_seed_scratch_batch(
                        dspark.seed_scratch_buf(), items, accepted_rows, M, nsa_state, stream);
                    if (!cuda_ok(seed_err, "scatter_seed_scratch_batch(solo)")) return false;
                } else {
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
                    wide_verify_dispatch = accepted_rows > 16;
                    cudaError_t seed_err = dspark.seed_rings(seed_src, weights, nsa_state, fp8_ws,
                                                             pos, accepted_rows, stream);
                    wide_verify_dispatch = false;
                    if (!cuda_ok(seed_err, "seed_rings(verify)")) return false;
                }
            }
            if (b1_server_trace) b1_r_seed = now_ms() - b1_seed_t0;
            {
                const double b1_sam_t0 = b1_server_trace ? now_ms() : 0.0;
                dual_sam.sync_history(host_seq.data(), (int)host_seq.size());
                if (b1_server_trace) b1_r_sam += now_ms() - b1_sam_t0;
            }
            if (dspark_active && accepted_rows > 0) {
                if (!cuda_ok(dspark.inject_pruned_oov(accepted_toks, accepted_rows,
                                                      weights, comm, stream, false),
                             "dspark.inject_pruned_oov(commit)")) return false;
            }

            if (metrics) {
                metrics->accepted_tokens += a;
            }

            // 6. Emit newly committed tokens accepted_toks[0..a] (batched once per round)
            bool stop = false;
            emit_buf.clear();
            for (int i = 0; i < accepted_rows; ++i) {
                int32_t tok = accepted_toks[i];
                if (skip_preemitted && i == 0) {
                    skip_preemitted = false;
                    continue;
                }
                if (!params.ignore_eos && tok == params.eos_token_id) {
                    stop = true;
                    break;
                }
                if (out_ids) out_ids->push_back(tok);
                emit_buf.push_back(tok);
                if (b1_trace) b1_ids += " " + std::to_string(tok);
                output_count++;
                if (output_count >= params.max_tokens) {
                    stop = true;
                    break;
                }
            }
            if (!emit_buf.empty()) {
                const double b1_emit_t0 = b1_server_trace ? now_ms() : 0.0;
                if (on_tokens_batch) on_tokens_batch(emit_buf.data(), (int)emit_buf.size(), user_ctx);
                else if (on_token) for (int32_t t : emit_buf) on_token(t, user_ctx);
                if (b1_server_trace) b1_r_emit = now_ms() - b1_emit_t0;
            }
            if (b1_trace) {
                fprintf(stderr, "[B1_STEP] pos=%d M=%d kept=%d capture=%d rows=%d chain=%d "
                        "primary=%d copy=%d dual=%d slot=%d forks=%d wins=%d accepted=%d emitted=%d "
                        "draft_ms=%.4f verify_ms=%.4f total_ms=%.4f "
                        "fork_new=%d fork_new_wins=%d fork_pruned=%d fork_pred=%.8f fork_scale_next=%.8f\n",
                        pos, b1_m, wide_step ? wide_M : M, int(b1_capture), b1_rows, int(b1_second),
                        step_primary, int(sam_used), b1_dual, b1_slot_added, __builtin_popcountll(fork_mask),
                        fork_acc_step, a, output_count - b1_out, b1_verify - b1_start,
                        b1_done - b1_verify, now_ms() - b1_start,
                        std::max(0, M - fork_first_added), fork_new_wins, fork_pruned,
                        fork_pred_step, fork_gain_scale);
            }
            if (stop) break;

            if (!params.ignore_eos && new_anchor == params.eos_token_id) break;

            // Wave 61-B: deterministic opt-in thinking budget & loop guard (identical across all TP ranks).
            int32_t next_anchor = new_anchor;
            if (think_guard_active) {
                for (int i = 0; i < accepted_rows; ++i) think_st.observe(accepted_toks[i]);
                const int gn = int(host_seq.size()) - think_gen_start;
                const char* brk_why = (gn > 0)
                    ? detect_dsv41_think_guard(
                          host_seq.data() + think_gen_start, gn,
                          think_st.in_think, think_st.toks_cur, think_st.toks_total,
                          think_st.breaks_cnt, params.max_think_tokens)
                    : nullptr;
                if (brk_why && next_anchor != THINK_CLOSE_TOKEN_ID) {
                    if (cfg.tp_rank == 0) {
                        fprintf(stderr, "[dsv41-think-guard] break=%s cur=%d total=%d cap=%d\n",
                                brk_why, think_st.toks_cur, think_st.toks_total, think_eff_cap);
                        std::fflush(stderr);
                    }
                    next_anchor = THINK_CLOSE_TOKEN_ID;
                    carry_valid = false;
                    carry_n = 0;
                    carry_cf_surv = false;
                    think_st.breaks_cnt++;
                }
            }

            // No rank can leave an in-flight verifier. After a completed
            // round all ranks either stop naturally above or consume exactly
            // one continue/cancel decision before entering the next graph.
            if (interruptible && eff_interrupt_stride > 0 && (((++ctrl_round) % eff_interrupt_stride) == 0)) {
                const double b1_op4_t0 = b1_server_trace ? now_ms() : 0.0;
                bool keep_going = true;
                if (w65_bcast_host() && v2_enabled && v2.ring && v2.ring->bcast_host_ready()) {
                    struct alignas(16) CancelMsg {
                        uint32_t op;
                        uint32_t flags;
                        int32_t  start_pos;
                        uint32_t pad;
                    } msg{};
                    msg.op = 4u;
                    msg.start_pos = pos + accepted_rows;
                    if (cfg.tp_rank == 0) msg.flags = params.cancelled(user_ctx) ? 0u : 1u;
                    if (!v2.ring->bcast_host(&msg, sizeof(msg)) ||
                        msg.op != 4u || msg.start_pos != pos + accepted_rows) {
                        return false;
                    }
                    keep_going = (msg.flags != 0u);
                } else if (w57_rdma_cancel() && v2_enabled && v2.ring && ensure_w57_sync()) {
                    const float cv = (cfg.tp_rank == 0 && params.cancelled(user_ctx)) ? 1.0f : 0.0f;
                    k_w57_set_cancel<<<1, 4, 0, stream>>>(d_w57_cancel, cv);
                    try {
                        v2.ring->allreduce_f32(d_w57_cancel, d_w57_cancel, 4, stream);
                    } catch (const std::exception& ex) {
                        fprintf(stderr, "[dsv41-v2] rdma cancel: %s\n", ex.what());
                        return false;
                    }
                    if (!cuda_ok(cudaMemcpyAsync(h_w57_cancel, d_w57_cancel, 4 * sizeof(float),
                                                 cudaMemcpyDeviceToHost, stream),
                                 "rdma cancel D2H")) return false;
                    const auto csync = w57_spin_sync() ? w57_spin_wait_stream(stream)
                                                       : cudaStreamSynchronize(stream);
                    if (!comm.check_health() || !cuda_ok(csync, "rdma cancel sync")) return false;
                    keep_going = !(h_w57_cancel[0] > 0.5f);
                } else {
                    StepControlCmd next{};
                    next.op = 4;
                    next.start_pos = pos + accepted_rows;
                    if (cfg.tp_rank == 0) next.flags = params.cancelled(user_ctx) ? 0 : 1;
                    if (!comm.broadcast_cmd(&next) || next.op != 4 ||
                        next.start_pos != pos + accepted_rows) return false;
                    keep_going = (next.flags != 0);
                }
                if (b1_server_trace) b1_r_op4 = now_ms() - b1_op4_t0;
                if (!keep_going) {
                    // Wave 30: preserve the paused anchor for a later B=1
                    // fast-path resume.
                    batch_resume_valid_ = true;
                    batch_resume_anchor_ = next_anchor;
                    batch_resume_pos_ = pos + accepted_rows;
                    break;
                }
            }
            if (b1_server_trace) {
                b1_gap_verify += b1_r_verify;
                b1_gap_commit += b1_r_commit;
                b1_gap_seed   += b1_r_seed;
                b1_gap_emit   += b1_r_emit;
                b1_gap_op4    += b1_r_op4;
                b1_gap_sam    += b1_r_sam;
                b1_gap_draft  += b1_r_draft;
                b1_gap_wall   += now_ms() - b1_wall_t0;
                ++b1_gap_r;
                if ((b1_gap_r % 16) == 0) {
                    const double inv = 1.0 / 16.0;
                    const double acct = b1_gap_verify + b1_gap_commit + b1_gap_seed +
                                        b1_gap_emit + b1_gap_op4 + b1_gap_sam + b1_gap_draft;
                    fprintf(stderr, "[B1_GAP] r=%d verify_ms=%.3f commit_ms=%.3f seed_ms=%.3f "
                            "emit_cb_ms=%.3f op4_ms=%.3f sam_copy_ms=%.3f draft_ms=%.3f "
                            "unacct_ms=%.3f wall_ms=%.3f\n",
                            b1_gap_r, b1_gap_verify * inv, b1_gap_commit * inv, b1_gap_seed * inv,
                            b1_gap_emit * inv, b1_gap_op4 * inv, b1_gap_sam * inv,
                            b1_gap_draft * inv, (b1_gap_wall - acct) * inv, b1_gap_wall * inv);
                    b1_gap_verify = b1_gap_commit = b1_gap_seed = b1_gap_emit = 0.0;
                    b1_gap_op4 = b1_gap_sam = b1_gap_draft = b1_gap_wall = 0.0;
                }
            }

            anchor = next_anchor;
            pos += accepted_rows;
            anchor_pos = pos - 1;
        }

        if (b1_trace) fprintf(stderr, "[B1_IDS]%s\n", b1_ids.c_str());
        if (metrics) {
            metrics->output_tokens = output_count;
            double elapsed = now_ms() - t_decode_start;
            metrics->decode_ms += elapsed;
        }
        return true;
    }

    #include "batch_engine.inl"
};

// ----------------------------------------------------------------------------
// AldriseDsv41Engine public API
// ----------------------------------------------------------------------------
AldriseDsv41Engine::AldriseDsv41Engine() : impl_(new Impl()) {}

void AldriseDsv41Engine::init_slot_sam_vocab(
        const std::function<std::string(int)>& decode_fn) {
    if (impl_) impl_->slot_sam_decode_fn = decode_fn;
}

AldriseDsv41Engine::~AldriseDsv41Engine() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool AldriseDsv41Engine::init(const Config& cfg) {
    if (!impl_) return false;
    Impl& im = *impl_;
    im.owner = this;
    if (im.initialized) return true;

    if ((cfg.tp_size != 3 && cfg.tp_size != 4) || cfg.tp_rank < 0 || cfg.tp_rank >= cfg.tp_size) {
        fprintf(stderr, "[dsv41-engine] invalid rank %d for tp_size %d\n", cfg.tp_rank, cfg.tp_size);
        return false;
    }
    if (cfg.model_dir.empty()) {
        fprintf(stderr, "[dsv41-engine] model_dir is empty\n");
        return false;
    }
    if (cfg.max_seq_len <= 0 || cfg.max_seq_len > 1048576) {
        fprintf(stderr, "[dsv41-engine] max_seq_len %d outside supported 1..1048576\n",
                cfg.max_seq_len);
        return false;
    }
    im.cfg = cfg;
    const bool batch_sam_vocab_wanted = [&]() {
        if (cfg.tp_rank != 0) return false;
        const char* bs = std::getenv("DSV41_BATCH_SAM");
        if (bs && *bs && std::atoi(bs) == 0) return false;
        const char* mb = std::getenv("DSV41_MAX_BATCH");
        return mb && *mb && std::atoi(mb) >= 2;
    }();
    BpeTokenizer shared_tok;
    bool shared_tok_loaded = false;
    const std::string shared_tok_path = cfg.tokenizer_path.empty()
        ? (cfg.model_dir + "/tokenizer.json") : cfg.tokenizer_path;
    auto ensure_shared_tok = [&]() -> bool {
        if (!shared_tok_loaded) {
            shared_tok_loaded = shared_tok.load(shared_tok_path.c_str());
        }
        return shared_tok_loaded;
    };
    if (tree_spec_enabled() || batch_sam_vocab_wanted) {
        bool sok = false;
        if (im.slot_sam_decode_fn) {
            sok = im.sam_corpus.vocab.init_from_decoder(VOCAB_SIZE, im.slot_sam_decode_fn);
        } else if (ensure_shared_tok()) {
            const int vsz = shared_tok.vocab_size();
            sok = im.sam_corpus.vocab.init_from_decoder(VOCAB_SIZE, [&](int id) {
                return (id >= 0 && id < vsz) ? shared_tok.decode_token(id) : std::string();
            });
        }
        im.sam_ready = sok;
        im.sam_session.reset();
        if (cfg.tp_rank == 0)
            fprintf(stderr, "[dsv41-tree] Slot-SAM vocab %s (%d tokens)\n",
                    sok ? "ready" : "unavailable (MTP-tree only)",
                    sok ? im.sam_corpus.vocab.size() : 0);
    }
    const char* b1_lex = std::getenv("DSV41_B1_SLOT");
    if (cfg.tp_size == 4 && b1_lex && std::atoi(b1_lex) && !tree_spec_enabled()) {
        // All four ranks must parse identical BPE text, including the head.
        im.b1_corpus = std::make_unique<slot_sam::Corpus>();
        bool bok = false;
        if (im.slot_sam_decode_fn) {
            bok = im.b1_corpus->vocab.init_from_decoder(VOCAB_SIZE, im.slot_sam_decode_fn);
        } else if (ensure_shared_tok()) {
            const int vsz = shared_tok.vocab_size();
            bok = im.b1_corpus->vocab.init_from_decoder(VOCAB_SIZE, [&](int id) {
                return (id >= 0 && id < vsz) ? shared_tok.decode_token(id) : std::string();
            });
        }
        if (!bok) {
            fprintf(stderr, "[dsv41-tree] requested solo vocabulary unavailable on rank %d\n", cfg.tp_rank);
            return false;
        }
        im.sam_session.reset();
    }
    {
        std::string ov = cfg.mtp_overlay;
        if (ov.empty()) {
            const char* e = std::getenv("DSV41_MTP_OVERLAY");
            if (e && *e) ov = e;
        }
        im.mtp_overlay_ = ov;
        if (!ov.empty()) setenv("DSV41_MTP_OVERLAY", ov.c_str(), 1);
        int bs_cache = cfg.dspark_block_size;
        if (bs_cache <= 0) {
            const char* e = std::getenv("DSV41_DSPARK_BLOCK_SIZE");
            if (e && *e) bs_cache = std::atoi(e);
        }
        if (bs_cache <= 0) bs_cache = !ov.empty() ? DSPARK_MAX_DRAFT : DSPARK_BLOCK_SIZE;
        if (bs_cache < 1 || bs_cache > DSPARK_MAX_DRAFT) {
            fprintf(stderr, "[dsv41-engine] invalid dspark_block_size=%d (valid 1..%d)\n",
                    bs_cache, DSPARK_MAX_DRAFT);
            return false;
        }
        // Wave 58: DSV41_DSPARK_BLOCK_SIZE_HOT overrides active drafter block_size (1..15)
        // without changing im.cfg.dspark_block_size (preserving the 80 GiB .pack cache hash!).
        int bs = bs_cache;
        bool bs_hot = false;
        if (const char* eh = std::getenv("DSV41_DSPARK_BLOCK_SIZE_HOT"); eh && *eh) {
            const int h = std::atoi(eh);
            if (h != 0) {
                if (h < 1 || h > DSPARK_MAX_DRAFT) {
                    fprintf(stderr, "[dsv41-engine] invalid DSV41_DSPARK_BLOCK_SIZE_HOT=%d (valid 1..%d)\n",
                            h, DSPARK_MAX_DRAFT);
                    return false;
                }
                bs = h;
                bs_hot = true;
            }
        }
        im.dspark_block_size_ = bs;
        im.cfg.mtp_overlay = ov;
        im.cfg.dspark_block_size = bs_cache;
        fprintf(stderr, "[dsv41-engine] rank=%d dspark_block_size=%d%s mtp_overlay=%s\n",
                cfg.tp_rank, bs, bs_hot ? " (HOT override, pack cache invariant)" : "",
                ov.empty() ? "<stock>" : ov.c_str());
    }
    const int vocab_shard = tp_vocab_shard(cfg.tp_size);
    static_assert(MAX_PREFILL_CHUNK == prefill_plan::standard && WINDOW_SIZE == prefill_plan::min_tail);
    im.chunk_size = prefill_plan::capacity(cfg.tp_size, cfg.prefill_chunk);
    if (!im.chunk_size) {
        fprintf(stderr, "[dsv41-engine] TP4 --prefill-chunk must be <= %d\n", prefill_plan::tp4_max);
        return false;
    }
    if (cfg.prefill_slice < 0) return false;
    im.slice_size = cfg.prefill_slice ? std::min(cfg.prefill_slice, im.chunk_size) : im.chunk_size;
    const char* cache = std::getenv("DSV41_PREFIX_CACHE");
    im.cache_enabled = cache ? std::strcmp(cache, "1") == 0 : cfg.spark_fast;
    im.max_rows = std::max(MAX_VERIFY_ROWS, im.chunk_size);
    im.vocab_offset = cfg.tp_rank * vocab_shard;
    int valid = VOCAB_SIZE - im.vocab_offset;
    im.valid_rows_shard = std::max(0, std::min(valid, vocab_shard));
    im.dspark_active = cfg.enable_dspark && cfg.num_layers >= NUM_LAYERS;

    for (int b = 0; b < batch::kMaxBatch; ++b) {
        for (int i = 0; i <= MAX_VERIFY_ROWS; ++i) {
            im.graph_exec[b][i] = nullptr;
            im.graph_exec_long[b][i] = nullptr;
            im.noisy_graph[b][i] = nullptr;
            im.no_head_graph[b][i] = nullptr;
        }
        for (int i = 0; i < 17; ++i) im.prefix_graph[b][i] = nullptr;
        for (int t = 0; t < 2; ++t)
            for (int i = 0; i < 17; ++i) im.suffix_graph[b][t][i] = nullptr;
    }

    if (!cuda_ok(cudaSetDevice(0), "cudaSetDevice")) return false;
    int least_prio = 0, greatest_prio = 0;
    if (!cuda_ok(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio), "stream priority range")) return false;
    if (!cuda_ok(cudaStreamCreateWithPriority(&im.stream, cudaStreamNonBlocking, greatest_prio),
                 "stream create"))
        return false;
    if (!cuda_ok(cudaStreamCreateWithPriority(&im.mhc_stream, cudaStreamNonBlocking, cfg.tp_size == 4 ? greatest_prio : least_prio),
                 "mhc_stream create"))
        return false;
    if (!cuda_ok(cudaStreamCreateWithPriority(&im.shared_stream, cudaStreamNonBlocking, greatest_prio),
                 "shared_stream create"))
        return false;
    if (!cuda_ok(cudaStreamCreateWithPriority(&im.pf_shared_stream, cudaStreamNonBlocking, least_prio),
                 "pf_shared_stream create"))
        return false;
    if (!cuda_ok(cudaStreamCreateWithPriority(&im.pf_mhc_stream, cudaStreamNonBlocking, least_prio),
                 "pf_mhc_stream create"))
        return false;
    if (!cuda_ok(cudaEventCreateWithFlags(&im.ev_shared_fork, cudaEventDisableTiming), "ev_shared_fork create"))
        return false;
    if (!cuda_ok(cudaEventCreateWithFlags(&im.ev_shared_done, cudaEventDisableTiming), "ev_shared_done create"))
        return false;
    if (!cuda_ok(cudaStreamCreateWithPriority(&im.tc_gu_stream, cudaStreamNonBlocking, greatest_prio),
                 "tc_gu_stream create"))
        return false;
    if (!cuda_ok(cudaEventCreateWithFlags(&im.ev_tc_gu_fork, cudaEventDisableTiming), "ev_tc_gu_fork create"))
        return false;
    if (!cuda_ok(cudaEventCreateWithFlags(&im.ev_tc_gu_done, cudaEventDisableTiming), "ev_tc_gu_done create"))
        return false;
    if (!cuda_ok(cudaEventCreateWithFlags(&im.ev_mhc_fork, cudaEventDisableTiming), "ev_mhc_fork create"))
        return false;
    if (!cuda_ok(cudaEventCreateWithFlags(&im.ev_mhc_join, cudaEventDisableTiming), "ev_mhc_join create"))
        return false;
    if (!cuda_ok(cudaEventCreateWithFlags(&im.ev_half0_done, cudaEventDisableTiming), "ev_half0_done create"))
        return false;

    // Negotiate a complete layout per layer via the existing NIC catalog.
    uint32_t shards = engram_layout::available(cfg.packed_engram_dir, cfg.tp_rank, cfg.tp_size);
    for (int slot = 0; slot < 2; ++slot) {
        for (int parts = 3; parts <= cfg.tp_size; ++parts) {
            const auto flag = engram_layout::capability(slot, parts, cfg.tp_size);
            if (!(shards & flag) || !engram_layout::owns(cfg.tp_rank, parts)) continue;
            const auto filename = engram_layout::path(cfg.packed_engram_dir, slot, cfg.tp_rank, parts);
            if (!matching_engram_samples(cfg.model_dir.c_str(), filename.c_str(),
                                         slot ? 14 : 1, cfg.tp_rank, parts)) {
                fprintf(stderr, "[Engram] rank %d excluding unverified pack %s\n", cfg.tp_rank, filename.c_str());
                shards &= ~flag;
            }
        }
    }
    const uint32_t local_shards = shards;
    if (!im.comm.init(cfg.tp_rank, cfg.head_ip.c_str(), cfg.rdma_tcp_port, cfg.sim_loopback, cfg.tp_size, &shards, im.chunk_size)) {
        fprintf(stderr, "[dsv41-engine] Tp3RdmaComm::init failed\n");
        return false;
    }
    {
        const char* v2env = std::getenv("DSV41_V2");
        const bool want = !(v2env && v2env[0] == '0' && !v2env[1]);
        im.v2_enabled = cfg.tp_size == 4 && want && im.comm.sp4() && !cfg.sim_loopback;
        if (im.v2_enabled) {
            im.v2.rank_map = v2_rank_map_from_env();
            if (!im.v2.rank_map.balanced)
                fprintf(stderr, "[dsv41-v2] periodic-128 rank weights=%d,%d,%d,%d (rank %d local_cap=%d at max rows)\n",
                        int(im.v2.rank_map.w[0]), int(im.v2.rank_map.w[1]),
                        int(im.v2.rank_map.w[2]), int(im.v2.rank_map.w[3]),
                        cfg.tp_rank, im.v2.rank_map.local_rows(cfg.tp_rank, im.max_rows));
            const char* portenv = std::getenv("DSV41_V2_RDMA_PORT");
            const int ring_port = portenv ? std::atoi(portenv) : (cfg.rdma_tcp_port + 1000);
            int legacy_cpu = 5;
            if (const char* pc = std::getenv("DSV41_RDMA_POLLER_CPU")) legacy_cpu = std::atoi(pc);
            int ring_cpu = 19;
            if (const char* rc = std::getenv("DSV41_V2_RDMA_CPU")) ring_cpu = std::atoi(rc);
            if (ring_cpu == legacy_cpu) ring_cpu = (legacy_cpu == 19) ? 18 : 19;
            if (ring_cpu == legacy_cpu) ring_cpu = 17;
            try {
                im.v2.ring = std::make_unique<dsv41_v2::Ring>();
                im.v2.ring->init(cfg.tp_rank, cfg.head_ip.c_str(), ring_port, ring_cpu,
                                 dsv41_v2::detail::discover(), &im.v2.rank_map, im.max_rows);
                (void)aldrise_dsv41::w72_dec::apply_env_thread_uclamp_min();
                fprintf(stderr, "[dsv41-v2] RDMA pollers: legacy cpu=%d ring cpu=%d\n",
                        legacy_cpu, ring_cpu);
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] Ring::init failed: %s\n", ex.what());
                return false;
            }
            const char* prof = std::getenv("DSV41_PREFILL_PROFILE");
            const char* prof2 = std::getenv("DSV41_V2_PROFILE");
            im.v2.profile = (prof && std::strcmp(prof, "1") == 0) ||
                            (prof2 && std::strcmp(prof2, "1") == 0);
            const char* mxi = std::getenv("DSV41_V2_MXFP4_IDX");
            im.v2.mxfp4_idx = !(mxi && mxi[0] == '0' && !mxi[1]);
            const char* tmin = std::getenv("DSV41_V2_DEC_TMA_MIN_M");
            im.v2.dec_tma_min_m = tmin ? std::atoi(tmin) : 1024;
            if (im.v2.dec_tma_min_m < 1) im.v2.dec_tma_min_m = 1;
            if (im.v2.dec_tma_min_m > MAX_VERIFY_ROWS) im.v2.dec_tma_min_m = MAX_VERIFY_ROWS;
            fprintf(stderr, "[dsv41-v2] decode TMA MoE threshold M >= %d\n", im.v2.dec_tma_min_m);
            fprintf(stderr, "[dsv41-v2] TP4 lean ring ready on port %d (profile=%d mxfp4_idx=%d)\n",
                    ring_port, int(im.v2.profile), int(im.v2.mxfp4_idx));
        }
    }
    // Wave 30: configure B=1..8 continuous batching (TP4 V2 only).
    {
        const char* be = std::getenv("DSV41_MAX_BATCH");
        int mb = (be && be[0]) ? std::atoi(be) : 1;
        if (mb < 1) mb = 1;
        if (mb > batch::kMaxBatch) mb = batch::kMaxBatch;
        if (cfg.tp_size != 4 || !im.v2_enabled) mb = 1;
        im.batch_max_ = mb;
        im.batch_mode_ = mb > 1;
        im.batch_ctx_.assign(size_t(im.batch_max_), Impl::BatchBankCtx{});
        if (im.batch_mode_) im.batch_queue_ = std::make_shared<batch::RequestQueue>();
        if (cfg.tp_rank == 0) {
            fprintf(stderr, "[dsv41-batch] continuous batching max_batch=%d (DSV41_MAX_BATCH=%s)\n",
                    im.batch_max_, be && be[0] ? be : "1");
        }
    }
    // Wave 28: configure the multi-slot LRU prefix cache pool (lazy per-slot
    // storage; all TP ranks mirror the same slot ids and snapshot lengths).
    {
        const char* slot_env = std::getenv("DSV41_PREFIX_SLOTS");
        int req_slots = slot_env && slot_env[0] ? std::atoi(slot_env) : (cfg.spark_fast ? 4 : 1);
        if (req_slots < 1) req_slots = 1;
        if (req_slots > prefix_pool::kMaxSlots) req_slots = prefix_pool::kMaxSlots;
        const char* kvfp4_e = std::getenv("DSV41_PF_ATTN_KV_FP4");
        const char* w72_kvfp4_e = std::getenv("DSV41_W72_NVFP4_KV");
        const bool kvfp4_on = (kvfp4_e && kvfp4_e[0] == '1' && !kvfp4_e[1]) ||
                              (w72_kvfp4_e && w72_kvfp4_e[0] == '1' && !w72_kvfp4_e[1]);
        im.save_comp_kv_fp4_ = (cfg.tp_size == 4 && im.v2_enabled && kvfp4_on);
        auto lay = prefix_pool::compute_slot_storage(cfg.max_seq_len, im.save_comp_kv_fp4_);
        size_t pool_cap = 0;
        const char* cap_env = std::getenv("DSV41_PREFIX_POOL_MIB");
        if (cap_env && cap_env[0]) {
            const long v = std::atol(cap_env);
            if (v > 0) pool_cap = size_t(v) << 20;
        }
        im.pool_.configure(req_slots, lay.device_bytes, pool_cap, im.cache_enabled);
        im.num_persistent_slots_ = im.cache_enabled ? im.pool_.persistent_slots() : 0;
        im.ephemeral_slot_ = im.num_persistent_slots_;
        im.slots_.assign(size_t(im.ephemeral_slot_ + 1), Impl::PrefixSlotRuntime{});
        im.active_slot_ = -1;
        im.slot_append_bytes_ = lay.append_bytes;
        im.slot_off_kv_ = 0;
        im.slot_off_fp4_ = lay.comp_kv_bytes;
        im.slot_off_idx_ = lay.comp_kv_bytes + lay.comp_kv_fp4_bytes;
        static const bool w72_prealloc_slot0 = [] {
            const char* e = std::getenv("DSV41_W72_PREALLOC_SLOT0");
            return !e || !*e || std::atoi(e) != 0;
        }();
        // Only the single-stream path commits a pool slot, and with batching on it
        // always runs in the ephemeral slot (batch_make_gp clears prefix_cache unless
        // the pool already holds the prompt). Reuse goes through the per-bank warm
        // snapshots below, so do not reserve a second full-context KV copy here.
        // ensure_slot_storage() still allocates on demand.
        if (w72_prealloc_slot0 && im.num_persistent_slots_ > 0 && !im.batch_mode_) {
            if (im.ensure_slot_storage(0)) {
                auto& s0 = im.slots_[0];
                if (s0.earlier_snapshot.data) (void)cudaMemsetAsync(s0.earlier_snapshot.data, 0, PrefixSnapshot::bytes, im.stream);
                if (s0.prompt_snapshot.data)  (void)cudaMemsetAsync(s0.prompt_snapshot.data, 0, PrefixSnapshot::bytes, im.stream);
                if (s0.live_snapshot.data)    (void)cudaMemsetAsync(s0.live_snapshot.data, 0, PrefixSnapshot::bytes, im.stream);
                if (s0.append_state && s0.append_bytes)
                    (void)cudaMemsetAsync(s0.append_state, 0, s0.append_bytes, im.stream);
                (void)cudaStreamSynchronize(im.stream);
            }
        }
        if (w72_prealloc_slot0 && im.batch_mode_ && im.cache_enabled) {
            bool any_warm = false;
            for (int b = 0; b < im.batch_max_ && b < batch::kMaxBatch; ++b) {
                if (!im.batch_warm_snap_[b].data &&
                    im.alloc_dev(&im.batch_warm_snap_[b].data, PrefixSnapshot::bytes, "batch warm snapshot")) {
                    (void)cudaMemsetAsync(im.batch_warm_snap_[b].data, 0, PrefixSnapshot::bytes, im.stream);
                    any_warm = true;
                }
            }
            if (any_warm) (void)cudaStreamSynchronize(im.stream);
        }
        if (cfg.tp_rank == 0) {
            const double mib = 1024.0 * 1024.0;
            fprintf(stderr,
                    "[dsv41-prefix] cache=%d slots=%d (requested=%d cap=%s) slot_device=%.2f MiB "
                    "(snapshots=%.2f append=%.2f) slot_host=%.2f MiB lazy_used=%d total_cap=%.2f GiB/rank\n",
                    int(im.cache_enabled), im.num_persistent_slots_, req_slots,
                    pool_cap ? (std::to_string(pool_cap >> 20) + " MiB").c_str() : "unlimited",
                    double(lay.device_bytes) / mib, double(lay.snapshots_total) / mib,
                    double(lay.append_bytes) / mib, double(lay.host_bytes) / mib,
                    0, double(lay.device_bytes) * double(im.num_persistent_slots_) / (1024.0 * mib));
        }
    }
    const int l1 = engram_layout::select(shards, 0, cfg.tp_size);
    const int l14 = engram_layout::select(shards, 1, cfg.tp_size);
    if (!l1 || !l14) {
        fprintf(stderr, "[dsv41-engine] rank=%d no common Engram layout for layer %d "
                "(local mask %x, common %x, dir %s). Check per-rank shards and binary versions.\n",
                cfg.tp_rank, !l1 ? 1 : 14, local_shards, shards, cfg.packed_engram_dir.c_str());
        return false;
    }
    fprintf(stderr, "[dsv41-engine] rank=%d TP%d Engram L1=%d-way L14=%d-way\n",
            cfg.tp_rank, cfg.tp_size, l1, l14);
    // Only can_pipeline_w2 supplies the prefill writer on eligible transports.
    // set_direct_w2 keeps the ordinary FP32 partial for diagnostic dumps.
    const bool use_w2_tx = cfg.tp_size == 3 || im.comm.can_pipeline_w2(768);
    im.comm.set_direct_w2(use_w2_tx);
    im.comm.set_discard_w2(use_w2_tx);
    const char* verify_math = std::getenv("DSV41_CHECKPOINT_MATH");
    if (verify_math && !std::strcmp(verify_math,"1") && cfg.tp_size==4 && im.comm.sp4()) {
        if(cublasCreate(&im.checkpoint.coefficients)!=CUBLAS_STATUS_SUCCESS ||
           !im.alloc_dev(&im.checkpoint.hidden, size_t(16)*HC_FLAT_DIM, "FP32 mHC") ||
           !im.alloc_dev(&im.checkpoint.scratch, 18u<<20, "checkpoint math")) return false;
        fprintf(stderr, "[dsv41-engine] checkpoint short-prompt arithmetic enabled\n");
    }
    int fp8_max_rows = im.max_rows;
    if (im.v2_enabled) {
        const int max_pad = (im.max_rows + 3) & ~3;
        const int raw_loc = im.v2.rank_map.balanced
            ? (max_pad / 4)
            : std::max(MAX_VERIFY_ROWS, im.v2.rank_map.local_rows(cfg.tp_rank, max_pad));
        const int buf_loc = v2_prefill_buf_rows(raw_loc);
        const int tune_loc = (im.max_rows > 16384) ? 8192 : 4096;
        fp8_max_rows = std::min(im.max_rows, std::max({MAX_VERIFY_ROWS, buf_loc, tune_loc}));
    }
    if (!cuda_ok(im.fp8_ws.init(fp8_max_rows, im.v2_enabled ? 32768 : 15360, 32768), "fp8_ws.init")) return false;
    // Release temporary tuning buffers before loading resident weights.
    if (cfg.tp_size == 4 && cfg.tune_prefill &&
        !cuda_ok(im.fp8_ws.prewarm_tp4(im.stream), "TP4 prefill tuning")) return false;
    if (!cuda_ok(im.moe_ws.init(im.max_rows, cfg.tp_size, im.v2_enabled), "moe_ws.init")) return false;
    const int batch_slot_cap = batch::batch_slot_cap_default();
    if (!cuda_ok(im.nsa_state.init(cfg.tp_rank, cfg.max_seq_len, im.max_rows, cfg.tp_size, im.v2_enabled,
                                   im.v2_enabled ? &im.v2.rank_map : nullptr, im.batch_max_,
                                   im.batch_max_ > 1 ? batch_slot_cap : 0),
                 "nsa_state.init")) return false;
    if (!im.engram.init(cfg.tp_rank, cfg.packed_engram_dir.c_str(), cfg.tokmap_path.c_str(),
                        cfg.max_seq_len, cfg.engram_hot_mib, cfg.tp_size, shards, im.max_rows,
                        im.v2_enabled, im.batch_max_,
                        im.batch_max_ > 1 ? batch_slot_cap : 0)) {
        fprintf(stderr, "[dsv41-engine] EngramTp3Runtime::init failed\n");
        return false;
    }
    if (im.dspark_active) {
        if (!cuda_ok(im.dspark.init(cfg.tp_rank, cfg.max_seq_len, cfg.tp_size, im.dspark_block_size_), "dspark.init")) return false;
    }

    // Wave 28: local pre-packed fast-boot cache session (read hit or record).
    im.packed_cache_enabled_ = false;
    im.packed_cache_load_ = false;
    {
        const char* pc_force = std::getenv("DSV41_PACKED_CACHE");
        const char* pc_dir = std::getenv("DSV41_PACKED_CACHE_DIR");
        const bool pc_want = pc_dir && pc_dir[0] &&
            (!pc_force || (pc_force[0] == '1' && !pc_force[1]));
        if (pc_want) {
            v2pc::FingerprintSpec fs;
            fs.model_dir = cfg.model_dir;
            fs.tokenizer_path = "";
            fs.tp_size = cfg.tp_size;
            fs.tp_rank = cfg.tp_rank;
            fs.num_layers = cfg.num_layers;
            fs.flags = packed_cache_flag_string(im.cfg, im.dspark_active, im.v2_enabled);
            fs.format_version = 1;
            std::string ferr;
            if (!v2pc::build_fingerprint(fs, im.packed_fp_, &ferr)) {
                fprintf(stderr, "[packed-cache] rank=%d disabled: fingerprint failed: %s\n",
                        cfg.tp_rank, ferr.c_str());
            } else {
                im.packed_cache_dir_ = pc_dir;
                int nthr = 8;
                if (const char* te = std::getenv("DSV41_PACKED_CACHE_THREADS")) {
                    const int v = std::atoi(te);
                    if (v > 0) nthr = std::min(v, 32);
                }
                im.packed_cache_.set_threads(nthr);
                auto cbs = packed_cache_callbacks();
                std::string err;
                auto res = v2pc::open_pack_for_load(im.packed_cache_, im.packed_cache_dir_,
                                                    cfg.tp_size, cfg.tp_rank, im.packed_fp_,
                                                    cbs, &err);
                if (res == v2pc::OpenResult::Loaded) {
                    im.packed_cache_load_ = true;
                    im.packed_cache_enabled_ = true;
                    v2pc::set_active_session(&im.packed_cache_);
                    std::fprintf(stderr,
                        "[packed-cache] rank=%d FASTBOOT hit %s (%.2f GiB, %d threads)\n",
                        cfg.tp_rank, im.packed_cache_.path().c_str(),
                        double(im.packed_cache_.load_total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                        nthr);
                } else {
                    if (res == v2pc::OpenResult::Invalid)
                        std::fprintf(stderr, "[packed-cache] rank=%d ignoring invalid cache: %s\n",
                                     cfg.tp_rank, err.c_str());
                    auto wo = packed_cache_writer_options();
                    if (im.packed_cache_.begin_record_for_rank(im.packed_cache_dir_,
                            cfg.tp_size, cfg.tp_rank, im.packed_fp_, cbs, wo, &err)) {
                        im.packed_cache_enabled_ = true;
                        v2pc::set_active_session(&im.packed_cache_);
                        std::fprintf(stderr, "[packed-cache] rank=%d record mode -> %s\n",
                                     cfg.tp_rank, im.packed_cache_.path().c_str());
                    } else {
                        std::fprintf(stderr, "[packed-cache] rank=%d record disabled: %s\n",
                                     cfg.tp_rank, err.c_str());
                    }
                }
            }
        }
    }
    bool loaded_ok = im.loader.load(cfg.model_dir.c_str(), cfg.tp_rank, &im.weights, im.stream,
                                    cfg.num_layers, im.dspark_active, 10.0, cfg.tp_size);
    if (!loaded_ok && im.packed_cache_load_) {
        std::fprintf(stderr,
            "[packed-cache] rank=%d fast restore failed (%s); rebuilding from safetensors\n",
            cfg.tp_rank, im.packed_cache_.error().c_str());
        im.packed_cache_.close();
        v2pc::set_active_session(nullptr);
        im.packed_cache_load_ = false;
        auto cbs = packed_cache_callbacks();
        auto wo = packed_cache_writer_options();
        std::string err;
        if (im.packed_cache_.begin_record_for_rank(im.packed_cache_dir_, cfg.tp_size,
                cfg.tp_rank, im.packed_fp_, cbs, wo, &err)) {
            v2pc::set_active_session(&im.packed_cache_);
            im.packed_cache_enabled_ = true;
            im.packed_cache_load_ = false;
        } else {
            im.packed_cache_enabled_ = false;
        }
        loaded_ok = im.loader.load(cfg.model_dir.c_str(), cfg.tp_rank, &im.weights, im.stream,
                                   cfg.num_layers, im.dspark_active, 10.0, cfg.tp_size);
    }
    if (!loaded_ok) {
        std::fprintf(stderr, "[dsv41-engine] Tp3WeightLoader::load failed\n");
        v2pc::set_active_session(nullptr);
        return false;
    }
    im.weights_loaded = true;
    const char* sketch=std::getenv("DSV41_SVD");
    if (im.dspark_active && w14_head4_enabled()) {
        const double start = now_ms();
        if (!cuda_ok(im.dspark.init_head4(im.weights.lm_head_tp, im.stream), "dspark init_head4"))
            return false;
        fprintf(stderr, "[dsv41] rank=%d head4 MXFP4 head setup %.2f ms\n", cfg.tp_rank, now_ms() - start);
    } else if(im.dspark_active && (sketch ? !std::strcmp(sketch,"1") : cfg.spark_fast)){
        const double start=now_ms();
        if(!cuda_ok(im.dspark.init_low_rank(im.weights.lm_head_bf16_tp,im.stream),"SVD setup"))return false;
        fprintf(stderr,"[dsv41] rank=%d MTP sign-sketch setup %.2f ms\n",cfg.tp_rank,now_ms()-start);
    }
    if (im.dspark_active) {
        // Wave 16-B: selective bitmask DSV41_DRAFT_FP4 (>1, e.g. 79/15) converts
        // the selected MTP projections into layout-1 FP16-scale MXFP4 once here.
        if (!cuda_ok(im.dspark.init_draft_fp4(im.weights, im.stream), "dspark init_draft_fp4"))
            return false;
    }
    if (im.v2_enabled) {
        if (!im.v2_pack_routed()) return false;
        if (!cuda_ok(pack_tp3_routed_mtp(im.weights, im.stream), "pack_tp3_routed_mtp"))
            return false;
        if (v2_dec_fp4::dec_fp4_enabled()) {
            const double t0 = now_ms();
            if (!cuda_ok(v2_dec_fp4::ensure_dec_fp4_attrs(), "dec_fp4 ensure_attrs")) return false;
            im.v2.dec_fp4.resize(NUM_LAYERS);
            int active_cnt = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& lw = im.weights.layers[l];
                if (!cuda_ok(v2_dec_fp4::convert_dec_fp4_layer(l, lw.attn, lw.moe, im.v2.dec_fp4[l], im.stream),
                             "convert_dec_fp4_layer"))
                    return false;
                if (im.v2.dec_fp4[l].active) {
                    lw.attn.dec_fp4 = &im.v2.dec_fp4[l];
                    lw.moe.dec_fp4 = &im.v2.dec_fp4[l];
                    ++active_cnt;
                }
            }
            if (!cuda_ok(cudaStreamSynchronize(im.stream), "dec_fp4 sync")) return false;
            fprintf(stderr, "[dsv41-v2] rank=%d DEC_FP4 enabled on %d/%d layers (skip=%d, L0..L%d & L%d pure FP8) in %.1f ms\n",
                    cfg.tp_rank, active_cnt, NUM_LAYERS, v2_dec_fp4::dec_fp4_skip(),
                    v2_dec_fp4::dec_fp4_skip() - 1, NUM_LAYERS - 1, now_ms() - t0);
        }
        if (v2_pf_dense::pf_dense_fp4_enabled()) {
            const double t0 = now_ms();
            im.v2.pf_dense_fp4.resize(NUM_LAYERS);
            int pfd_cnt = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& a = im.weights.layers[l].attn;
                if (!a.wq_b_full.weight || !a.wo_b_full.weight || !a.wqkv_a.weight || !a.wo_a_full.weight) continue;
                v2_pf_dense::Fp8Block32Src s_qkv{a.wqkv_a.weight, a.wqkv_a.scale, a.wqkv_a.rows, a.wqkv_a.cols};
                v2_pf_dense::Fp8Block32Src s_wqb{a.wq_b_full.weight, a.wq_b_full.scale, a.wq_b_full.rows, a.wq_b_full.cols};
                v2_pf_dense::Fp8Block32Src s_woa{a.wo_a_full.weight, a.wo_a_full.scale, a.wo_a_full.rows, a.wo_a_full.cols};
                v2_pf_dense::Fp8Block32Src s_wob{a.wo_b_full.weight, a.wo_b_full.scale, a.wo_b_full.rows, a.wo_b_full.cols};
                if (!cuda_ok(v2_pf_dense::convert_pf_dense_fp4_layer(l, s_qkv, s_wqb, s_woa, s_wob, im.v2.pf_dense_fp4[l], im.stream),
                             "convert_pf_dense_fp4_layer"))
                    return false;
                if (im.v2.pf_dense_fp4[l].active) {
                    a.pf_dense_fp4 = &im.v2.pf_dense_fp4[l];
                    ++pfd_cnt;
                }
            }
            if (!cuda_ok(cudaStreamSynchronize(im.stream), "pf_dense_fp4 sync")) return false;
            fprintf(stderr, "[dsv41-v2] rank=%d PF_DENSE_FP4 enabled on %d/%d layers (L0,L1,L39 pure FP8) in %.1f ms\n",
                    cfg.tp_rank, pfd_cnt, NUM_LAYERS, now_ms() - t0);
        }
        // Wave 50: post-load DSV41_W50_PF_SHARED_FP4=1 alias (0 .pack cache invalidation!).
        // Matches weight_loader_tp3.cpp:1326-1333 layout & dsv41_launch_fp8_to_mxfp4 bit-exact.
        static const bool w50_pf_shared_fp4 = []() {
            const char* v = std::getenv("DSV41_W50_PF_SHARED_FP4");
            return v && v[0] == '1' && !v[1];
        }();
        static const int w50_pf_shared_max_l = []() {
            const char* v = std::getenv("DSV41_W50_PF_SHARED_FP4_MAX_L");
            return (v && *v) ? std::atoi(v) : -1;
        }();
        if (w50_pf_shared_fp4 && im.v2_enabled) {
            const double t0 = now_ms();
            int sh_cnt = 0;
            size_t sh_bytes = 0;
            auto convert_shared_one = [&](const Fp8Block32Mat& src, Mxfp4Block32Mat& dst) -> bool {
                if (dst.weight || !src.weight || !src.scale || src.rows <= 0 || src.cols <= 0) return true;
                const size_t wbytes = (size_t)src.rows * (size_t)(src.cols / 2);
                const size_t sbytes = (size_t)src.rows * (size_t)(src.cols / 32);
                const size_t alloc_w = (wbytes + 255u) & ~size_t(255u);
                uint8_t* mem = nullptr;
                if (!cuda_ok(cudaMalloc(&mem, alloc_w + sbytes), "w50 pf_shared_fp4 alloc")) return false;
                im.v2.extra_allocs.push_back(mem);
                uint8_t* pk = mem;
                uint8_t* mx = mem + alloc_w;
                if (!cuda_ok(dsv41_launch_fp8_to_mxfp4(src.weight, src.scale, pk, mx,
                                                       src.rows, src.cols, im.stream),
                             "w50 pf_shared_fp4 convert")) return false;
                dst.weight = pk;
                dst.scale = mx;
                dst.rows = src.rows;
                dst.cols = src.cols;
                sh_bytes += alloc_w + sbytes;
                return true;
            };
            for (int l = 2; l <= NUM_LAYERS - 2; ++l) {
                if (w50_pf_shared_max_l >= 0 && l > w50_pf_shared_max_l) break;
                auto& moe = im.weights.layers[l].moe;
                const bool had = (moe.shared_w13_full_mx.weight != nullptr);
                if (!convert_shared_one(moe.shared_w13_full, moe.shared_w13_full_mx)) return false;
                if (!convert_shared_one(moe.shared_w2_full, moe.shared_w2_full_mx)) return false;
                if (!had && moe.shared_w13_full_mx.weight) ++sh_cnt;
            }
            if (!cuda_ok(cudaStreamSynchronize(im.stream), "w50 pf_shared_fp4 sync")) return false;
            fprintf(stderr, "[dsv41-v2] rank=%d W50_PF_SHARED_FP4 converted %d layers (%.2f MiB) in %.1f ms\n",
                    cfg.tp_rank, sh_cnt, sh_bytes / (1024.0 * 1024.0), now_ms() - t0);
        }
        // Wave 50 Lever 2A: contiguous wo_b decode view (0 .pack cache change, 100% bit-exact).
        static const bool wob_contig = []() {
            const char* v = std::getenv("DSV41_WOB_CONTIG");
            return v && std::atoi(v) != 0;
        }();
        if (wob_contig && im.v2_enabled) {
            const double t0 = now_ms();
            int repacked = 0;
            size_t total_bytes = 0;
            for (int l = 0; l < TOTAL_LAYERS; ++l) {
                auto& wob = im.weights.layers[l].attn.wo_b;
                if (!wob.weight || !wob.scale || wob.ld == 0 || wob.ld == wob.cols) continue;
                const size_t w_bytes = (size_t)wob.rows * (size_t)wob.cols;
                const size_t s_rows  = (size_t)(wob.rows / 32);
                const size_t s_cols  = (size_t)(wob.cols / 32);
                const size_t s_bytes = s_rows * s_cols;
                const size_t alloc_w = (w_bytes + 255u) & ~size_t(255u);
                uint8_t* dst = nullptr;
                if (!cuda_ok(cudaMalloc(&dst, alloc_w + s_bytes), "wo_b contig alloc")) return false;
                im.v2.extra_allocs.push_back(dst);
                uint8_t* dst_w = dst;
                uint8_t* dst_s = dst + alloc_w;
                if (!cuda_ok(cudaMemcpy2DAsync(dst_w, (size_t)wob.cols,
                                               wob.weight, (size_t)wob.ld,
                                               (size_t)wob.cols, (size_t)wob.rows,
                                               cudaMemcpyDeviceToDevice, im.stream),
                             "wo_b contig weight copy")) return false;
                if (!cuda_ok(cudaMemcpy2DAsync(dst_s, s_cols,
                                               wob.scale, (size_t)wob.ld_scale,
                                               s_cols, s_rows,
                                               cudaMemcpyDeviceToDevice, im.stream),
                             "wo_b contig scale copy")) return false;
                // Keep wo_b_full untouched for V2 packed prefill!
                wob.weight   = dst_w;
                wob.scale    = dst_s;
                wob.ld       = 0;
                wob.ld_scale = 0;
                total_bytes += alloc_w + s_bytes;
                ++repacked;
            }
            if (!cuda_ok(cudaStreamSynchronize(im.stream), "wo_b contig sync")) return false;
            fprintf(stderr, "[dsv41-v2] rank=%d WOB_CONTIG repacked %d/%d layers (%.2f MiB) in %.1f ms\n",
                    cfg.tp_rank, repacked, TOTAL_LAYERS, total_bytes / (1024.0 * 1024.0), now_ms() - t0);
        }
        // Wave 66 / Wave 70: Lossless BF16X-A5 MoE router (+ optional comp_wkv/wgate) codec.
        if (v2_router_bf16x::router_bf16x_enabled()) {
            const double t0 = now_ms();
            const bool bf16x_extra = w70_fp8h_extra_enabled();
            v2_router_bf16x::EncoderScratch rsc{};
            if (!cuda_ok(v2_router_bf16x::init_scratch(rsc, bf16x_extra ? HEAD_DIM : 384),
                         "w66 router_bf16x scratch")) return false;
            im.v2.router_bf16x_mats.reserve(size_t(NUM_LAYERS) + (bf16x_extra ? 12u : 0u));
            im.v2.router_bf16x_mats.resize(NUM_LAYERS);
            int enc_n = 0, enc_extra = 0;
            size_t raw_b = 0, cmp_b = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& moe = im.weights.layers[l].moe;
                if (moe.gate_weight && moe.num_experts == 384) {
                    if (!cuda_ok(v2_router_bf16x::encode_matrix_gpu(
                            moe.gate_weight, moe.num_experts, HIDDEN_DIM,
                            im.v2.router_bf16x_mats[l], &rsc, im.stream), "w66 router_bf16x encode")) {
                        v2_router_bf16x::free_scratch(rsc);
                        return false;
                    }
                    moe.router_bf16x = &im.v2.router_bf16x_mats[l];
                    raw_b += size_t(moe.num_experts) * HIDDEN_DIM * sizeof(__nv_bfloat16);
                    cmp_b += im.v2.router_bf16x_mats[l].total_bytes;
                    ++enc_n;
                }
            }
            if (bf16x_extra) {
                w70_clear_bf16x_attn();
                auto enc_attn_bf16x = [&](const __nv_bfloat16* wptr, int rows) -> bool {
                    if (!wptr || rows <= 0 || (rows % 8) != 0) return true;
                    im.v2.router_bf16x_mats.emplace_back();
                    auto& dst = im.v2.router_bf16x_mats.back();
                    if (!cuda_ok(v2_router_bf16x::encode_matrix_gpu(
                            wptr, rows, HIDDEN_DIM, dst, &rsc, im.stream), "w70 attn_bf16x encode"))
                        return false;
                    w70_register_bf16x_attn(wptr, &dst);
                    raw_b += size_t(rows) * HIDDEN_DIM * sizeof(__nv_bfloat16);
                    cmp_b += dst.total_bytes;
                    ++enc_extra;
                    return true;
                };
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    const auto& at = im.weights.layers[l].attn;
                    if (!at.has_compressor) continue;
                    if (!enc_attn_bf16x(at.comp_wkv, HEAD_DIM) ||
                        !enc_attn_bf16x(at.comp_wgate, HEAD_DIM)) {
                        v2_router_bf16x::free_scratch(rsc);
                        return false;
                    }
                }
            }
            if (!cuda_ok(cudaStreamSynchronize(im.stream), "w66 router_bf16x sync")) {
                v2_router_bf16x::free_scratch(rsc);
                return false;
            }
            v2_router_bf16x::free_scratch(rsc);
            im.bytes += cmp_b;
            fprintf(stderr, "[dsv41-v2] rank=%d W66_ROUTER_BF16X encoded %d/%d routers +%d attn (%.2f MiB raw -> %.2f MiB) in %.1f ms\n",
                    cfg.tp_rank, enc_n, NUM_LAYERS, enc_extra, raw_b / 1048576.0, cmp_b / 1048576.0, now_ms() - t0);
        }
        // Wave 66 / Wave 70: Lossless FP8H-P2144 zero-SMEM entropy dense weight slab (0 .pack change, 0-ULP).
        // Wave 70 unlocks KT=64 shared_w2 (-18.3 MB/step, DSV41_W70_FP8H_SW2=1) and optional
        // on-the-fly dspark.main_proj + engram.wkv rank shard (DSV41_W70_FP8H_EXTRA=1).
        if (v2_fp8h::fp8h_enabled()) {
            const double t0 = now_ms();
            const int g_local = tp_o_groups_count(cfg.tp_rank, cfg.tp_size);
            const bool sw2_on = w70_fp8h_sw2_enabled();
            const bool extra_on = w70_fp8h_extra_enabled();
            struct Job {
                Fp8Block32Mat* mat;
                const uint8_t* raw_w;
                const uint8_t* raw_s;
                int rows, cols, ld, ld_scale, groups;
            };
            std::vector<Job> jobs;
            jobs.reserve(size_t(TOTAL_LAYERS) * 8 + 4);
            auto add_job = [&](Fp8Block32Mat& m, int grp) {
                const int kt = v2_fp8h::fp8h_tile_kt(m.cols);
                if (m.weight && m.scale && (kt == 128 || (sw2_on && kt == 64)) &&
                    v2_fp8h::fp8h_shape_supported(m.rows, m.cols, grp)) {
                    jobs.push_back({&m, m.weight, m.scale, m.rows, m.cols, m.ld, m.ld_scale, grp});
                }
            };
            for (int l = 0; l < TOTAL_LAYERS; ++l) {
                auto& lw = im.weights.layers[l];
                add_job(lw.attn.wqkv_a, 1);
                add_job(lw.attn.wq_b, 1);
                add_job(lw.attn.wo_a, g_local);
                add_job(lw.attn.wo_b, 1);
                add_job(lw.moe.shared_w13, 1);
                if (sw2_on) add_job(lw.moe.shared_w2, 1);
                if (lw.attn.has_indexer) add_job(lw.attn.idx_wq_b, 1);
                if (extra_on && lw.engram.active && cfg.tp_size == 4 &&
                    lw.engram.wkv.weight && lw.engram.wkv.scale &&
                    lw.engram.wkv.rows == ENGRAM_WKV_OUT && lw.engram.wkv.cols == ENGRAM_FLAT_DIM &&
                    lw.engram.wkv.ld == 0 && lw.engram.wkv.ld_scale == 0) {
                    constexpr int kEngShard = ENGRAM_WKV_OUT / 4; // 6400 rows/rank
                    const int row_off = cfg.tp_rank * kEngShard;
                    if (v2_fp8h::fp8h_tile_kt(ENGRAM_FLAT_DIM) == 128 &&
                        v2_fp8h::fp8h_shape_supported(kEngShard, ENGRAM_FLAT_DIM, 1)) {
                        jobs.push_back({&lw.engram.wkv,
                                        lw.engram.wkv.weight + (size_t)row_off * ENGRAM_FLAT_DIM,
                                        lw.engram.wkv.scale + (size_t)(row_off / 32) * (ENGRAM_FLAT_DIM / 32),
                                        kEngShard, ENGRAM_FLAT_DIM, 0, 0, 1});
                    }
                }
            }
            if (extra_on && im.weights.dspark.main_proj.weight && im.weights.dspark.main_proj.scale) {
                add_job(im.weights.dspark.main_proj, 1);
            }
            size_t base_aligned = 0, grp_aligned = 0, raw_bytes = 0;
            for (const auto& j : jobs) {
                base_aligned += v2_fp8h::fp8h_align_up(v2_fp8h::fp8h_base_bytes(j.rows, j.cols));
                grp_aligned  += v2_fp8h::fp8h_align_up(v2_fp8h::fp8h_grp_bytes(j.rows, j.cols));
                raw_bytes    += size_t(j.rows) * size_t(j.cols);
            }
            if (!cuda_ok(v2_fp8h::fp8h_slab_alloc(im.v2.fp8h_slab, base_aligned, grp_aligned,
                                                  raw_bytes, int(jobs.size()), im.stream, 16),
                         "w66 fp8h slab alloc")) return false;
            im.v2.fp8h_mats.resize(jobs.size());
            for (size_t i = 0; i < jobs.size(); ++i) {
                const auto& j = jobs[i];
                if (!cuda_ok(v2_fp8h::fp8h_slab_encode_mat(im.v2.fp8h_slab, j.raw_w, j.raw_s,
                                                           j.rows, j.cols, im.v2.fp8h_mats[i],
                                                           im.stream, j.ld, j.ld_scale, j.groups),
                             "w66 fp8h encode")) return false;
                j.mat->fp8h = &im.v2.fp8h_mats[i];
            }
            if (!cuda_ok(v2_fp8h::fp8h_slab_finalize(im.v2.fp8h_slab, im.v2.fp8h_mats.data(),
                                                     int(jobs.size()), im.stream),
                         "w66 fp8h finalize")) return false;
            im.bytes += im.v2.fp8h_slab.total_bytes;
            const size_t payload_b = im.v2.fp8h_slab.base_used + im.v2.fp8h_slab.grp_used +
                                     size_t(im.v2.fp8h_slab.tail_used_u32) * 4;
            fprintf(stderr, "[dsv41-v2] rank=%d W66_FP8H encoded %zu mats (sw2=%d extra=%d, %.2f MiB raw -> %.2f MiB payload / %.2f MiB slab, tail=%u/%u u32) in %.1f ms\n",
                    cfg.tp_rank, jobs.size(), int(sw2_on), int(extra_on), raw_bytes / 1048576.0,
                    payload_b / 1048576.0, im.v2.fp8h_slab.total_bytes / 1048576.0,
                    im.v2.fp8h_slab.tail_used_u32, im.v2.fp8h_slab.tail_cap_u32, now_ms() - t0);
        } else if (v2_fp8x::fp8x_enabled()) {
            const double t0 = now_ms();
            const int g_local = tp_o_groups_count(cfg.tp_rank, cfg.tp_size);
            struct Job { Fp8Block32Mat* mat; int groups; };
            std::vector<Job> jobs;
            jobs.reserve(size_t(TOTAL_LAYERS) * 7);
            auto add_job = [&](Fp8Block32Mat& m, int grp) {
                if (m.weight && m.scale && v2_fp8x::fp8x_shape_supported(m.rows, m.cols, grp))
                    jobs.push_back({&m, grp});
            };
            for (int l = 0; l < TOTAL_LAYERS; ++l) {
                auto& lw = im.weights.layers[l];
                add_job(lw.attn.wqkv_a, 1);
                add_job(lw.attn.wq_b, 1);
                add_job(lw.attn.wo_a, g_local);
                add_job(lw.attn.wo_b, 1);
                add_job(lw.moe.shared_w13, 1);
                add_job(lw.moe.shared_w2, 1);
                if (lw.attn.has_indexer) add_job(lw.attn.idx_wq_b, 1);
            }
            size_t tiles_aligned = 0, total_tiles = 0, raw_bytes = 0;
            for (const auto& j : jobs) {
                tiles_aligned += v2_fp8x::fp8x_align_up(v2_fp8x::fp8x_tiles_bytes(j.mat->rows, j.mat->cols));
                total_tiles   += v2_fp8x::fp8x_num_tiles(j.mat->rows, j.mat->cols);
                raw_bytes     += size_t(j.mat->rows) * size_t(j.mat->cols);
            }
            if (!cuda_ok(v2_fp8x::fp8x_slab_alloc(im.v2.fp8x_slab, tiles_aligned, total_tiles, im.stream, 10),
                         "w65 fp8x slab alloc")) return false;
            im.v2.fp8x_mats.resize(jobs.size());
            for (size_t i = 0; i < jobs.size(); ++i) {
                auto& m = *jobs[i].mat;
                if (!cuda_ok(v2_fp8x::fp8x_slab_encode_mat(im.v2.fp8x_slab, m.weight, m.scale,
                                                           m.rows, m.cols, im.v2.fp8x_mats[i],
                                                           im.stream, m.ld, m.ld_scale, jobs[i].groups),
                             "w65 fp8x encode")) return false;
                m.fp8x = &im.v2.fp8x_mats[i];
            }
            if (!cuda_ok(v2_fp8x::fp8x_slab_finalize(im.v2.fp8x_slab, im.stream),
                         "w65 fp8x finalize")) return false;
            im.bytes += im.v2.fp8x_slab.total_bytes;
            fprintf(stderr, "[dsv41-v2] rank=%d W65_FP8X encoded %zu mats (%.2f MiB raw -> %.2f MiB slab, ovf=%u/%u) in %.1f ms\n",
                    cfg.tp_rank, jobs.size(), raw_bytes / 1048576.0,
                    im.v2.fp8x_slab.total_bytes / 1048576.0,
                    im.v2.fp8x_slab.ovf_used, im.v2.fp8x_slab.ovf_cap, now_ms() - t0);
        }
    } else if (cfg.pack_routed &&
        !cuda_ok(pack_tp3_routed(im.weights, im.stream), "pack_tp3_routed")) return false;
    if (cfg.head_screen) {
        if (l2_lmhead_enabled()) {
            if (!cuda_ok(im.l2_head_screen.init(im.weights.lm_head_bf16_tp, vocab_shard,
                                                im.valid_rows_shard, im.vocab_offset, 64, 16,
                                                im.stream),
                         "l2_head_screen.init")) return false;
            im.bytes += im.l2_head_screen.bytes();
            fprintf(stderr, "[dsv41-engine] rank=%d L2 0-ULP head screen (r=64 S=16), %zu extra bytes\n",
                    cfg.tp_rank, im.l2_head_screen.bytes());
        } else {
            if (!cuda_ok(im.head_screen.init(im.weights.lm_head_bf16_tp, vocab_shard,
                                             im.valid_rows_shard, im.vocab_offset, im.stream),
                         "head_screen.init")) return false;
            im.bytes += im.head_screen.bytes();
            fprintf(stderr, "[dsv41-engine] rank=%d %s head screen, BF16 refinement, %zu extra bytes\n",
                    cfg.tp_rank, w60_head_pca() ? "W60 4-bit g16" : "INT8", im.head_screen.bytes());
        }
    }

    if (!cfg.specialist_pool_dir.empty()) {
        if (cfg.enable_dspark && cfg.num_layers >= NUM_LAYERS) {
            const double t0 = now_ms();
            cudaError_t de = im.dspark16_.init(cfg.specialist_pool_dir, im.weights.embed,
                                               im.batch_max_, im.stream);
            if (!cuda_ok(de, "dspark16.init")) {
                fprintf(stderr, "[dsv41-engine] DSpark16 specialist pool init failed for %s\n",
                        cfg.specialist_pool_dir.c_str());
                return false;
            }
            im.dspark16_active_ = true;
            im.dspark16_init_router_template();
            if (!im.alloc_dev(&im.d_dspark16_tok_in_, (size_t)batch::kMaxBatch * 256,
                              "dspark16 tok in") ||
                !im.alloc_dev(&im.d_dspark16_out_tok_, (size_t)batch::kMaxBatch * 15,
                              "dspark16 out tok") ||
                !im.alloc_dev(&im.d_dspark16_out_top2_, (size_t)batch::kMaxBatch * 15,
                              "dspark16 out top2") ||
                !im.alloc_dev(&im.d_dspark16_out_conf_, (size_t)batch::kMaxBatch * 15,
                              "dspark16 out conf")) return false;
            if (cudaMallocHost(reinterpret_cast<void**>(&im.h_dspark16_tok_in_),
                               (size_t)batch::kMaxBatch * 256 * sizeof(int32_t)) != cudaSuccess) {
                fprintf(stderr, "[dsv41-engine] cudaMallocHost dspark16 tok staging failed\n");
                return false;
            }
            cudaError_t re = cudaSuccess;
            for (int b = 0; b < im.batch_max_; ++b)
                re = im.dspark16_.reset_bank(b, im.stream);
            if (!cuda_ok(re, "dspark16 reset banks")) return false;
            if (cfg.tp_rank == 0) {
                fprintf(stderr,
                        "[dsv41-engine] DSpark16 pool active: %d specialists mask=0x%x dir=%s "
                        "batch=%d init=%.1f ms\n",
                        im.dspark16_.num_specialists(), im.dspark16_.loaded_domain_mask(),
                        cfg.specialist_pool_dir.c_str(), im.batch_max_, now_ms() - t0);
            }
        } else {
            fprintf(stderr, "[dsv41-engine] rank=%d specialist pool %s ignored (dspark disabled or layers<%d)\n",
                    cfg.tp_rank, cfg.specialist_pool_dir.c_str(), NUM_LAYERS);
        }
    }

    const size_t mr = (size_t)im.max_rows;
    static_assert(MAX_VERIFY_ROWS < prefill_rows::sp_min_rows);
    size_t local_rows = prefill_rows::residual_capacity(im.max_rows, im.comm.sp4());
    if (im.v2_enabled) {
        const int max_pad = (im.max_rows + 3) & ~3;
        int raw_rows = im.v2.rank_map.balanced
            ? ((max_pad + 3) / 4)
            : std::max<int>(MAX_VERIFY_ROWS,
                            im.v2.rank_map.local_rows(cfg.tp_rank, max_pad));
        raw_rows = std::max<int>(raw_rows, int(local_rows));
        local_rows = size_t(v2_prefill_buf_rows(raw_rows));
    }
    const bool v2_tight = im.v2_enabled;
    const size_t x_rows = v2_tight ? local_rows : mr;
    const size_t ffn_rows = v2_tight ? size_t(MAX_VERIFY_ROWS) : mr;
    size_t engine_saved = 0;
    if (v2_tight) {
        engine_saved = 2 * (mr - x_rows) * HIDDEN_DIM * sizeof(__nv_bfloat16) +
                       (mr - ffn_rows) * HIDDEN_DIM * sizeof(float) +
                       (mr - ffn_rows) * HIDDEN_DIM * sizeof(__nv_bfloat16);
    }
    if(cfg.tp_size==4 && cfg.num_layers && im.weights.layers[0].moe.routed.inter_dim==MOE_INTER_DIM){
        if(!im.comm.sp4() || !im.alloc_dev(&im.ep_shared,ffn_rows*HIDDEN_DIM,"EP full shared"))return false;
    }
    if (!im.v2_enabled) {
        if (!im.init_sp(greatest_prio)) return false;
        if (cfg.tp_size == 4 && cfg.tune_prefill && im.comm.sp4() &&
            !cuda_ok(im.sp.wkv.prewarm_tp4(im.stream, &im.fp8_ws), "SP projection algorithms")) return false;
    }
    bool ok = true;
    ok &= im.alloc_dev(&im.h_buf_a, local_rows * HC_FLAT_DIM, "h_buf_a");
    ok &= im.alloc_dev(&im.h_buf_b, local_rows * HC_FLAT_DIM, "h_buf_b");
    ok &= im.alloc_dev(&im.x_norm, x_rows * HIDDEN_DIM, "x_norm");
    ok &= im.alloc_dev(&im.attn_partial, x_rows * HIDDEN_DIM, "attn_partial");
    ok &= im.alloc_dev(&im.attn_allred, local_rows * HIDDEN_DIM, "attn_allred");
    ok &= im.alloc_dev(&im.ffn_partial, ffn_rows * HIDDEN_DIM, "ffn_partial_f32");
    ok &= im.alloc_dev(&im.ffn_allred, local_rows * HIDDEN_DIM, "ffn_allred");
    // Wave 28: prefix snapshot buffers are allocated lazily per active slot.
    ok &= im.alloc_dev(&im.final_normed, (size_t)MAX_VERIFY_ROWS * HIDDEN_DIM, "final_normed");
    ok &= im.alloc_dev(&im.pre_buf0, local_rows * HC_MULT, "pre_buf0");
    ok &= im.alloc_dev(&im.pre_buf1, local_rows * HC_MULT, "pre_buf1");
    ok &= im.alloc_dev(&im.pre_buf2, local_rows * HC_MULT, "pre_buf2");
    ok &= im.alloc_dev(&im.post_buf, local_rows * HC_MULT, "post_buf");
    ok &= im.alloc_dev(&im.comb_buf, local_rows * HC_MULT * HC_MULT, "comb_buf");
    ok &= im.alloc_dev(&im.d_prefill_tokens, mr, "d_prefill_tokens");
    ok &= im.alloc_dev(&im.d_verify_taps, (size_t)MAX_VERIFY_ROWS * 15360, "d_verify_taps");
    const bool wide_verify_alloc = im.v2_enabled && copy_prefill_verify_enabled() &&
                                   im.v2.rank_map.balanced;
    const size_t tail_tap_rows = wide_verify_alloc
        ? (size_t)WIDE_VERIFY_ROWS
        : (im.v2_enabled && !im.v2.rank_map.balanced ? (size_t)256
                                                     : (im.dspark16_active_ ? (size_t)260
                                                                            : (size_t)132));
    ok &= im.alloc_dev(&im.d_tail_taps, tail_tap_rows * 15360, "d_tail_taps");
    ok &= im.alloc_dev(&im.d_local_top1, (size_t)MAX_VERIFY_ROWS, "d_local_top1");
    ok &= im.alloc_dev(&im.d_global_top1, (size_t)MAX_VERIFY_ROWS, "d_global_top1");
    ok &= im.alloc_dev(&im.d_accepted_rows, (size_t)MAX_VERIFY_ROWS, "d_accepted_rows");
    ok &= im.alloc_dev(&im.draws, MAX_VERIFY_ROWS*coupled::panels,"noise panels");
    ok &= im.alloc_dev(&im.ballot, MAX_VERIFY_ROWS*5*cfg.tp_size,"noise ballot");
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
    if (ok && im.batch_mode_) {
        ok &= im.alloc_dev(&im.d_batch_steps_, (size_t)batch::kMaxBatch, "batch steps");
        ok &= im.alloc_dev(&im.d_batch_row_slot_, (size_t)batch::kMaxPackedRows, "batch row_slot");
        ok &= im.alloc_dev(&im.d_batch_row_local_, (size_t)batch::kMaxPackedRows, "batch row_local");
    }
    if (!ok) {
        fprintf(stderr, "[dsv41-engine] buffer allocation failed\n");
        return false;
    }
    // Wave 23: initialize the cuBLAS handle + workspace used by the wide stock
    // BF16 head (M>16) before any CUDA graph capture so capture stays free of
    // lazy host driver initialization.
    if (im.weights.lm_head_bf16_tp) {
        if (!cuda_ok(cudaMemsetAsync(im.final_normed, 0,
                                     (size_t)MAX_VERIFY_ROWS * HIDDEN_DIM * sizeof(__nv_bfloat16),
                                     im.stream), "bf16 head warmup memset")) return false;
        cudaError_t we = head_top1_bf16(im.final_normed, im.weights.lm_head_bf16_tp, vocab_shard,
                                        im.logits_scratch, im.d_local_top1, MAX_VERIFY_ROWS,
                                        im.vocab_offset, im.valid_rows_shard, im.stream);
        if (!cuda_ok(we, "bf16 head warmup")) return false;
        if (!cuda_ok(cudaStreamSynchronize(im.stream), "bf16 head warmup sync")) return false;
    }

    if (im.v2_enabled && !im.v2_init_buffers()) return false;
    if (im.v2_enabled) {
        if (!im.alloc_dev(&im.v2.amax_local, (size_t)MAX_VERIFY_ROWS, "v2 allmax local") ||
            !im.alloc_dev(&im.v2.amax_global, (size_t)MAX_VERIFY_ROWS, "v2 allmax global"))
            return false;
        if (wide_verify_alloc) {
            // Wave 24: wider per-rank tap staging for all-row prefill taps and
            // prefill-backed wide CopySam verification scratch.
            im.free_dev(im.v2.taps);
            if (!im.alloc_dev(&im.v2.taps, (size_t)(WIDE_VERIFY_ROWS / 4 + 8) * 15360,
                              "v2 wide taps")) return false;
            if (!im.alloc_dev(&im.wide_normed, (size_t)WIDE_VERIFY_ROWS * HIDDEN_DIM,
                              "wide_normed")) return false;
            if (!im.alloc_dev(&im.wide_logits, (size_t)WIDE_LOGITS_CHUNK * vocab_shard,
                              "wide_logits")) return false;
            if (!im.alloc_dev(&im.d_wide_top1_local, (size_t)WIDE_VERIFY_ROWS,
                              "wide top1 local")) return false;
            if (!im.alloc_dev(&im.d_wide_top1_global, (size_t)WIDE_VERIFY_ROWS,
                              "wide top1 global")) return false;
            if (!im.alloc_dev(&im.v2save_kv,
                              (size_t)NUM_LAYERS * WIDE_VERIFY_ROWS * HEAD_DIM,
                              "v2 save kv")) return false;
            if (!im.alloc_dev(&im.v2save_cval,
                              (size_t)3 * WIDE_VERIFY_ROWS * HEAD_DIM,
                              "v2 save cval")) return false;
            if (!im.alloc_dev(&im.v2save_cgate,
                              (size_t)3 * WIDE_VERIFY_ROWS * HEAD_DIM,
                              "v2 save cgate")) return false;
            if (!im.alloc_dev(&im.v2ring_snap, WIDE_RING_BYTES + 2 * WIDE_TAIL_BYTES,
                              "v2 wide ring snap")) return false;
            fprintf(stderr, "[dsv41-v2] wide prefill-verify buffers ready (M<=%d, %.1f MiB)\n",
                    WIDE_VERIFY_ROWS,
                    double((size_t)NUM_LAYERS * WIDE_VERIFY_ROWS * HEAD_DIM * 2 +
                           (size_t)6 * WIDE_VERIFY_ROWS * HEAD_DIM * 4 +
                           (size_t)WIDE_VERIFY_ROWS * HIDDEN_DIM * 2 +
                           (size_t)WIDE_LOGITS_CHUNK * vocab_shard * 4 +
                           WIDE_RING_BYTES + 2 * WIDE_TAIL_BYTES) / (1024.0 * 1024.0));
        }
        if (im.dspark_active && im.v2.ring) {
            DSparkV2Comm vc;
            vc.ring = im.v2.ring.get();
            vc.amax_local = im.v2.amax_local;
            vc.amax_global = im.v2.amax_global;
            if (!cuda_ok(im.dspark.set_v2_comm(vc), "dspark set_v2_comm")) return false;
            im.engram.set_v2_comm(im.v2.ring.get());
        }
        const double MiB = 1024.0 * 1024.0;
        const double rdma_s = double(im.comm.saved_bytes()) / MiB;
        const double moe_s = double(im.moe_ws.saved_bytes()) / MiB;
        const double nsa_s = double(im.nsa_state.saved_bytes()) / MiB;
        const double eng_s = double(im.engram.saved_bytes()) / MiB;
        const double v2_s = double(im.v2.saved_bytes) / MiB;
        const double engn_s = double(engine_saved) / MiB;
        const double total_gib = (rdma_s + moe_s + nsa_s + eng_s + v2_s + engn_s) / 1024.0;
        fprintf(stderr,
                "[dsv41-v2] memory summary: rdma=%.1f MiB moe_ws=%.1f MiB nsa=%.1f MiB "
                "engram=%.1f MiB v2_bufs=%.1f MiB engine=%.1f MiB | total saved=%.2f GiB/rank\n",
                rdma_s, moe_s, nsa_s, eng_s, v2_s, engn_s, total_gib);
    }
    if (!cuda_ok(cudaMemsetAsync(im.d_step, 0, sizeof(DeviceStepState), im.stream),
                 "memset d_step")) return false;
    // Wave 65-B: Pin TP4 Markov FP8 head in hardware persisting L2 on large-L2 GPUs
    // (L2 >= 64 MiB, e.g. RTX PRO 6000 128 MiB) or when explicitly forced via DSV41_W65_L2_PIN=1.
    if (w65_l2_pin_mode() != 0 && im.dspark_active) {
        int dev = 0, l2_bytes = 0, max_persist = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess &&
            max_persist > 0 &&
            (w65_l2_pin_mode() == 1 || l2_bytes >= (64 << 20))) {
            const void* pin_ptr = nullptr;
            size_t pin_bytes = 0;
            if (im.dspark.prepare_markov_l2_pin(im.weights, im.stream, &pin_ptr, &pin_bytes) == cudaSuccess &&
                pin_ptr && pin_bytes > 0) {
                const size_t safe_cap = (l2_bytes <= (32 << 20))
                    ? std::min<size_t>(size_t(max_persist), 12u << 20)
                    : std::min<size_t>(size_t(max_persist), size_t(l2_bytes) / 2u);
                const size_t req_persist = std::min<size_t>(safe_cap, ((pin_bytes + (1u << 20) - 1u) & ~((1u << 20) - 1u)));
                if (req_persist > 0 &&
                    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, req_persist) == cudaSuccess) {
                    cudaStreamAttrValue attr{};
                    attr.accessPolicyWindow.base_ptr = const_cast<void*>(pin_ptr);
                    attr.accessPolicyWindow.num_bytes = std::min<size_t>(pin_bytes, req_persist);
                    attr.accessPolicyWindow.hitRatio = 1.0f;
                    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
                    if (cudaStreamSetAttribute(im.stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess &&
                        cfg.tp_rank == 0) {
                        fprintf(stderr,
                                "[dsv41-w65] L2 persist pinned Markov FP8 head: %.2f MiB/rank (cap=%.1f MiB, L2=%.1f MiB)\n",
                                double(attr.accessPolicyWindow.num_bytes) / (1024.0 * 1024.0),
                                double(req_persist) / (1024.0 * 1024.0),
                                double(l2_bytes) / (1024.0 * 1024.0));
                    }
                }
            }
        }
    }
    if (!im.reset_state()) return false;

    // Prebuild common widths for Bank 0 only. Banks 1..7 are captured lazily
    // on first B=1 use on that bank (BUG 2: graphs embed per-bank pointers).
    if (im.batch_mode_) {
        im.nsa_state.select_slot(0);
        im.engram.select_slot(0);
    }
    for (int m = 1; m <= std::min(16, MAX_VERIFY_ROWS); ++m) {
        if (!cuda_ok(im.build_verify_graph(m), "prebuild_verify_graph")) return false;
    }
    if (!im.reset_state()) return false;

    // Wave 28: finalize local pre-packed fast-boot cache.
    if (im.packed_cache_load_) {
        if (im.packed_cache_.load_missing_count() != 0) {
            auto missing = im.packed_cache_.load_missing_regions();
            std::fprintf(stderr,
                "[packed-cache] rank=%d WARN %zu unconsumed derived cache regions (first=%s; recomputed on GPU)\n",
                cfg.tp_rank, missing.size(), missing.empty() ? "" : missing[0].c_str());
        }
        std::fprintf(stderr, "[packed-cache] rank=%d FASTBOOT complete: restored %.2f GiB\n",
                     cfg.tp_rank,
                     double(im.packed_cache_.load_consumed_bytes()) / (1024.0 * 1024.0 * 1024.0));
        v2pc::set_active_session(nullptr);
        im.packed_cache_.close();
    } else if (im.packed_cache_enabled_) {
        if (cudaStreamSynchronize(im.stream) != cudaSuccess) {
            std::fprintf(stderr, "[packed-cache] rank=%d stream sync before save failed\n",
                         cfg.tp_rank);
        } else if (!im.packed_cache_.commit_record()) {
            std::fprintf(stderr, "[packed-cache] rank=%d cache not written: %s\n",
                         cfg.tp_rank, im.packed_cache_.error().c_str());
        } else {
            std::fprintf(stderr, "[packed-cache] rank=%d wrote %.2f GiB -> %s\n",
                         cfg.tp_rank,
                         double(im.packed_cache_.last_written_bytes()) / (1024.0 * 1024.0 * 1024.0),
                         im.packed_cache_.path().c_str());
        }
        v2pc::set_active_session(nullptr);
    }

    if (!im.comm.wait_model_ready()) return false;
    if (im.dspark_active) {
        if (!cuda_ok(im.dspark.init_pruned_head(im.weights, im.comm, im.stream),
                     "dspark init_pruned_head"))
            return false;
    }
    im.initialized = true;
    return true;
}

void AldriseDsv41Engine::shutdown() {
    if (!impl_) return;
    Impl& im = *impl_;
    v2pc::set_active_session(nullptr);
    im.packed_cache_.close();
    if (im.initialized && im.cfg.tp_rank == 0) {
        StepControlCmd stop_cmd;
        std::memset(&stop_cmd, 0, sizeof(stop_cmd));
        stop_cmd.op = 0;
        im.comm.broadcast_cmd(&stop_cmd);
    }
    if (im.stream) {
        cudaStreamSynchronize(im.stream);
    }
    if (im.shared_stream) {
        cudaStreamSynchronize(im.shared_stream);
        cudaStreamDestroy(im.shared_stream);
        im.shared_stream = nullptr;
    }
    if (im.pf_shared_stream) {
        cudaStreamSynchronize(im.pf_shared_stream);
        cudaStreamDestroy(im.pf_shared_stream);
        im.pf_shared_stream = nullptr;
    }
    if (im.pf_mhc_stream) {
        cudaStreamSynchronize(im.pf_mhc_stream);
        cudaStreamDestroy(im.pf_mhc_stream);
        im.pf_mhc_stream = nullptr;
    }
    if (im.ev_shared_fork) { cudaEventDestroy(im.ev_shared_fork); im.ev_shared_fork = nullptr; }
    if (im.ev_shared_done) { cudaEventDestroy(im.ev_shared_done); im.ev_shared_done = nullptr; }
    if (im.ev_half0_done) { cudaEventDestroy(im.ev_half0_done); im.ev_half0_done = nullptr; }
    if (im.tc_gu_stream) {
        cudaStreamSynchronize(im.tc_gu_stream);
        cudaStreamDestroy(im.tc_gu_stream);
        im.tc_gu_stream = nullptr;
    }
    if (im.ev_tc_gu_fork) { cudaEventDestroy(im.ev_tc_gu_fork); im.ev_tc_gu_fork = nullptr; }
    if (im.ev_tc_gu_done) { cudaEventDestroy(im.ev_tc_gu_done); im.ev_tc_gu_done = nullptr; }
    for (int b = 0; b < batch::kMaxBatch; ++b) {
        for (int i = 0; i <= MAX_VERIFY_ROWS; ++i) {
            if (i <= 16) {
                if (im.prefix_graph[b][i]) { cudaGraphExecDestroy(im.prefix_graph[b][i]); im.prefix_graph[b][i] = nullptr; }
                for (int t = 0; t < 2; ++t) {
                    if (im.suffix_graph[b][t][i]) {
                        cudaGraphExecDestroy(im.suffix_graph[b][t][i]);
                        im.suffix_graph[b][t][i] = nullptr;
                    }
                }
            }
            if (im.noisy_graph[b][i]) { cudaGraphExecDestroy(im.noisy_graph[b][i]); im.noisy_graph[b][i] = nullptr; }
            if (im.no_head_graph[b][i]) { cudaGraphExecDestroy(im.no_head_graph[b][i]); im.no_head_graph[b][i] = nullptr; }
            if (im.graph_exec[b][i]) { cudaGraphExecDestroy(im.graph_exec[b][i]); im.graph_exec[b][i] = nullptr; }
            if (im.graph_exec_long[b][i]) { cudaGraphExecDestroy(im.graph_exec_long[b][i]); im.graph_exec_long[b][i] = nullptr; }
        }
    }
    if (im.v2_enabled) {
        cudaStreamSynchronize(im.stream);
        if (im.v2.ring) {
            try { im.v2.ring->check(); } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] ring check at shutdown: %s\n", ex.what());
            }
            im.v2.ring.reset();
        }
        for (auto& ev : im.v2.prof) {
            if (ev.a) cudaEventDestroy(ev.a);
            if (ev.b) cudaEventDestroy(ev.b);
        }
        im.v2.prof.clear();
        im.v2_shutdown_buffers();
        im.v2.dec_w2_cache.clear();
        im.free_dev(im.v2.amax_local);
        im.free_dev(im.v2.amax_global);
        im.v2.w13.clear();
        im.v2.w13_ready.clear();
        im.v2.w13_fp4.clear();
        im.v2.w13_fp4_ready.clear();
        im.v2.w2_fp4_cache.clear();
        for (int l = 0; l < (int)im.v2.dec_fp4.size(); ++l) {
            if (l < NUM_LAYERS) {
                im.weights.layers[l].attn.dec_fp4 = nullptr;
                im.weights.layers[l].moe.dec_fp4 = nullptr;
            }
            v2_dec_fp4::free_dec_fp4_layer(im.v2.dec_fp4[l]);
        }
        im.v2.dec_fp4.clear();
        for (int l = 0; l < (int)im.v2.pf_dense_fp4.size(); ++l) {
            if (l < NUM_LAYERS) im.weights.layers[l].attn.pf_dense_fp4 = nullptr;
            v2_pf_dense::free_pf_dense_fp4_layer(im.v2.pf_dense_fp4[l]);
        }
        im.v2.pf_dense_fp4.clear();
        for (auto& d : im.v2.dscale) {
            if (d.z13) cudaFree(d.z13);
            if (d.z2) cudaFree(d.z2);
        }
        im.v2.dscale.clear();
        for (uint8_t* p : im.v2.extra_allocs) {
            if (p) cudaFree(p);
        }
        im.v2.extra_allocs.clear();
        v2_fp8x::fp8x_slab_free(im.v2.fp8x_slab);
        im.v2.fp8x_mats.clear();
        v2_fp8h::fp8h_slab_free(im.v2.fp8h_slab);
        im.v2.fp8h_mats.clear();
        w70_clear_bf16x_attn();
        for (auto& rm : im.v2.router_bf16x_mats) v2_router_bf16x::free_matrix(rm);
        im.v2.router_bf16x_mats.clear();
        im.v2.decode_ready.clear();
    }
    if (im.checkpoint.coefficients) cublasDestroy(im.checkpoint.coefficients);
    im.checkpoint.coefficients=nullptr;
    im.free_dev(im.checkpoint.hidden);
    im.free_dev(im.checkpoint.scratch);
    im.free_dev(im.h_buf_a);
    im.free_dev(im.h_buf_b);
    im.free_dev(im.x_norm);
    im.shutdown_sp();im.free_dev(im.ep_shared);
    im.free_dev(im.attn_partial);
    im.free_dev(im.attn_allred);
    im.free_dev(im.ffn_partial);
    im.free_dev(im.ffn_allred);
    im.free_dev(im.final_normed);
    for (auto& sl : im.slots_) {
        im.free_dev(sl.earlier_snapshot.data);
        im.free_dev(sl.prompt_snapshot.data);
        im.free_dev(sl.live_snapshot.data);
        im.free_dev(sl.append_state);
        sl.earlier_snapshot.length = sl.prompt_snapshot.length = sl.live_snapshot.length = 0;
    }
    im.slots_.clear();
    im.pool_.clear();
    im.active_slot_ = -1;
    im.live_length = 0;
    im.cached_tokens_.clear();
    im.cached_segments.clear();
    im.free_dev(im.pre_buf0);
    im.free_dev(im.pre_buf1);
    im.free_dev(im.pre_buf2);
    im.free_dev(im.post_buf);
    im.free_dev(im.comb_buf);
    im.free_dev(im.d_prefill_tokens);
    im.free_dev(im.d_verify_taps);
    im.free_dev(im.d_tail_taps);
    im.free_dev(im.wide_normed);
    im.free_dev(im.wide_logits);
    im.free_dev(im.d_wide_top1_local);
    im.free_dev(im.d_wide_top1_global);
    im.free_dev(im.v2save_kv);
    im.free_dev(im.v2save_cval);
    im.free_dev(im.v2save_cgate);
    im.free_dev(im.v2ring_snap);
    im.free_dev(im.d_local_top1);
    im.free_dev(im.d_global_top1);
    im.free_dev(im.d_accepted_rows);
    im.free_dev(im.draws); im.free_dev(im.ballot);
    im.free_dev(im.d_top64_buf_);
    if (im.h_top64_buf_) { cudaFreeHost(im.h_top64_buf_); im.h_top64_buf_ = nullptr; }
    im.free_dev(im.d_row_inv_t_);
    im.free_dev(im.d_fb_rows_);
    im.free_dev(im.d_fb_max_l_);
    im.free_dev(im.d_fb_inv_t_);
    im.free_dev(im.d_fb_tau_);
    im.free_dev(im.d_fb_cnt_);
    im.free_dev(im.d_fb_seeds_);
    im.free_dev(im.d_fb_pos_);
    im.free_dev(im.d_fb_temps_);
    im.free_dev(im.d_fb_top1_);
    im.top64_cap_ = 0;
    im.free_dev(im.logits_scratch);
    im.free_dev(im.d_step);
    im.free_dev(im.d_batch_steps_);
    im.free_dev(im.d_batch_row_slot_);
    im.free_dev(im.d_batch_row_local_);
    im.free_dev(im.d_dspark16_tok_in_);
    im.free_dev(im.d_dspark16_out_tok_);
    im.free_dev(im.d_dspark16_out_top2_);
    im.free_dev(im.d_dspark16_out_conf_);
    if (im.h_dspark16_tok_in_) {
        cudaFreeHost(im.h_dspark16_tok_in_);
        im.h_dspark16_tok_in_ = nullptr;
    }
    if (im.h_w57_spin_flag) {
        cudaFreeHost(im.h_w57_spin_flag);
        im.h_w57_spin_flag = nullptr;
        im.d_w57_spin_flag = nullptr;
    }
    if (im.d_w57_cancel) {
        cudaFree(im.d_w57_cancel);
        im.d_w57_cancel = nullptr;
    }
    if (im.h_w57_cancel) {
        cudaFreeHost(im.h_w57_cancel);
        im.h_w57_cancel = nullptr;
    }
    for (int b = 0; b < batch::kMaxBatch; ++b) {
        im.free_dev(im.batch_warm_snap_[b].data);
        im.batch_warm_snap_[b].length = 0;
        im.batch_warm_valid_[b] = false;
    }
    for (auto& g : im.batch_graphs_) {
        if (g.exec) cudaGraphExecDestroy(g.exec);
        g.exec = nullptr;
    }
    im.batch_graphs_.clear();
    if (im.batch_queue_) im.batch_queue_->close();

    if (im.dspark16_active_ || im.dspark16_.initialized()) {
        im.dspark16_.shutdown();
        im.dspark16_active_ = false;
    }
    if (im.initialized) {
        if (im.dspark_active) im.dspark.shutdown();
        im.engram.shutdown();
        im.nsa_state.shutdown();
        im.moe_ws.shutdown();
        im.head_screen.shutdown();
        im.l2_head_screen.shutdown();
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
    (void)aldrise_dsv41::w72_dec::apply_env_thread_uclamp_min();

    while (true) {
        StepControlCmd cmd;
        batch::BatchStepCmd bcmd{};
        std::memset(&cmd, 0, sizeof(cmd));
        int kind = 0;
        if (!im.comm.recv_ctrl(&cmd, &bcmd, &kind)) break;
        if (kind == 2) {
            if (!im.batch_worker_step(bcmd)) break;
            continue;
        }
        if (kind != 1) break;
        if (cmd.op == 0) break;
        if (cmd.op == 1) {
            if (!im.begin_request(cmd)) break;
            continue;
        }
        if (cmd.op == 2) {
            int M = cmd.rows;
            if (M <= 0 || M > im.chunk_size || cmd.start_pos < 0 ||
                cmd.start_pos > im.cfg.max_seq_len - M) break;
            std::vector<int32_t> toks((size_t)M);
            if (!im.comm.broadcast_prefill_tokens(toks.data(), M)) break;
            if (!im.process_chunk(cmd, toks.data())) break;
            continue;
        }
        if (cmd.op == 3) {
            GenerationParams p;
            p.max_tokens = cmd.rows;
            p.use_dspark = (cmd.flags & 1) != 0;
            p.use_dual_sam = (cmd.flags & 2) != 0;
            p.adaptive_draft = (cmd.flags & 8) != 0;
            p.ignore_eos = (cmd.flags & 4) != 0;
            p.min_draft = cmd.tokens[2];
            p.max_draft = cmd.tokens[3];
            float th = 0.45f;
            std::memcpy(&th, &cmd.tokens[4], sizeof(float));
            p.confidence_threshold = th;
            p.eos_token_id = cmd.tokens[5];
            p.fork_depth=cmd.tokens[6];p.verify_cut=cmd.tokens[7]!=0;
            p.draft_svd=cmd.tokens[8]!=0;
            p.anchor_already_emitted = (cmd.flags & 64) != 0;
            p.starts_in_think = (cmd.flags & 128) != 0;
            p.max_think_tokens = cmd.tokens[10];
            int32_t anchor = cmd.tokens[0];
            int32_t anchor_pos = cmd.tokens[1];
            const int bank = (im.batch_mode_ && cmd.tokens[9] > 0) ? cmd.tokens[9] - 1 : -1;
            if (bank >= 0 && bank < im.batch_max_) im.batch_bind_bank(bank);
            p.seed=im.seed;p.temperature=im.temperature;p.top_p=im.top_p_;p.top_k=im.top_k_;
            const bool dok = im.decode_loop(p, anchor, anchor_pos, nullptr, nullptr, nullptr, nullptr,
                                            cmd.flags & prefix::interruptible);
            if (bank >= 0 && bank < im.batch_max_) {
                if (im.batch_resume_valid_) {
                    im.anchor_token = im.batch_resume_anchor_;
                }
                im.batch_unbind_bank(bank);
                auto& bc = im.batch_ctx_[size_t(bank)];
                if (im.batch_resume_valid_) {
                    bc.pos = im.batch_resume_pos_;
                    bc.anchor = im.batch_resume_anchor_;
                    bc.anchor_pos = bc.pos - 1;
                }
            }
            if (!dok) break;
            continue;
        }
        break; // invalid command at a request boundary
    }
}

int AldriseDsv41Engine::max_seq_len() const {
    return impl_ && impl_->initialized ? impl_->cfg.max_seq_len : 0;
}

GenerationParams AldriseDsv41Engine::request_defaults() const {
    GenerationParams p;
    if (impl_ && impl_->cfg.spark_fast) {
        p.adaptive_draft = true;
        p.max_draft = MAX_VERIFY_ROWS - 1;
        p.fork_depth = 3;
        p.draft_svd = true;
        const char* vc = std::getenv("DSV41_VERIFY_CUT_DEFAULT");
        p.verify_cut = vc ? (std::atoi(vc) != 0) : true;
    } else if (impl_ && impl_->dspark_active &&
               impl_->dspark.block_size() > DSPARK_BLOCK_SIZE) {
        p.max_draft = std::max(p.max_draft, impl_->dspark.block_size());
    }
    return p;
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
    if (prompt_ids.size() > size_t(im.cfg.max_seq_len)) {
        fprintf(stderr, "[dsv41-engine] prompt length %zu exceeds max_seq_len %d\n",
                prompt_ids.size(), im.cfg.max_seq_len);
        return false;
    }

    if (out_ids) out_ids->clear();
    if (out_metrics) *out_metrics = GenerationMetrics{};

    const bool echo_lp = params.echo_logprobs;
    if (echo_lp && (!im.v2_enabled || im.cfg.tp_size != 4 || im.cfg.num_layers != NUM_LAYERS ||
                    !im.weights.lm_head_bf16_tp || !im.wide_normed || !im.wide_logits ||
                    !im.v2.rank_map.balanced || !im.v2.ring)) {
        fprintf(stderr, "[dsv41-engine] echo_logprobs requires TP4 V2 balanced wide buffers\n");
        return false;
    }

    if (params.chat_top_logprobs > 20) {
        fprintf(stderr, "[dsv41-engine] chat_top_logprobs=%d exceeds max 20\n",
                params.chat_top_logprobs);
        return false;
    }
    if (params.chat_top_logprobs >= 0 && !im.weights.lm_head_bf16_tp && !im.weights.lm_head_tp.weight) {
        fprintf(stderr, "[dsv41-engine] chat_top_logprobs requires LM head weights\n");
        return false;
    }

    if(params.fork_depth<0 || params.fork_depth>3 || !std::isfinite(params.temperature) ||
       params.temperature<0 || (params.temperature>0 && !im.weights.lm_head_bf16_tp))return false;
    GenerationParams eff = params; // mutated below for warm-replay fast path
    int room = im.cfg.max_seq_len - (int)prompt_ids.size();
    if (room < 0) room = 0;
    if (eff.max_tokens > room) eff.max_tokens = room;

    if (out_metrics) out_metrics->prompt_tokens = int(prompt_ids.size());

    // ---------------- Prefill (chunked, eager) ----------------
    double t_prefill = now_ms();
    int P = (int)prompt_ids.size();
    if (echo_lp && im.cfg.tp_rank == 0) {
        im.prompt_lp_len = P;
        im.prompt_lp_host.assign((size_t)P, 0.0f);
    }
    // Explicit offline diagnostic only. The first short request logs prompt
    // IDs and last-row residuals for comparison to the checkpoint model.
    if (im.first_request) {
        im.first_request = false;
        const char* opt = std::getenv("DSV41_TRACE_FIRST");
        im.trace_last_row = opt && std::strcmp(opt, "1") == 0 && P <= 128 && P <= im.slice_size;
        if (im.trace_last_row) {
            fprintf(stderr, "[reference ids]");
            for (int id : prompt_ids) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n");
        }
    }
    bool save = im.cache_enabled && params.prefix_cache && P >= prefix::minimum;
    // P1: a cold (prefix_cache == false) request must not be cut at the
    // 256-aligned prefix-cache assistant boundary.  That boundary leaves a
    // tiny trailing segment (e.g. 16,357 -> 16,128 + 229) that launches a
    // second 40-layer chunk for almost no work.  Cached requests keep the
    // original segment schedule bit-exact.
    auto ends = save ? prefix::segments(prompt_ids, im.cache_enabled)
                     : std::vector<int>{P};
    int chosen_slot = im.ephemeral_slot_;
    prefix::Match hit{};
    if (echo_lp) {
        // Exact full-prompt scoring: cold full-40-layer execution, no prefix
        // cache shortcut or bounded-prefill omission.
        save = false;
        ends.assign(1, P);
        chosen_slot = im.ephemeral_slot_;
        hit.keep = 0;
        hit.source = prefix::cold;
        hit.slot = chosen_slot;
    } else {
        if (save && im.cfg.tp_rank == 0) {
            for (int i = 0; i < im.num_persistent_slots_; ++i) {
                auto& pm = im.pool_.mutable_slot(i);
                pm.earlier_len = im.slots_[size_t(i)].earlier_snapshot.length;
                pm.prompt_len = im.slots_[size_t(i)].prompt_snapshot.length;
                if (pm.has_live_snapshot) pm.live_len = im.slots_[size_t(i)].saved_live_len;
            }
            auto res = im.pool_.find(prompt_ids, ends, params.cache_salt,
                                     im.active_slot_, im.live_length);
            if (res.slot >= 0) chosen_slot = res.slot;
            hit.keep = res.keep;
            hit.source = static_cast<prefix::Source>(res.source);
        }
        hit.slot = chosen_slot;
    }
    if (im.cfg.tp_rank == 0) {
        const bool active_persistent = im.active_slot_ >= 0 &&
            im.active_slot_ < im.num_persistent_slots_;
        const bool old_valid = active_persistent && im.active_slot_ != chosen_slot &&
            im.live_length > 0 && int(im.host_seq.size()) >= im.live_length &&
            (!im.cache_enabled || im.pool_.slot(im.active_slot_).valid);
        hit.save_old = old_valid;
    }
    // No scratch cache key survives a bypass, partial prefill, or failed decode.
    im.cached_tokens_.clear();
    im.cached_segments.clear();
    if (!im.prefill(prompt_ids, ends, hit, save, eff, user_ctx)) {
        if (im.cfg.tp_rank == 0 && save && chosen_slot < im.num_persistent_slots_)
            im.pool_.invalidate(chosen_slot);
        im.trace_last_row = false;
        return false;
    }
    if (echo_lp && params.out_logprobs && im.cfg.tp_rank == 0)
        *params.out_logprobs = im.prompt_lp_host;
    if (params.chat_top_logprobs >= 0 && params.out_first_logprobs && im.cfg.tp_rank == 0)
        *params.out_first_logprobs = im.first_lp_host_;
    if (out_metrics) out_metrics->prefix_cached_tokens = hit.keep;
    if (im.trace_last_row) {
        fprintf(stderr, "[reference next] %d\n", im.anchor_token);
        im.trace_last_row = false;
    }
    if (out_metrics) out_metrics->prefill_ms = now_ms() - t_prefill;

    // FIX C: sub-20 ms exact warm replay. When the full prompt matches the
    // saved prompt_snapshot (keep == P), begin_request() already restored the
    // rings/tails + last normalized hidden row (~11.5 us) and evaluate_anchor()
    // re-ran the exact LM head (~1-2 ms). Stream that bit-exact first token
    // immediately; for max_tokens == 1 skip the extra 40-layer decode round
    // entirely. For longer outputs decode_loop continues from the same anchor
    // with anchor_already_emitted so row 0 is not emitted twice.
    const bool exact_prompt_hit = !echo_lp && hit.keep == P &&
                                  hit.source == prefix::prompt && P >= prefix::minimum;
    if (exact_prompt_hit && eff.max_tokens > 0) {
        const int32_t first = im.anchor_token;
        const bool first_eos = !eff.ignore_eos && first == eff.eos_token_id;
        if (!first_eos) {
            if (out_ids) out_ids->push_back(first);
            if (on_token) on_token(first, user_ctx);
            if (out_metrics) out_metrics->output_tokens = 1;
        }
        if (first_eos || eff.max_tokens <= 1) {
            if (out_metrics) out_metrics->output_tokens = first_eos ? 0 : 1;
            return true;
        }
        eff.anchor_already_emitted = true;
    }

    // ---------------- Decode/Verify ----------------
    StepControlCmd gcmd;
    std::memset(&gcmd, 0, sizeof(gcmd));
    gcmd.op = 3;
    gcmd.start_pos = P - 1; // anchor_pos (tap position)
    gcmd.rows = eff.max_tokens;
    gcmd.flags = (eff.use_dspark ? 1 : 0) | (eff.use_dual_sam ? 2 : 0) |
                 (eff.ignore_eos ? 4 : 0) | (eff.adaptive_draft ? 8 : 0) |
                 (eff.anchor_already_emitted ? 64 : 0) |
                 (eff.starts_in_think ? 128 : 0) |
                 (eff.cancelled ? prefix::interruptible : 0);
    gcmd.tokens[0] = im.anchor_token;
    gcmd.tokens[1] = P - 1;
    gcmd.tokens[2] = eff.min_draft;
    gcmd.tokens[3] = eff.max_draft;
    float th = eff.confidence_threshold;
    std::memcpy(&gcmd.tokens[4], &th, sizeof(float));
    gcmd.tokens[5] = eff.eos_token_id;
    gcmd.tokens[6]=eff.fork_depth;gcmd.tokens[7]=eff.verify_cut;gcmd.tokens[8]=eff.draft_svd;
    gcmd.tokens[10] = eff.max_think_tokens;
    if (!im.comm.broadcast_cmd(&gcmd)) return false;

    GenerationMetrics local;
    auto* metrics = out_metrics ? out_metrics : &local;
    if (!im.decode_loop(eff, im.anchor_token, P - 1, out_ids, metrics, on_token, user_ctx,
                        eff.cancelled != nullptr)) {
        if (im.cfg.tp_rank == 0 && save && chosen_slot < im.num_persistent_slots_)
            im.pool_.invalidate(chosen_slot);
        return false;
    }
    if (eff.cancelled && eff.cancelled(user_ctx)) {
        if (im.cfg.tp_rank == 0 && save && chosen_slot < im.num_persistent_slots_)
            im.pool_.invalidate(chosen_slot);
        return false;
    }
    if (save) {
        im.cached_tokens_ = prompt_ids;
        im.cached_segments = std::move(ends);
        // Decode uses a different reduction schedule. Canonicalize only the
        // emitted reply, excluding EOS and speculative overrun, before using
        // the live end as a cold-equivalent continuation.
        if (metrics->output_tokens && prefix::assistant_boundary(prompt_ids, P)) {
            const double start = now_ms();
            const int end = P + metrics->output_tokens;
            im.cached_tokens_.insert(im.cached_tokens_.end(), im.host_seq.begin() + P,
                                     im.host_seq.begin() + end);
            auto reply_ends = prefix::segments(im.cached_tokens_, true);
            prefix::Match promo;
            promo.keep = P;
            promo.source = prefix::prompt;
            promo.slot = im.active_slot_;
            if (!im.prefill(im.cached_tokens_, reply_ends, promo, false,
                            eff, user_ctx, true)) {
                im.cached_tokens_.clear();
                im.cached_segments.clear();
                if (im.cfg.tp_rank == 0 && chosen_slot < im.num_persistent_slots_)
                    im.pool_.invalidate(chosen_slot);
                return false;
            }
            im.cached_segments = std::move(reply_ends);
            metrics->cache_prepare_ms = now_ms() - start;
        }
        if (im.cfg.tp_rank == 0 && chosen_slot >= 0 &&
            chosen_slot < im.num_persistent_slots_) {
            auto& sr = im.slots_[size_t(chosen_slot)];
            im.pool_.commit(chosen_slot, im.cached_tokens_, im.cached_segments,
                            params.cache_salt, sr.earlier_snapshot.length,
                            sr.prompt_snapshot.length, im.live_length, ++im.prefix_clock_);
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Wave 30: continuous batching public API (rank 0 service / HTTP submit)
// ----------------------------------------------------------------------------
bool AldriseDsv41Engine::batch_service_enabled() const {
    return impl_ && impl_->batch_mode_;
}

int AldriseDsv41Engine::batch_max_slots() const {
    return impl_ ? impl_->batch_max_ : 0;
}

bool AldriseDsv41Engine::batch_submit(batch::RequestPtr req) {
    if (!impl_ || !impl_->batch_mode_ || !impl_->batch_queue_ || !req) return false;
    if (req->cfg.chat_top_logprobs >= 0 || req->cfg.echo_logprobs) req->exclusive = true;
    req->state.store(int(batch::kReqQueued), std::memory_order_release);
    impl_->batch_queue_->push(req);
    return true;
}

void AldriseDsv41Engine::run_batch_service(std::atomic<bool>* stop_flag) {
    if (!impl_ || !impl_->batch_mode_) return;
    if (impl_->cfg.tp_rank != 0) return;
    impl_->run_batch_service_impl(stop_flag);
}

void AldriseDsv41Engine::shutdown_batch_service() {
    if (!impl_ || !impl_->batch_queue_) return;
    impl_->batch_queue_->close();
}

} // namespace aldrise_dsv41

#endif // DSV41_NSA_PREFIX_VIEW
