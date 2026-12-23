#include "dsv41_aldrise.cuh"
#include "mhc_kernels_impl.cuh"
#include "checkpoint_math.cuh"
#include "nsa_rope_quant_impl.cuh"
#include "tp4_fast_attn.cuh"
#include "v2_sp64_attn.cuh"
#include "v2_w72_kv_nvfp4.cuh"
#include "comp_gemm_w10.cuh"
#include "v2_dec_fp4.cuh"
#include "v2_pf_dense_fp4.cuh"
#include "w22_decode_opt.cuh"
#include "v2_fp4_kv_decode.cuh"
#include "v2_sparse_attn_mma.cuh"
#include "v2_topk_par_radix.cuh"
#include "v2_sparse_attn_union.cuh"
#include "v2_router_bf16x.cuh"
#include <cmath>
#include <cstddef>
#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace aldrise_dsv41 {

// Wave 44 kill switches (default ON; 0 restores the legacy bit-exact path).
static inline bool w44_fp4_index_k_on() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_FP4_INDEX_K");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
static inline bool w44_sparse_mma_on() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_SPARSE_MMA");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
// Wave 65 Qwen4 V8.2 ports:
//   - DSV41_W65_SPARSE_UNION: 4-row union-dedup sparse MQA-512 attention (default OFF:
//     verified 11/11 parity cos=0.999999997, but 0.52-0.79x vs mma_w54 on DSV41 MQA-16)
//   - DSV41_W65_PAR_TOPK: 0=off, 4=4-pass 256-bin (default, 1.35x@8K..12.4x@524K), 3=3-pass 2048-bin
//   - DSV41_W65_PAR_TOPK_MIN_VIS: minimum vis threshold to engage multi-CTA top-k (default 8192)
static inline bool w65_sparse_union_on() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W65_SPARSE_UNION");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}
static inline int w73_sparse_union_max_m() {
    static const int lim = []() {
        const char* v = std::getenv("DSV41_W73_SPARSE_UNION_MAX_M");
        return (v && *v) ? std::max(0, std::atoi(v)) : 0;
    }();
    return lim;
}
static inline int w65_par_topk_mode() {
    static const int mode = []() {
        const char* v = std::getenv("DSV41_W65_PAR_TOPK");
        if (!v || !v[0]) return 4;
        const int m = std::atoi(v);
        return (m == 0 || m == 3 || m == 4) ? m : 4;
    }();
    return mode;
}
static inline int w65_par_topk_min_vis() {
    static const int mv = []() {
        const char* v = std::getenv("DSV41_W65_PAR_TOPK_MIN_VIS");
        return (v && v[0]) ? std::atoi(v) : 8192;
    }();
    return mv;
}

// Wave 70: BF16X lossless codec lookup for comp_wkv/comp_wgate (registered at boot under DSV41_W70_FP8H_EXTRA=1).
struct W70Bf16xAttnEntry {
    const __nv_bfloat16* raw = nullptr;
    const v2_router_bf16x::RouterMat* mat = nullptr;
};
static std::vector<W70Bf16xAttnEntry>& w70_bf16x_attn_reg() {
    static std::vector<W70Bf16xAttnEntry> reg;
    return reg;
}
void w70_clear_bf16x_attn() {
    w70_bf16x_attn_reg().clear();
}
void w70_register_bf16x_attn(const __nv_bfloat16* raw, const v2_router_bf16x::RouterMat* mat) {
    if (!raw || !mat || !mat->valid()) return;
    auto& reg = w70_bf16x_attn_reg();
    for (auto& e : reg) {
        if (e.raw == raw) { e.mat = mat; return; }
    }
    reg.push_back({raw, mat});
}
static inline const v2_router_bf16x::RouterMat* w70_lookup_bf16x_attn(const __nv_bfloat16* raw) {
    const auto& reg = w70_bf16x_attn_reg();
    for (const auto& e : reg) {
        if (e.raw == raw) return e.mat;
    }
    return nullptr;
}

static inline bool w70_attn_ov_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W70_ATTN_OV");
        if (e && *e) return std::atoi(e) != 0;
        const char* e66 = std::getenv("DSV41_W66_ATTN_OV");
        if (e66 && *e66) return std::atoi(e66) != 0;
        return true;
    }();
    return on;
}

// A different grouping of the 10 softmax partials can round a marginal
// FP8 activation differently. Pin the scalar target's split for parity runs.
static inline int sparse_mma_split(int adaptive) {
    static const int fixed = [] {
        const char* v = std::getenv("DSV41_W49_MMA_SPLIT");
        const int n = v ? std::atoi(v) : 0;
        return n >= 1 && n <= 24 ? n : 0;
    }();
    return fixed ? fixed : adaptive;
}

// Wave 45: env-gated per-layer decode-core sub-phase profiler (eager only).
// Records cudaEvents on the caller's stream; off => zero overhead.
namespace w45core {
constexpr int kMaxEv = 1024;
struct State {
    bool enabled = false;
    bool ev_init = false;
    cudaEvent_t ev[kMaxEv] = {};
    int tag[kMaxEv] = {};
    int n = 0;
    int layers = 0, fp4_layers = 0, mma_layers = 0;
};
static State g;
static void ensure_events() {
    if (g.ev_init) return;
    for (int i = 0; i < kMaxEv; ++i) {
        if (cudaEventCreate(&g.ev[i]) != cudaSuccess) {
            g.enabled = false;
            return;
        }
    }
    g.ev_init = true;
}
static inline void mark(int phase, cudaStream_t s) {
    if (!g.enabled || g.n >= kMaxEv) return;
    if (!g.ev_init) ensure_events();
    if (!g.ev_init) return;
    cudaEventRecord(g.ev[g.n], s);
    g.tag[g.n] = phase;
    g.n++;
}
} // namespace w45core

void w45_core_prof_enable(bool on) {
    w45core::g.enabled = on;
    if (on) w45core::ensure_events();
}
void w45_core_prof_begin() {
    w45core::g.n = 0;
    w45core::g.layers = 0;
    w45core::g.fp4_layers = 0;
    w45core::g.mma_layers = 0;
}
void w45_core_prof_end(double out_ms[16], int fired[3]) {
    for (int i = 0; i < 16; ++i) out_ms[i] = 0.0;
    fired[0] = w45core::g.fp4_layers;
    fired[1] = w45core::g.mma_layers;
    fired[2] = w45core::g.layers;
    auto& g = w45core::g;
    if (!g.enabled || !g.ev_init || g.n < 2) return;
    for (int i = 1; i < g.n; ++i) {
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, g.ev[i - 1], g.ev[i]) != cudaSuccess) ms = 0.f;
        const int t = g.tag[i];
        if (t >= 1 && t <= 4) out_ms[t - 1] += ms;
        else if (t == 5) out_ms[4] += ms;
        else if (t >= 10 && t <= 16) out_ms[6 + (t - 10)] += ms;
        else if (t >= 21 && t <= 23) out_ms[13 + (t - 21)] += ms;
    }
    out_ms[5] = (double)g.n;
}

__device__ __forceinline__ bool step_visible(const DeviceStepState* step, int row, int i) {
    if (!step || i < 0) return false;
    const uint64_t bit = (i < 64) ? (step->anc_mask[row] >> i)
                                  : (step->anc_mask_hi[row] >> (i - 64));
    return (bit & 1ull) != 0;
}

// Wave 46: per-bank pointer table for dynamic-row (water-filled) decode core.
struct BankDynPtrs {
    __nv_bfloat16* ring[8] = {};
    __nv_bfloat16* comp[8] = {};
    __nv_bfloat16* prov_comp[8] = {};
    __nv_bfloat16* prov_ik[8] = {};
    __nv_bfloat16* index_k[8] = {};
    const uint8_t* ik_nib[8] = {};
    const uint8_t* ik_scale[8] = {};
    const float* kv_tail[8] = {};
    const float* sc_tail[8] = {};
    float* pcv[8] = {};
    float* pcg[8] = {};
};

struct W70NsaImplBase {
    bool canonical_attn = false;
    bool fuse_attn_fp8 = false, full_wo = false, index_bound = false;
    int tp_rank = 0, tp_size = 3, max_seq_len = 0, max_rows = 0;
    bool v2_tight = false;
    size_t attn_out_elems = 0;
    size_t saved_bytes = 0;
    float *d_freqs_[2] = {};
    __nv_bfloat16 *d_window_rings_ = nullptr;
    __nv_bfloat16 *d_comp_kv_[4] = {};
    uint8_t *d_comp_kv_fp4_[4] = {};
    __nv_bfloat16 *d_index_k_[4] = {};
    uint8_t *d_index_nib_[4] = {};
    uint8_t *d_index_scale_[4] = {};
    __nv_bfloat16 *d_prov_comp_kv_[4] = {};
    __nv_bfloat16 *d_prov_index_k_[4] = {};
    float *d_prov_cval_[3] = {}, *d_prov_cgate_[3] = {};
    int32_t *d_commit_rows_ = nullptr;
    float *d_comp_kv_tail_ = nullptr, *d_comp_score_tail_ = nullptr;
    // Wave 24: prefill-backed wide verify save views (null outside a wide step).
    __nv_bfloat16 *v2_verify_save_kv = nullptr;
    float *v2_verify_save_cval = nullptr, *v2_verify_save_cgate = nullptr;
    int v2_verify_save_cap = 0;
    __nv_bfloat16 *d_saved_rings_ = nullptr;
    float *d_saved_kv_tails_ = nullptr, *d_saved_sc_tails_ = nullptr;
    // Wave 30 continuous batching: per-stream active KV/NSA banks.
    // Empty banks vector keeps the legacy single-bank fields untouched.
    struct SlotBank {
        int cap = 0; // FIX B: per-bank context capacity (bank 0 = max_seq_len)
        __nv_bfloat16 *window_rings = nullptr;
        __nv_bfloat16 *comp_kv[4] = {};
        uint8_t *comp_kv_fp4[4] = {};
        __nv_bfloat16 *index_k[4] = {};
        uint8_t *index_nib[4] = {};
        uint8_t *index_scale[4] = {};
        __nv_bfloat16 *prov_comp_kv[4] = {};
        __nv_bfloat16 *prov_index_k[4] = {};
        float *prov_cval[3] = {};
        float *prov_cgate[3] = {};
        __nv_bfloat16 *saved_rings = nullptr;
        float *comp_kv_tail = nullptr;
        float *comp_score_tail = nullptr;
    };
    std::vector<SlotBank> banks;
    int active_slot = 0;
    int slot_alloc_rows = MAX_VERIFY_ROWS;
    bool batch_banks() const { return !banks.empty(); }
    int bank_count() const { return banks.empty() ? 1 : int(banks.size()); }
    __nv_bfloat16 *cur_window_rings() const {
        return banks.empty() ? d_window_rings_ : banks[size_t(active_slot)].window_rings;
    }
    __nv_bfloat16 *cur_comp_kv(int b) const {
        return banks.empty() ? d_comp_kv_[b] : banks[size_t(active_slot)].comp_kv[b];
    }
    uint8_t *cur_comp_kv_fp4(int b) const {
        return banks.empty() ? d_comp_kv_fp4_[b] : banks[size_t(active_slot)].comp_kv_fp4[b];
    }
    __nv_bfloat16 *cur_index_k(int b) const {
        return banks.empty() ? d_index_k_[b] : banks[size_t(active_slot)].index_k[b];
    }
    uint8_t *cur_index_nib(int b) const {
        return banks.empty() ? d_index_nib_[b] : banks[size_t(active_slot)].index_nib[b];
    }
    uint8_t *cur_index_scale(int b) const {
        return banks.empty() ? d_index_scale_[b] : banks[size_t(active_slot)].index_scale[b];
    }
    __nv_bfloat16 *cur_prov_comp_kv(int b) const {
        return banks.empty() ? d_prov_comp_kv_[b] : banks[size_t(active_slot)].prov_comp_kv[b];
    }
    __nv_bfloat16 *cur_prov_index_k(int b) const {
        return banks.empty() ? d_prov_index_k_[b] : banks[size_t(active_slot)].prov_index_k[b];
    }
    float *cur_prov_cval(int b) const {
        return banks.empty() ? d_prov_cval_[b] : banks[size_t(active_slot)].prov_cval[b];
    }
    float *cur_prov_cgate(int b) const {
        return banks.empty() ? d_prov_cgate_[b] : banks[size_t(active_slot)].prov_cgate[b];
    }
    __nv_bfloat16 *cur_saved_rings() const {
        return banks.empty() ? d_saved_rings_ : banks[size_t(active_slot)].saved_rings;
    }
    float *cur_kv_tail() const {
        return banks.empty() ? d_comp_kv_tail_ : banks[size_t(active_slot)].comp_kv_tail;
    }
    float *cur_score_tail() const {
        return banks.empty() ? d_comp_score_tail_ : banks[size_t(active_slot)].comp_score_tail;
    }
    BankDynPtrs dyn_ptrs(int layer_id) const {
        BankDynPtrs p{};
        const int bankk = layer_kv_bank(layer_id);
        if (banks.empty()) {
            p.ring[0] = d_window_rings_ + (size_t)layer_id * WINDOW_SIZE * HEAD_DIM;
            if (bankk >= 0) {
                p.comp[0] = d_comp_kv_[bankk];
                p.prov_comp[0] = d_prov_comp_kv_[bankk];
                p.prov_ik[0] = d_prov_index_k_[bankk];
                p.index_k[0] = d_index_k_[bankk];
                p.ik_nib[0] = d_index_nib_[bankk];
                p.ik_scale[0] = d_index_scale_[bankk];
                if (bankk < 3) { p.pcv[0] = d_prov_cval_[bankk]; p.pcg[0] = d_prov_cgate_[bankk]; }
            }
            p.kv_tail[0] = d_comp_kv_tail_;
            p.sc_tail[0] = d_comp_score_tail_;
        } else {
            const int nb = std::min(8, int(banks.size()));
            for (int b = 0; b < nb; ++b) {
                const SlotBank& sb = banks[size_t(b)];
                p.ring[b] = sb.window_rings + (size_t)layer_id * WINDOW_SIZE * HEAD_DIM;
                if (bankk >= 0) {
                    p.comp[b] = sb.comp_kv[bankk];
                    p.prov_comp[b] = sb.prov_comp_kv[bankk];
                    p.prov_ik[b] = sb.prov_index_k[bankk];
                    p.index_k[b] = sb.index_k[bankk];
                    p.ik_nib[b] = sb.index_nib[bankk];
                    p.ik_scale[b] = sb.index_scale[bankk];
                    if (bankk < 3) { p.pcv[b] = sb.prov_cval[bankk]; p.pcg[b] = sb.prov_cgate[bankk]; }
                }
                p.kv_tail[b] = sb.comp_kv_tail;
                p.sc_tail[b] = sb.comp_score_tail;
            }
        }
        return p;
    }
    __nv_bfloat16 *d_qkv_a_ = nullptr;
    __nv_bfloat16 *d_qr_ = nullptr, *d_q_ = nullptr, *d_kv_ = nullptr, *d_window_cat_ = nullptr;
    __nv_bfloat16 *d_latent_ = nullptr, *d_ik_ = nullptr, *d_iq_ = nullptr;
    __nv_bfloat16 *d_attn_out_ = nullptr, *d_og_ = nullptr;
    float *d_cval_ = nullptr, *d_cgate_ = nullptr, *d_iw_ = nullptr, *d_scores_ = nullptr;
    float *d_mhc_rms_ = nullptr, *d_mhc_mix_ = nullptr;
    int *d_mhc_sink_ctr_ = nullptr;
    float *d_attn_partial_m_ = nullptr, *d_attn_partial_l_ = nullptr, *d_attn_partial_acc_ = nullptr;
    uint8_t *d_cand_mask_ = nullptr;
    int32_t *d_topk_idxs_ = nullptr;
    size_t score_words = 0;
    // Wave 65 Qwen4 V8.2 ports scratch (< 7 MiB total):
    uint32_t *d_par_topk_scratch_ = nullptr;
    int par_topk_max_rows_ = 0;
    int par_topk_pos_hint_ = -1;
    w65_union::UnionScratch union_scratch_{};
    struct V2AttnBuf {
        int max_rows_pad = 0;
        int local_cap = 0;
        __nv_bfloat16 *kv_full = nullptr;
        __nv_bfloat16 *win = nullptr;
        void *ag_local = nullptr;
        void *ag_full = nullptr;
        float *cval_local = nullptr;
        float *cgate_local = nullptr;
        uint8_t *cand_local = nullptr;
        __nv_bfloat16 *kv_stage = nullptr;
        uint8_t *comp_stage = nullptr;
        uint8_t *win_fp4 = nullptr;
        int win_lo = 0;
        int win_old = 0;
        int qr_fp8_lt_rows = 0;
        int qr_fp8_lt_gemm_m = 0;
        int qr_norm_pending = 0;
        int comp_ag_packed_rows = 0;
        int comp_ag_packed_ratio = 0;
        V2RankMap rank_map{};
        struct FusedPrepW {
            __nv_bfloat16* w = nullptr;
            const __nv_bfloat16* k_ptr = nullptr;
            const __nv_bfloat16* g_ptr = nullptr;
            const __nv_bfloat16* i_ptr = nullptr;
            int n_tot = 0;
            bool has_gate = false;
            bool has_idx = false;
        } fused_prep[40]{};
    } v2;
};

struct NsaMhcState::Impl : W70NsaImplBase {};

static constexpr int SPLIT_KV_MAX = 16;   // Wave 17: max partial slots (M<=4 uses SP=32 on <=4*24 rows)

// Wave 15: pre-quantized NVFP4 compressed-KV shadows for sparse attention.
static bool pf_attn_kvfp4_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DSV41_PF_ATTN_KV_FP4");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}
// Wave 72: 0-bit-diff model-native 288 B NVFP4 compressed KV + upgraded sp64
// attention (window stays exact BF16; compressed KV unpacks exact BF16 in regs).
static bool w72_nvfp4_kv_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DSV41_W72_NVFP4_KV");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}
static int pf_attn_kvfp4_max_l() {
    static const int m = [] {
        const char* e = std::getenv("DSV41_PF_ATTN_KV_FP4_MAX_L");
        return (e && e[0]) ? std::atoi(e) : 35;
    }();
    return m;
}
// Wave 16: fuse wq_b -> RoPE(448..511) -> 288 B/head NVFP4 Q + direct NVFP4 Q load in sp64.
// Active only when DSV41_PF_ATTN_KV_FP4=1 & DSV41_PF_DENSE_FP4=1 & L2..MAX_L (same gate as kvfp4).
static bool pf_wqb_nvf4_q_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DSV41_PF_WQB_NVF4_Q");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}
// Wave 24-B: packed KV allgather (544 B/row MXFP8, bit-exact decode).
// Default ON on L2..L38; DSV41_V2_KV_AG_FP8=0 disables. Disabled for the
// experimental A/B split-attention path (AB path keeps BF16 1024 B rows) and
// while a prefill-backed wide CopySam verify save buffer is armed.
static bool kv_ag_fp8_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DSV41_V2_KV_AG_FP8");
        if (!e || !e[0]) return true;
        return std::atoi(e) != 0;
    }();
    return on;
}
static bool kv_ag_ab_attn_path() {
    static const bool on = [] {
        const char* e = std::getenv("DSV41_V2_AB_ATTN");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}
static bool kv_ag_fp8_layer(int layer) {
    (void)layer;
    return kv_ag_fp8_enabled() && !kv_ag_ab_attn_path();
}

__global__ void k_fill_f32(float *p, size_t n, float v) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = v;
}
__global__ void k_fill_i32(int32_t *p, size_t n, int32_t v) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = v;
}
__global__ void k_copy_ring(__nv_bfloat16 *dst, const __nv_bfloat16 *src) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < WINDOW_SIZE * HEAD_DIM) dst[i] = src[i];
}
__global__ void k_ring_prepare(__nv_bfloat16 *ring, __nv_bfloat16 *cat, const __nv_bfloat16 *kv,
                               __nv_bfloat16 *saved, int M, int start_pos, const DeviceStepState *step, int layer_id) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * HEAD_DIM) return;
    int r = idx / HEAD_DIM, d = idx - r * HEAD_DIM;
    int sp = step ? step->start_pos : start_pos;
    int slot = (sp + r) & (WINDOW_SIZE - 1);
    cat[(WINDOW_SIZE + r) * HEAD_DIM + d] = kv[idx];
    if (step && layer_id < NUM_LAYERS)
        saved[((size_t)layer_id * MAX_VERIFY_ROWS + r) * HEAD_DIM + d] = ring[slot * HEAD_DIM + d];
    if (r >= M - WINDOW_SIZE)
        ring[slot * HEAD_DIM + d] = kv[idx];
}
__global__ void k_group_positions(int32_t *pos_out, int M, int ratio, int start_pos, const DeviceStepState *step) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    int pos = step ? step->positions[r] : (start_pos + r);
    pos_out[r] = ratio == 1 ? pos : (pos / ratio) * ratio;
}
__global__ void k_pool_comp_tree(const float * __restrict__ cval, const float * __restrict__ cgate,
                                 __nv_bfloat16 * __restrict__ latent,
                                 const float * __restrict__ kv_tail, const float * __restrict__ sc_tail,
                                 float * __restrict__ prov_cval, float * __restrict__ prov_cgate,
                                 int M, int ratio, int bank, const DeviceStepState * __restrict__ step) {
    int r = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= M || d >= HEAD_DIM) return;
    if (ratio == 2) {
        const int b = bank < 3 ? bank : 0;
        const float *kt = kv_tail + (size_t)b * 2 * HEAD_DIM;
        const float *st = sc_tail + (size_t)b * 2 * HEAD_DIM;
        const float v = cval[(size_t)r * HEAD_DIM + d];
        const float g = cgate ? cgate[(size_t)r * HEAD_DIM + d] : 0.f;
        if (prov_cval)  prov_cval[(size_t)r * HEAD_DIM + d] = v;
        if (prov_cgate) prov_cgate[(size_t)r * HEAD_DIM + d] = g;
        const int pos = step->positions[r];
        if ((pos & 1) == 0) {
            latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16(0.f);
        } else {
            const int p = step->parent[r];
            const float v0 = (p >= 0) ? cval[(size_t)p * HEAD_DIM + d] : kt[d];
            const float s0 = (p >= 0) ? (cgate ? cgate[(size_t)p * HEAD_DIM + d] : 0.f) : st[d];
            const float v1 = v, s1 = g;
            float mx = fmaxf(s0, s1);
            float w0 = s0 <= -1e29f ? 0.f : expf(s0 - mx);
            float w1 = s1 <= -1e29f ? 0.f : expf(s1 - mx);
            float den = w0 + w1;
            if (den <= 0.f) { w0 = 1.f; w1 = 0.f; den = 1.f; }
            latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16((w0 * v0 + w1 * v1) / den);
        }
    } else {
        latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16(cval[(size_t)r * HEAD_DIM + d]);
    }
}
// Wave 46: dynamic-row compressor pool. Every packed row resolves its bank and
// local row from device row maps; writes both packed d_latent_ and per-bank
// prov_comp_kv so the rest of the pipeline can run packed GEMMs in one launch.
__global__ void k_pool_comp_tree_dyn(
        const float * __restrict__ cval_base,
        const float * __restrict__ cgate_base,
        __nv_bfloat16 * __restrict__ latent_packed,
        BankDynPtrs ptrs,
        const DeviceStepState * __restrict__ steps,
        const int32_t * __restrict__ row_slot,
        const int32_t * __restrict__ row_local,
        int total_rows, int ratio, int bankk) {
    const int grow = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (grow >= total_rows || d >= HEAD_DIM) return;
    const int slot = row_slot[grow];
    const int lr = row_local[grow];
    const int slot_off = grow - lr;
    const float *cv = cval_base + (size_t)grow * HEAD_DIM;
    const float *cg = cgate_base ? cgate_base + (size_t)grow * HEAD_DIM : nullptr;
    __nv_bfloat16 *prov = ptrs.prov_comp[slot] + (size_t)lr * HEAD_DIM;
    __nv_bfloat16 *packed = latent_packed + (size_t)grow * HEAD_DIM;
    const DeviceStepState *step = steps + slot;
    __nv_bfloat16 val;
    if (ratio == 2) {
        const int b = bankk < 3 ? bankk : 0;
        const float *kt = ptrs.kv_tail[slot] + (size_t)b * 2 * HEAD_DIM;
        const float *st = ptrs.sc_tail[slot] + (size_t)b * 2 * HEAD_DIM;
        const float v = cv[d];
        const float g = cg ? cg[d] : 0.f;
        if (ptrs.pcv[slot])  ptrs.pcv[slot][(size_t)lr * HEAD_DIM + d] = v;
        if (ptrs.pcg[slot])  ptrs.pcg[slot][(size_t)lr * HEAD_DIM + d] = g;
        const int pos = step->positions[lr];
        if ((pos & 1) == 0) {
            val = __float2bfloat16(0.f);
        } else {
            const int p = step->parent[lr];
            const float v0 = (p >= 0) ? cval_base[(size_t)(slot_off + p) * HEAD_DIM + d] : kt[d];
            const float s0 = (p >= 0)
                ? (cgate_base ? cgate_base[(size_t)(slot_off + p) * HEAD_DIM + d] : 0.f)
                : st[d];
            const float v1 = v, s1 = g;
            float mx = fmaxf(s0, s1);
            float w0 = s0 <= -1e29f ? 0.f : expf(s0 - mx);
            float w1 = s1 <= -1e29f ? 0.f : expf(s1 - mx);
            float den = w0 + w1;
            if (den <= 0.f) { w0 = 1.f; w1 = 0.f; den = 1.f; }
            val = __float2bfloat16((w0 * v0 + w1 * v1) / den);
        }
    } else {
        val = __float2bfloat16(cv[d]);
    }
    packed[d] = val;
    prov[d] = val;
}

__global__ void k_pool_comp_prefill_rows(const float * __restrict__ cval,
                                         const float * __restrict__ cgate,
                                         __nv_bfloat16 * __restrict__ latent,
                                         const float * __restrict__ kv_tail,
                                         const float * __restrict__ sc_tail,
                                         int start_pos, int M, int ratio, int bank) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= M || d >= HEAD_DIM) return;
    if (ratio == 2) {
        const int pos = start_pos + r;
        if ((pos & 1) == 0) {
            latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16(0.f);
        } else {
            const int b = bank < 3 ? bank : 0;
            const float v0 = (r > 0) ? cval[(size_t)(r - 1) * HEAD_DIM + d]
                                     : kv_tail[(size_t)b * 2 * HEAD_DIM + d];
            const float s0 = (r > 0) ? (cgate ? cgate[(size_t)(r - 1) * HEAD_DIM + d] : 0.f)
                                     : sc_tail[(size_t)b * 2 * HEAD_DIM + d];
            const float v1 = cval[(size_t)r * HEAD_DIM + d];
            const float s1 = cgate ? cgate[(size_t)r * HEAD_DIM + d] : 0.f;
            const float mx = fmaxf(s0, s1);
            float w0 = s0 <= -1e29f ? 0.f : expf(s0 - mx);
            float w1 = s1 <= -1e29f ? 0.f : expf(s1 - mx);
            float den = w0 + w1;
            if (den <= 0.f) { w0 = 1.f; w1 = 0.f; den = 1.f; }
            latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16((w0 * v0 + w1 * v1) / den);
        }
    } else {
        latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16(cval[(size_t)r * HEAD_DIM + d]);
    }
}

__global__ void k_pool_comp_update_tail(const float * __restrict__ cval,
                                        const float * __restrict__ cgate,
                                        float * __restrict__ kv_tail,
                                        float * __restrict__ sc_tail,
                                        int start_pos, int M, int bank) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HEAD_DIM || M <= 0 || bank >= 3) return;
    float *kt = kv_tail + (size_t)bank * 2 * HEAD_DIM;
    float *st = sc_tail + (size_t)bank * 2 * HEAD_DIM;
    const int last_pos = start_pos + M - 1;
    if ((last_pos & 1) == 0) {
        kt[d] = cval[(size_t)(M - 1) * HEAD_DIM + d];
        st[d] = cgate ? cgate[(size_t)(M - 1) * HEAD_DIM + d] : 0.f;
        kt[HEAD_DIM + d] = 0.f;
        st[HEAD_DIM + d] = -1e30f;
    } else {
        // Wave 62: preserve the (last_pos - 1) even-token tail in slot 1 so
        // 1-token chat rollback (e.g. dropping trailing <think> on Turn 2)
        // restores exact ratio=2 compressor state with 0 extra prefill cost.
        if (M >= 2) {
            kt[HEAD_DIM + d] = cval[(size_t)(M - 2) * HEAD_DIM + d];
            st[HEAD_DIM + d] = cgate ? cgate[(size_t)(M - 2) * HEAD_DIM + d] : 0.f;
        } else {
            kt[HEAD_DIM + d] = kt[d];
            st[HEAD_DIM + d] = st[d];
        }
        kt[d] = 0.f;
        st[d] = -1e30f;
    }
}
// Wave 46: packed-row -> per-bank scatter for dynamic-row decode core.
struct BankBfPtrs { __nv_bfloat16* p[8] = {}; };
__global__ void k_scatter_bf16_dyn(
        const __grid_constant__ BankBfPtrs dst, const __nv_bfloat16 * __restrict__ src,
        const int32_t * __restrict__ row_slot, const int32_t * __restrict__ row_local,
        int total_rows, int dim) {
    const int grow = blockIdx.x;
    if (grow >= total_rows) return;
    const int slot = row_slot[grow];
    const int lr = row_local[grow];
    __nv_bfloat16 *d = dst.p[slot] + (size_t)lr * dim;
    const __nv_bfloat16 *s = src + (size_t)grow * dim;
    const int nvec = dim >> 3; // 8 bf16 = 16 bytes
    for (int i = threadIdx.x; i < nvec; i += blockDim.x)
        reinterpret_cast<uint4*>(d)[i] = reinterpret_cast<const uint4*>(s)[i];
}

// W51: capture-time switch. Prefill and checkpoint math stay on their own path.
static bool w51_attn_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("DSV41_W51_ATTN_FAST");
        return v && v[0] == '1' && !v[1];
    }();
    return enabled;
}

namespace w51 {
using BF = __nv_bfloat16;

// Index K needs RMSNorm first. The compressor's 512-wide latent has already
// been normalized before idx_wk. Keep the BF16 boundaries on both sides of RoPE.
template<bool Index>
static __global__ void k_finish_key(BF* packed, const BF* norm, const float* freq,
        const int32_t* pos, const __grid_constant__ BankBfPtrs dst, const int32_t* slot, const int32_t* local) {
    constexpr int dim = Index ? INDEX_HEAD_DIM : HEAD_DIM;
    const int t = threadIdx.x, r = blockIdx.x, lane = t & 31;
    BF* row = packed + size_t(r)*dim;
    float2 v;
    if constexpr (Index) {
        // The reference has 256 lanes. Its last four warp sums are zero.
        const float a = __bfloat162float(row[t]);
        float sum = a*a;
        #pragma unroll
        for (int off=16; off; off>>=1) sum += __shfl_down_sync(~0u,sum,off);
        __shared__ float ws[4];
        if (!lane) ws[t>>5] = sum;
        __syncthreads();
        sum = lane < 4 ? ws[lane] : 0.f;
        #pragma unroll
        for (int off=16; off; off>>=1) sum += __shfl_down_sync(~0u,sum,off);
        const float inv = rsqrtf(__shfl_sync(~0u,sum,0) / float(dim) + 1.e-20f);
        __shared__ __align__(4) BF normalized[dim];
        normalized[t] = __float2bfloat16((a*inv)*__bfloat162float(norm[t]));
        __syncthreads();
        if (t >= dim/2) return;
        v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(normalized)[t]);
    } else {
        v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row)[t]);
    }
    if (t >= dim/2-32) {
        const float2 cs = reinterpret_cast<const float2*>(freq + size_t(pos[r])*64)[lane];
        v = __bfloat1622float2(nsa_detail::rope_pair(v.x,v.y,cs.x,cs.y,false));
    }
    constexpr int width = Index ? 16 : 8;
    float hi = fmaxf(fabsf(v.x),fabsf(v.y));
    #pragma unroll
    for (int o=width/2; o; o>>=1)
        hi = fmaxf(hi,__shfl_xor_sync(~0u,hi,o,width));
    const float scale = Index ? w43kv::ue8m0_to_float(w43kv::ue8m0_byte_ceil(hi))
                              : w43kv::e4m3_to_float(w43kv::e4m3_byte_from_amax(hi));
    const float x = Index ? v.x/scale : __fdiv_rn(v.x,scale);
    const float y = Index ? v.y/scale : __fdiv_rn(v.y,scale);
    const auto z = __floats2bfloat162_rn(nsa_detail::nsa_e2m1_round(x)*scale,
                                         nsa_detail::nsa_e2m1_round(y)*scale);
    reinterpret_cast<__nv_bfloat162*>(row)[t] = z;
    if (slot) {
        BF* bank = dst.p[slot[r]] + size_t(local[r])*dim;
        reinterpret_cast<__nv_bfloat162*>(bank)[t] = z;
    }
}

template<bool Index>
static void finish_key(bool fast, BF* buf, const BF* norm, const float* freq,
        const int32_t* pos, int rows, cudaStream_t s, BankBfPtrs dst = {},
        const int32_t* slot = nullptr, const int32_t* local = nullptr) {
    constexpr int dim = Index ? INDEX_HEAD_DIM : HEAD_DIM;
    if (fast && !checkpoint_prefill) {
        k_finish_key<Index><<<rows,Index ? 128 : 256,0,s>>>(buf,norm,freq,pos,dst,slot,local);
        return;
    }
    if constexpr (Index) nsa_detail::launch_rmsnorm_inplace(buf,norm,rows,dim,s);
    nsa_detail::launch_rope_tail64(buf,freq,rows,1,dim,0,1,pos,false,s,checkpoint_prefill!=nullptr);
    nsa_detail::launch_fp4_inplace_grid(buf,rows,dim,Index ? 32 : 16,!Index,s);
    if (slot) k_scatter_bf16_dyn<<<rows,128,0,s>>>(dst,buf,slot,local,rows,dim);
}

__device__ __forceinline__ unsigned inclusive(unsigned n) {
    #pragma unroll
    for (int o=1; o<32; o*=2) {
        unsigned prev = __shfl_up_sync(~0u,n,o);
        if ((threadIdx.x&31) >= o) n += prev;
    }
    return n;
}

// Reuse the W22 radix threshold. A masked key is zero, below every
// admissible key. Scan both classes together, in increasing g order.
// Underfilled masks still need a separate tail for the lowest scoring ties.
static __global__ __launch_bounds__(512) void k_topk(
        const float* scores, const uint8_t* mask, int32_t* topk,
        const DeviceStepState* steps, const int32_t* slot, const int32_t* local,
        int pitch, int ratio, bool later, int mask_pitch, w43kv::Fp4IdxTable table) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int row = blockIdx.x;
    int lr = row;
    if (slot) {
        steps += slot[row];
        lr = local[row];
    } else if (table.nslots) {
        int sl = 0;
        while (sl+1 < table.nslots && row >= table.s[sl+1].row_begin) ++sl;
        const auto& q = table.s[sl];
        row -= q.row_begin;
        lr = row;
        steps = q.step; scores = q.scores; mask = q.cmask; topk = q.topk;
    }
    const int vis = min(pitch,(steps->positions[lr]+1)/ratio);
    int32_t* out = topk + size_t(row)*INDEX_TOPK;
    static_assert(INDEX_TOPK == 512);
    if (vis <= INDEX_TOPK) { out[tid] = tid < vis ? tid : -1; return; }
    const bool prune = later && vis > w22idx::W22_CANDIDATE_LIMIT;
    w22idx::W22ScoreKey key{scores + size_t(row)*pitch,
        prune ? mask + size_t(row)*mask_pitch : nullptr, prune};
    __shared__ int hist[16*256];
    unsigned thr = w22idx::radix_topk_thr_w22<16>(vis,INDEX_TOPK,tid,512,hist,key);
    if (!thr) {
        // Less than K valid scores. W22 uses k=valid, so the threshold
        // is the minimum nonzero key. Keep its ties after the strict winners.
        unsigned lo = ~0u;
        for (int g=tid; g<vis; g+=512) {
            const unsigned u = key(g);
            if (u) lo = min(lo,u);
        }
        lo = __reduce_min_sync(~0u,lo);
        if (!lane) hist[warp] = int(lo);
        __syncthreads();
        thr = __reduce_min_sync(~0u,lane<16 ? unsigned(hist[lane]) : ~0u);
        __syncthreads();
    }
    // Recycle the histogram for 512 ordered warp ballots per class, their
    // packed 16-bit counts, warp prefixes, and the first 512 ties.
    int *gt = hist, *eq = gt+512, *counts = eq+512, *prefix = counts+512, *ties = prefix+16;
    int ng = 0, ne = 0;
    for (int base=0; base<vis; base+=16384) {
        for (int j=warp; j<512 && base+j*32<vis; j+=16) {
            const int g = base+j*32+lane;
            const unsigned val = g < vis ? key(g) : 0u;
            const unsigned a = __ballot_sync(~0u,val>thr);
            const unsigned b = __ballot_sync(~0u,val && val==thr);
            if (!lane) { gt[j] = a; eq[j] = b; }
        }
        __syncthreads();
        const bool in = base+tid*32 < vis;
        const unsigned a = in ? unsigned(gt[tid]) : 0u;
        const unsigned b = in ? unsigned(eq[tid]) : 0u;
        const unsigned n = __popc(a) + (__popc(b)<<16);
        const unsigned sum = inclusive(n);
        if (lane == 31) counts[warp] = sum;
        __syncthreads();
        if (!warp) {
            const unsigned val = lane<16 ? unsigned(counts[lane]) : 0u;
            const unsigned total = inclusive(val);
            if (lane<16) prefix[lane] = total;
        }
        __syncthreads();
        unsigned before = sum-n + (warp ? unsigned(prefix[warp-1]) : 0u);
        // A thread emits one 32-key ballot. Stable even for a flat score row.
        unsigned bits = a;
        int pos = ng + int(before & 65535u);
        while (bits && pos<INDEX_TOPK) {
            out[pos++] = base+tid*32 + __ffs(bits)-1;
            bits &= bits-1;
        }
        bits = b;
        pos = ne + int(before>>16);
        while (bits && pos<INDEX_TOPK) {
            ties[pos++] = base+tid*32 + __ffs(bits)-1;
            bits &= bits-1;
        }
        const unsigned all = prefix[15];
        ng += int(all & 65535u);
        ne += int(all>>16);
        __syncthreads();
    }
    if (tid >= ng) out[tid] = tid-ng < ne ? ties[tid-ng] : -1;
}

// Keep the exact FP4 tensor-core score path, including its grouping and mask.
// Only independent key tiles move between CTAs.
static int score_grid(int groups) {
    static const int sms = [] {
        int dev=0, n=0;
        return cudaGetDevice(&dev)==cudaSuccess &&
               cudaDeviceGetAttribute(&n,cudaDevAttrMultiProcessorCount,dev)==cudaSuccess ? n : 48;
    }();
    return std::min(512,std::max(16,(sms*8)/groups));
}

static cudaError_t dispatch_topk_w65(const float* scores, const uint8_t* mask, int32_t* topk,
        const DeviceStepState* steps, const int32_t* slot, const int32_t* local,
        int rows, int pitch, int ratio, bool later, int mp, const w43kv::Fp4IdxTable& tab,
        uint32_t* par_scratch, int par_max_rows, bool allow_par, cudaStream_t s) {
    const int pmode = allow_par ? w65_par_topk_mode() : 0;
    if (pmode != 0 && par_scratch && rows > 0 && rows <= par_max_rows) {
        if (pmode == 4) {
            return w65_topk::launch_par_radix4<32>(
                scores, mask, topk, par_scratch, steps, slot, local,
                rows, pitch, ratio, later, mp, tab, s);
        }
        return w65_topk::launch_par_radix3<32>(
            scores, mask, topk, par_scratch, steps, slot, local,
            rows, pitch, ratio, later, mp, tab, s);
    }
    k_topk<<<rows, 512, 0, s>>>(scores, mask, topk, steps, slot, local, pitch, ratio, later, mp, tab);
    return cudaGetLastError();
}

static inline bool w73_idx_dyn_rq4_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DSV41_W73_IDX_DYN_RQ4");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}

static cudaError_t index_dyn(const BF* iq, const float* iw, w43kv::Fp4DynBankPtrs idx,
        float* scores, uint8_t* mask, int32_t* topk, const DeviceStepState* steps,
        const int32_t* slot, const int32_t* local, int rows, int pitch, int layer,
        int ratio, int mp, cudaStream_t s,
        uint32_t* par_scratch = nullptr, int par_max_rows = 0, bool allow_par = false,
        w65_union::UnionGroupDesc* dyn_descs = nullptr, int32_t* dyn_ngroups = nullptr) {
    const bool later = layer > CANDIDATE_SOURCE_L;
    const bool prune = later && ratio==1 && pitch>w43kv::kCandidateLimit;
    if (w73_idx_dyn_rq4_enabled() && dyn_descs && dyn_ngroups && rows >= 2) {
        static_assert(sizeof(w65_union::UnionGroupDesc) == sizeof(int4), "UnionGroupDesc int4 layout");
        w65_union::k_union_plan_dyn<<<1, 32, 0, s>>>(slot, local, rows, dyn_descs, dyn_ngroups);
        auto ep = cudaGetLastError();
        if (ep != cudaSuccess) return ep;
        const int max_g = std::min(w65_union::kUnionMaxGroups,
            std::min(rows, (rows + 3 * 8) / 4 + 2));
        const int est_ng = std::max(1, (rows + 2) / 3);
        const dim3 grid_rq4(max_g, score_grid(est_ng));
        const int4* descs_i4 = reinterpret_cast<const int4*>(dyn_descs);
        if (prune)
            w43kv::k_index_scores_fp4_tc_dyn_rq4<true><<<grid_rq4, 256, 0, s>>>(
                iq, iw, idx, scores, steps, descs_i4, dyn_ngroups, pitch, ratio, mp, mask);
        else
            w43kv::k_index_scores_fp4_tc_dyn_rq4<false><<<grid_rq4, 256, 0, s>>>(
                iq, iw, idx, scores, steps, descs_i4, dyn_ngroups, pitch, ratio, mp, mask);
    } else {
        const dim3 grid(rows,score_grid(rows));
        if (prune)
            w43kv::k_index_scores_fp4_tc_dyn<true><<<grid,64,0,s>>>(
                iq,iw,idx,scores,steps,slot,local,rows,pitch,ratio,mp,mask);
        else
            w43kv::k_index_scores_fp4_tc_dyn<false><<<grid,64,0,s>>>(
                iq,iw,idx,scores,steps,slot,local,rows,pitch,ratio,mp,mask);
    }
    auto e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (layer==CANDIDATE_SOURCE_L) {
        w43kv::k_candidate_mask_fp4_dyn<<<rows,128,0,s>>>(scores,mask,steps,slot,local,rows,pitch,ratio,mp);
        if ((e=cudaGetLastError())!=cudaSuccess) return e;
    }
    return dispatch_topk_w65(scores, mask, topk, steps, slot, local, rows, pitch, ratio, later, mp, {},
                             par_scratch, par_max_rows, allow_par, s);
}

template<bool MS>
static cudaError_t index_table(const w43kv::Fp4IdxTable& tab, int rows, int pitch,
        int layer, int ratio, int mp, cudaStream_t s, int start=0,
        uint32_t* par_scratch = nullptr, int par_max_rows = 0, bool allow_par = false) {
    const int rq = MS ? w43kv::detail_w43::pick_rq_ms(tab) : w43kv::detail_w43::pick_rq_single(rows);
    int groups = 1;
    for (int i=0;i<tab.nslots;++i) groups = std::max(groups,(tab.s[i].rows+rq-1)/rq);
    const bool later = layer>CANDIDATE_SOURCE_L;
    w22idx::W22Rows wr{};
    wr.mask_pitch = mp;
    // A one-slot table keeps the same RQ and per-key dot order. It also
    // avoids the RQ=2/3/4 scalar-address variants' local spill on sm_121a.
    auto e = w43kv::detail_w43::launch_tc_rq<true>(rq,
        dim3(groups,score_grid(groups*tab.nslots),tab.nslots),nullptr,nullptr,nullptr,nullptr,
        nullptr,nullptr,rows,0,pitch,start,ratio,nullptr,nullptr,
        later && ratio==1 && pitch>w43kv::kCandidateLimit,wr,tab,s);
    if (e!=cudaSuccess) return e;
    if (layer==CANDIDATE_SOURCE_L) {
        for (int i=0;i<tab.nslots;++i) {
            const auto& a = tab.s[i];
            w43kv::k_candidate_mask_fp4<<<a.rows,128,0,s>>>(a.scores,const_cast<uint8_t*>(a.cmask),
                a.rows,0,pitch,start,ratio,a.step,wr);
            if ((e=cudaGetLastError())!=cudaSuccess) return e;
        }
    }
    return dispatch_topk_w65(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                             rows, pitch, ratio, later, mp, tab,
                             par_scratch, par_max_rows, allow_par, s);
}

static cudaError_t index_single(const BF* iq, const float* iw, const uint8_t* nib,
        const uint8_t* scales, const BF* prov, float* scores, size_t words, uint8_t* mask,
        int32_t* topk, int pitch, int layer, int ratio, int start, const DeviceStepState* step,
        int rows, int mp, cudaStream_t s,
        uint32_t* par_scratch = nullptr, int par_max_rows = 0, bool allow_par = false) {
    if (!w51_attn_fast())
        return w43kv::launch_index_scores_fp4_decode(iq,iw,nib,scales,prov,scores,words,mask,
            topk,pitch,layer,ratio,start,step,rows,mp,s);
    w43kv::Fp4IdxTable tab{};
    tab.nslots = 1;
    tab.s[0] = {iq,iw,nib,scales,prov,scores,mask,topk,step,rows,0};
    return index_table<false>(tab,rows,pitch,layer,ratio,mp,s,start,par_scratch,par_max_rows,allow_par);
}

// Keep the MMA producer and its exact split assignment. Specialization
// removes the variable-index m/l arrays in the original merge kernel.
template<int Split>
static __global__ __launch_bounds__(128) void k_merge(
        w43sa::MmaSparseTable tab, const float* sink, const float* freq, int heads) {
    const int g = blockIdx.x/heads, h = blockIdx.x%heads, t = threadIdx.x;
    int pos;
    size_t rh;
    const float *pm, *pl, *pa;
    uint8_t *out, *scale;
    if (tab.row_slot) {
        pos = tab.steps[tab.row_slot[g]].positions[tab.row_local[g]];
        rh = blockIdx.x;
        pm = tab.pm_base; pl = tab.pl_base; pa = tab.pacc_base;
        out = tab.fp8_base; scale = tab.scale_base;
    } else {
        int sl = 0;
        while (sl+1 < tab.nslots && g >= tab.row_begin[sl+1]) ++sl;
        const int r = g-tab.row_begin[sl];
        pos = tab.step[sl] ? tab.step[sl]->positions[r] : tab.start_pos[sl]+r;
        rh = size_t(r)*heads+h;
        pm = tab.pm[sl]; pl = tab.pl[sl]; pa = tab.pacc[sl];
        out = tab.fp8[sl]; scale = tab.scale[sl];
    }
    const size_t base = rh*Split;
    float mx = -1.e30f;
    #pragma unroll
    for (int i=0; i<Split; ++i) mx = fmaxf(mx,pm[base+i]);
    mx = fmaxf(mx,sink[h]);
    float den = expf(sink[h]-mx);
    float v[4] = {};
    #pragma unroll
    for (int i=0; i<Split; ++i) {
        const float w = expf(pm[base+i]-mx);
        den += pl[base+i]*w;
        const float4 p = reinterpret_cast<const float4*>(pa + (base+i)*HEAD_DIM)[t];
        v[0] += p.x*w; v[1] += p.y*w; v[2] += p.z*w; v[3] += p.w*w;
    }
    const float inv = 1.f/den;
    #pragma unroll
    for (int j=0; j<4; j+=2) {
        float2 a = __bfloat1622float2(__floats2bfloat162_rn(v[j]*inv,v[j+1]*inv));
        if (t*4 >= HEAD_DIM-64) {
            const float* f = freq + size_t(pos)*64 + t*4-(HEAD_DIM-64)+j;
            a = __bfloat1622float2(nsa_detail::rope_pair(a.x,a.y,f[0],-f[1],false));
        }
        v[j] = a.x; v[j+1] = a.y;
    }
    float amax = fabsf(v[0]);
    #pragma unroll
    for (int j=1; j<4; ++j) amax = fmaxf(amax,fabsf(v[j]));
    #pragma unroll
    for (int o=1; o<=4; o*=2) amax = fmaxf(amax,__shfl_xor_sync(~0u,amax,o));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax,1.e-4f),1.f/448.f);
    const float inv_s = 1.f/ue8m0_to_float(ue);
    unsigned packed = 0;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        const float a = fminf(fmaxf(v[j]*inv_s,-448.f),448.f);
        packed |= unsigned(__nv_cvt_float_to_fp8(a,__NV_SATFINITE,__NV_E4M3)) << (8*j);
    }
    reinterpret_cast<unsigned*>(out+rh*HEAD_DIM)[t] = packed;
    if (!(t&7)) scale[rh*(HEAD_DIM/32)+t/8] = ue;
}

static bool has_merge(int split) {
    return split==2 || split==4 || split==8 || split==10;
}
static cudaError_t merge(const w43sa::MmaSparseTable& tab, const float* sink,
        const float* freq, int heads, int split, cudaStream_t s) {
    const int blocks = tab.total_rows*heads;
    switch (split) {
        case 2: k_merge<2><<<blocks,128,0,s>>>(tab,sink,freq,heads); break;
        case 4: k_merge<4><<<blocks,128,0,s>>>(tab,sink,freq,heads); break;
        case 8: k_merge<8><<<blocks,128,0,s>>>(tab,sink,freq,heads); break;
        case 10: k_merge<10><<<blocks,128,0,s>>>(tab,sink,freq,heads); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
static cudaError_t sparse_ms(const w43sa::MmaSparseTable& tab, const float* sink, int heads,
        int ratio, const float* freq, bool fuse, int split, cudaStream_t s, bool fast = w51_attn_fast()) {
    if (!fast || !fuse || !freq || !has_merge(split))
        return w43sa::launch_sparse_attn_mma_decode_ms(tab,sink,heads,ratio,freq,fuse,split,s);
    const auto e = w43sa::launch_mma_kernel<true,true,true>(
        nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,sink,nullptr,0,heads,0,ratio,
        nullptr,freq,nullptr,nullptr,nullptr,nullptr,nullptr,split,true,tab,s);
    return e == cudaSuccess ? merge(tab,sink,freq,heads,split,s) : e;
}
} // namespace w51

// W54-A: capture-time switch for non-dense attention optimizations:
//   - Fused block-32 FP8 quantization of qr inside k_split_norm_qkv (skips 48 launches)
//   - w54_bf16_mma_gemv (m16n8k16 + evict_first.v8 + evict_last.v8 + SK) for comp_wkv/wgate/idx_wproj/idx_wk
//   - k_sparse_attn_mma_w54 + k_merge_w54 (single s_kptr zero, evict_last KV, skip empty pacc R/W, tuned split)
static bool w54_attn_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("DSV41_W54_ATTN_FAST");
        return v && v[0] == '1' && !v[1];
    }();
    return enabled;
}

static bool w55_attn_kill() {
    static const bool enabled = [] {
        const char* v = std::getenv("DSV41_W55_ATTN_KILL");
        return v && v[0] == '1' && !v[1];
    }();
    return enabled;
}

namespace w54 {
using BF = __nv_bfloat16;

// Fused split + RMSNorm + (qr FP8 quant) + (kv RoPE + FP8 grid + saved_rings).
// Exact bit-compatible with k_split_norm_qkv + quantize_aligned_kernel.
// Wave 67-A (Blackwell SM12x backport): register-resident 1-barrier k_split_norm_qkv_quant
// (7.90 -> 5.86 us = 1.35x on GB10, fp8=0 sc=0 kv=0 qr_max_ulp=1, REG:35 STACK:0 LOCAL:0).
static inline bool w66_split_fast_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W66_SPLIT_FAST");
        if (e && *e) return std::atoi(e) != 0;
        return true;
    }();
    return on;
}

__global__ __launch_bounds__(320) void k_split_norm_qkv_quant_fast_w66(
        const BF* __restrict__ qkv, const BF* __restrict__ q_norm, const BF* __restrict__ kv_norm,
        BF* __restrict__ qr_out, uint8_t* __restrict__ qr_fp8, uint8_t* __restrict__ qr_scale,
        BF* __restrict__ kv_out, BF* __restrict__ saved_rings, const float* __restrict__ freq,
        const DeviceStepState* __restrict__ step, int layer_id, int M) {
    const int row = blockIdx.x, is_kv = blockIdx.y;
    if (row >= M) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    __shared__ float ws[10];
    if (!is_kv) {
        const BF* src = qkv + (size_t)row * (Q_LORA_RANK + HEAD_DIM);
        BF* dst = qr_out + (size_t)row * Q_LORA_RANK;
        float v[4];
        float sum = 0.f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int col = (p * 10 + wid) * 32 + lane;
            const float x = __bfloat162float(__ldg(src + col));
            v[p] = x; sum += x * x;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) ws[wid] = sum;
        __syncthreads();
        float t = (lane < 10) ? ws[lane] : 0.f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
        const float inv = rsqrtf(__shfl_sync(0xffffffffu, t, 0) / float(Q_LORA_RANK) + 1e-20f);
        uint8_t* xf_row = qr_fp8 + (size_t)row * Q_LORA_RANK;
        uint8_t* xs_row = qr_scale + (size_t)row * (Q_LORA_RANK / 32);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kb = p * 10 + wid, col = kb * 32 + lane;
            const BF b = __float2bfloat16(v[p] * inv * __bfloat162float(__ldg(q_norm + col)));
            dst[col] = b;
            const float val = __bfloat162float(b);
            float amax = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
            const float inv_s = 1.0f / ue8m0_to_float(ue);
            xf_row[col] = (uint8_t)__nv_cvt_float_to_fp8(fminf(fmaxf(val * inv_s, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
            if (lane == 0) xs_row[kb] = ue;
        }
        return;
    }
    const bool active = (wid < 8);
    const BF* src = qkv + (size_t)row * (Q_LORA_RANK + HEAD_DIM) + Q_LORA_RANK;
    float v[2] = {0.f, 0.f};
    float sum = 0.f;
    if (active) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col = (p * 8 + wid) * 32 + lane;
            const float x = __bfloat162float(__ldg(src + col));
            v[p] = x; sum += x * x;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (!active) return;
    float t = (lane < 8) ? ws[lane] : 0.f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
    const float inv = rsqrtf(__shfl_sync(0xffffffffu, t, 0) / float(HEAD_DIM) + 1e-20f);
    BF* dst = kv_out + (size_t)row * HEAD_DIM;
    BF* sav = (saved_rings && layer_id < NUM_LAYERS)
        ? (saved_rings + ((size_t)layer_id * MAX_VERIFY_ROWS + row) * HEAD_DIM)
        : nullptr;
    const float* ft = (step && freq) ? (freq + (size_t)step->positions[row] * 64) : nullptr;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int kb = p * 8 + wid, col = kb * 32 + lane;
        const BF b = __float2bfloat16(v[p] * inv * __bfloat162float(__ldg(kv_norm + col)));
        float val = __bfloat162float(b);
        if (ft && kb >= 14) {
            const int local = (kb - 14) * 32 + lane;
            const int pair = local >> 1;
            const float c = ft[2 * pair], sn = ft[2 * pair + 1];
            const float other = __shfl_xor_sync(0xffffffffu, val, 1);
            const float re = (lane & 1) ? other : val;
            const float im = (lane & 1) ? val : other;
            val = __bfloat162float(__float2bfloat16((lane & 1) ? (re * sn + im * c) : (re * c - im * sn)));
        }
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
        const float sf = ue8m0_to_float(ue);
        const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(fminf(fmaxf(val / sf, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
        const BF qb = __float2bfloat16(__half2float(__half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3))) * sf);
        dst[col] = qb;
        if (sav) sav[col] = qb;
    }
}

__global__ void k_split_norm_qkv_quant(
        const BF* __restrict__ qkv, const BF* __restrict__ q_norm, const BF* __restrict__ kv_norm,
        BF* __restrict__ qr_out, uint8_t* __restrict__ qr_fp8, uint8_t* __restrict__ qr_scale,
        BF* __restrict__ kv_out, BF* __restrict__ saved_rings, const float* __restrict__ freq,
        const DeviceStepState* __restrict__ step, int layer_id, int M) {
    const int row = blockIdx.x, is_kv = blockIdx.y;
    if (row >= M) return;
    const int dim = is_kv ? HEAD_DIM : Q_LORA_RANK;
    const BF* src = qkv + (size_t)row * (Q_LORA_RANK + HEAD_DIM) + (is_kv ? Q_LORA_RANK : 0);
    const BF* w = is_kv ? kv_norm : q_norm;
    BF* dst = (is_kv ? kv_out : qr_out) + (size_t)row * dim;
    float sum = 0.f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        float v = __bfloat162float(src[j]);
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float ws[8];
    __shared__ float s_buf[Q_LORA_RANK]; // 5120 B; holds qr (1280) or kv (512)
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? ws[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) ws[0] = rsqrtf(t / (float)dim + 1e-20f);
    }
    __syncthreads();
    const float inv = ws[0];
    if (!is_kv) {
        for (int j = threadIdx.x; j < Q_LORA_RANK; j += 256) {
            BF b = __float2bfloat16(__bfloat162float(src[j]) * inv * __bfloat162float(w[j]));
            dst[j] = b;
            s_buf[j] = __bfloat162float(b);
        }
        __syncthreads();
        constexpr int ng = Q_LORA_RANK / 32; // 40 = 5 * 8 warps
        uint8_t* xf_row = qr_fp8 + (size_t)row * Q_LORA_RANK;
        uint8_t* xs_row = qr_scale + (size_t)row * ng;
        #pragma unroll
        for (int pass = 0; pass < ng / 8; ++pass) {
            const int kb = pass * 8 + wid;
            const int col = kb * 32 + lane;
            const float val = s_buf[col];
            float amax = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
            const float inv_s = 1.0f / ue8m0_to_float(ue);
            const float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
            xf_row[col] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
            if (lane == 0) xs_row[kb] = ue;
        }
        return;
    }
    for (int j = threadIdx.x; j < HEAD_DIM; j += 256) {
        BF b = __float2bfloat16(__bfloat162float(src[j]) * inv * __bfloat162float(w[j]));
        s_buf[j] = __bfloat162float(b);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int i = threadIdx.x;
        const int pos = step->positions[row];
        const float* t = freq + (size_t)pos * 64;
        const float c = t[2 * i], sn = t[2 * i + 1];
        const int base = HEAD_DIM - 64 + 2 * i;
        const float re = s_buf[base + 0], im = s_buf[base + 1];
        s_buf[base + 0] = __bfloat162float(__float2bfloat16(re * c - im * sn));
        s_buf[base + 1] = __bfloat162float(__float2bfloat16(re * sn + im * c));
    }
    __syncthreads();
    BF* sav = (saved_rings && layer_id < NUM_LAYERS)
        ? (saved_rings + ((size_t)layer_id * MAX_VERIFY_ROWS + row) * HEAD_DIM)
        : nullptr;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int col = (pass * 8 + wid) * 32 + lane;
        const float val = s_buf[col];
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
        const float sf = ue8m0_to_float(ue);
        const float qv = fminf(fmaxf(val / sf, -448.f), 448.f);
        const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        const __half hv = __half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
        const BF qb = __float2bfloat16(__half2float(hv) * sf);
        dst[col] = qb;
        if (sav) sav[col] = qb;
    }
}

// BF16 Tensor-Core GEMV (m16n8k16 + evict_first.v8.u32 weights + evict_last.v8.u32 acts + SK).
// Used for comp_wkv/comp_wgate (512x5120), idx_weights_proj (32x5120), idx_wk (128x512).
template <typename OutT, int SK, int KT = 64>
__global__ void w54_bf16_mma_gemv(
        const BF* __restrict__ A, const BF* __restrict__ W, OutT* __restrict__ C,
        int M, int N, int K, float alpha,
        const DeviceStepState* __restrict__ skip_step = nullptr, int skip_max_sp = -1) {
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int col = blockIdx.x * 8;
    if (col >= N) return;
    const int k_per_w = K / SK;
    const int k0 = warp * k_per_w;

    constexpr int stride_bf = KT + 8;
    __shared__ __align__(16) BF smB[SK][8][stride_bf];
    __shared__ __align__(16) BF smA[SK][16][stride_bf];
    __shared__ float4 partial[SK > 1 ? SK : 1][32];

    struct Frag { uint4 lo, hi; };
    auto ld_evict_first = [](const void* ptr) -> Frag {
        Frag f;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(f.lo.x), "=r"(f.lo.y), "=r"(f.lo.z), "=r"(f.lo.w),
              "=r"(f.hi.x), "=r"(f.hi.y), "=r"(f.hi.z), "=r"(f.hi.w) : "l"(ptr));
#else
        f.lo = __ldcs(reinterpret_cast<const uint4*>(ptr));
        f.hi = __ldcs(reinterpret_cast<const uint4*>(ptr) + 1);
#endif
        return f;
    };
    auto ld_evict_last = [](const void* ptr) -> Frag {
        Frag f;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(f.lo.x), "=r"(f.lo.y), "=r"(f.lo.z), "=r"(f.lo.w),
              "=r"(f.hi.x), "=r"(f.hi.y), "=r"(f.hi.z), "=r"(f.hi.w) : "l"(ptr));
#else
        f.lo = __ldg(reinterpret_cast<const uint4*>(ptr));
        f.hi = __ldg(reinterpret_cast<const uint4*>(ptr) + 1);
#endif
        return f;
    };

    const BF* Bp = W + size_t(col + r) * K + k0;
    const int r_lo = (r < M) ? r : 0;
    const int r_hi = (r + 8 < M) ? (r + 8) : 0;
    const bool has_hi = (M > 8);
    const BF* Ap_lo = A + size_t(r_lo) * K + k0;
    const BF* Ap_hi = A + size_t(r_hi) * K + k0;

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    const int start = t * 16;
    Frag wv = ld_evict_first(Bp + start);
    Frag al = ld_evict_last(Ap_lo + start);
    Frag ah{};
    if (has_hi) ah = ld_evict_last(Ap_hi + start);

    #pragma unroll 1
    for (int off = 0; off < k_per_w; off += KT) {
        __syncwarp();
        auto* sb = reinterpret_cast<uint4*>(&smB[warp][r][start]);
        sb[0] = wv.lo; sb[1] = wv.hi;
        auto* sal = reinterpret_cast<uint4*>(&smA[warp][r][start]);
        sal[0] = al.lo; sal[1] = al.hi;
        if (has_hi) {
            auto* sah = reinterpret_cast<uint4*>(&smA[warp][r + 8][start]);
            sah[0] = ah.lo; sah[1] = ah.hi;
        }
        if (off + KT < k_per_w) {
            wv = ld_evict_first(Bp + off + KT + start);
            al = ld_evict_last(Ap_lo + off + KT + start);
            if (has_hi) ah = ld_evict_last(Ap_hi + off + KT + start);
        }
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < KT / 16; ++ks) {
            const int kc = ks * 16;
            uint32_t a0, a1, a2, a3, b0, b1;
            {
                const int row = lane & 15;
                const int c = kc + (lane >> 4) * 8;
                const uint32_t sa = (uint32_t)__cvta_generic_to_shared(&smA[warp][row][c]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa));
            }
            {
                const int l16 = lane & 15;
                const int rk = l16 & 7;
                const int c = kc + (l16 >> 3) * 8;
                const uint32_t sbp = (uint32_t)__cvta_generic_to_shared(&smB[warp][rk][c]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1) : "r"(sbp));
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    if constexpr (SK > 1) {
        partial[warp][lane] = make_float4(c0, c1, c2, c3);
        __syncthreads();
        if (warp != 0) return;
        c0 = c1 = c2 = c3 = 0.f;
        #pragma unroll
        for (int s = 0; s < SK; ++s) {
            const float4 p = partial[s][lane];
            c0 += p.x; c1 += p.y; c2 += p.z; c3 += p.w;
        }
    }
    const int c_off = col + t * 2;
    if (c_off + 1 < N) {
        if (r < M) {
            if constexpr (std::is_same_v<OutT, BF>)
                *reinterpret_cast<__nv_bfloat162*>(C + size_t(r) * N + c_off) = __floats2bfloat162_rn(c0 * alpha, c1 * alpha);
            else
                *reinterpret_cast<float2*>(C + size_t(r) * N + c_off) = make_float2(c0 * alpha, c1 * alpha);
        }
        if (has_hi && r + 8 < M) {
            if constexpr (std::is_same_v<OutT, BF>)
                *reinterpret_cast<__nv_bfloat162*>(C + size_t(r + 8) * N + c_off) = __floats2bfloat162_rn(c2 * alpha, c3 * alpha);
            else
                *reinterpret_cast<float2*>(C + size_t(r + 8) * N + c_off) = make_float2(c2 * alpha, c3 * alpha);
        }
    }
}

template <typename OutT>
static bool try_bf16_mma_gemv(const BF* A, const BF* W, OutT* C, int M, int N, int K,
        float alpha, cudaStream_t s, const DeviceStepState* skip_step = nullptr, int skip_max_sp = -1) {
    if (!w54_attn_fast() || checkpoint_prefill || M < 1 || M > 16) return false;
    if ((K & 63) || (N & 7) || ((uintptr_t(A) | uintptr_t(W)) & 31) ||
        (uintptr_t(C) & (2 * sizeof(OutT) - 1))) return false;
    if (N == 512 && K == 5120) {
        static const bool w66_comp10 = []() {
            const char* e = std::getenv("DSV41_W66_COMP_SK10");
            if (e && *e) return std::atoi(e) != 0;
            return true;
        }();
        if (w66_comp10 && M <= 8)
            w54_bf16_mma_gemv<OutT, 10, 64><<<N / 8, 10 * 32, 0, s>>>(A, W, C, M, N, K, alpha, skip_step, skip_max_sp);
        else if (M >= 5 && M <= 8)
            w54_bf16_mma_gemv<OutT, 4, 64><<<N / 8, 4 * 32, 0, s>>>(A, W, C, M, N, K, alpha, skip_step, skip_max_sp);
        else
            w54_bf16_mma_gemv<OutT, 5, 64><<<N / 8, 5 * 32, 0, s>>>(A, W, C, M, N, K, alpha, skip_step, skip_max_sp);
        return true;
    }
    if (N == 32 && K == 5120) {
        w54_bf16_mma_gemv<OutT, 10, 64><<<N / 8, 10 * 32, 0, s>>>(A, W, C, M, N, K, alpha, skip_step, skip_max_sp);
        return true;
    }
    if (N == 128 && K == 512) {
        w54_bf16_mma_gemv<OutT, 4, 64><<<N / 8, 4 * 32, 0, s>>>(A, W, C, M, N, K, alpha, skip_step, skip_max_sp);
        return true;
    }
    return false;
}

// Sparse MQA MMA decode kernel (single s_kptr pass, evict_last.v8 KV gather,
// exact DOUBLE_PV residual BF16 MMA = 0 byte diffs, skip empty pacc writes).
template <bool MS>
__global__ __launch_bounds__(256)
void k_sparse_attn_mma_w54(const BF* q, const BF* ring, const BF* prov_win_kv,
        const BF* comp_kv, const BF* prov_comp_kv, const int32_t* topk,
        int M, int heads, int start_pos, int ratio,
        const DeviceStepState* step, const float* freq,
        float* pm_arg, float* pl_arg, float* pacc_arg, int split,
        const w43sa::MmaSparseTable ms) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int SQ_S = HEAD_DIM + 8, SKV_S = HEAD_DIM + 8, SP_S = 64 + 8;
    BF* sQ = reinterpret_cast<BF*>(smem_raw);
    BF* sKV = sQ + 16 * SQ_S;
    BF* sP = sKV + 64 * SKV_S;
    BF* sPl = sP + 16 * SP_S;
    float* smaxloc = reinterpret_cast<float*>(sPl + 16 * SP_S);
    float* slsum = smaxloc + 8 * 16;
    const BF** s_kptr = reinterpret_cast<const BF**>(slsum + 8 * 16);
    int* s_g2row = reinterpret_cast<int*>(s_kptr + 640);
    int* s_prov = s_g2row + MAX_VERIFY_ROWS;
    __shared__ int s_vis_rows;

    int lr = blockIdx.x;
    const BF *q_v = q, *ring_v = ring, *prov_win_v = prov_win_kv;
    const BF *comp_v = comp_kv, *prov_comp_v = prov_comp_kv;
    const int32_t* topk_v = topk;
    const DeviceStepState* step_v = step;
    float *pm_v = pm_arg, *pl_v = pl_arg, *pacc_v = pacc_arg;
    int start_pos_v = start_pos;
    if constexpr (MS) {
        if (ms.row_slot != nullptr) {
            const int grow = (int)blockIdx.x;
            const int bank = ms.row_slot[grow];
            lr = ms.row_local[grow];
            const int slot_off = grow - lr;
            step_v = ms.steps + bank;
            M = step_v->rows;
            q_v = ms.q_base + (size_t)slot_off * heads * HEAD_DIM;
            ring_v = ms.ring_bank[bank];
            prov_win_v = ms.prov_win_base + (size_t)slot_off * HEAD_DIM;
            comp_v = ms.comp_bank[bank];
            prov_comp_v = ms.prov_comp_bank[bank];
            topk_v = ms.topk_base + (size_t)slot_off * INDEX_TOPK;
            pm_v = ms.pm_base + (size_t)slot_off * heads * split;
            pl_v = ms.pl_base + (size_t)slot_off * heads * split;
            pacc_v = ms.pacc_base + (size_t)slot_off * heads * split * HEAD_DIM;
        } else {
            int sl = 0;
            while (sl + 1 < ms.nslots && (int)blockIdx.x >= ms.row_begin[sl + 1]) ++sl;
            lr = (int)blockIdx.x - ms.row_begin[sl];
            q_v = ms.q[sl]; ring_v = ms.ring[sl]; prov_win_v = ms.prov_win[sl];
            comp_v = ms.comp[sl]; prov_comp_v = ms.prov_comp[sl]; topk_v = ms.topk[sl];
            step_v = ms.step[sl]; start_pos_v = ms.start_pos[sl];
            pm_v = ms.pm[sl]; pl_v = ms.pl[sl]; pacc_v = ms.pacc[sl];
            M = ms.rows[sl];
        }
    } else {
        if (lr >= M) return;
    }

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, t4 = lane & 3;
    const int headA = group, headB = group + 8;

    const int sp = step_v ? step_v->start_pos : start_pos_v;
    const int pos = step_v ? step_v->positions[lr] : start_pos_v + lr;
    const int committed_g = (step_v && ratio > 0) ? (sp / ratio) : 0x7fffffff;
    int lo = max(0, pos - (WINDOW_SIZE - 1));
    const int ring_n = max(0, min(sp - lo, WINDOW_SIZE));
    int wcount = max(0, min(WINDOW_SIZE, pos - lo + 1));
    if (tid < MAX_VERIFY_ROWS) s_g2row[tid] = -1;
    __syncthreads();
    if (step_v) {
        if (warp == 0) {
            int vis_total = 0;
            for (int base = 0; base < M; base += 32) {
                const int i = base + lane;
                const bool active = i < M && w43sa::mma_step_visible(step_v, lr, i);
                const int pc = active ? step_v->positions[i] : -1;
                const bool visible = active && pc >= lo && pc <= pos;
                const unsigned mask = __ballot_sync(0xffffffffu, visible);
                if (visible) s_prov[vis_total + __popc(mask & ((1u << lane) - 1u))] = i;
                vis_total += __popc(mask);
                if (active && ratio > 0 && (ratio == 1 || (pc & 1))) {
                    int dg = (pc / ratio) - committed_g;
                    if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = i;
                }
            }
            if (lane == 0) s_vis_rows = vis_total;
        }
        __syncthreads();
        wcount = min(WINDOW_SIZE, ring_n + s_vis_rows);
    }

    const int total_keys = wcount + (ratio > 0 ? INDEX_TOPK : 0);
    // In the single-slot kernel, this CTA only reads chunks whose index
    // modulo gridDim.y equals blockIdx.y. Four groups of 64 lanes map
    // exactly those chunks. Keep the original key indices and MMA order.
    const int key0 = MS ? tid : 64 * (int(blockIdx.y) + (tid / 64) * int(gridDim.y)) + (tid % 64);
    const int key_stride = MS ? 256 : 256 * int(gridDim.y);
    for (int j = key0; j < total_keys; j += key_stride) {
        const BF* ptr = nullptr;
        if (j < wcount) {
            const int p = lo + j;
            ptr = (j < ring_n)
                ? ring_v + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM
                : prov_win_v + (size_t)s_prov[j - ring_n] * HEAD_DIM;
        } else {
            const int32_t g = topk_v[(size_t)lr * INDEX_TOPK + (j - wcount)];
            if (g >= 0) {
                if (!step_v || g < committed_g) ptr = comp_v + (size_t)g * HEAD_DIM;
                else {
                    const int dg = g - committed_g;
                    const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
                    ptr = (prow >= 0 && prov_comp_v) ? (prov_comp_v + (size_t)prow * HEAD_DIM) : comp_v;
                }
            }
        }
        s_kptr[j] = ptr;
    }
    for (int k = tid; k < 16 * (HEAD_DIM / 8); k += 256) {
        const int r = k / (HEAD_DIM / 8), c8 = k - r * (HEAD_DIM / 8);
        uint4 v = (r < heads)
            ? __ldg(reinterpret_cast<const uint4*>(q_v + ((size_t)lr * heads + r) * HEAD_DIM + c8 * 8))
            : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(sQ + (size_t)r * SQ_S)[c8] = v;
    }
    __syncthreads();
    if (freq) {
        const float* t = freq + (size_t)pos * 64;
        for (int idx = tid; idx < heads * 32; idx += 256) {
            const int r = idx / 32, pair = idx - r * 32;
            BF* p = sQ + (size_t)r * SQ_S + (HEAD_DIM - 64) + 2 * pair;
            const __nv_bfloat162 z = w43sa::mma_rope_pair_fwd(
                __bfloat162float(p[0]), __bfloat162float(p[1]), t[2 * pair], t[2 * pair + 1]);
            p[0] = z.x; p[1] = z.y;
        }
        __syncthreads();
    }

    float o[8][4] = {};
    float mA = -1e30f, lA = 0.f, mB = -1e30f, lB = 0.f;
    const float scale = rsqrtf(512.0f);
    const int nchunks = (total_keys + 63) / 64;
    const bool validA = (headA < heads), validB = (headB < heads);
    const int sid = blockIdx.y;
    bool any_live = false;

    for (int c = sid; c < nchunks; c += gridDim.y) {
        const int cbase = c * 64;
        const bool live = __syncthreads_or(tid < 64 && (cbase + tid) < total_keys && s_kptr[cbase + tid] != nullptr);
        if (!live) continue;
        any_live = true;
        #pragma unroll
        for (int rd = 0; rd < 4; ++rd) {
            const int kl = rd * 16 + (tid >> 4);
            const int jg = cbase + kl;
            const BF* ptr = (jg < total_keys) ? s_kptr[jg] : nullptr;
            const int off = (tid & 15) * 32;
            uint4* dst = reinterpret_cast<uint4*>(sKV + (size_t)kl * SKV_S + off);
            if (ptr) {
                const uint4* src = reinterpret_cast<const uint4*>(ptr + off);
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
                uint4 v0, v1, v2, v3;
                // Wave 65-B: evict_first on scattered compressed KV stops 64-256 MiB KV banks
                // from thrashing GB10's 24 MiB L2; keep evict_last on hot 128-slot window ring!
                if (jg >= wcount) {
                    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w),
                          "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(src));
                    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w),
                          "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(src + 2));
                } else {
                    asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w),
                          "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(src));
                    asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w),
                          "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(src + 2));
                }
                dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
#else
                dst[0] = __ldg(src); dst[1] = __ldg(src + 1);
                dst[2] = __ldg(src + 2); dst[3] = __ldg(src + 3);
#endif
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Wave 65-B: k+1 chunk lookahead L2 prefetch during QK^T + Softmax + Double-PV MMA
        // (0 extra barriers for M=1 split=8; 1.15x-1.35x speedup at M=16..48, 16K-256K!).
        if (c + int(gridDim.y) < nchunks) {
            const int jg_next = (c + int(gridDim.y)) * 64 + (tid >> 2);
            if (jg_next < total_keys) {
                const BF* pn = s_kptr[jg_next];
                if (pn) {
                    const uint8_t* bp = reinterpret_cast<const uint8_t*>(pn) + (tid & 3) * 256;
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(bp));
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(bp + 128));
                }
            }
        }

        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        const BF* KVbase = sKV + (size_t)(warp * 8) * SKV_S;
        for (int kd = 0; kd < HEAD_DIM / 16; ++kd) {
            const int k0 = kd * 16;
            uint32_t a0, a1, a2, a3, b0, b1;
            {
                const int row = lane & 15, col = k0 + ((lane >> 4) * 8);
                const uint32_t sa = (uint32_t)__cvta_generic_to_shared(sQ + (size_t)row * SQ_S + col);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(sa));
            }
            {
                const int l16 = lane & 15, rowk = l16 & 7, coloff = (l16 >> 3) * 8;
                const uint32_t sb = (uint32_t)__cvta_generic_to_shared(KVbase + (size_t)rowk * SKV_S + k0 + coloff);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0),"=r"(b1) : "r"(sb));
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(s0),"+f"(s1),"+f"(s2),"+f"(s3)
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        const int kj0 = cbase + warp * 8 + 2 * t4, kj1 = kj0 + 1;
        const bool ok0 = (kj0 < total_keys) && (s_kptr[kj0] != nullptr);
        const bool ok1 = (kj1 < total_keys) && (s_kptr[kj1] != nullptr);
        float v0 = (validA && ok0) ? s0 * scale : -CUDART_INF_F;
        float v1 = (validA && ok1) ? s1 * scale : -CUDART_INF_F;
        float v2 = (validB && ok0) ? s2 * scale : -CUDART_INF_F;
        float v3 = (validB && ok1) ? s3 * scale : -CUDART_INF_F;

        float tA = fmaxf(v0, v1), tB = fmaxf(v2, v3);
        #pragma unroll
        for (int off = 2; off; off >>= 1) {
            tA = fmaxf(tA, __shfl_xor_sync(0xffffffffu, tA, off));
            tB = fmaxf(tB, __shfl_xor_sync(0xffffffffu, tB, off));
        }
        if (t4 == 0) { smaxloc[warp * 16 + headA] = tA; smaxloc[warp * 16 + headB] = tB; }
        __syncthreads();
        float cA = -CUDART_INF_F, cB = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            cA = fmaxf(cA, smaxloc[w * 16 + headA]);
            cB = fmaxf(cB, smaxloc[w * 16 + headB]);
        }
        const float newMA = fmaxf(mA, cA), newMB = fmaxf(mB, cB);
        const float alphaA = expf(mA - newMA), alphaB = expf(mB - newMB);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            o[t][0] *= alphaA; o[t][1] *= alphaA;
            o[t][2] *= alphaB; o[t][3] *= alphaB;
        }
        const float p0 = expf(v0 - newMA), p1 = expf(v1 - newMA);
        const float p2 = expf(v2 - newMB), p3 = expf(v3 - newMB);
        const int kl0 = warp * 8 + 2 * t4;
        {
            __nv_bfloat162 hA = __floats2bfloat162_rn(p0, p1);
            __nv_bfloat162 hB = __floats2bfloat162_rn(p2, p3);
            float2 fA = __bfloat1622float2(hA), fB = __bfloat1622float2(hB);
            *reinterpret_cast<__nv_bfloat162*>(&sP[headA * SP_S + kl0]) = hA;
            *reinterpret_cast<__nv_bfloat162*>(&sP[headB * SP_S + kl0]) = hB;
            *reinterpret_cast<__nv_bfloat162*>(&sPl[headA * SP_S + kl0]) = __floats2bfloat162_rn(p0 - fA.x, p1 - fA.y);
            *reinterpret_cast<__nv_bfloat162*>(&sPl[headB * SP_S + kl0]) = __floats2bfloat162_rn(p2 - fB.x, p3 - fB.y);
        }
        float uA = p0 + p1, uB = p2 + p3;
        #pragma unroll
        for (int off = 2; off; off >>= 1) {
            uA += __shfl_xor_sync(0xffffffffu, uA, off);
            uB += __shfl_xor_sync(0xffffffffu, uB, off);
        }
        if (t4 == 0) { slsum[warp * 16 + headA] = uA; slsum[warp * 16 + headB] = uB; }
        __syncthreads();
        float sumA = 0.f, sumB = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sumA += slsum[w * 16 + headA];
            sumB += slsum[w * 16 + headB];
        }
        lA = lA * alphaA + sumA; lB = lB * alphaB + sumB;
        mA = newMA; mB = newMB;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16;
            uint32_t a0, a1, a2, a3, l0, l1, l2, l3;
            {
                const int row = lane & 15, col = k0 + ((lane >> 4) * 8);
                const uint32_t sa = (uint32_t)__cvta_generic_to_shared(sP + (size_t)row * SP_S + col);
                const uint32_t sl = (uint32_t)__cvta_generic_to_shared(sPl + (size_t)row * SP_S + col);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(sa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(l0),"=r"(l1),"=r"(l2),"=r"(l3) : "r"(sl));
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int n0 = warp * 64 + t * 8;
                uint32_t b0, b1;
                {
                    const int l16 = lane & 15, rk = l16 & 7, add = l16 >> 3;
                    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sKV + (size_t)(k0 + rk + add * 8) * SKV_S + n0);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                        : "=r"(b0),"=r"(b1) : "r"(sb));
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o[t][0]),"+f"(o[t][1]),"+f"(o[t][2]),"+f"(o[t][3])
                    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o[t][0]),"+f"(o[t][1]),"+f"(o[t][2]),"+f"(o[t][3])
                    : "r"(l0),"r"(l1),"r"(l2),"r"(l3),"r"(b0),"r"(b1));
            }
        }
        __syncthreads();
    }
    if (warp == 0 && t4 == 0) {
        if (headA < heads) {
            size_t pidx = ((size_t)lr * heads + headA) * split + sid;
            pm_v[pidx] = any_live ? mA : -1e30f;
            pl_v[pidx] = any_live ? lA : 0.f;
        }
        if (headB < heads) {
            size_t pidx = ((size_t)lr * heads + headB) * split + sid;
            pm_v[pidx] = any_live ? mB : -1e30f;
            pl_v[pidx] = any_live ? lB : 0.f;
        }
    }
    if (!any_live) return;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int d0 = warp * 64 + t * 8 + 2 * t4;
        if (headA < heads) {
            float* pa = pacc_v + (((size_t)lr * heads + headA) * split + sid) * HEAD_DIM + d0;
            pa[0] = o[t][0]; pa[1] = o[t][1];
        }
        if (headB < heads) {
            float* pa = pacc_v + (((size_t)lr * heads + headB) * split + sid) * HEAD_DIM + d0;
            pa[0] = o[t][2]; pa[1] = o[t][3];
        }
    }
}

template <int Split>
__global__ __launch_bounds__(128) void k_merge_w54(
        w43sa::MmaSparseTable tab, const float* sink, const float* freq, int heads) {
    const int g = blockIdx.x / heads, h = blockIdx.x % heads, t = threadIdx.x;
    int pos;
    size_t rh;
    const float *pm, *pl, *pa;
    uint8_t *out, *scale;
    if (tab.row_slot) {
        pos = tab.steps[tab.row_slot[g]].positions[tab.row_local[g]];
        rh = blockIdx.x;
        pm = tab.pm_base; pl = tab.pl_base; pa = tab.pacc_base;
        out = tab.fp8_base; scale = tab.scale_base;
    } else {
        int sl = 0;
        while (sl + 1 < tab.nslots && g >= tab.row_begin[sl + 1]) ++sl;
        const int r = g - tab.row_begin[sl];
        pos = tab.step[sl] ? tab.step[sl]->positions[r] : tab.start_pos[sl] + r;
        rh = size_t(r) * heads + h;
        pm = tab.pm[sl]; pl = tab.pl[sl]; pa = tab.pacc[sl];
        out = tab.fp8[sl]; scale = tab.scale[sl];
    }
    const size_t base = rh * Split;
    float pms[Split];
    float mx = sink[h];
    #pragma unroll
    for (int i = 0; i < Split; ++i) { pms[i] = pm[base + i]; mx = fmaxf(mx, pms[i]); }
    float den = expf(sink[h] - mx);
    float v[4] = {};
    #pragma unroll
    for (int i = 0; i < Split; ++i) {
        if (pms[i] <= -1e29f) continue;
        const float w = expf(pms[i] - mx);
        den += pl[base + i] * w;
        const float4 p = reinterpret_cast<const float4*>(pa + (base + i) * HEAD_DIM)[t];
        v[0] += p.x * w; v[1] += p.y * w; v[2] += p.z * w; v[3] += p.w * w;
    }
    const float inv = 1.f / den;
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
        float2 a = __bfloat1622float2(__floats2bfloat162_rn(v[j] * inv, v[j + 1] * inv));
        if (t * 4 >= HEAD_DIM - 64) {
            const float* f = freq + size_t(pos) * 64 + t * 4 - (HEAD_DIM - 64) + j;
            a = __bfloat1622float2(nsa_detail::rope_pair(a.x, a.y, f[0], -f[1], false));
        }
        v[j] = a.x; v[j + 1] = a.y;
    }
    float amax = fabsf(v[0]);
    #pragma unroll
    for (int j = 1; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j]));
    #pragma unroll
    for (int o = 1; o <= 4; o *= 2) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, o));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1.e-4f), 1.f / 448.f);
    const float inv_s = 1.f / ue8m0_to_float(ue);
    unsigned packed = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = fminf(fmaxf(v[j] * inv_s, -448.f), 448.f);
        packed |= unsigned(__nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3)) << (8 * j);
    }
    reinterpret_cast<unsigned*>(out + rh * HEAD_DIM)[t] = packed;
    if (!(t & 7)) scale[rh * (HEAD_DIM / 32) + t / 8] = ue;
}

// Wave 70: 32-key-chunk 2-way QK^T split-K sparse MQA MMA decode kernel
// (20 chunks across 640 keys -> enables 48-SM-aligned split=12, 16, 20, 24 with all 8 warps active).
template <bool MS>
__global__ __launch_bounds__(256)
void k_sparse_attn_c32_sk2_w70(const BF* q, const BF* ring, const BF* prov_win_kv,
        const BF* comp_kv, const BF* prov_comp_kv, const int32_t* topk,
        int M, int heads, int start_pos, int ratio,
        const DeviceStepState* step, const float* freq,
        float* pm_arg, float* pl_arg, float* pacc_arg, int split,
        const w43sa::MmaSparseTable ms) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int SQ_S = HEAD_DIM + 8, SKV_S = HEAD_DIM + 8, SP_S = 32 + 8;
    BF* sQ = reinterpret_cast<BF*>(smem_raw);
    BF* sKV = sQ + 16 * SQ_S;
    BF* sP = sKV + 32 * SKV_S;
    BF* sPl = sP + 16 * SP_S;
    float4* s_qkhalf = reinterpret_cast<float4*>(sPl + 16 * SP_S); // 4 * 32 * 16 B = 2048 B
    float* smaxloc = reinterpret_cast<float*>(s_qkhalf + 4 * 32);
    float* slsum = smaxloc + 4 * 16;
    const BF** s_kptr = reinterpret_cast<const BF**>(slsum + 4 * 16);
    int* s_g2row = reinterpret_cast<int*>(s_kptr + 640);
    int* s_prov = s_g2row + MAX_VERIFY_ROWS;
    __shared__ int s_vis_rows;

    int lr = blockIdx.x;
    const BF *q_v = q, *ring_v = ring, *prov_win_v = prov_win_kv;
    const BF *comp_v = comp_kv, *prov_comp_v = prov_comp_kv;
    const int32_t* topk_v = topk;
    const DeviceStepState* step_v = step;
    float *pm_v = pm_arg, *pl_v = pl_arg, *pacc_v = pacc_arg;
    int start_pos_v = start_pos;
    if constexpr (MS) {
        if (ms.row_slot != nullptr) {
            const int grow = (int)blockIdx.x;
            const int bank = ms.row_slot[grow];
            lr = ms.row_local[grow];
            const int slot_off = grow - lr;
            step_v = ms.steps + bank;
            M = step_v->rows;
            q_v = ms.q_base + (size_t)slot_off * heads * HEAD_DIM;
            ring_v = ms.ring_bank[bank];
            prov_win_v = ms.prov_win_base + (size_t)slot_off * HEAD_DIM;
            comp_v = ms.comp_bank[bank];
            prov_comp_v = ms.prov_comp_bank[bank];
            topk_v = ms.topk_base + (size_t)slot_off * INDEX_TOPK;
            pm_v = ms.pm_base + (size_t)slot_off * heads * split;
            pl_v = ms.pl_base + (size_t)slot_off * heads * split;
            pacc_v = ms.pacc_base + (size_t)slot_off * heads * split * HEAD_DIM;
        } else {
            int sl = 0;
            while (sl + 1 < ms.nslots && (int)blockIdx.x >= ms.row_begin[sl + 1]) ++sl;
            lr = (int)blockIdx.x - ms.row_begin[sl];
            q_v = ms.q[sl]; ring_v = ms.ring[sl]; prov_win_v = ms.prov_win[sl];
            comp_v = ms.comp[sl]; prov_comp_v = ms.prov_comp[sl]; topk_v = ms.topk[sl];
            step_v = ms.step[sl]; start_pos_v = ms.start_pos[sl];
            pm_v = ms.pm[sl]; pl_v = ms.pl[sl]; pacc_v = ms.pacc[sl];
            M = ms.rows[sl];
        }
    } else {
        if (lr >= M) return;
    }

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q_grp = warp & 3, k_half = warp >> 2;
    const int group = lane >> 2, t4 = lane & 3;
    const int headA = group, headB = group + 8;

    const int sp = step_v ? step_v->start_pos : start_pos_v;
    const int pos = step_v ? step_v->positions[lr] : start_pos_v + lr;
    const int committed_g = (step_v && ratio > 0) ? (sp / ratio) : 0x7fffffff;
    int lo = max(0, pos - (WINDOW_SIZE - 1));
    const int ring_n = max(0, min(sp - lo, WINDOW_SIZE));
    int wcount = max(0, min(WINDOW_SIZE, pos - lo + 1));
    if (tid < MAX_VERIFY_ROWS) s_g2row[tid] = -1;
    __syncthreads();
    if (step_v) {
        if (warp == 0) {
            int vis_total = 0;
            for (int base = 0; base < M; base += 32) {
                const int i = base + lane;
                const bool active = i < M && w43sa::mma_step_visible(step_v, lr, i);
                const int pc = active ? step_v->positions[i] : -1;
                const bool visible = active && pc >= lo && pc <= pos;
                const unsigned mask = __ballot_sync(0xffffffffu, visible);
                if (visible) s_prov[vis_total + __popc(mask & ((1u << lane) - 1u))] = i;
                vis_total += __popc(mask);
                if (active && ratio > 0 && (ratio == 1 || (pc & 1))) {
                    int dg = (pc / ratio) - committed_g;
                    if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = i;
                }
            }
            if (lane == 0) s_vis_rows = vis_total;
        }
        __syncthreads();
        wcount = min(WINDOW_SIZE, ring_n + s_vis_rows);
    }

    const int total_keys = wcount + (ratio > 0 ? INDEX_TOPK : 0);
    for (int j = tid; j < total_keys; j += 256) {
        const BF* ptr = nullptr;
        if (j < wcount) {
            const int p = lo + j;
            ptr = (j < ring_n)
                ? ring_v + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM
                : prov_win_v + (size_t)s_prov[j - ring_n] * HEAD_DIM;
        } else {
            const int32_t g = topk_v[(size_t)lr * INDEX_TOPK + (j - wcount)];
            if (g >= 0) {
                if (!step_v || g < committed_g) ptr = comp_v + (size_t)g * HEAD_DIM;
                else {
                    const int dg = g - committed_g;
                    const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
                    ptr = (prow >= 0 && prov_comp_v) ? (prov_comp_v + (size_t)prow * HEAD_DIM) : comp_v;
                }
            }
        }
        s_kptr[j] = ptr;
    }
    for (int k = tid; k < 16 * (HEAD_DIM / 8); k += 256) {
        const int r = k / (HEAD_DIM / 8), c8 = k - r * (HEAD_DIM / 8);
        uint4 v = (r < heads)
            ? __ldg(reinterpret_cast<const uint4*>(q_v + ((size_t)lr * heads + r) * HEAD_DIM + c8 * 8))
            : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(sQ + (size_t)r * SQ_S)[c8] = v;
    }
    __syncthreads();
    if (freq) {
        const float* t = freq + (size_t)pos * 64;
        for (int idx = tid; idx < heads * 32; idx += 256) {
            const int r = idx / 32, pair = idx - r * 32;
            BF* p = sQ + (size_t)r * SQ_S + (HEAD_DIM - 64) + 2 * pair;
            const __nv_bfloat162 z = w43sa::mma_rope_pair_fwd(
                __bfloat162float(p[0]), __bfloat162float(p[1]), t[2 * pair], t[2 * pair + 1]);
            p[0] = z.x; p[1] = z.y;
        }
        __syncthreads();
    }

    float o[8][4] = {};
    float mA = -1e30f, lA = 0.f, mB = -1e30f, lB = 0.f;
    const float scale = rsqrtf(512.0f);
    const int nchunks = (total_keys + 31) / 32;
    const bool validA = (headA < heads), validB = (headB < heads);
    const int sid = blockIdx.y;
    bool any_live = false;

    for (int c = sid; c < nchunks; c += gridDim.y) {
        const int cbase = c * 32;
        const bool live = __syncthreads_or(tid < 32 && (cbase + tid) < total_keys && s_kptr[cbase + tid] != nullptr);
        if (!live) continue;
        any_live = true;
        #pragma unroll
        for (int rd = 0; rd < 2; ++rd) {
            const int kl = rd * 16 + (tid >> 4);
            const int jg = cbase + kl;
            const BF* ptr = (jg < total_keys) ? s_kptr[jg] : nullptr;
            const int off = (tid & 15) * 32;
            uint4* dst = reinterpret_cast<uint4*>(sKV + (size_t)kl * SKV_S + off);
            if (ptr) {
                const uint4* src = reinterpret_cast<const uint4*>(ptr + off);
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
                uint4 v0, v1, v2, v3;
                if (jg >= wcount) {
                    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w),
                          "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(src));
                    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w),
                          "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(src + 2));
                } else {
                    asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w),
                          "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(src));
                    asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w),
                          "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(src + 2));
                }
                dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
#else
                dst[0] = __ldg(src); dst[1] = __ldg(src + 1);
                dst[2] = __ldg(src + 2); dst[3] = __ldg(src + 3);
#endif
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        const BF* KVbase = sKV + (size_t)(q_grp * 8) * SKV_S;
        const int kd_start = k_half * (HEAD_DIM / 32);
        #pragma unroll 4
        for (int kd = 0; kd < HEAD_DIM / 32; ++kd) {
            const int k0 = (kd_start + kd) * 16;
            uint32_t a0, a1, a2, a3, b0, b1;
            {
                const int row = lane & 15, col = k0 + ((lane >> 4) * 8);
                const uint32_t sa = (uint32_t)__cvta_generic_to_shared(sQ + (size_t)row * SQ_S + col);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(sa));
            }
            {
                const int l16 = lane & 15, rowk = l16 & 7, coloff = (l16 >> 3) * 8;
                const uint32_t sb = (uint32_t)__cvta_generic_to_shared(KVbase + (size_t)rowk * SKV_S + k0 + coloff);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0),"=r"(b1) : "r"(sb));
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(s0),"+f"(s1),"+f"(s2),"+f"(s3)
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        if (k_half == 1) s_qkhalf[q_grp * 32 + lane] = make_float4(s0, s1, s2, s3);
        __syncthreads();
        float v0 = -CUDART_INF_F, v1 = -CUDART_INF_F, v2 = -CUDART_INF_F, v3 = -CUDART_INF_F;
        if (k_half == 0) {
            const float4 h1 = s_qkhalf[q_grp * 32 + lane];
            s0 += h1.x; s1 += h1.y; s2 += h1.z; s3 += h1.w;
            const int kj0 = cbase + q_grp * 8 + 2 * t4, kj1 = kj0 + 1;
            const bool ok0 = (kj0 < total_keys) && (s_kptr[kj0] != nullptr);
            const bool ok1 = (kj1 < total_keys) && (s_kptr[kj1] != nullptr);
            v0 = (validA && ok0) ? s0 * scale : -CUDART_INF_F;
            v1 = (validA && ok1) ? s1 * scale : -CUDART_INF_F;
            v2 = (validB && ok0) ? s2 * scale : -CUDART_INF_F;
            v3 = (validB && ok1) ? s3 * scale : -CUDART_INF_F;
            float mxA = fmaxf(v0, v1), mxB = fmaxf(v2, v3);
            #pragma unroll
            for (int off = 2; off; off >>= 1) {
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, off));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, off));
            }
            if (t4 == 0) { smaxloc[q_grp * 16 + headA] = mxA; smaxloc[q_grp * 16 + headB] = mxB; }
        }
        __syncthreads();
        float newMA = mA, newMB = mB;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            newMA = fmaxf(newMA, smaxloc[w * 16 + headA]);
            newMB = fmaxf(newMB, smaxloc[w * 16 + headB]);
        }
        const float alphaA = (mA <= -1e29f) ? 0.f : expf(mA - newMA);
        const float alphaB = (mB <= -1e29f) ? 0.f : expf(mB - newMB);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            o[t][0] *= alphaA; o[t][1] *= alphaA;
            o[t][2] *= alphaB; o[t][3] *= alphaB;
        }
        if (k_half == 0) {
            const float p0 = expf(v0 - newMA), p1 = expf(v1 - newMA);
            const float p2 = expf(v2 - newMB), p3 = expf(v3 - newMB);
            const int kl0 = q_grp * 8 + 2 * t4;
            __nv_bfloat162 hA = __floats2bfloat162_rn(p0, p1);
            __nv_bfloat162 hB = __floats2bfloat162_rn(p2, p3);
            float2 fA = __bfloat1622float2(hA), fB = __bfloat1622float2(hB);
            *reinterpret_cast<__nv_bfloat162*>(&sP[headA * SP_S + kl0]) = hA;
            *reinterpret_cast<__nv_bfloat162*>(&sP[headB * SP_S + kl0]) = hB;
            *reinterpret_cast<__nv_bfloat162*>(&sPl[headA * SP_S + kl0]) = __floats2bfloat162_rn(p0 - fA.x, p1 - fA.y);
            *reinterpret_cast<__nv_bfloat162*>(&sPl[headB * SP_S + kl0]) = __floats2bfloat162_rn(p2 - fB.x, p3 - fB.y);
            float uA = p0 + p1, uB = p2 + p3;
            #pragma unroll
            for (int off = 2; off; off >>= 1) {
                uA += __shfl_xor_sync(0xffffffffu, uA, off);
                uB += __shfl_xor_sync(0xffffffffu, uB, off);
            }
            if (t4 == 0) { slsum[q_grp * 16 + headA] = uA; slsum[q_grp * 16 + headB] = uB; }
        }
        __syncthreads();
        float sumA = 0.f, sumB = 0.f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            sumA += slsum[w * 16 + headA];
            sumB += slsum[w * 16 + headB];
        }
        lA = lA * alphaA + sumA; lB = lB * alphaB + sumB;
        mA = newMA; mB = newMB;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16;
            uint32_t a0, a1, a2, a3, l0, l1, l2, l3;
            {
                const int row = lane & 15, col = k0 + ((lane >> 4) * 8);
                const uint32_t sa = (uint32_t)__cvta_generic_to_shared(sP + (size_t)row * SP_S + col);
                const uint32_t sl = (uint32_t)__cvta_generic_to_shared(sPl + (size_t)row * SP_S + col);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(sa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(l0),"=r"(l1),"=r"(l2),"=r"(l3) : "r"(sl));
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int n0 = warp * 64 + t * 8;
                uint32_t b0, b1;
                {
                    const int l16 = lane & 15, rk = l16 & 7, add = l16 >> 3;
                    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sKV + (size_t)(k0 + rk + add * 8) * SKV_S + n0);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                        : "=r"(b0),"=r"(b1) : "r"(sb));
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o[t][0]),"+f"(o[t][1]),"+f"(o[t][2]),"+f"(o[t][3])
                    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o[t][0]),"+f"(o[t][1]),"+f"(o[t][2]),"+f"(o[t][3])
                    : "r"(l0),"r"(l1),"r"(l2),"r"(l3),"r"(b0),"r"(b1));
            }
        }
        __syncthreads();
    }
    if (warp == 0 && t4 == 0) {
        if (headA < heads) {
            size_t pidx = ((size_t)lr * heads + headA) * split + sid;
            pm_v[pidx] = any_live ? mA : -1e30f;
            pl_v[pidx] = any_live ? lA : 0.f;
        }
        if (headB < heads) {
            size_t pidx = ((size_t)lr * heads + headB) * split + sid;
            pm_v[pidx] = any_live ? mB : -1e30f;
            pl_v[pidx] = any_live ? lB : 0.f;
        }
    }
    if (!any_live) return;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int d0 = warp * 64 + t * 8 + 2 * t4;
        if (headA < heads) {
            float* pa = pacc_v + (((size_t)lr * heads + headA) * split + sid) * HEAD_DIM + d0;
            pa[0] = o[t][0]; pa[1] = o[t][1];
        }
        if (headB < heads) {
            float* pa = pacc_v + (((size_t)lr * heads + headB) * split + sid) * HEAD_DIM + d0;
            pa[0] = o[t][2]; pa[1] = o[t][3];
        }
    }
}

static inline int sparse_split_policy(int total_rows) {
    static const int w65_sp = []() {
        const char* e = std::getenv("DSV41_W65_SPARSE_SPLIT");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    static const int w73_auto = []() {
        const char* e = std::getenv("DSV41_W73_SPARSE_SPLIT_AUTO");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    if (w65_sp > 0 && total_rows <= 16) {
        if (w65_sp == 3 || w65_sp == 4 || w65_sp == 5 || w65_sp == 6 || w65_sp == 8 ||
            w65_sp == 10 || w65_sp == 12 || w65_sp == 16 || w65_sp == 20 || w65_sp == 24)
            return w65_sp;
        return 12;
    }
    if (w73_auto > 0) {
        // Wave 73-r38 (Cut 2B): Fill GB10's 48 SMs in 1 wave across M=9..16 (nchunks=10):
        // M=9->5 (45 CTAs, 2 chunks/CTA), M=10..12->4 (40..48 CTAs, 3 chunks), M=13..16->3 (39..48 CTAs, 4 chunks).
        if (total_rows >= 24) return 1;
        if (total_rows >= 13) return 3;
        if (total_rows >= 10) return 4;
        if (total_rows == 9)  return 5;
        return (total_rows >= 5) ? 4 : 8;
    }
    return (total_rows >= 24) ? 1 : (total_rows >= 9 ? 2 : (total_rows >= 5 ? 4 : 8));
}
static inline bool has_merge(int split) {
    return split == 2 || split == 3 || split == 4 || split == 5 || split == 6 || split == 8 ||
           split == 10 || split == 12 || split == 16 || split == 20 || split == 24;
}
static inline cudaError_t ensure_smem() {
    static cudaError_t st = cudaSuccess;
    static bool done = false;
    if (!done) {
        st = cudaFuncSetAttribute(k_sparse_attn_mma_w54<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, w43sa::MMA_SMEM_BYTES);
        if (st == cudaSuccess)
            st = cudaFuncSetAttribute(k_sparse_attn_mma_w54<true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, w43sa::MMA_SMEM_BYTES);
        if (st == cudaSuccess)
            st = cudaFuncSetAttribute(k_sparse_attn_c32_sk2_w70<false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, w43sa::MMA_SMEM_BYTES);
        if (st == cudaSuccess)
            st = cudaFuncSetAttribute(k_sparse_attn_c32_sk2_w70<true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, w43sa::MMA_SMEM_BYTES);
        done = (st == cudaSuccess);
    }
    return st;
}
static cudaError_t merge(const w43sa::MmaSparseTable& tab, const float* sink,
        const float* freq, int heads, int split, cudaStream_t s) {
    const int blocks = tab.total_rows * heads;
    switch (split) {
        case 2:  k_merge_w54<2><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        case 3:  k_merge_w54<3><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        case 4:  k_merge_w54<4><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        case 5:  k_merge_w54<5><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        case 6:  k_merge_w54<6><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        case 8:  k_merge_w54<8><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        case 10: k_merge_w54<10><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        case 12: k_merge_w54<12><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        case 16: k_merge_w54<16><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        case 20: k_merge_w54<20><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        case 24: k_merge_w54<24><<<blocks, 128, 0, s>>>(tab, sink, freq, heads); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
static cudaError_t sparse_single_union(const BF* q, const BF* ring, const BF* prov_win_kv,
        const BF* comp_kv, const BF* prov_comp_kv, const int32_t* topk,
        const float* sink, int M, int heads, int start_pos, int ratio,
        const DeviceStepState* step, const float* freq,
        uint8_t* fp8_out, uint8_t* quant_scale,
        float* pm, float* pl, float* pacc, int split,
        const w65_union::UnionScratch& us, cudaStream_t s) {
    cudaError_t e = w65_union::launch_union_single(
        q, ring, prov_win_kv, comp_kv, prov_comp_kv, topk,
        M, heads, start_pos, ratio, step, freq, pm, pl, pacc, split, us, s);
    if (e != cudaSuccess) return e;
    w43sa::MmaSparseTable tab{};
    tab.nslots = 1; tab.total_rows = M; tab.rows[0] = M; tab.step[0] = step;
    tab.start_pos[0] = start_pos;
    tab.pm[0] = pm; tab.pl[0] = pl; tab.pacc[0] = pacc;
    tab.fp8[0] = fp8_out; tab.scale[0] = quant_scale;
    return merge(tab, sink, freq, heads, split, s);
}
static cudaError_t sparse_ms_union(const w43sa::MmaSparseTable& tab, const float* sink, int heads,
        int ratio, const float* freq, int split,
        const w65_union::UnionScratch& us, cudaStream_t s) {
    cudaError_t e = w65_union::launch_union_ms(tab, heads, ratio, freq, split, us, s);
    return e == cudaSuccess ? merge(tab, sink, freq, heads, split, s) : e;
}
static cudaError_t sparse_single(const BF* q, const BF* ring, const BF* prov_win_kv,
        const BF* comp_kv, const BF* prov_comp_kv, const int32_t* topk,
        const float* sink, int M, int heads, int start_pos, int ratio,
        const DeviceStepState* step, const float* freq,
        uint8_t* fp8_out, uint8_t* quant_scale,
        float* pm, float* pl, float* pacc, int split, cudaStream_t s) {
    cudaError_t e = ensure_smem();
    if (e != cudaSuccess) return e;
    w43sa::MmaSparseTable tab{};
    tab.nslots = 1; tab.total_rows = M; tab.rows[0] = M; tab.step[0] = step;
    tab.start_pos[0] = start_pos;
    tab.pm[0] = pm; tab.pl[0] = pl; tab.pacc[0] = pacc;
    tab.fp8[0] = fp8_out; tab.scale[0] = quant_scale;
    if (split > 10) {
        k_sparse_attn_c32_sk2_w70<false><<<dim3(M, split), 256, w43sa::MMA_SMEM_BYTES, s>>>(
            q, ring, prov_win_kv, comp_kv, prov_comp_kv, topk,
            M, heads, start_pos, ratio, step, freq, pm, pl, pacc, split, tab);
    } else {
        k_sparse_attn_mma_w54<false><<<dim3(M, split), 256, w43sa::MMA_SMEM_BYTES, s>>>(
            q, ring, prov_win_kv, comp_kv, prov_comp_kv, topk,
            M, heads, start_pos, ratio, step, freq, pm, pl, pacc, split, tab);
    }
    e = cudaGetLastError();
    return e == cudaSuccess ? merge(tab, sink, freq, heads, split, s) : e;
}
static cudaError_t sparse_ms(const w43sa::MmaSparseTable& tab, const float* sink, int heads,
        int ratio, const float* freq, bool fuse, int split, cudaStream_t s) {
    if (!fuse || !freq || !has_merge(split))
        return w51::sparse_ms(tab, sink, heads, ratio, freq, fuse, split, s);
    cudaError_t e = ensure_smem();
    if (e != cudaSuccess) return e;
    if (split > 10) {
        k_sparse_attn_c32_sk2_w70<true><<<dim3(tab.total_rows, split), 256, w43sa::MMA_SMEM_BYTES, s>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            0, heads, 0, ratio, nullptr, freq, nullptr, nullptr, nullptr, split, tab);
    } else {
        k_sparse_attn_mma_w54<true><<<dim3(tab.total_rows, split), 256, w43sa::MMA_SMEM_BYTES, s>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            0, heads, 0, ratio, nullptr, freq, nullptr, nullptr, nullptr, split, tab);
    }
    e = cudaGetLastError();
    return e == cudaSuccess ? merge(tab, sink, freq, heads, split, s) : e;
}
} // namespace w54

__global__ void k_store_comp(const __nv_bfloat16 *src, __nv_bfloat16 *dst, int M, int ratio, int dim,
                             int start_pos, const DeviceStepState *step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * dim) return;
    int r = idx / dim, d = idx - r * dim;
    int sp = step ? step->start_pos : start_pos;
    int pos = sp + r;
    if (ratio != 1 && ((pos + 1) % ratio) != 0) return;
    int g = ratio == 1 ? pos : pos / ratio;
    dst[(size_t)g * dim + d] = src[idx];
}
// Wave 44: pack committed index_k BF16 rows into the SoA MXFP4 pool using
// the exact k_store_comp group/ratio mapping (ratio 1 -> every pos, ratio 2
// -> odd positions only, g = pos / ratio).
__global__ void k_store_index_fp4(const __nv_bfloat16 *src, uint8_t *nib, uint8_t *scales,
                                  int M, int ratio, int start_pos) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= M) return;
    const int lane = threadIdx.x & 31;
    const int pos = start_pos + r;
    if (ratio != 1 && ((pos + 1) % ratio) != 0) return;
    const int g = ratio == 1 ? pos : pos / ratio;
    w43kv::pack_index_row_fp4_warp(src + (size_t)r * INDEX_HEAD_DIM,
                                   nib + (size_t)g * 64,
                                   scales + (size_t)g * 4, lane);
}
__device__ __forceinline__ uint32_t f2ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
template <class GetKey>
__device__ uint32_t radix_topk_thr(int n, int k, int tid, int nth, GetKey get, int *sh) {
    // 4 warp-private 256-bin histograms (`sh` must hold `4 * 256` ints when `nth == 128`),
    // using warp-level `__match_any_sync` aggregation (zero atomic contention!) + warp-0 parallel prefix scan.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int *wh = sh + warp * 256;
    uint32_t prefix = 0u, mask = 0u;
    int need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 4 * 256; i += nth) sh[i] = 0;
        __syncthreads();
        for (int base = warp * 32; base < n; base += nth) {
            const int i = base + lane;
            int b = -1;
            if (i < n) {
                const uint32_t key = get(i);
                if ((key & mask) == prefix) b = (int)((key >> shift) & 255u);
            }
            const uint32_t valid_mask = __ballot_sync(0xffffffffu, b >= 0);
            if (b >= 0) {
                const uint32_t peers = __match_any_sync(valid_mask, b);
                if (lane == (__ffs(peers) - 1)) {
                    wh[b] += __popc(peers);
                }
            }
            __syncwarp(); // The next iteration may assign this bin to another lane.
        }
        __syncthreads();
        for (int b = tid; b < 256; b += nth) {
            sh[b] = sh[b] + sh[256 + b] + sh[512 + b] + sh[768 + b];
        }
        __syncthreads();
        if (warp == 0) {
            int cum = 0, chosen = 0;
            #pragma unroll
            for (int blk = 7; blk >= 0; --blk) {
                const int b = blk * 32 + (31 - lane);
                const int c = sh[b];
                int pref = c;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int u = __shfl_up_sync(0xffffffffu, pref, off);
                    if (lane >= off) pref += u;
                }
                const uint32_t hit = __ballot_sync(0xffffffffu, cum + pref >= need);
                if (hit) {
                    const int win = __ffs(hit) - 1;
                    const int before = __shfl_sync(0xffffffffu, pref - c, win);
                    chosen = blk * 32 + (31 - win);
                    need -= (cum + before);
                    break;
                }
                cum += __shfl_sync(0xffffffffu, pref, 31);
            }
            if (lane == 0) { sh[0] = chosen; sh[1] = need; }
        }
        __syncthreads();
        const int chosen = sh[0]; need = sh[1];
        prefix |= (uint32_t)chosen << shift;
        mask |= 0xFFu << shift;
        __syncthreads();
    }
    return prefix;
}
__host__ __device__ constexpr int candidate_stride(int n) {
    return (n + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
}
// Queries and outputs are compact. Only the position and (after L20)
// the read-only gathered mask still advance in global row coordinates.
struct IndexRows {
    int step = 1, mask_pitch = 0;
    V2RowPos rp{};
    __host__ __device__ int pitch(int max_seq) const {
        return mask_pitch ? mask_pitch : candidate_stride(max_seq);
    }
    __device__ __forceinline__ int pos(int start_arg, int r) const {
        if (rp.active) return rp.pos(r);
        return start_arg + r * step;
    }
    __device__ __forceinline__ int group_pos(int start_arg, int r) const {
        if (rp.active) return rp.group_pos(r);
        return start_arg + (r & ~3) * step;
    }
    __device__ __forceinline__ size_t mask_offset(int r, int max_seq) const {
        if (rp.active) return size_t(rp.mask_row(r)) * size_t(mask_pitch);
        return size_t(r) * size_t(pitch(max_seq));
    }
};
static constexpr int sp_mask_bytes(int end) { return ((end + 127) / 128) * 16; }
static size_t index_score_words(int tp, int rows, int seq) {
    // Retain the decode/TP3 allocation floor. At 64K SP4 fits 1024 rows
    // (2048 with ratio two), without allocating a full M x context matrix.
    // Wave 73: optional DSV41_W73_IDX_SCORE_MB override (0 = default 256 MiB).
    static const size_t ov_words = [] {
        const char* v = std::getenv("DSV41_W73_IDX_SCORE_MB");
        if (!v || !v[0]) return size_t(0);
        const long mb = std::atol(v);
        return (mb > 0 && mb <= 2048) ? (size_t(mb) * 1024u * 256u) : size_t(0);
    }();
    size_t base = size_t(256) * seq;
    size_t def = tp == 4 ? std::max(base, size_t(std::min(1024,(rows+3)/4))*std::min(seq,65536)) : base;
    return tp == 4 && ov_words > def ? ov_words : def;
}
struct ScoreKey {
    const float *sc; const uint8_t *cm; bool use_mask; int first = 0;
    __device__ uint32_t operator()(int g) const {
        g += first;
        if (use_mask && !cm[g/CANDIDATE_BLOCK_SIZE]) return 0u;
        return f2ord(sc[g]);
    }
};
struct BlockKey {
    const float *sc; int vis, nb;
    __device__ uint32_t operator()(int b) const {
        if (b == nb - 1) return 0xffffffffu;
        float mx = -3.402823466e+38f;
        int e = min(vis, (b + 1) * CANDIDATE_BLOCK_SIZE);
        for (int g = b * CANDIDATE_BLOCK_SIZE; g < e; ++g) mx = fmaxf(mx, sc[g]);
        return f2ord(mx);
    }
};
// L20 writes one eligibility byte per eight-key block. Only later index sources can
// omit a dot. The selector checks this same mask before reading its score.
static constexpr int CANDIDATE_LIMIT = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE;
template<bool PRUNE>
__global__ void k_index_scores(const __nv_bfloat16 *iq, const float *iw, const __nv_bfloat16 *index_k,
                               const __nv_bfloat16 *prov_index_k,
                               float *scores, int tile_rows, int r0, int max_seq, int start_pos,
                               int ratio, const DeviceStepState *step, const uint8_t *cmask,
                               IndexRows rows = {}) {
    int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    int r = r0 + lr;
    int sp = step ? step->start_pos : start_pos;
    int pos = step ? step->positions[r] : rows.pos(start_pos, r);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK || (int)blockIdx.y * 4 >= vis) return;
    int committed_g = step ? (sp / ratio) : vis;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float s_iq[INDEX_HEADS][INDEX_HEAD_DIM];
    __shared__ float s_iw[INDEX_HEADS];
    __shared__ int   s_g2row[MAX_VERIFY_ROWS];
    for (int idx = tid; idx < INDEX_HEADS * INDEX_HEAD_DIM; idx += blockDim.x) {
        int h = idx >> 7;
        int d = idx & 127;
        s_iq[h][d] = __bfloat162float(iq[((size_t)r * INDEX_HEADS + h) * INDEX_HEAD_DIM + d]);
    }
    if (tid < INDEX_HEADS) s_iw[tid] = iw[(size_t)r * INDEX_HEADS + tid];
    if (step && tid < MAX_VERIFY_ROWS) s_g2row[tid] = -1;
    __syncthreads();
    if (step && tid < MAX_VERIFY_ROWS) {
        int M_step = step->rows;
        if (tid < M_step && step_visible(step, r, tid)) {
            int pc = step->positions[tid];
            if (ratio == 1 || (pc & 1) == 1) {
                int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = tid;
            }
        }
    }
    __syncthreads();

    for (int g = (int)blockIdx.y * 4 + warp; g < vis; g += (int)gridDim.y * 4) {
        // The captured graph's actual row positions can straddle the limit.
        // Use the absolute row for the mask and the tile-local row for scores.
        if constexpr (PRUNE) {
            if (vis > CANDIDATE_LIMIT && !cmask[rows.mask_offset(r,max_seq) + g/CANDIDATE_BLOCK_SIZE]) continue;
        }
        const __nv_bfloat16 *kr = nullptr;
        if (!step || g < committed_g) {
            kr = index_k + (size_t)g * INDEX_HEAD_DIM;
        } else {
            int dg = g - committed_g;
            int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
            if (prow < 0 || !prov_index_k) {
                if (lane == 0) scores[(size_t)lr * max_seq + g] = -1e30f;
                continue;
            }
            kr = prov_index_k + (size_t)prow * INDEX_HEAD_DIM;
        }
        float kf0 = __bfloat162float(kr[lane + 0]);
        float kf1 = __bfloat162float(kr[lane + 32]);
        float kf2 = __bfloat162float(kr[lane + 64]);
        float kf3 = __bfloat162float(kr[lane + 96]);
        float score = 0.f;
        #pragma unroll 4
        for (int h = 0; h < INDEX_HEADS; ++h) {
            float dot = s_iq[h][lane + 0]  * kf0 +
                        s_iq[h][lane + 32] * kf1 +
                        s_iq[h][lane + 64] * kf2 +
                        s_iq[h][lane + 96] * kf3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (lane == 0) score += s_iw[h] * fmaxf(dot, 0.f);
        }
        if (lane == 0) scores[(size_t)lr * max_seq + g] = score;
    }
}

// Fast 4-query-row batched BF16 Tensor-Core MMA prefill indexer scorer:
// 2 warps per query row (qhalf=0: heads 0..15, qhalf=1: heads 16..31) hold iq[16, 128] permanently in registers,
// while all 256 threads cooperatively stream shared [32, 128] index_k tiles (9.2 KB smem -> 4x fewer index_k reads, 3-4 CTAs/SM!).
// CSA2 screen on the engine's dequantized FP4 grid. Taking the absolute
// maximum of BF16 keys directly avoids another quantization or cache copy.
static constexpr int NSA_SEED = 2048, NSA_PAGE = 64;
static_assert(INDEX_HEAD_DIM == 128 && INDEX_HEADS == 32 && INDEX_TOPK == 512);
struct PageEnvelope {
    uint16_t max_abs[INDEX_HEAD_DIM];
    uint32_t finalized;
};
__global__ void k_page_envelopes(const __nv_bfloat16 *ik, PageEnvelope *pages, int committed) {
    const int d = threadIdx.x, first = blockIdx.x * NSA_PAGE;
    int mx = 0;
    const bool closed = first + NSA_PAGE <= committed;
    if (closed) {
        #pragma unroll 4
        for (int i=0; i<NSA_PAGE; ++i)
            mx = max(mx, __bfloat16_as_ushort(ik[size_t(first+i)*INDEX_HEAD_DIM+d]) & 32767);
    }
    pages[blockIdx.x].max_abs[d] = uint16_t(mx);
    if (!d) pages[blockIdx.x].finalized = closed;
}

// All four rows in a score CTA use the same page boundary. Phase one
// scores the union of their most recent 2048 keys, including any open tail.
__device__ __forceinline__ int seed_start(int r, int start_pos, int ratio, int max_seq, const IndexRows& rows) {
    const int first_vis = min(max_seq,(rows.group_pos(start_pos, r) + 1)/ratio);
    return max(0,first_vis-NSA_SEED) / NSA_PAGE * NSA_PAGE;
}
__global__ void k_screen_pages(const __nv_bfloat16 *iq, const float *iw, float *scores,
        const uint8_t *candidate_rows, int r0, int max_seq, int start_pos, int ratio, bool use_mask,
        const PageEnvelope *pages, uint8_t *reject, int stride, IndexRows rows) {
    const int lr = blockIdx.x, r = r0 + lr, tid = threadIdx.x;
    const int vis = min(max_seq, (rows.pos(start_pos, r)+1)/ratio);
    const int limit = seed_start(r,start_pos,ratio,max_seq,rows) / NSA_PAGE;
    if (!limit) return;
    float *sc = scores + size_t(lr)*max_seq;
    ScoreKey key{sc, candidate_rows + rows.mask_offset(r,max_seq),
                 use_mask && vis > CANDIDATE_LIMIT, vis - NSA_SEED};
    __shared__ int hist[4 * 256];
    const uint32_t thr = radix_topk_thr(NSA_SEED, INDEX_TOPK, tid, 128, key, hist);
    __shared__ float qeff[INDEX_HEAD_DIM];
    float acc = 0.f;
    #pragma unroll 4
    for (int h=0; h<INDEX_HEADS; ++h) {
        float q = __bfloat162float(iq[(size_t(r)*INDEX_HEADS+h)*INDEX_HEAD_DIM+tid]);
        float w = iw[size_t(r)*INDEX_HEADS+h];
        acc = __fmaf_ru(fmaxf(w,0.f),fabsf(q),acc);
    }
    qeff[tid] = acc;
    __syncthreads();
    // Higham gamma_512 covers the dot, weighted ReLU and contraction.
    // Round every term upward and advance a final ULP. Ineligible seeds
    // have ordinal zero. A nonpositive threshold cannot reject anything.
    constexpr double u = 0x1p-24, gamma = 512*u/(1-512*u);
    const int lane = tid & 31;
    for (int p=tid/32; p<limit; p+=4) {
        bool skip = false;
        if (pages[p].finalized && (p+1)*NSA_PAGE <= vis && thr > f2ord(0.f)) {
            float bound = 0.f;
            #pragma unroll
            for (int d=lane; d<INDEX_HEAD_DIM; d+=32) {
                float k = __bfloat162float(__ushort_as_bfloat16(pages[p].max_abs[d]));
                bound = __fmaf_ru(qeff[d],k,bound);
            }
            #pragma unroll
            for (int off=16; off; off>>=1)
                bound = __fadd_ru(bound,__shfl_xor_sync(~0u,bound,off));
            bound = __fmul_ru(bound, float(1.0 + gamma));
            bound = __uint_as_float(__float_as_uint(bound)+1u);
            skip = isfinite(bound) && f2ord(bound) < thr;
        }
        if (!lane) reject[size_t(lr)*stride+p] = skip;
        if (skip) {
            sc[p*NSA_PAGE+lane] = -3.402823466e+38f;
            sc[p*NSA_PAGE+lane+32] = -3.402823466e+38f;
        }
    }
}

template<bool PRUNE, int PHASE = 0>
__global__ __launch_bounds__(256)
void k_index_scores_tc4_prefill(const __nv_bfloat16 * __restrict__ iq,
                                const float * __restrict__ iw,
                                const __nv_bfloat16 * __restrict__ index_k,
                                float * __restrict__ scores,
                                int tile_rows, int r0, int max_seq,
                                int start_pos, int ratio,
                                const uint8_t * __restrict__ cmask,
                                const uint8_t * __restrict__ reject = nullptr, int stride = 0,
                                IndexRows rows = {}) {
    const int lr0 = blockIdx.x * 4;
    if (lr0 >= tile_rows) return;
    const int lr_last = (lr0 + 3 < tile_rows) ? (lr0 + 3) : (tile_rows - 1);
    int max_vis = (rows.pos(start_pos, r0 + lr_last) + 1) / ratio;
    if (max_vis > max_seq) max_vis = max_seq;
    const int boundary = PHASE ? seed_start(r0+lr0,start_pos,ratio,max_seq,rows) : 0;
    const int begin = PHASE == 1 ? boundary : 0;
    if constexpr (PHASE == 2) max_vis = boundary;
    if (max_vis == 0 || (PHASE != 2 && max_vis <= INDEX_TOPK) ||
        begin + (int)blockIdx.y * 32 >= max_vis) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int qm    = warp >> 1;  // 0..3 (which of the 4 query rows in this CTA)
    const int qhalf = warp & 1;   // 0: heads 0..15, 1: heads 16..31
    const int group = lane >> 2;  // 0..7
    const int t4    = lane & 3;   // 0..3

    const int lr = lr0 + qm;
    const bool row_valid = (lr < tile_rows);
    const int r = r0 + lr;
    int my_vis = row_valid ? ((rows.pos(start_pos, r) + 1) / ratio) : 0;
    if (my_vis > max_seq) my_vis = max_seq;
    const bool row_active = row_valid && (my_vis > INDEX_TOPK);

    uint32_t a_reg[8][4];
    float w0 = 0.f, w1 = 0.f;
    const int h0 = qhalf * 16 + group;
    const int h1 = h0 + 8;
    if (row_active) {
        const __nv_bfloat16 *iq_r = iq + (size_t)r * INDEX_HEADS * INDEX_HEAD_DIM;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int koff = ki * 16 + t4 * 2;
            a_reg[ki][0] = __ldg(reinterpret_cast<const uint32_t *>(iq_r + h0 * INDEX_HEAD_DIM + koff));
            a_reg[ki][1] = __ldg(reinterpret_cast<const uint32_t *>(iq_r + h1 * INDEX_HEAD_DIM + koff));
            a_reg[ki][2] = __ldg(reinterpret_cast<const uint32_t *>(iq_r + h0 * INDEX_HEAD_DIM + koff + 8));
            a_reg[ki][3] = __ldg(reinterpret_cast<const uint32_t *>(iq_r + h1 * INDEX_HEAD_DIM + koff + 8));
        }
        w0 = iw[(size_t)r * INDEX_HEADS + h0];
        w1 = iw[(size_t)r * INDEX_HEADS + h1];
    }

    constexpr int S_STRIDE = 136; // 128 + 8 pad avoids shared bank conflicts
    __shared__ __align__(16) __nv_bfloat16 s_ik[32 * S_STRIDE];
    __shared__ float s_partial[4][32];

    const int step_g = (int)gridDim.y * 32;
    for (int g0 = begin + (int)blockIdx.y * 32; g0 < max_vis; g0 += step_g) {
        // Each MMA covers exactly one aligned candidate block. Both warps
        // of a query agree on the mask, independently of the other queries.
        // Shared key loads and all CTA barriers still run for the whole CTA.
        unsigned keep = ~0u;
        if constexpr (PRUNE) {
            static_assert(CANDIDATE_BLOCK_SIZE == 8);
            if (my_vis > CANDIDATE_LIMIT) {
                const int g = g0 + lane;
                keep = __ballot_sync(~0u, g < my_vis && cmask[rows.mask_offset(r,max_seq) + g/CANDIDATE_BLOCK_SIZE]);
            }
        }
        if constexpr (PHASE == 2) {
            // k_screen_pages writes flags only for full, visible pages.
            if (g0 / NSA_PAGE < my_vis / NSA_PAGE &&
                reject[size_t(lr)*stride + g0 / NSA_PAGE]) keep = 0;
            if (!__syncthreads_or(keep && g0 < my_vis)) continue;
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u * 256 + tid; // 0..511
            const int gr  = idx >> 4;      // 0..31
            const int c   = idx & 15;      // 0..15
            const uint4 v = (g0 + gr < max_vis)
                ? __ldg(reinterpret_cast<const uint4 *>(index_k + (size_t)(g0 + gr) * INDEX_HEAD_DIM + c * 8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(s_ik + gr * S_STRIDE + c * 8) = v;
        }
        __syncthreads();

        float sc0[4], sc1[4];
        if (row_active && g0 < my_vis) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (!(keep & (1u << (nt * 8)))) continue;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                const int kb_row = nt * 8 + group;
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int koff = ki * 16 + t4 * 2;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_ik + kb_row * S_STRIDE + koff);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_ik + kb_row * S_STRIDE + koff + 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a_reg[ki][0]), "r"(a_reg[ki][1]), "r"(a_reg[ki][2]), "r"(a_reg[ki][3]),
                          "r"(b0), "r"(b1));
#endif
                }
                float c0 = w0 * fmaxf(d0, 0.f) + w1 * fmaxf(d2, 0.f);
                float c1 = w0 * fmaxf(d1, 0.f) + w1 * fmaxf(d3, 0.f);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    c0 += __shfl_xor_sync(0xffffffffu, c0, off);
                    c1 += __shfl_xor_sync(0xffffffffu, c1, off);
                }
                sc0[nt] = c0;
                sc1[nt] = c1;
                if (qhalf == 1 && group == 0) {
                    s_partial[qm][nt * 8 + t4 * 2]     = c0;
                    s_partial[qm][nt * 8 + t4 * 2 + 1] = c1;
                }
            }
        }
        __syncthreads();

        if (qhalf == 0 && row_active && g0 < my_vis && group == 0) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (!(keep & (1u << (nt * 8)))) continue;
                const int c = nt * 8 + t4 * 2;
                if (g0 + c < my_vis)
                    scores[(size_t)lr * max_seq + g0 + c] = sc0[nt] + s_partial[qm][c];
                if (g0 + c + 1 < my_vis)
                    scores[(size_t)lr * max_seq + g0 + c + 1] = sc1[nt] + s_partial[qm][c + 1];
            }
        }
        __syncthreads();
    }
}
template<bool PRUNE>
static inline void launch_page_scores(dim3 grid, const __nv_bfloat16 *iq,
        const float *iw, const __nv_bfloat16 *ik, float *scores,
        int tile, int r0, int max_seq, int start_pos, int ratio, const uint8_t *cm,
        const PageEnvelope *pages, uint8_t *reject, int stride, cudaStream_t s, IndexRows rows = {}) {
    k_index_scores_tc4_prefill<PRUNE,1><<<grid,256,0,s>>>(
        iq, iw, ik, scores, tile, r0, max_seq, start_pos, ratio, cm, nullptr, 0, rows);
    k_screen_pages<<<tile,128,0,s>>>(iq, iw, scores, cm, r0, max_seq,
        start_pos, ratio, PRUNE, pages, reject, stride, rows);
    k_index_scores_tc4_prefill<PRUNE,2><<<grid,256,0,s>>>(
        iq, iw, ik, scores, tile, r0, max_seq, start_pos, ratio, cm, reject, stride, rows);
}

// These two selectors use the same 128-thread CTA as radix_topk_thr.
// Rank a flag by index, including across warps. Every lane participates,
// including inactive lanes of the final tile. Reuse the radix scratch.
__device__ __forceinline__ int ordered_slot(bool flag, int* warp_counts, int& count) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned mask = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) warp_counts[warp] = __popc(mask);
    __syncthreads();
    int slot = count + __popc(mask & ((1u << lane) - 1u));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int n = warp_counts[i];
        if (i < warp) slot += n;
        count += n;
    }
    __syncthreads();
    return slot;
}

__global__ void k_candidate_mask(const float *scores, uint8_t *cmask, int tile_rows, int r0, int max_seq,
                                 int start_pos, int ratio, const DeviceStepState *step, IndexRows rows = {}) {
    int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    int r = r0 + lr;
    int pos = step ? step->positions[r] : rows.pos(start_pos, r);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    if (vis <= 0 || nb <= CANDIDATE_TOPK_BLOCKS) return;
    const float *sc = scores + (size_t)lr * max_seq;
    uint8_t *cm = cmask + (size_t)r * rows.pitch(max_seq);
    int tid = threadIdx.x;
    __shared__ int sh[4 * 256];
    BlockKey bk{sc, vis, nb};
    uint32_t thr = radix_topk_thr(nb, CANDIDATE_TOPK_BLOCKS, tid, blockDim.x, bk, sh);
    __shared__ int cnt;
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int b = tid; b < nb; b += blockDim.x) if (bk(b) > thr) atomicAdd(&cnt, 1);
    __syncthreads();
    const int ng = cnt;
    int ties = 0;
    for (int base = 0; base < nb; base += blockDim.x) {
        const int b = base + tid;
        const uint32_t key = b < nb ? bk(b) : 0u;
        const int slot = ordered_slot(b < nb && key == thr, sh, ties);
        if (b >= nb) continue;
        const bool sel = key > thr || (key == thr && ng + slot < CANDIDATE_TOPK_BLOCKS);
        cm[b] = sel ? 1 : 0;
    }
}
__global__ void k_topk_row(const float *scores, const uint8_t *cmask, int32_t *topk,
                           int tile_rows, int r0, int max_seq, int start_pos, int ratio,
                           const DeviceStepState *step, int use_mask, IndexRows rows = {}) {
    int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    int tid = threadIdx.x;
    int r = r0 + lr;
    int pos = step ? step->positions[r] : rows.pos(start_pos, r);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t *out = topk + (size_t)r * INDEX_TOPK;
    if (vis <= INDEX_TOPK) {
        for (int i = tid; i < INDEX_TOPK; i += blockDim.x) {
            out[i] = (i < vis) ? i : -1;
        }
        return;
    }
    const bool eff_mask = (use_mask != 0) && (vis > CANDIDATE_LIMIT);
    const float *sc = scores + (size_t)lr * max_seq;
    const uint8_t *cm = cmask + rows.mask_offset(r,max_seq);
    __shared__ int hist[4 * 256];
    ScoreKey key{sc, cm, eff_mask};
    if (tid == 0) hist[255] = 0;
    __syncthreads();
    int local = 0;
    for (int g = tid; g < vis; g += blockDim.x) if (key(g) != 0u) ++local;
    if (local) atomicAdd(&hist[255], local);
    __syncthreads();
    int valid = hist[255];
    __syncthreads(); // Read the count in every warp before reusing the scratch.
    int k = valid < INDEX_TOPK ? valid : INDEX_TOPK;
    if (k <= 0) {
        for (int i = tid; i < INDEX_TOPK; i += blockDim.x) out[i] = -1;
        return;
    }
    uint32_t thr = radix_topk_thr(vis, k, tid, blockDim.x, key, hist);
    // Preserve the existing two groups, with increasing key indices inside
    // each group. Ties at the cutoff keep the lowest indices first.
    int filled = 0;
    for (int pass = 0; pass < 2 && filled < k; ++pass) {
        for (int base = 0; base < vis && filled < k; base += blockDim.x) {
            const int g = base + tid;
            const uint32_t score = g < vis ? key(g) : 0u;
            const bool selected = g < vis && (pass == 0 ? score > thr : score == thr);
            const int slot = ordered_slot(selected, hist, filled);
            if (selected && slot < k) out[slot] = g;
        }
    }
    filled = min(filled, k);
    for (int i = filled + tid; i < INDEX_TOPK; i += blockDim.x) out[i] = -1;
}
__device__ __forceinline__ float block_sum128(float v, float *sm) {
    int tid = threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sm[tid] += sm[tid + off];
        __syncthreads();
    }
    float r = sm[0];
    __syncthreads();
    return r;
}
__device__ __forceinline__ void attn_accum(const __nv_bfloat16 *k, const float *q, float scale,
                                           float &m, float &l, float acc[4], float *sm) {
    int tid = threadIdx.x;
    float p = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) p += q[j] * __bfloat162float(k[tid * 4 + j]);
    float s = block_sum128(p, sm) * scale;
    if (s > m) {
        float a = expf(m - s);
        l = l * a + 1.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[j] *= a; acc[j] += __bfloat162float(k[tid * 4 + j]); }
        m = s;
    } else {
        float b = expf(s - m);
        l += b;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] += b * __bfloat162float(k[tid * 4 + j]);
    }
}
__device__ __forceinline__ int kv_swizzle(int d) {
    return d ^ ((d >> 5) & 15);
}
__global__ void k_sparse_attn(const __nv_bfloat16 *q, const __nv_bfloat16 *ring, const __nv_bfloat16 *cat,
                              const __nv_bfloat16 *prov_win_kv,
                              const __nv_bfloat16 *comp_kv, const __nv_bfloat16 *prov_comp_kv,
                              const int32_t *topk, const float *sink,
                              __nv_bfloat16 *out, int M, int heads, int start_pos, int ratio,
                              const DeviceStepState *step) {
    constexpr int TILE_KV = 8;
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = blockIdx.y * 8 + warp;
    const bool active = head < heads;
    const int use_comp = (ratio > 0) ? 1 : 0;

    __shared__ float s_kv[TILE_KV][HEAD_DIM];
    __shared__ const __nv_bfloat16 *s_ptrs[TILE_KV];
    __shared__ int s_cnt;
    __shared__ int s_g2row[MAX_VERIFY_ROWS];

    const int sp = step ? step->start_pos : start_pos;
    const int pos = step ? step->positions[row] : start_pos + row;
    const int committed_g = (step && ratio > 0) ? (sp / ratio) : 0x7fffffff;
    const float scale = rsqrtf(512.0f);
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;

    if (step && use_comp) {
        if (tid < MAX_VERIFY_ROWS) s_g2row[tid] = -1;
        __syncthreads();
        if (tid < MAX_VERIFY_ROWS && tid < M && step_visible(step, row, tid)) {
            int pc = step->positions[tid];
            if (ratio == 1 || (pc & 1) == 1) {
                int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = tid;
            }
        }
        __syncthreads();
    }

    float qv[16], acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { qv[j] = 0.f; acc[j] = 0.f; }
    if (active) {
        const __nv_bfloat16 *qptr = q + ((size_t)row * heads + head) * HEAD_DIM + lane * 16;
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162 *>(qptr + j);
            float2 f = __bfloat1622float2(b);
            qv[j] = f.x; qv[j + 1] = f.y;
        }
    }
    float m = -1e30f, l = 0.f;

    int cur_p = lo;
    int cur_prov = 0;
    int tki = 0;
    bool comp_done = !use_comp;
    const int32_t *tk = use_comp ? topk + (size_t)row * INDEX_TOPK : nullptr;
    const int comm_end = step ? sp : (pos + 1);

    for (;;) {
        if (tid == 0) {
            int n = 0;
            while (n < TILE_KV && cur_p < comm_end) {
                int p = cur_p++;
                const __nv_bfloat16 *kp = nullptr;
                if (step) {
                    kp = ring + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM;
                } else if (p < sp) {
                    kp = cat + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM;
                } else {
                    kp = cat + (size_t)(WINDOW_SIZE + (p - sp)) * HEAD_DIM;
                }
                s_ptrs[n++] = kp;
            }
            if (step) {
                while (n < TILE_KV && cur_prov < M) {
                    int c = cur_prov++;
                    if (!step_visible(step, row, c)) continue;
                    int pc = step->positions[c];
                    if (pc < lo || pc > pos) continue;
                    s_ptrs[n++] = prov_win_kv + (size_t)c * HEAD_DIM;
                }
            }
            while (!comp_done && n < TILE_KV) {
                if (tki >= INDEX_TOPK) { comp_done = true; break; }
                int g = tk[tki++];
                if (g < 0) { comp_done = true; break; }
                if (!step || g < committed_g) {
                    s_ptrs[n++] = comp_kv + (size_t)g * HEAD_DIM;
                } else {
                    int dg = g - committed_g;
                    int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
                    if (prow >= 0 && prov_comp_kv) s_ptrs[n++] = prov_comp_kv + (size_t)prow * HEAD_DIM;
                }
            }
            s_cnt = n;
        }
        __syncthreads();
        const int n = s_cnt;
        if (n == 0) break;

        const int nwords = n * (HEAD_DIM / 2);
        for (int w = tid; w < nwords; w += blockDim.x) {
            int t = w >> 8;
            int c = w & 255;
            __nv_bfloat162 b = reinterpret_cast<const __nv_bfloat162 *>(s_ptrs[t])[c];
            float2 f = __bfloat1622float2(b);
            int d0 = c * 2;
            s_kv[t][kv_swizzle(d0)] = f.x;
            s_kv[t][kv_swizzle(d0 + 1)] = f.y;
        }
        __syncthreads();

        if (active) {
            const int base = lane * 16;
            const int sw = (lane >> 1) & 15;
            for (int t = 0; t < n; ++t) {
                float p[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int jj = g * 4 + j;
                        p[g] += qv[jj] * s_kv[t][base + (jj ^ sw)];
                    }
                }
                #pragma unroll
                for (int b = 4; b >= 0; --b) {
                    int off = 1 << b;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        float other = __shfl_xor_sync(0xffffffffu, p[g], off);
                        if ((lane & off) == 0) p[g] += other;
                    }
                }
                p[0] += p[2];
                p[1] += p[3];
                p[0] += p[1];
                float s = __shfl_sync(0xffffffffu, p[0], 0) * scale;
                if (s > m) {
                    float a = expf(m - s);
                    l = l * a + 1.f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        acc[j] = acc[j] * a + s_kv[t][base + (j ^ sw)];
                    m = s;
                } else {
                    float b = expf(s - m);
                    l += b;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        acc[j] += b * s_kv[t][base + (j ^ sw)];
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;
    l += expf(sink[head] - m);
    __nv_bfloat16 *optr = out + ((size_t)row * heads + head) * HEAD_DIM + lane * 16;
    float inv = 1.f / l;
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[j] * inv, acc[j + 1] * inv);
        *reinterpret_cast<__nv_bfloat162 *>(optr + j) = v;
    }
}

// Wave 45: batched ratio-0 decode sparse attention across packed slots.
// One launch replaces B sequential per-slot k_sparse_attn launches (each only
// 6 blocks at M/slot=3); per-block arithmetic is identical to k_sparse_attn.
struct MsRatio0Slot {
    const __nv_bfloat16* ring;
    const DeviceStepState* step;
    const __nv_bfloat16* prov_win;
    int row_offset;
    int rows;
};
struct MsRatio0Table {
    int nslots;
    int total_rows;
    MsRatio0Slot s[8];
};
__global__ void k_sparse_attn_ratio0_ms(const __nv_bfloat16* __restrict__ q,
                                        __nv_bfloat16* __restrict__ out,
                                        const float* __restrict__ sink,
                                        MsRatio0Table tab, int heads) {
    constexpr int TILE_KV = 8;
    const int grow = blockIdx.x;
    if (grow >= tab.total_rows) return;
    int slot = 0, local = grow;
    for (int i = 0; i < tab.nslots; ++i) {
        const MsRatio0Slot& cs = tab.s[i];
        if (grow >= cs.row_offset && grow < cs.row_offset + cs.rows) {
            slot = i;
            local = grow - cs.row_offset;
            break;
        }
    }
    const MsRatio0Slot& sl = tab.s[slot];
    const __nv_bfloat16* ring = sl.ring;
    const __nv_bfloat16* prov_win_kv = sl.prov_win;
    const DeviceStepState* step = sl.step;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int head = blockIdx.y * 8 + warp;
    const bool active = head < heads;
    __shared__ float s_kv[TILE_KV][HEAD_DIM];
    __shared__ const __nv_bfloat16* s_ptrs[TILE_KV];
    __shared__ int s_cnt;
    const int sp = step->start_pos;
    const int pos = step->positions[local];
    const float scale = rsqrtf(512.0f);
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;
    float qv[16], acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { qv[j] = 0.f; acc[j] = 0.f; }
    if (active) {
        const __nv_bfloat16* qptr = q + ((size_t)grow * heads + head) * HEAD_DIM + lane * 16;
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qptr + j);
            float2 f = __bfloat1622float2(b);
            qv[j] = f.x; qv[j + 1] = f.y;
        }
    }
    float m = -1e30f, l = 0.f;
    int cur_p = lo, cur_prov = 0;
    const int comm_end = sp;
    const int Mloc = sl.rows;
    for (;;) {
        if (tid == 0) {
            int n = 0;
            while (n < TILE_KV && cur_p < comm_end) {
                int p = cur_p++;
                s_ptrs[n++] = ring + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM;
            }
            while (n < TILE_KV && cur_prov < Mloc) {
                int c = cur_prov++;
                if (!step_visible(step, local, c)) continue;
                int pc = step->positions[c];
                if (pc < lo || pc > pos) continue;
                s_ptrs[n++] = prov_win_kv + (size_t)c * HEAD_DIM;
            }
            s_cnt = n;
        }
        __syncthreads();
        const int n = s_cnt;
        if (n == 0) break;
        const int nwords = n * (HEAD_DIM / 2);
        for (int w = tid; w < nwords; w += blockDim.x) {
            int t = w >> 8;
            int c = w & 255;
            __nv_bfloat162 b = reinterpret_cast<const __nv_bfloat162*>(s_ptrs[t])[c];
            float2 f = __bfloat1622float2(b);
            int d0 = c * 2;
            s_kv[t][kv_swizzle(d0)] = f.x;
            s_kv[t][kv_swizzle(d0 + 1)] = f.y;
        }
        __syncthreads();
        if (active) {
            const int base = lane * 16;
            const int sw = (lane >> 1) & 15;
            for (int t = 0; t < n; ++t) {
                float p[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int jj = g * 4 + j;
                        p[g] += qv[jj] * s_kv[t][base + (jj ^ sw)];
                    }
                }
                #pragma unroll
                for (int b = 4; b >= 0; --b) {
                    int off = 1 << b;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        float other = __shfl_xor_sync(0xffffffffu, p[g], off);
                        if ((lane & off) == 0) p[g] += other;
                    }
                }
                p[0] += p[2];
                p[1] += p[3];
                p[0] += p[1];
                float sv = __shfl_sync(0xffffffffu, p[0], 0) * scale;
                if (sv > m) {
                    float a = expf(m - sv);
                    l = l * a + 1.f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        acc[j] = acc[j] * a + s_kv[t][base + (j ^ sw)];
                    m = sv;
                } else {
                    float b = expf(sv - m);
                    l += b;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        acc[j] += b * s_kv[t][base + (j ^ sw)];
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    l += expf(sink[head] - m);
    __nv_bfloat16* optr = out + ((size_t)grow * heads + head) * HEAD_DIM + lane * 16;
    float inv = 1.f / l;
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[j] * inv, acc[j + 1] * inv);
        *reinterpret_cast<__nv_bfloat162*>(optr + j) = v;
    }
}

// Wave 46: dynamic-row ratio-0 decode attention. Identical arithmetic to
// k_sparse_attn_ratio0_ms; blockMap resolves (bank, local row) per packed row.
__global__ void k_sparse_attn_ratio0_dyn(const __nv_bfloat16* __restrict__ q,
                                         __nv_bfloat16* __restrict__ out,
                                         const float* __restrict__ sink,
                                         BankDynPtrs ptrs,
                                         const __nv_bfloat16* __restrict__ prov_win_base,
                                         const DeviceStepState* __restrict__ steps,
                                         const int32_t* __restrict__ row_slot,
                                         const int32_t* __restrict__ row_local,
                                         int total_rows, int heads) {
    constexpr int TILE_KV = 8;
    const int grow = blockIdx.x;
    if (grow >= total_rows) return;
    const int slot = row_slot[grow];
    const int local = row_local[grow];
    const int slot_off = grow - local;
    const __nv_bfloat16* ring = ptrs.ring[slot];
    const __nv_bfloat16* prov_win_kv = prov_win_base + (size_t)slot_off * HEAD_DIM;
    const DeviceStepState* step = steps + slot;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int head = blockIdx.y * 8 + warp;
    const bool active = head < heads;
    __shared__ float s_kv[TILE_KV][HEAD_DIM];
    __shared__ const __nv_bfloat16* s_ptrs[TILE_KV];
    __shared__ int s_cnt;
    const int sp = step->start_pos;
    const int pos = step->positions[local];
    const float scale = rsqrtf(512.0f);
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;
    float qv[16], acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { qv[j] = 0.f; acc[j] = 0.f; }
    if (active) {
        const __nv_bfloat16* qptr = q + ((size_t)grow * heads + head) * HEAD_DIM + lane * 16;
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qptr + j);
            float2 f = __bfloat1622float2(b);
            qv[j] = f.x; qv[j + 1] = f.y;
        }
    }
    float m = -1e30f, l = 0.f;
    int cur_p = lo, cur_prov = 0;
    const int comm_end = sp;
    const int Mloc = step->rows;
    for (;;) {
        if (tid == 0) {
            int n = 0;
            while (n < TILE_KV && cur_p < comm_end) {
                int p = cur_p++;
                s_ptrs[n++] = ring + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM;
            }
            while (n < TILE_KV && cur_prov < Mloc) {
                int c = cur_prov++;
                if (!step_visible(step, local, c)) continue;
                int pc = step->positions[c];
                if (pc < lo || pc > pos) continue;
                s_ptrs[n++] = prov_win_kv + (size_t)c * HEAD_DIM;
            }
            s_cnt = n;
        }
        __syncthreads();
        const int n = s_cnt;
        if (n == 0) break;
        const int nwords = n * (HEAD_DIM / 2);
        for (int w = tid; w < nwords; w += blockDim.x) {
            int t = w >> 8;
            int c = w & 255;
            __nv_bfloat162 b = reinterpret_cast<const __nv_bfloat162*>(s_ptrs[t])[c];
            float2 f = __bfloat1622float2(b);
            int d0 = c * 2;
            s_kv[t][kv_swizzle(d0)] = f.x;
            s_kv[t][kv_swizzle(d0 + 1)] = f.y;
        }
        __syncthreads();
        if (active) {
            const int base = lane * 16;
            const int sw = (lane >> 1) & 15;
            for (int t = 0; t < n; ++t) {
                float p[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int jj = g * 4 + j;
                        p[g] += qv[jj] * s_kv[t][base + (jj ^ sw)];
                    }
                }
                #pragma unroll
                for (int b = 4; b >= 0; --b) {
                    int off = 1 << b;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        float other = __shfl_xor_sync(0xffffffffu, p[g], off);
                        if ((lane & off) == 0) p[g] += other;
                    }
                }
                p[0] += p[2];
                p[1] += p[3];
                p[0] += p[1];
                float sv = __shfl_sync(0xffffffffu, p[0], 0) * scale;
                if (sv > m) {
                    float a = expf(m - sv);
                    l = l * a + 1.f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        acc[j] = acc[j] * a + s_kv[t][base + (j ^ sw)];
                    m = sv;
                } else {
                    float b = expf(sv - m);
                    l += b;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        acc[j] += b * s_kv[t][base + (j ^ sw)];
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    l += expf(sink[head] - m);
    __nv_bfloat16* optr = out + ((size_t)grow * heads + head) * HEAD_DIM + lane * 16;
    float inv = 1.f / l;
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[j] * inv, acc[j + 1] * inv);
        *reinterpret_cast<__nv_bfloat162*>(optr + j) = v;
    }
}

// Fast BF16 Tensor-Core MMA Prefill Sparse Attention (1 CTA per query row across all <=24 local heads!):
// Computes BOTH S[32, 16] = Q[32, 512] @ K[16, 512]^T AND Acc[32, 512] += P_bf16[32, 16] @ K[16, 512]
// on GB10 Tensor Cores via mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32!
template<int CAP, bool PIPE = false>
__global__ __launch_bounds__(256, CAP == 16 && !PIPE ? 3 : 2)
void k_sparse_attn_tc_prefill(const __nv_bfloat16 * __restrict__ q,
                              const __nv_bfloat16 * __restrict__ cat,
                              const __nv_bfloat16 * __restrict__ comp_kv,
                              const int32_t * __restrict__ topk,
                              const float * __restrict__ sink,
                              __nv_bfloat16 * __restrict__ out,
                              int M, int local_heads, int start_pos, int use_comp) {
    // All TP4 ranks and the final TP3 rank have exactly 16 heads. Keep
    // the dynamic fallback for other shapes, with the same MMA ordering.
    static_assert(CAP == 16 || CAP == 24);
    const int heads = CAP == 16 ? 16 : local_heads;
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int group = lane >> 2; // 0..7
    const int t4 = lane & 3;     // 0..3

    constexpr int TILE_KV = 16;
    constexpr int K_STRIDE = 520; // 512 + 8 pad
    constexpr int STAGES = PIPE ? 2 : 1;
    __shared__ __align__(16) __nv_bfloat16 stages[STAGES][TILE_KV * K_STRIDE];
    __shared__ const __nv_bfloat16 *s_ptrs[WINDOW_SIZE + INDEX_TOPK];
    __shared__ int s_cnt;
    __shared__ float s_part_scores[CAP][8][17]; // padded inner dim 17 -> zero bank conflicts!
    __shared__ __align__(16) __nv_bfloat16 s_q1[8 * K_STRIDE]; // heads 16..23 in smem (-8 regs -> STACK:0 at 2 CTAs/SM!)
    __shared__ __align__(16) __nv_bfloat16 s_p[CAP * 16];
    __shared__ float s_m[CAP];
    __shared__ float s_l[CAP];
    __shared__ float s_alpha[CAP];

    const int pos = start_pos + row;
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;
    const int win_cnt = pos - lo + 1;
    const int max_keys = win_cnt + (use_comp ? INDEX_TOPK : 0);
    const float scale = rsqrtf(512.0f);

    if (tid < CAP) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.f;
        s_alpha[tid] = 1.f;
    }

    // Load heads 16..23 into s_q1[8, 520] (8 * 64 = 512 uint4 = 2 uint4/thread)
    if (heads > 16) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u * 256 + tid;
            const int h_loc = idx >> 6; // 0..7
            const int c = idx & 63;
            const int gh = 16 + h_loc;
            const uint4 v = (gh < heads)
                ? __ldg(reinterpret_cast<const uint4 *>(q + ((size_t)row * heads + gh) * HEAD_DIM + c * 8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(s_q1 + h_loc * K_STRIDE + c * 8) = v;
        }
    }

    // Each warp w (0..7) permanently holds its 64-dim slice [w*64 .. w*64+63] of Q[0..15, 512] in 16 registers!
    const int d_base = warp * 64;
    uint32_t q0_reg[4][4]; // heads 0..15 (16 regs)
    {
        const int h0 = group;
        const int h1 = group + 8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int koff = d_base + ks * 16 + t4 * 2;
            q0_reg[ks][0] = (h0 < heads) ? __ldg(reinterpret_cast<const uint32_t *>(q + ((size_t)row * heads + h0) * HEAD_DIM + koff)) : 0u;
            q0_reg[ks][1] = (h1 < heads) ? __ldg(reinterpret_cast<const uint32_t *>(q + ((size_t)row * heads + h1) * HEAD_DIM + koff)) : 0u;
            q0_reg[ks][2] = (h0 < heads) ? __ldg(reinterpret_cast<const uint32_t *>(q + ((size_t)row * heads + h0) * HEAD_DIM + koff + 8)) : 0u;
            q0_reg[ks][3] = (h1 < heads) ? __ldg(reinterpret_cast<const uint32_t *>(q + ((size_t)row * heads + h1) * HEAD_DIM + koff + 8)) : 0u;
        }
    }

    float acc0[8][4]; // heads 0..15  (32 regs)
    float acc1[8][2]; // heads 16..23 (16 regs)
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc0[nt][0] = 0.f; acc0[nt][1] = 0.f; acc0[nt][2] = 0.f; acc0[nt][3] = 0.f;
        acc1[nt][0] = 0.f; acc1[nt][1] = 0.f;
    }

    const int32_t *tk = use_comp ? topk + (size_t)row * INDEX_TOPK : nullptr;
    // Resolve the whole row before the MMA loop. k_topk_row pads only
    // at the end. The last valid key owns s_cnt, including partial tiles.
    for (int ki = tid; ki < max_keys; ki += blockDim.x) {
        const __nv_bfloat16 *kp = nullptr;
        if (ki < win_cnt) {
            const int p = lo + ki;
            kp = (p < start_pos)
                ? cat + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM
                : cat + (size_t)(WINDOW_SIZE + (p - start_pos)) * HEAD_DIM;
        } else {
            const int g = tk[ki - win_cnt];
            if (g >= 0) kp = comp_kv + (size_t)g * HEAD_DIM;
        }
        s_ptrs[ki] = kp;
    }
    __syncthreads();
    for (int ki = tid; ki < max_keys; ki += blockDim.x) {
        if (s_ptrs[ki] && (ki + 1 == max_keys || !s_ptrs[ki + 1])) s_cnt = ki + 1;
    }
    __syncthreads();
    const int count = s_cnt;
    auto prefetch = [&](int k0, int stage) {
        const int n = min(TILE_KV, count - k0);
        auto *tile = stages[stage];
        // 1. Four aligned 16-byte transfers per thread. Use a valid
        // address with zero source bytes to pad the final tile.
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = u * 4 + (tid >> 6);
            const int c = tid & 63;
            const auto *ptr = s_ptrs[k0 + min(t, n - 1)] + c * 8;
            const unsigned dest = __cvta_generic_to_shared(tile + t * K_STRIDE + c * 8);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dest), "l"(ptr), "r"(t < n ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if constexpr (STAGES == 2) prefetch(0, 0);
    for (int k0 = 0; k0 < count; k0 += TILE_KV) {
        const int n = min(TILE_KV, count - k0);
        const int stage = (k0 / TILE_KV) % STAGES;
        const auto *s_kv = stages[stage];
        if constexpr (STAGES == 1) prefetch(k0, 0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // Previous PV readers retired at the end-of-tile barrier. Only
        // overwrite the other stage while this one feeds QK and PV.
        if constexpr (STAGES == 2) {
            if (k0 + TILE_KV < count) prefetch(k0 + TILE_KV, stage ^ 1);
        }

        // Lanes 0..7 load the first 8x8 matrix, lanes 8..15 the second.
        auto load_pair = [lane](const __nv_bfloat16 *p, uint32_t &x, uint32_t &y) {
            const unsigned addr = __cvta_generic_to_shared(p + (lane & 7) * K_STRIDE + (lane & 8));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                         : "=r"(x), "=r"(y) : "r"(addr));
        };

        // 2. Score GEMM: warp w computes partial dot over dims [w*64 .. w*64+63] for <=24 heads x 16 KV tokens
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = nt * 8 + t4 * 2;
            {
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t b0, b1;
                    load_pair(s_kv + nt * 8 * K_STRIDE + d_base + ks * 16, b0, b1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                        : "r"(q0_reg[ks][0]), "r"(q0_reg[ks][1]),
                          "r"(q0_reg[ks][2]), "r"(q0_reg[ks][3]),
                          "r"(b0), "r"(b1));
#endif
                }
                const int h0 = group;
                const int h1 = group + 8;
                if (h0 < heads) {
                    s_part_scores[h0][warp][col0]     = s0;
                    s_part_scores[h0][warp][col0 + 1] = s1;
                }
                if (h1 < heads) {
                    s_part_scores[h1][warp][col0]     = s2;
                    s_part_scores[h1][warp][col0 + 1] = s3;
                }
            }
            if (heads > 16) {
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t a0, a2;
                    load_pair(s_q1 + d_base + ks * 16, a0, a2);
                    uint32_t b0, b1;
                    load_pair(s_kv + nt * 8 * K_STRIDE + d_base + ks * 16, b0, b1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                        : "r"(a0), "r"(0u),
                          "r"(a2), "r"(0u),
                          "r"(b0), "r"(b1));
#endif
                }
                const int h2 = 16 + group;
                if (h2 < heads) {
                    s_part_scores[h2][warp][col0]     = s0;
                    s_part_scores[h2][warp][col0 + 1] = s1;
                }
            }
        }
        __syncthreads();

        // 3. Parallel 256-thread (16 half-warps) bank-conflict-free online softmax (0 array regs, 2 expf/thread!)
        {
            const int hw_id = warp * 2 + (lane >> 4); // 0..15
            const int t = lane & 15;                  // 0..15
            const int passes = (heads > 16) ? 2 : 1;
            for (int pass = 0; pass < passes; ++pass) {
                const int h = pass * 16 + hw_id;
                float v = -1e30f;
                float m_old = -1e30f;
                if (h < heads) {
                    m_old = s_m[h];
                    if (t < n) {
                        v = (s_part_scores[h][0][t] + s_part_scores[h][1][t] +
                             s_part_scores[h][2][t] + s_part_scores[h][3][t] +
                             s_part_scores[h][4][t] + s_part_scores[h][5][t] +
                             s_part_scores[h][6][t] + s_part_scores[h][7][t]) * scale;
                    }
                }
                float vmax = v;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
                }
                const float m_new = fmaxf(m_old, vmax);
                const float p_val = (h < heads && t < n) ? expf(v - m_new) : 0.f;
                const __nv_bfloat16 pb = __float2bfloat16_rn(p_val);
                if (h < CAP) s_p[h * 16 + t] = pb;
                float p_sum = __bfloat162float(pb);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    p_sum += __shfl_xor_sync(0xffffffffu, p_sum, off);
                }
                // All lanes must have read the previous maximum before
                // lane zero of each half-warp replaces it.
                __syncwarp();
                if (h < heads && t == 0) {
                    const float alpha = expf(m_old - m_new);
                    s_m[h] = m_new;
                    s_l[h] = s_l[h] * alpha + p_sum;
                    s_alpha[h] = alpha;
                }
            }
        }
        __syncthreads();

        // 4. Value GEMM: Acc[<=24, w*64..w*64+63] = alpha * Acc + s_p @ s_kv
        uint32_t p0_0, p0_1, p0_2, p0_3;
        uint32_t p1_0 = 0u, p1_1 = 0u;
        {
            const int h0 = group;
            const int h1 = group + 8;
            const int koff = t4 * 2;
            p0_0 = (h0 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h0 * 16 + koff) : 0u;
            p0_1 = (h1 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h1 * 16 + koff) : 0u;
            p0_2 = (h0 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h0 * 16 + koff + 8) : 0u;
            p0_3 = (h1 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h1 * 16 + koff + 8) : 0u;
            const float al0 = (h0 < heads) ? s_alpha[h0] : 1.f;
            const float al1 = (h1 < heads) ? s_alpha[h1] : 1.f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc0[nt][0] *= al0;
                acc0[nt][1] *= al0;
                acc0[nt][2] *= al1;
                acc0[nt][3] *= al1;
            }
            if (heads > 16) {
                const int h2 = 16 + group;
                p1_0 = (h2 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h2 * 16 + koff) : 0u;
                p1_1 = (h2 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h2 * 16 + koff + 8) : 0u;
                const float al2 = (h2 < heads) ? s_alpha[h2] : 1.f;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    acc1[nt][0] *= al2;
                    acc1[nt][1] *= al2;
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt == 4) asm volatile("" ::: "memory");
            // Two transposed 8x8 blocks give each lane both BF16 pairs
            // for its value column, in the same order as the scalar loads.
            const int row_k = lane & 15;
            const int col_k = d_base + nt * 8;
            const unsigned addr = __cvta_generic_to_shared(s_kv + row_k * K_STRIDE + col_k);
            uint32_t b0, b1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                         : "=r"(b0), "=r"(b1) : "r"(addr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc0[nt][0]), "+f"(acc0[nt][1]),
                  "+f"(acc0[nt][2]), "+f"(acc0[nt][3])
                : "r"(p0_0), "r"(p0_1),
                  "r"(p0_2), "r"(p0_3),
                  "r"(b0), "r"(b1));
#endif
            if (heads > 16) {
                float d2 = 0.f, d3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc1[nt][0]), "+f"(acc1[nt][1]),
                      "+f"(d2), "+f"(d3)
                    : "r"(p1_0), "r"(0u),
                      "r"(p1_1), "r"(0u),
                      "r"(b0), "r"(b1));
#endif
            }
        }
        __syncthreads();
    }

    auto *out_row = out + size_t(row) * heads * HEAD_DIM;
    if (tid < heads) {
        s_l[tid] = 1.0f / (s_l[tid] + expf(sink[tid] - s_m[tid]));
    }
    __syncthreads();
    {
        const int h0 = group;
        const int h1 = group + 8;
        const float inv0 = (h0 < heads) ? s_l[h0] : 0.f;
        const float inv1 = (h1 < heads) ? s_l[h1] : 0.f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = d_base + nt * 8 + t4 * 2;
            if (h0 < heads) {
                __nv_bfloat162 v0 = __floats2bfloat162_rn(acc0[nt][0] * inv0, acc0[nt][1] * inv0);
                *reinterpret_cast<__nv_bfloat162 *>(out_row + h0 * HEAD_DIM + col0) = v0;
            }
            if (h1 < heads) {
                __nv_bfloat162 v1 = __floats2bfloat162_rn(acc0[nt][2] * inv1, acc0[nt][3] * inv1);
                *reinterpret_cast<__nv_bfloat162 *>(out_row + h1 * HEAD_DIM + col0) = v1;
            }
        }
        if (heads > 16) {
            const int h2 = 16 + group;
            if (h2 < heads) {
                const float inv2 = s_l[h2];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col0 = d_base + nt * 8 + t4 * 2;
                    __nv_bfloat162 v2 = __floats2bfloat162_rn(acc1[nt][0] * inv2, acc1[nt][1] * inv2);
                    *reinterpret_cast<__nv_bfloat162 *>(out_row + h2 * HEAD_DIM + col0) = v2;
                }
            }
        }
    }
}

// Wave 42: per-slot descriptors for multi-slot batched decode sparse attention.
struct MsSparseTable {
    const __nv_bfloat16 *q[8] = {}, *ring[8] = {}, *prov_win[8] = {};
    const __nv_bfloat16 *comp[8] = {}, *prov_comp[8] = {};
    const int32_t *topk[8] = {};
    const DeviceStepState *step[8] = {};
    float *pm[8] = {}, *pl[8] = {}, *pacc[8] = {};
    __nv_bfloat16 *out_bf16[8] = {};
    uint8_t *fp8[8] = {}, *scale[8] = {};
    int row_begin[8] = {}, rows[8] = {}, start_pos[8] = {};
    int nslots = 0, total_rows = 0, M_total = 0;
    // Wave 46: dynamic-row addressing (see MmaSparseTable).
    const int32_t *row_slot = nullptr, *row_local = nullptr;
    const DeviceStepState *steps = nullptr;
    const __nv_bfloat16 *q_base = nullptr, *prov_win_base = nullptr;
    const int32_t *topk_base = nullptr;
    __nv_bfloat16 *out_base = nullptr;
    uint8_t *fp8_base = nullptr, *scale_base = nullptr;
    float *pm_base = nullptr, *pl_base = nullptr, *pacc_base = nullptr;
    const __nv_bfloat16 *ring_bank[8] = {}, *comp_bank[8] = {}, *prov_comp_bank[8] = {};
};
template <int SP, bool RopeQ = false, bool MS = false>
__global__ void k_sparse_attn_split(const __nv_bfloat16 *q, const __nv_bfloat16 *ring,
                                    const __nv_bfloat16 *cat, const __nv_bfloat16 *prov_win_kv,
                                    const __nv_bfloat16 *comp_kv, const __nv_bfloat16 *prov_comp_kv,
                                    const int32_t *topk, const float *sink,
                                    int M, int heads, int start_pos, int ratio, const DeviceStepState *step,
                                    float *pm, float *pl, float *pacc, const float *freq,
                                    const MsSparseTable ms = {}) {
    (void)sink;
    const int row_g = blockIdx.x;
    int lr = row_g;
    const __nv_bfloat16 *q_v=q, *ring_v=ring, *prov_win_v=prov_win_kv, *comp_v=comp_kv, *prov_comp_v=prov_comp_kv;
    const int32_t *topk_v=topk;
    const DeviceStepState *step_v=step;
    float *pm_v=pm, *pl_v=pl, *pacc_v=pacc;
    int start_pos_v=start_pos;
    if constexpr (MS) {
        if (ms.row_slot != nullptr) {
            const int grow = row_g;
            const int bank = ms.row_slot[grow];
            lr = ms.row_local[grow];
            const int slot_off = grow - lr;
            step_v = ms.steps + bank;
            M = step_v->rows;
            q_v = ms.q_base + (size_t)slot_off * heads * HEAD_DIM;
            ring_v = ms.ring_bank[bank];
            prov_win_v = ms.prov_win_base + (size_t)slot_off * HEAD_DIM;
            comp_v = ms.comp_bank[bank];
            prov_comp_v = ms.prov_comp_bank[bank];
            topk_v = ms.topk_base + (size_t)slot_off * INDEX_TOPK;
            pm_v = ms.pm_base + (size_t)slot_off * heads * SP;
            pl_v = ms.pl_base + (size_t)slot_off * heads * SP;
            pacc_v = ms.pacc_base + (size_t)slot_off * heads * SP * HEAD_DIM;
        } else {
            int sl = 0;
            while (sl + 1 < ms.nslots && row_g >= ms.row_begin[sl + 1]) ++sl;
            lr = row_g - ms.row_begin[sl];
            q_v=ms.q[sl]; ring_v=ms.ring[sl]; prov_win_v=ms.prov_win[sl];
            comp_v=ms.comp[sl]; prov_comp_v=ms.prov_comp[sl]; topk_v=ms.topk[sl];
            step_v=ms.step[sl]; pm_v=ms.pm[sl]; pl_v=ms.pl[sl]; pacc_v=ms.pacc[sl];
            start_pos_v=ms.start_pos[sl];
            M = ms.rows[sl];
        }
    }
    // One warp per (lr, head, slice). Adjacent CTAs visit neighboring
    // rows first so shared prefix reads can hit in the same cache lines.
    static_assert(MAX_VERIFY_ROWS <= 128 && HEAD_DIM == 512);
    static_assert((WINDOW_SIZE + INDEX_TOPK) % (2 * SP) == 0);
    const int head = blockIdx.y;
    const int slice = blockIdx.z;
    const int lane = threadIdx.x;
    const int sp = step_v ? step_v->start_pos : start_pos_v;
    const int pos = step_v ? step_v->positions[lr] : start_pos_v + lr;
    const int committed_g = (step_v && ratio > 0) ? (sp / ratio) : 0x7fffffff;
    const float scale = rsqrtf(512.0f);
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;

    __shared__ int s_g2row[MAX_VERIFY_ROWS];
    __shared__ int s_prov[MAX_VERIFY_ROWS];
    const int ring_n = max(0, min(sp - lo, WINDOW_SIZE));
    int wcount = max(0, min(WINDOW_SIZE, pos - lo + 1));
    if (step_v) {
        // Compact the visible provisional ancestors in lr order, as in
        // the serial window builder. Non-ancestors never supply keys.
        for (int i = lane; i < MAX_VERIFY_ROWS; i += 32) s_g2row[i] = -1;
        __syncwarp();
        int visible_rows = 0;
        // Ballot in increasing lr order. Base is uniform across the warp.
        for (int base = 0; base < M; base += 32) {
            const int i = base + lane;
            const bool active = i < M && step_visible(step_v, lr, i);
            const int pc = active ? step_v->positions[i] : -1;
            const bool visible = active && pc >= lo && pc <= pos;
            const unsigned mask = __ballot_sync(0xffffffffu, visible);
            if (visible) s_prov[visible_rows + __popc(mask & ((1u << lane) - 1u))] = i;
            visible_rows += __popc(mask);
            if (active && (ratio == 1 || (pc & 1))) {
                int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = i;
            }
        }
        wcount = min(WINDOW_SIZE, ring_n + visible_rows);
        __syncwarp();
    }
    const int32_t *tk = topk_v + (size_t)lr * INDEX_TOPK;
    auto resolve_window = [&](int j) -> const __nv_bfloat16 * {
        const int p = lo + j;
        if (!step_v) return cat + (size_t)(p < sp ? p & (WINDOW_SIZE - 1) : WINDOW_SIZE + (p - sp)) * HEAD_DIM;
        return j < ring_n ? ring_v + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM
                          : prov_win_v + (size_t)s_prov[j - ring_n] * HEAD_DIM;
    };

    auto resolve_comp = [&](int g) -> const __nv_bfloat16 * {
        if (!step_v || g < committed_g) return comp_v + (size_t)g * HEAD_DIM;
        int dg = g - committed_g;
        int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
        return (prow >= 0 && prov_comp_v) ? (prov_comp_v + (size_t)prow * HEAD_DIM) : comp_v;
    };

    // k_topk_row emits a contiguous valid prefix followed by -1.
    // Resolve only this slice, using nullptr as the end sentinel.
    constexpr int max_keys = (WINDOW_SIZE + INDEX_TOPK) / SP;
    __shared__ const __nv_bfloat16 *keys[max_keys];
    for (int t = lane; t < max_keys; t += 32) {
        int j = slice + t * SP;
        int g = j >= wcount && j < wcount + INDEX_TOPK ? tk[j - wcount] : -1;
        const __nv_bfloat16* ptr = j < wcount ? resolve_window(j) : (g >= 0 ? resolve_comp(g) : nullptr);
        keys[t] = ptr;
    }
    __syncwarp();

    float qv[16], acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { qv[j] = 0.f; acc[j] = 0.f; }
    const __nv_bfloat16 *qptr = q_v + ((size_t)lr * heads + head) * HEAD_DIM + lane * 16;
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162 *>(qptr + j);
        float2 f = __bfloat1622float2(b);
        qv[j] = f.x; qv[j + 1] = f.y;
    }
    // Wave 18: apply the forward tail-64 rotary rotation directly to the
    // register-resident Q tile, removing 38 decode graph launches and the
    // in-place BF16 DRAM read-modify-write of d_q_ (bit-exact rope_pair).
    if constexpr (RopeQ) {
        if (lane >= 28) {
            const float *t = freq + (size_t)pos * 64;
            const int base_i = (lane - 28) * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int j = 2 * k;
                const auto z = nsa_detail::rope_pair(
                    qv[j], qv[j + 1], t[2 * (base_i + k)], t[2 * (base_i + k) + 1], false);
                const float2 f = __bfloat1622float2(z);
                qv[j] = f.x; qv[j + 1] = f.y;
            }
        }
    }
    float m = -1e30f, l = 0.f;

    // Each 512-element KV lr starts on a device-allocation boundary
    // or a multiple of 1024 bytes past it. Lane offsets are 32 bytes.
    auto fetch = [](const __nv_bfloat16 *ptr, float (&values)[16]) {
        __nv_bfloat162 pairs[8];
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        unsigned u[8];
        asm("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]),
              "=r"(u[4]), "=r"(u[5]), "=r"(u[6]), "=r"(u[7]) : "l"(ptr));
        memcpy(pairs, u, sizeof(u));
#else
        memcpy(pairs, ptr, sizeof(pairs));
#endif
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __bfloat1622float2(pairs[i]);
            values[2 * i] = f.x;
            values[2 * i + 1] = f.y;
        }
    };

    #pragma unroll 1
    for (int j = 0; j < max_keys; j += 2) {
        int j2 = j + 1;
        if (!keys[j]) break;
        bool has2 = keys[j2] != nullptr;
        const __nv_bfloat16 *kp0 = keys[j];
        const __nv_bfloat16 *kp1 = has2 ? keys[j2] : kp0;
        float kv0[16], kv1[16];
        const __nv_bfloat16 *kb0 = kp0 + lane * 16;
        const __nv_bfloat16 *kb1 = kp1 + lane * 16;
        fetch(kb0, kv0);
        fetch(kb1, kv1);
        float p0[4] = {0.f, 0.f, 0.f, 0.f};
        float p1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int jj = g * 4 + e;
                p0[g] += qv[jj] * kv0[jj];
                p1[g] += qv[jj] * kv1[jj];
            }
        }
        #pragma unroll
        for (int b = 4; b >= 0; --b) {
            int off = 1 << b;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float o0 = __shfl_xor_sync(0xffffffffu, p0[g], off);
                float o1 = __shfl_xor_sync(0xffffffffu, p1[g], off);
                // Lane zero consumes only lower-half subtrees at each
                // XOR stage. The extra upper-half sums never feed it.
                p0[g] += o0; p1[g] += o1;
            }
        }
        p0[0] += p0[2]; p0[1] += p0[3]; p0[0] += p0[1];
        p1[0] += p1[2]; p1[1] += p1[3]; p1[0] += p1[1];
        float s = __shfl_sync(0xffffffffu, p0[0], 0) * scale;
        if (s > m) {
            float a = expf(m - s);
            l = l * a + 1.f;
            #pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] = acc[e] * a + kv0[e];
            m = s;
        } else {
            float b = expf(s - m);
            l += b;
            #pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] += b * kv0[e];
        }
        if (has2) {
            float s2 = __shfl_sync(0xffffffffu, p1[0], 0) * scale;
            if (s2 > m) {
                float a = expf(m - s2);
                l = l * a + 1.f;
                #pragma unroll
                for (int e = 0; e < 16; ++e) acc[e] = acc[e] * a + kv1[e];
                m = s2;
            } else {
                float b = expf(s2 - m);
                l += b;
                #pragma unroll
                for (int e = 0; e < 16; ++e) acc[e] += b * kv1[e];
            }
        }
    }

    size_t pidx = ((size_t)lr * heads + head) * SP + slice;
    if (lane == 0) {
        pm_v[pidx] = m;
        pl_v[pidx] = l;
    }
    float *pa = pacc_v + pidx * HEAD_DIM + lane * 16;
    // The global partial buffer is unchanged. Each lane writes 64 bytes.
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
    #pragma unroll
    for (int e = 0; e < 16; e += 8) {
        asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                     :: "l"(pa + e), "f"(acc[e]), "f"(acc[e+1]), "f"(acc[e+2]), "f"(acc[e+3]),
                        "f"(acc[e+4]), "f"(acc[e+5]), "f"(acc[e+6]), "f"(acc[e+7]) : "memory");
    }
#else
    memcpy(pa, acc, sizeof(acc));
#endif
}

template <int SP, bool MS = false>
__global__ void k_sparse_attn_merge(const float *pm, const float *pl, const float *pacc, const float *sink,
                                    __nv_bfloat16 *out, int M, int heads,
                                    const MsSparseTable mst = {}) {
    (void)M;
    (void)M;
    const int row_g = blockIdx.x / heads;
    const int head = blockIdx.x - row_g * heads;
    int row = row_g; __nv_bfloat16 *out_v = out;
    const float *pm_v = pm, *pl_v = pl, *pacc_v = pacc;
    if constexpr (MS) {
        if (row_g >= mst.total_rows) return;
        if (mst.row_slot != nullptr) {
            const int grow = row_g;
            const int bank = mst.row_slot[grow];
            row = mst.row_local[grow];
            const int slot_off = grow - row;
            out_v = mst.out_base + (size_t)slot_off * heads * HEAD_DIM;
            pm_v = mst.pm_base + (size_t)slot_off * heads * SP;
            pl_v = mst.pl_base + (size_t)slot_off * heads * SP;
            pacc_v = mst.pacc_base + (size_t)slot_off * heads * SP * HEAD_DIM;
            (void)bank;
        } else {
            int sl = 0;
            while (sl + 1 < mst.nslots && row_g >= mst.row_begin[sl + 1]) ++sl;
            row = row_g - mst.row_begin[sl];
            out_v = mst.out_bf16[sl];
            pm_v = mst.pm[sl]; pl_v = mst.pl[sl]; pacc_v = mst.pacc[sl];
        }
    } else {
        if (row_g >= M) return;
    }
    const int tid = threadIdx.x;
    const int d0 = tid * 4;
    size_t base = ((size_t)row * heads + head) * SP;
    float ms[SP], ls[SP];
    float mmax = -1e30f;
    #pragma unroll
    for (int s = 0; s < SP; ++s) {
        ms[s] = pm_v[base + s];
        ls[s] = pl_v[base + s];
        mmax = fmaxf(mmax, ms[s]);
    }
    const float sk = sink[head];
    mmax = fmaxf(mmax, sk);
    float lsum = expf(sk - mmax);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < SP; ++s) {
        float w = expf(ms[s] - mmax);
        lsum += ls[s] * w;
        const float *pa = pacc_v + (base + s) * HEAD_DIM + d0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] += pa[e] * w;
    }
    float inv = 1.f / lsum;
    __nv_bfloat16 *optr = out_v + ((size_t)row * heads + head) * HEAD_DIM + d0;
    #pragma unroll
    for (int e = 0; e < 4; e += 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[e] * inv, acc[e + 1] * inv);
        *reinterpret_cast<__nv_bfloat162 *>(optr + e) = v;
    }
}

// Wave 18: fused sparse-attention merge + BF16 round + inverse RoPE tail-64
// + direct block-32 E4M3(UE8M0) activation quantization. Eliminates the
// [M,heads,512] BF16 round-trip through d_attn_out_ and 38 decode graph
// launches. Bit-exact vs k_sparse_attn_merge<SP> + k_inv_rope_to_fp8_act.
template <int SP, bool MS = false>
__global__ void k_sparse_attn_merge_fp8(const float *pm, const float *pl, const float *pacc,
                                        const float *sink, uint8_t *out_fp8, uint8_t *out_scale,
                                        const float *freq, int M, int heads, int start_pos,
                                        const int32_t *d_positions, bool precise,
                                        const MsSparseTable mst = {}) {
    (void)M;
    const int row_g = blockIdx.x / heads;
    const int head_x = blockIdx.x - row_g * heads;
    int row = row_g, head = head_x;
    uint8_t *out_fp8_v = out_fp8; uint8_t *out_scale_v = out_scale;
    const float *pm_v = pm, *pl_v = pl, *pacc_v = pacc;
    const DeviceStepState *step_v = nullptr;
    int start_pos_v = start_pos;
    if constexpr (MS) {
        if (row_g >= mst.total_rows) return;
        if (mst.row_slot != nullptr) {
            const int grow = row_g;
            const int bank = mst.row_slot[grow];
            row = mst.row_local[grow];
            const int slot_off = grow - row;
            head = head_x;
            out_fp8_v = mst.fp8_base ? mst.fp8_base + (size_t)slot_off * heads * HEAD_DIM : nullptr;
            out_scale_v = mst.scale_base
                ? mst.scale_base + (size_t)slot_off * (heads * HEAD_DIM / 32) : nullptr;
            pm_v = mst.pm_base + (size_t)slot_off * heads * SP;
            pl_v = mst.pl_base + (size_t)slot_off * heads * SP;
            pacc_v = mst.pacc_base + (size_t)slot_off * heads * SP * HEAD_DIM;
            step_v = mst.steps + bank;
            (void)M;
        } else {
            int sl = 0;
            while (sl + 1 < mst.nslots && row_g >= mst.row_begin[sl + 1]) ++sl;
            row = row_g - mst.row_begin[sl];
            head = head_x;
            out_fp8_v = mst.fp8[sl]; out_scale_v = mst.scale[sl];
            pm_v = mst.pm[sl]; pl_v = mst.pl[sl]; pacc_v = mst.pacc[sl];
            step_v = mst.step[sl]; start_pos_v = mst.start_pos[sl];
            (void)M;
        }
    } else {
        if (row_g >= M) return;
    }

    const int tid = threadIdx.x;
    const int d0 = tid * 4;
    size_t base = ((size_t)row * heads + head) * SP;
    float ms[SP], ls[SP];
    float mmax = -1e30f;
    #pragma unroll
    for (int s = 0; s < SP; ++s) {
        ms[s] = pm_v[base + s];
        ls[s] = pl_v[base + s];
        mmax = fmaxf(mmax, ms[s]);
    }
    const float sk = sink[head];
    mmax = fmaxf(mmax, sk);
    float lsum = expf(sk - mmax);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < SP; ++s) {
        float w = expf(ms[s] - mmax);
        lsum += ls[s] * w;
        const float *pa = pacc_v + (base + s) * HEAD_DIM + d0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] += pa[e] * w;
    }
    const float inv = 1.f / lsum;
    float y[4];
    #pragma unroll
    for (int e = 0; e < 4; e += 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[e] * inv, acc[e + 1] * inv);
        const float2 f = __bfloat1622float2(v);
        y[e] = f.x;
        y[e + 1] = f.y;
    }
    const long long rh = (long long)row * heads + head;
    if (d0 >= HEAD_DIM - 64) {
        const int row_pos = step_v ? step_v->positions[row] : (d_positions ? d_positions[row] : (start_pos_v + row));
        const float *t = freq + (size_t)row_pos * 64;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col_e = d0 + 2 * p;
            const int pair_i = (col_e - (HEAD_DIM - 64)) >> 1;
            const float c = t[2 * pair_i];
            const float s_val = -t[2 * pair_i + 1];
            const float ve = y[2 * p];
            const float vo = y[2 * p + 1];
            const float rot_e = precise
                ? __fmaf_rn(ve, c, __fmul_rn(vo, -s_val))
                : (ve * c - vo * s_val);
            const float rot_o = precise
                ? __fmaf_rn(vo, c, __fmul_rn(ve, s_val))
                : (ve * s_val + vo * c);
            y[2 * p] = __bfloat162float(__float2bfloat16(rot_e));
            y[2 * p + 1] = __bfloat162float(__float2bfloat16(rot_o));
        }
    }
    float amax = fabsf(y[0]);
    #pragma unroll
    for (int e = 1; e < 4; ++e) amax = fmaxf(amax, fabsf(y[e]));
    #pragma unroll
    for (int o = 1; o <= 4; o <<= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const float inv_s = 1.0f / ue8m0_to_float(ue);
    uint32_t packed = 0;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float qv = fminf(fmaxf(y[e] * inv_s, -448.f), 448.f);
        packed |= (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3) << (8 * e);
    }
    *reinterpret_cast<uint32_t *>(out_fp8_v + rh * HEAD_DIM + d0) = packed;
    if ((tid & 7) == 0) out_scale_v[rh * (HEAD_DIM / 32) + (tid >> 3)] = ue;
}

// The checkpoint constructs the complex phase table on the GPU. Host
// libm can differ by one FP32 bit near a BF16 rounding boundary.
extern "C" __device__ float __nv_powf(float,float);
extern "C" __device__ float __nv_sinf(float);
extern "C" __device__ float __nv_cosf(float);
static __global__ void checkpoint_frequencies(float* out, int positions, bool yarn) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    int pos=j/32,i=j%32;
    if(pos>=positions) return;
    float f=__fdiv_rn(1.0f,__nv_powf(yarn?160000.0f:10000.0f,float(i)/32.0f));
    if(yarn) {
        constexpr int low=15, high=25;
        const float ramp=fminf(fmaxf(float(i-low)*(1.f/(high-low)),0.f),1.f);
        float smooth=1.f-ramp;
        f=__fadd_rn(__fmul_rn(f/16.f,1.f-smooth),__fmul_rn(f,smooth));
    }
    const float a=__fmul_rn(float(pos),f);
    out[2*j]=__nv_cosf(a);
    out[2*j+1]=__nv_sinf(a);
}

// Optional short-row reference. One warp owns eight consecutive QK scores
// per head, then 64 PV columns. The QK dot never splits the K reduction.
struct CanonicalTile {
    alignas(16) __nv_bfloat16 q[16][520], kv[64][520];
    alignas(16) __nv_bfloat16 prob[16][64];
    float2 score[16][32];
    float alpha[16], denominator[16], maximum[16];
    int provisional[MAX_VERIFY_ROWS], order[INDEX_TOPK];
    int valid[64];
};
static_assert(sizeof(CanonicalTile) <= 99 * 1024);
static_assert(MAX_VERIFY_ROWS <= 128 && WINDOW_SIZE == 128 && HEAD_DIM == 512 && INDEX_TOPK == 512);

// The rest of this translation unit is built with --use_fast_math.
// Select CUDA's normal expf libdevice entry for the official softmax.
extern "C" __device__ float __nv_expf(float);
__device__ __forceinline__ float canonical_exp(float x) {
    return __nv_expf(x);
}

__global__ __launch_bounds__(256,1)
void k_sparse_attn_canonical(const __nv_bfloat16 *q, const __nv_bfloat16 *ring,
        const __nv_bfloat16 *cat, const __nv_bfloat16 *prov_win, const __nv_bfloat16 *comp,
        const __nv_bfloat16 *prov_comp, const int32_t *topk, const float *sink,
        __nv_bfloat16 *out, int M, int heads, int start, int ratio, const DeviceStepState *step) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto &a = *reinterpret_cast<CanonicalTile *>(smem);
    const int row = blockIdx.x, base = 16 * blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = lane >> 2, pair = (lane & 3) * 2;
    const int sp = step ? step->start_pos : start;
    const int pos = step ? step->positions[row] : start + row;
    const int lo = max(0, pos + 1 - WINDOW_SIZE);
    // Cold prefill right-pads each causal row to min(M,128). Official
    // one-token decode rotates the ring first, leaving any holes on the left.
    const int width = step ? WINDOW_SIZE : min(WINDOW_SIZE, start + M);
    const int left = step ? width - (pos + 1 - lo) : 0;
    const int visible = ratio ? (pos + 1) / ratio : 0;
    const int count = min(visible, INDEX_TOPK);
    if (tid < MAX_VERIFY_ROWS) a.provisional[tid] = -1;
    if (ratio) {
        for (int j = tid; j < INDEX_TOPK; j += 256) {
            const int g = j < count ? topk[size_t(row)*INDEX_TOPK + j] : -1;
            a.order[j] = g >= 0 && g < visible ? g : INT_MAX;
        }
    }
    for (int j = tid; j < 16 * 64; j += 256) {
        const int head = base + (j >> 6), d = 8 * (j & 63);
        *reinterpret_cast<uint4*>(&a.q[j >> 6][d]) = head < heads
            ? *reinterpret_cast<const uint4*>(q + (size_t(row)*heads + head)*HEAD_DIM+d)
            : make_uint4(0,0,0,0);
    }
    __syncthreads();
    if (step && tid < M && step_visible(step, row, tid)) {
        const int i = step->positions[tid] - sp;
        if (i >= 0 && i < MAX_VERIFY_ROWS && i <= pos-sp) a.provisional[i] = tid;
    }
    __syncthreads();
    // The normal selector emits >threshold followed by ==threshold. Keep
    // that exact membership but visit it in the checkpoint's position order.
    if (visible > INDEX_TOPK) {
        for (int span = 2; span <= INDEX_TOPK; span <<= 1) {
            for (int sep = span >> 1; sep; sep >>= 1) {
                const int i = 2 * tid - (tid & (sep - 1));
                const int x = a.order[i], y = a.order[i + sep];
                a.order[i] = (i & span) ? max(x,y) : min(x,y);
                a.order[i+sep] = (i & span) ? min(x,y) : max(x,y);
                __syncthreads();
            }
        }
    }
    if (tid < 16) { a.maximum[tid] = -1e30f; a.denominator[tid] = 0.f; }
    float acc[8][4] = {};
    for (int tile = 0; tile < width + count; tile += 64) {
        // Each group of four threads copies a key or writes a zero row.
        const int key = tid >> 2, slot = tile + key;
        const __nv_bfloat16 *src = nullptr;
        if (slot < width) {
            const int p = lo + slot - left;
            if (slot >= left && p <= pos) {
                if (!step) src = cat + size_t(p < sp ? p & 127 : WINDOW_SIZE + p-sp)*HEAD_DIM;
                else if (p < sp) src = ring + size_t(p & 127)*HEAD_DIM;
                else if (p-sp < MAX_VERIFY_ROWS && a.provisional[p-sp] >= 0)
                    src = prov_win + size_t(a.provisional[p-sp])*HEAD_DIM;
            }
        } else if (slot < width + count) {
            const int g = a.order[slot-width];
            if (g < visible) {
                // A compressed row belongs to the last position of its
                // group, including an odd-position continuation of a carry.
                const int end = (g+1)*ratio-1;
                if (!step || end < sp) src = comp + size_t(g)*HEAD_DIM;
                else if (end-sp < MAX_VERIFY_ROWS && a.provisional[end-sp] >= 0 && prov_comp)
                    src = prov_comp + size_t(a.provisional[end-sp])*HEAD_DIM;
            }
        }
        if (!(tid&3)) a.valid[key] = src != nullptr;
        for (int d = (tid&3)*8; d < HEAD_DIM; d += 32)
            *reinterpret_cast<uint4*>(&a.kv[key][d]) = src ? *reinterpret_cast<const uint4*>(src+d)
                                                          : make_uint4(0,0,0,0);
        __syncthreads();
        auto mma = [](float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                      uint32_t b0, uint32_t b1) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        };
        auto reg = [](const __nv_bfloat16 *p) { return *reinterpret_cast<const uint32_t*>(p); };
        float scores[4] = {};
        #pragma unroll 4
        for (int k = pair; k < HEAD_DIM; k += 16)
            mma(scores, reg(a.q[h]+k), reg(a.q[h+8]+k), reg(a.q[h]+k+8), reg(a.q[h+8]+k+8),
                reg(a.kv[warp*8+h]+k), reg(a.kv[warp*8+h]+k+8));
        const int col = warp*8 + pair;
        for (int v=0; v<2; ++v) {
            for (int b=0; b<2; ++b) {
                const int j = v*2+b;
                scores[j] = a.valid[col+b] ? scores[j] * 0x1.6a09e6p-5f : -INFINITY;
            }
            a.score[h+8*v][col/2] = make_float2(scores[v*2],scores[v*2+1]);
        }
        __syncthreads();
        // Each warp now owns two full head rows. Pair first, then XOR
        // 16,8,4,2,1 matches TileLang's cross-warp then four-lane reduction.
        for (int i = warp; i < 16; i += 8) {
            const float2 v = a.score[i][lane];
            float m = fmaxf(v.x,v.y);
            for (int o=16; o; o>>=1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu,m,o));
            const float old = a.maximum[i];
            m = fmaxf(old,m);
            const float p = canonical_exp(v.x-m), r = canonical_exp(v.y-m);
            float total = p+r;
            for (int o=16; o; o>>=1) total += __shfl_xor_sync(0xffffffffu,total,o);
            *reinterpret_cast<__nv_bfloat162*>(&a.prob[i][2*lane]) = __floats2bfloat162_rn(p,r);
            __syncwarp();
            if (!lane) {
                a.maximum[i] = m;
                a.alpha[i] = canonical_exp(old-m);
                a.denominator[i] = fmaf(a.denominator[i],a.alpha[i],total);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j=0; j<8; ++j) {
            for (int t=0; t<4; ++t) acc[j][t] *= a.alpha[h+(t>>1)*8];
            for (int k=0; k<64; k+=16) {
                const int b = warp*64 + j*8;
                const unsigned addr = __cvta_generic_to_shared(&a.kv[k+(lane&15)][b]);
                uint32_t b0,b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(addr));
                const int ka = k+pair;
                mma(acc[j],reg(a.prob[h]+ka),reg(a.prob[h+8]+ka),reg(a.prob[h]+ka+8),
                    reg(a.prob[h+8]+ka+8),b0,b1);
            }
        }
        __syncthreads();
    }
    for (int t=0; t<2; ++t) {
        const int i = h+t*8, head = base+i;
        if (head >= heads) continue;
        const float den = a.denominator[i]+canonical_exp(sink[head]-a.maximum[i]);
        for (int j=0; j<8; ++j) {
            const int d = warp*64 + j*8 + pair;
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t(row)*heads+head)*HEAD_DIM+d) =
                __floats2bfloat162_rn(__fdiv_rn(acc[j][2*t],den),__fdiv_rn(acc[j][2*t+1],den));
        }
    }
}

static inline bool launch_sparse_attn(const __nv_bfloat16 *q, const __nv_bfloat16 *ring, const __nv_bfloat16 *cat,
                                      const __nv_bfloat16 *prov_win_kv,
                                      const __nv_bfloat16 *comp_kv, const __nv_bfloat16 *prov_comp_kv,
                                      const int32_t *topk, const float *sink,
                                      __nv_bfloat16 *out, int M, int heads, int start_pos, int ratio,
                                      const DeviceStepState *step, float *pm, float *pl, float *pacc,
                                      cudaStream_t s,
                                      uint8_t *fp8_out, uint8_t *quant_scale,
                                      const float *freq, bool allow_fuse, cudaError_t& status,
                                      const w65_union::UnionScratch* us = nullptr) {
    status = cudaSuccess;
    // Wave 55-A + Wave 65 union: route L0 & L1 (ratio == 0, WINDOW_SIZE == 128) through
    // fused MMA (+ union-dedup for M >= 2) + forward/inverse RoPE + FP8 quant!
    if (ratio == 0 && step && w55_attn_kill() && w44_sparse_mma_on() && w54_attn_fast() &&
        allow_fuse && fp8_out && quant_scale && freq && sink &&
        M <= MAX_VERIFY_ROWS && heads > 0 && heads <= 16 && pm && pl && pacc) {
        if (w65_sparse_union_on() && M >= 2 && us && us->ready()) {
            const int sp_u = w65_union::union_split_policy((M + 3) / 4, M, heads);
            if (w54::has_merge(sp_u)) {
                status = w54::sparse_single_union(
                    q, ring, prov_win_kv, comp_kv, prov_comp_kv, nullptr, sink,
                    M, heads, start_pos, 0, step, freq, fp8_out, quant_scale,
                    pm, pl, pacc, sp_u, *us, s);
                return true;
            }
        }
        status = w54::sparse_single(
            q, ring, prov_win_kv, comp_kv, prov_comp_kv, nullptr, sink,
            M, heads, start_pos, 0, step, freq, fp8_out, quant_scale,
            pm, pl, pacc, 2, s);
        return true;
    }
    if ((M <= 16 || step) && M <= MAX_VERIFY_ROWS && ratio > 0 && pm && pl && pacc) {
        // Wave 17: decode split-KV adaptive 32 (M<=4) / 16 (M>4) for higher
        // SM occupancy and latency hiding; prefill small-M stays at 8. The
        // per-slice softmax arithmetic is unchanged (merge reassociates the
        // slice weights in FP32; cos = 1.0000000 vs split-8).
        static const int env_sp = []() {
            const char* e = std::getenv("DSV41_DEC_SPLIT_KV");
            const int v = e ? std::atoi(e) : 0;
            return (v == 8 || v == 16 || v == 32) ? v : 0;
        }();
        int sp = 8;
        if (step) {
            if (env_sp == 8) sp = 8;
            else if (env_sp == 16) sp = 16;
            else sp = (M <= 4) ? 32 : 16;  // SP=32 only for M<=4 (buffer stride bound)
        }
        const bool do_fuse = allow_fuse && step && fp8_out && quant_scale && freq;
        // Wave 44: MQA-MMA sparse attention (TP4 heads <= 16). Legacy path
        // remains the exact bit-identical fallback under DSV41_SPARSE_MMA=0.
        if (w44_sparse_mma_on() && step && heads > 0 && heads <= 16 && sink != nullptr && pm && pl && pacc) {
            const int rows_sp = M;
            int split = w54_attn_fast()
                ? w54::sparse_split_policy(rows_sp)
                : ((rows_sp >= 48) ? 1 : (rows_sp >= 24 ? 2 : (rows_sp >= 12 ? 4 : (rows_sp >= 4 ? 8 : 10))));
            const int cap_sp = (MAX_VERIFY_ROWS * 24 * SPLIT_KV_MAX) / (rows_sp * (heads > 0 ? heads : 1));
            split = std::max(1, std::min({sparse_mma_split(split), 24, cap_sp}));
            if (do_fuse && w54_attn_fast()) {
                if (w65_sparse_union_on() && M >= 2 && us && us->ready() && !std::getenv("DSV41_W49_MMA_SPLIT")) {
                    const int sp_u = w65_union::union_split_policy((M + 3) / 4, M, heads);
                    if (w54::has_merge(sp_u)) {
                        status = w54::sparse_single_union(
                            q, ring, prov_win_kv, comp_kv, prov_comp_kv, topk, sink,
                            M, heads, start_pos, ratio, step, freq, fp8_out, quant_scale,
                            pm, pl, pacc, sp_u, *us, s);
                        return true;
                    }
                }
                if (w54::has_merge(split)) {
                    status = w54::sparse_single(
                        q, ring, prov_win_kv, comp_kv, prov_comp_kv, topk, sink,
                        M, heads, start_pos, ratio, step, freq, fp8_out, quant_scale,
                        pm, pl, pacc, split, s);
                    return true;
                }
            }
            if (do_fuse && w51_attn_fast() && w51::has_merge(split)) {
                w43sa::MmaSparseTable tab{};
                tab.nslots = 1;
                tab.total_rows = M;
                tab.rows[0] = M;
                tab.step[0] = step;
                tab.pm[0] = pm; tab.pl[0] = pl; tab.pacc[0] = pacc;
                tab.fp8[0] = fp8_out; tab.scale[0] = quant_scale;
                const auto e = w43sa::launch_mma_kernel<false,true,true>(
                    q, ring, cat, prov_win_kv, comp_kv, prov_comp_kv, topk, sink, out,
                    M, heads, start_pos, ratio, step, freq, fp8_out, quant_scale,
                    pm, pl, pacc, split, true, tab, s);
                status = e == cudaSuccess ? w51::merge(tab, sink, freq, heads, split, s) : e;
                return true;
            }
            status = w43sa::launch_sparse_attn_mma_decode(
                q, ring, cat, prov_win_kv, comp_kv, prov_comp_kv, topk, sink, out,
                M, heads, start_pos, ratio, step, do_fuse ? freq : nullptr,
                do_fuse ? fp8_out : nullptr, do_fuse ? quant_scale : nullptr, do_fuse,
                pm, pl, pacc, split, s);
            return do_fuse;
        }
        const int32_t *dpos = do_fuse ? reinterpret_cast<const int32_t *>(
            reinterpret_cast<const uint8_t *>(step) + offsetof(DeviceStepState, positions)) : nullptr;
        auto launch = [&](auto sp_tag) {
            constexpr int SP = decltype(sp_tag)::value;
            dim3 grid(M, heads, SP);
            if (do_fuse) {
                k_sparse_attn_split<SP, true><<<grid, 32, 0, s>>>(
                    q, ring, cat, prov_win_kv, comp_kv, prov_comp_kv,
                    topk, sink, M, heads, start_pos, ratio, step, pm, pl, pacc, freq);
                k_sparse_attn_merge_fp8<SP><<<M * heads, 128, 0, s>>>(
                    pm, pl, pacc, sink, fp8_out, quant_scale, freq, M, heads, start_pos, dpos, false);
            } else {
                k_sparse_attn_split<SP, false><<<grid, 32, 0, s>>>(
                    q, ring, cat, prov_win_kv, comp_kv, prov_comp_kv,
                    topk, sink, M, heads, start_pos, ratio, step, pm, pl, pacc, nullptr);
                k_sparse_attn_merge<SP><<<M * heads, 128, 0, s>>>(pm, pl, pacc, sink, out, M, heads);
            }
        };
        if (sp == 32) launch(std::integral_constant<int, 32>{});
        else if (sp == 16) launch(std::integral_constant<int, 16>{});
        else launch(std::integral_constant<int, 8>{});
        return do_fuse;
    } else if (!step && M > 16 && heads <= 24) {
        if (heads == 16 && M >= 8192)
            k_sparse_attn_tc_prefill<16, true><<<M, 256, 0, s>>>(q, cat, comp_kv, topk, sink, out,
                                                                 M, heads, start_pos, ratio > 0 ? 1 : 0);
        else if (heads == 16)
            k_sparse_attn_tc_prefill<16><<<M, 256, 0, s>>>(q, cat, comp_kv, topk, sink, out,
                                                           M, heads, start_pos, ratio > 0 ? 1 : 0);
        else
            k_sparse_attn_tc_prefill<24><<<M, 256, 0, s>>>(q, cat, comp_kv, topk, sink, out,
                                                           M, heads, start_pos, ratio > 0 ? 1 : 0);
    } else {
        k_sparse_attn<<<dim3(M, (heads + 7) / 8), 256, 0, s>>>(q, ring, cat, prov_win_kv, comp_kv, prov_comp_kv,
                                                               topk, sink, out, M, heads, start_pos, ratio, step);
    }
    return false;
}

__global__ void k_commit_tree_state(__nv_bfloat16 * __restrict__ rings,
                                    const __nv_bfloat16 * __restrict__ saved_rings,
                                    __nv_bfloat16 * __restrict__ comp_kv0,
                                    __nv_bfloat16 * __restrict__ comp_kv1,
                                    __nv_bfloat16 * __restrict__ comp_kv2,
                                    __nv_bfloat16 * __restrict__ comp_kv3,
                                    uint8_t * __restrict__ comp_fp4_0,
                                    uint8_t * __restrict__ comp_fp4_1,
                                    uint8_t * __restrict__ comp_fp4_2,
                                    uint8_t * __restrict__ comp_fp4_3,
                                    const __nv_bfloat16 * __restrict__ prov_kv0,
                                    const __nv_bfloat16 * __restrict__ prov_kv1,
                                    const __nv_bfloat16 * __restrict__ prov_kv2,
                                    const __nv_bfloat16 * __restrict__ prov_kv3,
                                    __nv_bfloat16 * __restrict__ index_k0,
                                    __nv_bfloat16 * __restrict__ index_k1,
                                    __nv_bfloat16 * __restrict__ index_k2,
                                    __nv_bfloat16 * __restrict__ index_k3,
                                    uint8_t * __restrict__ ix_nib0,
                                    uint8_t * __restrict__ ix_nib1,
                                    uint8_t * __restrict__ ix_nib2,
                                    uint8_t * __restrict__ ix_nib3,
                                    uint8_t * __restrict__ ix_sc0,
                                    uint8_t * __restrict__ ix_sc1,
                                    uint8_t * __restrict__ ix_sc2,
                                    uint8_t * __restrict__ ix_sc3,
                                    const __nv_bfloat16 * __restrict__ prov_ik0,
                                    const __nv_bfloat16 * __restrict__ prov_ik1,
                                    const __nv_bfloat16 * __restrict__ prov_ik2,
                                    const __nv_bfloat16 * __restrict__ prov_ik3,
                                    float * __restrict__ kv_tail,
                                    float * __restrict__ sc_tail,
                                    const float * __restrict__ prov_cv0,
                                    const float * __restrict__ prov_cv1,
                                    const float * __restrict__ prov_cv2,
                                    const float * __restrict__ prov_cg0,
                                    const float * __restrict__ prov_cg1,
                                    const float * __restrict__ prov_cg2,
                                    const int32_t * __restrict__ commit_rows,
                                    int start_pos, int accepted_count) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    if (bid < NUM_LAYERS) {
        const int l = bid;
        for (int i = 0; i < accepted_count; ++i) {
            const int r = commit_rows[i];
            const int slot = (start_pos + i) & (WINDOW_SIZE - 1);
            for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
                rings[((size_t)l * WINDOW_SIZE + slot) * HEAD_DIM + d] =
                    saved_rings[((size_t)l * MAX_VERIFY_ROWS + r) * HEAD_DIM + d];
            }
        }
        return;
    }
    const int bank = bid - NUM_LAYERS;
    if (bank >= 4) return;
    __nv_bfloat16 *ckv = (bank == 0) ? comp_kv0 : ((bank == 1) ? comp_kv1 : ((bank == 2) ? comp_kv2 : comp_kv3));
    uint8_t *cfp4 = (bank == 0) ? comp_fp4_0 : ((bank == 1) ? comp_fp4_1 : ((bank == 2) ? comp_fp4_2 : comp_fp4_3));
    const __nv_bfloat16 *pkv = (bank == 0) ? prov_kv0 : ((bank == 1) ? prov_kv1 : ((bank == 2) ? prov_kv2 : prov_kv3));
    __nv_bfloat16 *cik = (bank == 0) ? index_k0 : ((bank == 1) ? index_k1 : ((bank == 2) ? index_k2 : index_k3));
    uint8_t *cnib = (bank == 0) ? ix_nib0 : ((bank == 1) ? ix_nib1 : ((bank == 2) ? ix_nib2 : ix_nib3));
    uint8_t *csc = (bank == 0) ? ix_sc0 : ((bank == 1) ? ix_sc1 : ((bank == 2) ? ix_sc2 : ix_sc3));
    const __nv_bfloat16 *pik = (bank == 0) ? prov_ik0 : ((bank == 1) ? prov_ik1 : ((bank == 2) ? prov_ik2 : prov_ik3));
    const int ratio = (bank < 3) ? 2 : 1;
    const bool pack_warp = (tid < 32);
    const bool fp4_warp = (tid >= 32 && tid < 64);
    for (int i = 0; i < accepted_count; ++i) {
        const int pos = start_pos + i;
        if (ratio == 1 || (pos & 1) == 1) {
            const int g = pos / ratio;
            const int r = commit_rows[i];
            for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
                ckv[(size_t)g * HEAD_DIM + d] = pkv[(size_t)r * HEAD_DIM + d];
            }
            for (int d = tid; d < INDEX_HEAD_DIM; d += blockDim.x) {
                cik[(size_t)g * INDEX_HEAD_DIM + d] = pik[(size_t)r * INDEX_HEAD_DIM + d];
            }
            if (pack_warp && cnib && csc)
                w43kv::pack_index_row_fp4_warp(pik + (size_t)r * INDEX_HEAD_DIM,
                                               cnib + (size_t)g * 64,
                                               csc + (size_t)g * 4, tid);
            // Wave 62: keep the NVFP4 shadow bank synchronized with BF16 comp_kv
            // on Warp 1 (zero extra launch, zero latency) so prefix::live multi-turn
            // suffix prefill reads exact decoded KV rows.
            if (fp4_warp && cfp4)
                sp64::kvfp4::quant_row_nvf4(pkv + (size_t)r * HEAD_DIM,
                                            cfp4 + (size_t)g * sp64::kvfp4::ROW_BYTES,
                                            tid - 32);
        }
    }
    if (bank < 3) {
        const float *pcv = (bank == 0) ? prov_cv0 : ((bank == 1) ? prov_cv1 : prov_cv2);
        const float *pcg = (bank == 0) ? prov_cg0 : ((bank == 1) ? prov_cg1 : prov_cg2);
        float *kt = kv_tail + (size_t)bank * 2 * HEAD_DIM;
        float *st = sc_tail + (size_t)bank * 2 * HEAD_DIM;
        const int end_pos = start_pos + accepted_count;
        const int r_last = commit_rows[accepted_count - 1];
        for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
            if ((end_pos & 1) == 0) {
                if (accepted_count >= 2) {
                    const int r_prev = commit_rows[accepted_count - 2];
                    kt[HEAD_DIM + d] = pcv[(size_t)r_prev * HEAD_DIM + d];
                    st[HEAD_DIM + d] = pcg[(size_t)r_prev * HEAD_DIM + d];
                } else {
                    kt[HEAD_DIM + d] = kt[d];
                    st[HEAD_DIM + d] = st[d];
                }
                kt[d] = 0.f;
                st[d] = -1e30f;
            } else {
                kt[d] = pcv[(size_t)r_last * HEAD_DIM + d]; kt[HEAD_DIM + d] = 0.f;
                st[d] = pcg[(size_t)r_last * HEAD_DIM + d]; st[HEAD_DIM + d] = -1e30f;
            }
        }
    }
}

// The stock short ratio-one compressor projects BF16 directly. Its observed
// reduction rounds sixteen consecutive K=320 partials to BF16. Use the same
// layout for every captured width, including tree suffixes and partial tiles.
// The existing ratio-one pooling step rounds the final FP32 sum before RMS.
__global__ void k_comp_ratio1_k320(const __nv_bfloat16 * __restrict__ x,
                                   const __nv_bfloat16 * __restrict__ w,
                                   float * __restrict__ cval, int rows) {
    constexpr int K = 320, R = 8;
    static_assert(HIDDEN_DIM == 16*K && HEAD_DIM % 8 == 0);
    const int n = blockIdx.x*8 + (threadIdx.x >> 5);
    const int row = blockIdx.y*R;
    const int lane = threadIdx.x & 31;
    float sum = 0.f;
    #pragma unroll 1
    for (int start = 0; start < HIDDEN_DIM; start += K) {
        float part[R] = {};
        // As in the small BF16 projection, each lane loads eight adjacent
        // columns. Lanes 0..7 also contribute the final 64 columns.
        #pragma unroll
        for (int k = lane*8; k < K; k += 256) {
            const uint4 weights = __ldg(reinterpret_cast<const uint4*>(
                w + size_t(n)*HIDDEN_DIM + start + k));
            const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&weights);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row+r >= rows) continue;
                const uint4 input = __ldg(reinterpret_cast<const uint4*>(
                    x + size_t(row+r)*HIDDEN_DIM + start + k));
                const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&input);
                float dot = 0.f;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 a = __bfloat1622float2(wb[p]);
                    const float2 b = __bfloat1622float2(xb[p]);
                    dot = __fadd_rn(dot, __fadd_rn(a.x*b.x, a.y*b.y));
                }
                part[r] = __fadd_rn(part[r], dot);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row+r >= rows) continue;
            float v = part[r];
            #pragma unroll
            for (int off = 16; off; off >>= 1)
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
            if (lane == r)
                sum = __fadd_rn(sum, __bfloat162float(__float2bfloat16_rn(v)));
        }
    }
    if (lane < R && row+lane < rows)
        cval[size_t(row+lane)*HEAD_DIM+n] = sum;
}

template <typename OutT>
__global__ void k_small_bf16_gemm(const __nv_bfloat16 * __restrict__ A,
                                  const __nv_bfloat16 * __restrict__ W,
                                  OutT * __restrict__ C,
                                  int M, int N, int K, float alpha) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.f;
    const uint4 *wrow = reinterpret_cast<const uint4 *>(W + (size_t)n * K);
    const int chunks = K >> 3;
    for (int c = lane; c < chunks; c += 32) {
        uint4 wv = __ldg(wrow + c);
        const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 p = __bfloat1622float2(wb[i]);
            wf[2 * i] = p.x;
            wf[2 * i + 1] = p.y;
        }
        for (int m = 0; m < M; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4 *>(A + (size_t)m * K) + c);
            const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(xb[i]);
                s += wf[2 * i] * p.x + wf[2 * i + 1] * p.y;
            }
            acc[m] += s;
        }
    }
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) {
            float outv = v * alpha;
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(size_t)m * N + n] = __float2bfloat16_rn(outv);
            else
                C[(size_t)m * N + n] = outv;
        }
    }
}

// Fused split + RMSNorm for [M, 1792] = [qr (1280); kv (512)], plus fused KV RoPE + E4M3(UE8M0) grid
// rounding + saved_rings write when step != nullptr (eliminating 160 launches + 10.2 MB ring copies/step!)
__global__ void k_split_norm_qkv(const __nv_bfloat16 * __restrict__ qkv,
                                 const __nv_bfloat16 * __restrict__ q_norm,
                                 const __nv_bfloat16 * __restrict__ kv_norm,
                                 __nv_bfloat16 * __restrict__ qr_out,
                                 __nv_bfloat16 * __restrict__ kv_out,
                                 __nv_bfloat16 * __restrict__ saved_rings,
                                 const float * __restrict__ freq,
                                 const DeviceStepState * __restrict__ step,
                                 int layer_id, int M,
                                 int packet_units = Q_LORA_RANK + HEAD_DIM,
                                 float *packet_iw = nullptr, float *packet_cv = nullptr,
                                 float *packet_cg = nullptr, int index_rank = -1) {
    const int row = blockIdx.x;
    const int is_kv = blockIdx.y; // 0 = qr (1280), 1 = kv (512)
    if (row >= M) return;
    const int dim = is_kv ? HEAD_DIM : Q_LORA_RANK;
    const __nv_bfloat16 *src = qkv + (size_t)row * packet_units + (is_kv ? Q_LORA_RANK : 0);
    // The same CTA that consumes K copies that row's exact index weights
    // and optional compressor inputs. No arithmetic or conversion here.
    if (is_kv && packet_iw) {
        auto *p = reinterpret_cast<const uint4*>(src+HEAD_DIM);
        int t = threadIdx.x;
        if (t < INDEX_HEADS/4 && (index_rank < 0 || row%4 == index_rank)) {
            int j = index_rank < 0 ? row : row/4;
            reinterpret_cast<uint4*>(packet_iw)[size_t(j)*(INDEX_HEADS/4)+t] = p[t];
        }
        if (packet_cv && t < HEAD_DIM/4) {
            reinterpret_cast<uint4*>(packet_cv)[size_t(row)*(HEAD_DIM/4)+t] = p[INDEX_HEADS/4+t];
            if (packet_cg)
                reinterpret_cast<uint4*>(packet_cg)[size_t(row)*(HEAD_DIM/4)+t] =
                    p[INDEX_HEADS/4+HEAD_DIM/4+t];
        }
    }

    const __nv_bfloat16 *w   = is_kv ? kv_norm : q_norm;
    __nv_bfloat16 *dst       = (is_kv ? kv_out : qr_out) + (size_t)row * dim;
    float sum = 0.f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        float v = __bfloat162float(src[j]);
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float ws[8];
    __shared__ float s_kv_f[HEAD_DIM];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? ws[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) ws[0] = rsqrtf(t / (float)dim + 1e-20f);
    }
    __syncthreads();
    const float inv = ws[0];
    if (!is_kv || !step) {
        for (int j = threadIdx.x; j < dim; j += 256) {
            dst[j] = __float2bfloat16(__bfloat162float(src[j]) * inv * __bfloat162float(w[j]));
        }
        return;
    }
    // Decode/Tree-Verify fused KV path: RMSNorm -> BF16 round -> RoPE tail64 -> E4M3(UE8M0) grid -> kv_out & saved_rings
    for (int j = threadIdx.x; j < HEAD_DIM; j += 256) {
        __nv_bfloat16 b = __float2bfloat16(__bfloat162float(src[j]) * inv * __bfloat162float(w[j]));
        s_kv_f[j] = __bfloat162float(b);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int i = threadIdx.x;
        const int pos = step->positions[row];
        const float *t = freq + (size_t)pos * 64;
        const float c = t[2 * i];
        const float sn = t[2 * i + 1];
        const int base = HEAD_DIM - 64 + 2 * i;
        const float re = s_kv_f[base + 0];
        const float im = s_kv_f[base + 1];
        s_kv_f[base + 0] = __bfloat162float(__float2bfloat16(re * c - im * sn));
        s_kv_f[base + 1] = __bfloat162float(__float2bfloat16(re * sn + im * c));
    }
    __syncthreads();
    __nv_bfloat16 *sav = (saved_rings && layer_id < NUM_LAYERS)
        ? (saved_rings + ((size_t)layer_id * MAX_VERIFY_ROWS + row) * HEAD_DIM)
        : nullptr;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int col = (pass * 8 + wid) * 32 + lane;
        const float val = s_kv_f[col];
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
        const float sf = ue8m0_to_float(ue);
        const float qv = fminf(fmaxf(val / sf, -448.f), 448.f);
        const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        const __half hv = __half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
        const __nv_bfloat16 qb = __float2bfloat16(__half2float(hv) * sf);
        dst[col] = qb;
        if (sav) sav[col] = qb;
    }
}

// Fused inverse RoPE (last 64 dims) + block-32 E4M3(UE8M0) grid rounding on d_attn_out_ [M, heads, 512]
__global__ void k_inv_rope_fp8_grid(__nv_bfloat16 * __restrict__ x,
                                    const float * __restrict__ freq,
                                    int M, int heads, int start_pos,
                                    const int32_t * __restrict__ d_positions) {
    const long long total_blocks = (long long)M * heads * (HEAD_DIM / 32);
    const long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int rh = (int)(wg >> 4); // row * heads + head
    const int kb = (int)(wg & 15); // 0..15 (32-elem block along HEAD_DIM=512)
    const int col = kb * 32 + lane;
    float val = __bfloat162float(x[(size_t)rh * HEAD_DIM + col]);
    if (kb >= 14) {
        const int row = rh / heads;
        const int pos = d_positions ? d_positions[row] : (start_pos + row);
        const int pair_i = (col - (HEAD_DIM - 64)) >> 1;
        const float *t = freq + (size_t)pos * 64;
        const float c = t[2 * pair_i];
        const float s_val = -t[2 * pair_i + 1]; // inverse RoPE
        const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        const float rot = (lane & 1) ? (partner * s_val + val * c) : (val * c - partner * s_val);
        val = __bfloat162float(__float2bfloat16(rot));
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const float sf = ue8m0_to_float(ue);
    const float qv = fminf(fmaxf(val / sf, -448.f), 448.f);
    const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    const __half hv = __half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
    x[(size_t)rh * HEAD_DIM + col] = __float2bfloat16(__half2float(hv) * sf);
}

// Fused inverse-RoPE + direct block-32 E4M3(UE8M0) activation quantization into Fp8GemmWorkspace buffers,
// eliminating 12.1 GB of redundant BF16 DRAM bounce on 4K prefill and 40 quantize_act launches per decode graph!
__global__ void k_inv_rope_to_fp8_act(const __nv_bfloat16 * __restrict__ x,
                                      uint8_t * __restrict__ out_fp8,
                                      uint8_t * __restrict__ out_scale,
                                      const float * __restrict__ freq,
                                      int M, int heads, int start_pos,
                                      const int32_t * __restrict__ d_positions, bool precise) {
    const long long total_blocks = (long long)M * heads * (HEAD_DIM / 32);
    const long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int rh = (int)(wg >> 4); // row * heads + head
    const int kb = (int)(wg & 15); // 0..15
    const int col = kb * 32 + lane;
    float val = __bfloat162float(x[(size_t)rh * HEAD_DIM + col]);
    if (kb >= 14) {
        const int row = rh / heads;
        const int pos = d_positions ? d_positions[row] : (start_pos + row);
        const int pair_i = (col - (HEAD_DIM - 64)) >> 1;
        const float *t = freq + (size_t)pos * 64;
        const float c = t[2 * pair_i];
        const float s_val = -t[2 * pair_i + 1];
        const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        const float rot = precise
            ? __fmaf_rn(val,c,__fmul_rn(partner,(lane&1) ? s_val : -s_val))
            : (lane & 1) ? (partner * s_val + val * c) : (val * c - partner * s_val);
        val = __bfloat162float(__float2bfloat16(rot));
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const float inv_s = 1.0f / ue8m0_to_float(ue);
    const float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
    out_fp8[(size_t)rh * HEAD_DIM + col] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) out_scale[wg] = ue;
}

// 4-warp cooperative small-N BF16 GEMM (2 output rows per 256-thread CTA, 128 threads/row),
// eliminating 46 multi-kernel cuBLAS launches from decode graphs (idx_weights_proj N=32, idx_wk N=128).
template <typename OutT>
__global__ void k_small_bf16_gemm_coop4(const __nv_bfloat16 * __restrict__ A,
                                        const __nv_bfloat16 * __restrict__ W,
                                        OutT * __restrict__ C,
                                        int M, int N, int K, float alpha,
                                        const DeviceStepState * __restrict__ skip_step = nullptr,
                                        int skip_max_sp = -1) {
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;           // 0..7
    const int lane = tid & 31;
    const int sub_row = wid >> 2;       // 0 or 1
    const int sub_warp = wid & 3;       // 0..3
    const int rtid = sub_warp * 32 + lane; // 0..127
    const int n = blockIdx.x * 2 + sub_row;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.f;

    if (n < N) {
        const uint4 *wrow = reinterpret_cast<const uint4 *>(W + (size_t)n * K);
        const int chunks = K >> 3;
        for (int c = rtid; c < chunks; c += 128) {
            uint4 wv = __ldcs(wrow + c);
            const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
            float wf[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(wb[i]);
                wf[2 * i] = p.x;
                wf[2 * i + 1] = p.y;
            }
            for (int m = 0; m < M; ++m) {
                uint4 xv = __ldg(reinterpret_cast<const uint4 *>(A + (size_t)m * K) + c);
                const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
                float s = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 p = __bfloat1622float2(xb[i]);
                    s += wf[2 * i] * p.x + wf[2 * i + 1] * p.y;
                }
                acc[m] += s;
            }
        }
    }

    __shared__ float s_red[2][4][16];
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_red[sub_row][sub_warp][m] = v;
    }
    __syncthreads();
    if (sub_warp == 0 && lane < M && n < N) {
        float sum = s_red[sub_row][0][lane] + s_red[sub_row][1][lane] +
                    s_red[sub_row][2][lane] + s_red[sub_row][3][lane];
        float outv = sum * alpha;
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
            C[(size_t)lane * N + n] = __float2bfloat16_rn(outv);
        else
            C[(size_t)lane * N + n] = outv;
    }
}

// Fused RoPE tail64 + block-32 FP4(UE8M0) inplace grid rounding for Indexer queries d_iq_ [M, 32, 128].
__global__ void k_iq_rope_fp4_fused(__nv_bfloat16 * __restrict__ iq,
                                    const float * __restrict__ freq,
                                    int M, int start_pos,
                                    const DeviceStepState * __restrict__ step,
                                    int skip_max_sp, int row_step, V2RowPos rp) {
    if (step && step->start_pos <= skip_max_sp) return;
    const long long total_groups = (long long)M * INDEX_HEADS * (INDEX_HEAD_DIM / 32);
    const long long wg = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const int kb = (int)(wg & 3);       // 0..3 (cols kb*32 .. kb*32+31 within 128-dim head)
    const int rh = (int)(wg >> 2);      // 0 .. M*INDEX_HEADS - 1
    const int r  = rh / INDEX_HEADS;
    const size_t idx = (size_t)rh * INDEX_HEAD_DIM + kb * 32 + lane;
    float val = __bfloat162float(iq[idx]);
    if (kb >= 2) {
        const int pos = step ? step->positions[r] : rp.pos(r);
        const int pair_i = (kb - 2) * 16 + (lane >> 1); // 0..31
        const float *t = freq + (size_t)pos * 64;
        const float c = t[2 * pair_i];
        const float sn = t[2 * pair_i + 1];
        const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        const float rot = (lane & 1) ? (partner * sn + val * c) : (val * c - partner * sn);
        val = __bfloat162float(__float2bfloat16(rot));
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
    const float scale = nsa_detail::nsa_ue8m0_ceil_scale(amax);
    iq[idx] = __float2bfloat16(nsa_detail::nsa_e2m1_round(val / scale) * scale);
}

static inline cudaError_t gemm_bf16_f32(cublasHandle_t h, const __nv_bfloat16 *A, const __nv_bfloat16 *W,
                                        float *C, int M, int N, int K, float alpha, cudaStream_t s,
                                        const DeviceStepState *skip_step = nullptr, int skip_max_sp = -1) {
    if (wide_verify_dispatch && M > 16) {
        cudaError_t e = gemm_bf16_f32(h, A, W, C, 16, N, K, alpha, s, skip_step, skip_max_sp);
        if (e != cudaSuccess) return e;
        return gemm_bf16_f32(h, A + 16 * K, W, C + 16 * N, M - 16, N, K, alpha, s, skip_step, skip_max_sp);
    }
    if (M <= 24 && alpha == 1.0f && !skip_step && K == HIDDEN_DIM && (N & 7) == 0) {
        if (const auto* bx = w70_lookup_bf16x_attn(W)) {
            if (bx->E == N && bx->K == K)
                return v2_router_bf16x::route_logits(A, *bx, C, M, s);
        }
    }
    if (M <= 16 && (K & 7) == 0) {
        if (w54::try_bf16_mma_gemv<float>(A, W, C, M, N, K, alpha, s, skip_step, skip_max_sp))
            return cudaGetLastError();
        if (M <= 8 && N >= 256 && !skip_step) {
            cudaError_t le = launch_small_bf16_gemm_staged<float>(A, W, C, M, N, K, alpha, s);
            if (le == cudaSuccess) return cudaGetLastError();
            if (le != cudaErrorInvalidValue) return le;
        }
        if (N >= 256 && !skip_step) {
            k_small_bf16_gemm<float><<<(N + 7) / 8, 256, 0, s>>>(A, W, C, M, N, K, alpha);
        } else {
            k_small_bf16_gemm_coop4<float><<<(N + 1) / 2, 256, 0, s>>>(
                A, W, C, M, N, K, alpha, skip_step, skip_max_sp);
        }
        return cudaGetLastError();
    }
    cublasSetStream(h, s);
    float beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                     W, CUDA_R_16BF, K, A, CUDA_R_16BF, K,
                                     &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}
static inline cudaError_t gemm_bf16_bf16(cublasHandle_t h, const __nv_bfloat16 *A, const __nv_bfloat16 *W,
                                         __nv_bfloat16 *C, int M, int N, int K, cudaStream_t s) {
    if (wide_verify_dispatch && M > 16) {
        cudaError_t e = gemm_bf16_bf16(h, A, W, C, 16, N, K, s);
        if (e != cudaSuccess) return e;
        return gemm_bf16_bf16(h, A + 16 * K, W, C + 16 * N, M - 16, N, K, s);
    }
    if (M <= 16 && (K & 7) == 0) {
        if (w54::try_bf16_mma_gemv<__nv_bfloat16>(A, W, C, M, N, K, 1.0f, s))
            return cudaGetLastError();
        if (M <= 8 && N >= 256) {
            cudaError_t le = launch_small_bf16_gemm_staged<__nv_bfloat16>(A, W, C, M, N, K, 1.0f, s);
            if (le == cudaSuccess) return cudaGetLastError();
            if (le != cudaErrorInvalidValue) return le;
        }
        if (N >= 256) {
            k_small_bf16_gemm<__nv_bfloat16><<<(N + 7) / 8, 256, 0, s>>>(A, W, C, M, N, K, 1.0f);
        } else {
            k_small_bf16_gemm_coop4<__nv_bfloat16><<<(N + 1) / 2, 256, 0, s>>>(A, W, C, M, N, K, 1.0f);
        }
        return cudaGetLastError();
    }
    cublasSetStream(h, s);
    float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                     W, CUDA_R_16BF, K, A, CUDA_R_16BF, K,
                                     &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

// Fixed 2048-row blocked BF16 GEMMs used by V2 A/B slices so each row's
// cuBLAS reduction is bit-identical to the single-pass full-row panel without
// 256-row launch overhead.
static inline cudaError_t gemm_bf16_f32_v2(cublasHandle_t h, const __nv_bfloat16 *A, const __nv_bfloat16 *W,
                                           float *C, int M, int N, int K, float alpha, cudaStream_t s) {
    // 2048-row panels match the single-pass V2 prefill layout (loc_rows=4096)
    // and halve cuBLAS launch overhead. Fall back to 256-row panels for other
    // row counts so A/B-sliced and single-pass shapes stay bit-identical.
    const int step = (M >= 2048 && (M % 2048) == 0) ? 2048 : 256;
    for (int first = 0; first < M; first += step) {
        const int cnt = M - first < step ? M - first : step;
        cudaError_t e = gemm_bf16_f32(h, A + (size_t)first * K, W,
                                      C + (size_t)first * N, cnt, N, K, alpha, s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}
static inline cudaError_t gemm_bf16_bf16_v2(cublasHandle_t h, const __nv_bfloat16 *A, const __nv_bfloat16 *W,
                                            __nv_bfloat16 *C, int M, int N, int K, cudaStream_t s) {
    const int step = (M >= 2048 && (M % 2048) == 0) ? 2048 : 256;
    for (int first = 0; first < M; first += step) {
        const int cnt = M - first < step ? M - first : step;
        cudaError_t e = gemm_bf16_bf16(h, A + (size_t)first * K, W,
                                       C + (size_t)first * N, cnt, N, K, s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

__global__ void k_pack_attn_sp(const __nv_bfloat16 *qkv, const float *iw,
                              const float *cv, const float *cg, __nv_bfloat16 *dst, int units) {
    const int row = blockIdx.x;
    constexpr int nq = (Q_LORA_RANK+HEAD_DIM)/8;
    auto *out = reinterpret_cast<uint4*>(dst + size_t(row)*units);
    auto *in = reinterpret_cast<const uint4*>(qkv) + size_t(row)*nq;
    int t = threadIdx.x;
    if (t<nq) out[t] = in[t];
    if (t<INDEX_HEADS/4)
        out[nq+t] = reinterpret_cast<const uint4*>(iw)[size_t(row)*(INDEX_HEADS/4)+t];
    if (cv && t<HEAD_DIM/4) {
        out[nq+INDEX_HEADS/4+t] = reinterpret_cast<const uint4*>(cv)[size_t(row)*(HEAD_DIM/4)+t];
        if (cg) out[nq+INDEX_HEADS/4+HEAD_DIM/4+t] =
            reinterpret_cast<const uint4*>(cg)[size_t(row)*(HEAD_DIM/4)+t];
    }
}

cudaError_t NsaMhcState::pack_attn_sp(const LayerAttnWeights &a, Fp8GemmWorkspace &ws,
                                      __nv_bfloat16 *x, uint8_t *compact,
                                      __nv_bfloat16 *tmp, int n, int k,
                                      const void *&send, cudaStream_t s) {
    // This uses the independent private wire workspace. It must not mutate
    // the compute stream's Lt handle, packed scales or current layer data.
    constexpr int nq = Q_LORA_RANK + HEAD_DIM;
    if (!x || !compact || !tmp || n <= 0 || n > 32768 || k < n/4 || k > (n+3)/4 ||
        !a.wqkv_a.weight || a.wqkv_a.rows != nq || a.wqkv_a.cols != HIDDEN_DIM ||
        (a.has_compressor && !a.has_indexer) ||
        (a.has_compressor && (a.compress_ratio==2) != bool(a.comp_wgate)) ||
        sp_attn_units(a) > HIDDEN_DIM)
        return cudaErrorInvalidValue;
    if (!k) { send = compact; return cudaSuccess; }
    auto *qkv = reinterpret_cast<__nv_bfloat16*>(compact);
    auto e = ws.gemm_bf16_out(x,a.wqkv_a,qkv,k,s);
    if (e != cudaSuccess) return e;
    send = qkv;
    if (!a.has_indexer) return cudaSuccess;
    static_assert(2*nq + 4*INDEX_HEADS*4 <= HIDDEN_DIM + HIDDEN_DIM/32);
    auto *iw = reinterpret_cast<float*>(qkv+size_t(k)*nq);
    // Keep the established reduction size for aligned panels. For a
    // short tail use at most n scratch rows, even on the last rank.
    const int block = std::min(4096,n);
    const __nv_bfloat16 *iw_x = x;
    if (k != block) {
        e = cudaMemcpyAsync(tmp,x,size_t(k)*HIDDEN_DIM*2,cudaMemcpyDeviceToDevice,s);
        if (e != cudaSuccess) return e;
        e = cudaMemsetAsync(tmp+size_t(k)*HIDDEN_DIM,0,size_t(block-k)*HIDDEN_DIM*2,s);
        if (e != cudaSuccess) return e;
        iw_x = tmp;
    }
    e = gemm_bf16_f32(ws.cublas(),iw_x,a.idx_weights_proj,iw,block,INDEX_HEADS,HIDDEN_DIM,
                      1.f/64.f,s);
    if (e != cudaSuccess) return e;
    float *cv=nullptr, *cg=nullptr;
    if (a.has_compressor) {
        cv = reinterpret_cast<float*>(tmp);
        e = gemm_bf16_f32(ws.cublas(),x,a.comp_wkv,cv,k,HEAD_DIM,HIDDEN_DIM,1.f,s);
        if (e != cudaSuccess) return e;
        if (a.comp_wgate) {
            cg = cv + size_t(k)*HEAD_DIM;
            e = gemm_bf16_f32(ws.cublas(),x,a.comp_wgate,cg,k,HEAD_DIM,HIDDEN_DIM,1.f,s);
            if (e != cudaSuccess) return e;
        }
    }
    k_pack_attn_sp<<<k,256,0,s>>>(qkv,iw,cv,cg,x,sp_attn_units(a));
    send=x;
    return cudaGetLastError();
}

// Each SP panel and each cropped suffix starts on a multiple of four.
// The same compact row j must drive IQ RoPE, page bounds and both selectors.
struct IndexPanel {
    int first, count, step, rank, mask_bytes;
    V2RowPos rp{};
    static IndexPanel make(int start, int n, int max_seq, int rank = -1, int end = 0) {
        if (rank < 0) return {start,n,1,0,candidate_stride(max_seq)};
        return {start+rank,(n+3-rank)/4,4,rank,sp_mask_bytes(end)};
    }
};
static __host__ __device__ inline bool impl_rank_map_balanced(const IndexPanel& p) {
    return !p.rp.active;
}

template<int Width, class T>
__global__ void k_index_owned(const T *src, T *dst, int rank) {
    const int j = blockIdx.x;
    constexpr int words = Width * sizeof(T) / sizeof(uint4);
    for (int t=threadIdx.x; t<words; t+=blockDim.x)
        reinterpret_cast<uint4*>(dst)[j*words+t] =
            reinterpret_cast<const uint4*>(src)[(4*j+rank)*words+t];
}

// Only used with local projection disabled. cuBLAS can change its FP32
// reduction even between columns of one short panel. Preserve both shape
// and column positions, then compact the 32 weights for the owned queries.
static cudaError_t unprojected_index_weights(Fp8GemmWorkspace& ws, const __nv_bfloat16 *x,
        const __nv_bfloat16 *weight, float *full, float *local, int n, IndexPanel panel, cudaStream_t s) {
    auto e = gemm_bf16_f32(ws.cublas(),x,weight,full,n,INDEX_HEADS,HIDDEN_DIM,1.f/64.f,s);
    if (e != cudaSuccess) return e;
    k_index_owned<INDEX_HEADS><<<panel.count,32,0,s>>>(full,local,panel.rank);
    return cudaGetLastError();
}

static cudaError_t project_index_query(Fp8GemmWorkspace& ws, const Fp8Block32Mat& w,
        const __nv_bfloat16 *qr, __nv_bfloat16 *compact, __nv_bfloat16 *iq,
        IndexPanel panel, const DeviceStepState *step, int skip_max_sp, cudaStream_t s,
        bool qr_prequant = false) {
    if (panel.step == 1) {
        if (!qr_prequant) {
            // Wave 17: DEC_FP4 fused wq_b (and any fused BF16 GEMM) no longer
            // leaves the quantized QR rows in the workspace activation buffers.
            // Quantize qr explicitly so the reused GEMM never reads stale
            // (e.g. Engram K=6144) activations/scales at long context.
            cudaError_t qe = ws.quantize_act(qr, ws.act_fp8_buf(), ws.act_scale_buf(),
                                             panel.count, Q_LORA_RANK, s);
            if (qe != cudaSuccess) return qe;
        }
        return ws.gemm_bf16_out_reuse_if_needed(w,iq,panel.count,step,skip_max_sp,s);
    }
    // Q-B already consumed all QR rows. Reuse the now dead QKV-A buffer.
    k_index_owned<Q_LORA_RANK><<<panel.count,160,0,s>>>(qr,compact,panel.rank);
    return ws.gemm_bf16_out(compact,w,iq,panel.count,s);
}

static cudaError_t select_index_rows(IndexPanel panel, int layer_id, int ratio, int max_seq,
        const DeviceStepState *step, const __nv_bfloat16 *iq, const float *iw,
        const __nv_bfloat16 *ik, const __nv_bfloat16 *prov, float *scores, size_t score_words,
        uint8_t *candidate, int32_t *topk, bool index_bound, void *scratch, size_t scratch_bytes,
        cudaStream_t s) {
    const int n = panel.count, first = panel.first;
    const bool sharded = panel.step == 4;
    const bool source = layer_id == CANDIDATE_SOURCE_L;
    const bool later = layer_id > CANDIDATE_SOURCE_L;
    const bool use_map = !impl_rank_map_balanced(panel);
    IndexRows rows{};
    rows.step = panel.step;
    rows.mask_pitch = use_map ? panel.mask_bytes : panel.mask_bytes * (later ? panel.step : 1);
    if (use_map) {
        rows.rp = panel.rp;
        rows.rp.active = 1;
    }
    const int last_pos = rows.rp.active ? rows.rp.pos(n-1) : (first+(n-1)*panel.step);
    const int last_vis = std::min(max_seq,(last_pos+1)/ratio);
    // The kernels use max_seq as the score pitch and visibility clamp.
    // All rows in this panel fit in the last visible prefix. Mask pitch
    // is independent of that prefix, including when L20 runs in two parts.
    const int pitch = sharded ? std::max(1,last_vis) : max_seq;
    const int cap = sharded ? std::min(size_t(n),(score_words/pitch) & ~size_t(3)) : 256;
    if (cap < 1) return cudaErrorInvalidValue;
    if (later && !use_map) candidate += size_t(panel.rank)*panel.mask_bytes;
    if (sharded && source) {
        // Initialize padding and invisible suffixes before transmitting them.
        auto e = cudaMemsetAsync(candidate,0,size_t(n)*panel.mask_bytes,s);
        if (e != cudaSuccess) return e;
    }
    const int npages = (last_vis + NSA_PAGE - 1)/NSA_PAGE;
    const bool tc = !step && (sharded || n > 16);
    const bool screen = tc && index_bound && !source && last_vis >= NSA_SEED &&
        size_t(npages)*(sizeof(PageEnvelope)+cap) <= scratch_bytes;
    auto *pages = static_cast<PageEnvelope*>(scratch);
    auto *reject = screen ? reinterpret_cast<uint8_t*>(pages+npages) : nullptr;
    if (screen) k_page_envelopes<<<npages,128,0,s>>>(ik,pages,last_vis);
    for (int r0=0; r0<n; r0+=cap) {
        const int tile = std::min(n-r0,cap);
        const int tile_last = rows.rp.active ? rows.rp.pos(r0+tile-1) : (first+(r0+tile-1)*panel.step);
        const int vis = std::min(max_seq,(tile_last+1)/ratio);
        if (step || vis > INDEX_TOPK) {
            const bool prune = later && ratio==1 && max_seq > CANDIDATE_LIMIT &&
                               (step || vis > CANDIDATE_LIMIT);
            auto score = [&](auto masked) {
                constexpr bool mask = decltype(masked)::value;
                if (tc) {
                    const dim3 grid((tile+3)/4,16);
                    if (screen && vis >= NSA_SEED)
                        launch_page_scores<mask>(grid,iq,iw,ik,scores,tile,r0,pitch,first,ratio,
                                                 candidate,pages,reject,npages,s,rows);
                    else
                        k_index_scores_tc4_prefill<mask><<<grid,256,0,s>>>(
                            iq,iw,ik,scores,tile,r0,pitch,first,ratio,candidate,nullptr,0,rows);
                } else {
                    // Wave 22-B: for step/verify the host `vis` is derived from
                    // panel-relative positions (0..M-1) and is always tiny, so
                    // the old grid_y clamped to 32 blocks per row (each warp
                    // serialized up to 32 keys). Size the grid from the actual
                    // SM count so all resident CTA slots are filled; key->warp
                    // assignment changes but every key keeps identical math.
                    int grid_y;
                    if (step) {
                        static const int sms = []() {
                            int dev = 0, n = 0;
                            if (cudaGetDevice(&dev) == cudaSuccess &&
                                cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
                                return n;
                            return 0;
                        }();
                        const int target = (sms > 0 ? sms * 5 : 240) / std::max(1, tile);
                        grid_y = std::min(512, std::max(32, target));
                    } else {
                        grid_y = std::min(256, std::max(32, vis / 32));
                    }
                    w22idx::W22Rows wr{};
                    wr.step = rows.step; wr.mask_pitch = rows.mask_pitch; wr.rp = rows.rp;
                    w22idx::k_index_scores_w22<mask, 8><<<dim3(tile, grid_y), 128, 0, s>>>(
                        iq,iw,ik,prov,scores,tile,r0,pitch,first,ratio,step,candidate,wr);
                }
            };
            if (prune) score(std::true_type{});
            else score(std::false_type{});
            if (source)
                k_candidate_mask<<<tile,128,0,s>>>(scores,candidate,tile,r0,pitch,first,ratio,step,rows);
        }
        {
            w22idx::W22Rows wr{};
            wr.step = rows.step; wr.mask_pitch = rows.mask_pitch; wr.rp = rows.rp;
            w22idx::k_topk_row_w22<16><<<tile,512,0,s>>>(
                scores,candidate,topk,tile,r0,pitch,first,ratio,step,later,wr);
        }
    }
    return cudaGetLastError();
}

// The wire stream owns gpu_seq, including the preceding panel's reduction.
// sp_gather stages each slice tail-first, so both expansions can be in place.
static cudaError_t gather_index_rows(const NsaMhcState::SpIndex& sp, cudaStream_t compute,
        int n, int32_t *topk, uint8_t *candidate, int mask_bytes) {
    auto e = cudaEventRecord(sp.ready,compute);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(sp.wire,sp.ready,0);
    if (e == cudaSuccess) e = sp.comm.allgather_rows(topk,topk,n,INDEX_TOPK*sizeof(int32_t),sp.wire);
    if (e == cudaSuccess && mask_bytes)
        e = sp.comm.allgather_rows(candidate,candidate,n,mask_bytes,sp.wire);
    if (e == cudaSuccess) e = cudaEventRecord(sp.done,sp.wire);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(compute,sp.done,0);
    return e;
}

template <class ImplT>
static cudaError_t run_attention(ImplT *im, int layer_id, const __nv_bfloat16 *x,
                                 const LayerAttnWeights &attn, Fp8GemmWorkspace &ws,
                                 int start_pos, int M, const DeviceStepState *step,
                                 __nv_bfloat16 *out_partial, cudaStream_t s,
                                 Tp3RdmaComm *early_attn = nullptr, int row_offset = 0,
                                 bool keys_only = false,
                                 const uint8_t *qkv_fp8 = nullptr, const uint8_t *qkv_scale = nullptr,
                                 bool sp_projected = false, const NsaMhcState::SpIndex *sp_index = nullptr,
                                 const DecodeDirectTx *wo_b_dtx = nullptr) {
    if (sp_projected && (step || !x || qkv_fp8 || !attn.wqkv_a.weight || checkpoint_prefill || row_offset%4))
        return cudaErrorInvalidValue;
    if ((qkv_fp8 != nullptr) != (qkv_scale != nullptr) ||
        (qkv_fp8 && !attn.wqkv_a.weight) ||
        (!x && (!qkv_fp8 || attn.has_indexer || attn.has_compressor)))
        return cudaErrorInvalidValue;
    if (keys_only && (step || early_attn || layer_id < CANDIDATE_SOURCE_L))
        return cudaErrorInvalidValue;
    if (!im || M <= 0 || M > im->max_rows || row_offset < 0 || row_offset > im->max_rows - M ||
        (row_offset && (step || row_offset > start_pos ||
         (layer_id <= CANDIDATE_SOURCE_L && !sp_projected && row_offset % 4096))))
        return cudaErrorInvalidValue;
    // Earlier layers may process successive aligned 4096-row panels in
    // order, using absolute start_pos for the ring and compressor carry.
    // L20 writes in full chunk coordinates. The indexer and consumers must
    // agree on the same row even as later layers shrink the active suffix.
    if (sp_index && (im->tp_size != 4 || step || checkpoint_prefill || early_attn || row_offset%4 ||
                     M < 32 || sp_index->chunk_end > im->max_seq_len || start_pos+M > sp_index->chunk_end))
        return cudaErrorInvalidValue;
    const auto panel = IndexPanel::make(start_pos,M,im->max_seq_len,
        sp_index ? im->tp_rank : -1, sp_index ? sp_index->chunk_end : 0);
    auto* candidate_rows = im->d_cand_mask_ + size_t(row_offset) * panel.mask_bytes;
    auto* topk_rows = im->d_topk_idxs_ + size_t(row_offset) * INDEX_TOPK;
    // Project only live rows. Keep the original reduction grouping for
    // checkpoint math, including a possible cropped leading block.
    const int iw_prefix = checkpoint_prefill ? row_offset % 4096 : 0;
    auto* iw_rows = im->d_iw_ + size_t(iw_prefix) * INDEX_HEADS;
    auto project = [](int rows, auto launch) -> cudaError_t {
        if (!checkpoint_prefill) return launch(0,rows);
        constexpr int block = 4096;
        for (int first = 0; first < rows; first += block) {
            const int count = rows - first < block ? rows - first : block;
            cudaError_t status = launch(first, count);
            if (status != cudaSuccess) return status;
        }
        return cudaSuccess;
    };
    int heads = tp_heads_count(im->tp_rank, im->tp_size);
    int groups = tp_o_groups_count(im->tp_rank, im->tp_size);
    int bank = layer_kv_bank(layer_id);
    int ratio = attn.compress_ratio;
    const int skip_max_sp = (ratio > 0) ? ((INDEX_TOPK + 1) * ratio - 1 - M) : -1;
    const bool prefill_all_visible = (!step && ratio > 0 && start_pos <= skip_max_sp);
    const float *freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    __nv_bfloat16 *ring = im->cur_window_rings() + (size_t)layer_id * WINDOW_SIZE * HEAD_DIM;
    const int32_t *dpos = step ? reinterpret_cast<const int32_t *>(
        reinterpret_cast<const uint8_t *>(step) + offsetof(DeviceStepState, positions)) : nullptr;
    // Wave 18: decode ratio>0 layers fuse forward Q rotary into split and
    // inverse rotary + block-32 FP8 quant into merge (38 layers/step).
    const bool decode_fuse = (step != nullptr) && !im->canonical_attn && !checkpoint_prefill &&
        (ratio > 0 || (w55_attn_kill() && w44_sparse_mma_on() && w54_attn_fast())) &&
        M <= MAX_VERIFY_ROWS && im->d_attn_partial_m_ &&
        im->d_attn_partial_l_ && im->d_attn_partial_acc_;
    int32_t *grp_pos = reinterpret_cast<int32_t *>(im->d_og_);
    cudaError_t e;
    const bool w54_fuse_qr = w54_attn_fast() && step != nullptr && !checkpoint_prefill &&
        !sp_projected && M <= 64 && attn.wqkv_a.weight &&
        !(attn.dec_fp4 && attn.dec_fp4->active);
    // Wave 70: Backport W66_ATTN_OV overlapping comp_wkv + comp_wgate + pool + rmsnorm +
    // idx_wk + idx_weights_proj on a side stream behind wqkv_a -> split -> wq_b -> idx_wq_b.
    const bool do_comp_ov = w70_attn_ov_enabled() && step != nullptr && !checkpoint_prefill &&
        !sp_projected && !sp_index && !keys_only && ratio == 2 &&
        attn.has_compressor && attn.has_indexer && w54_attn_fast() &&
        M <= 16 && !im->canonical_attn && !(attn.dec_fp4 && attn.dec_fp4->active) &&
        attn.comp_wkv != nullptr && x != nullptr && bank >= 0 && bank < 3;
    cudaStream_t comp_s = s;
    cudaEvent_t ev_cfork = nullptr, ev_cdone = nullptr;
    if (do_comp_ov) {
        struct CompOvCtx { cudaStream_t st = nullptr; cudaEvent_t f = nullptr, d = nullptr; };
        static CompOvCtx ov;
        if (!ov.st) {
            cudaStreamCreateWithFlags(&ov.st, cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&ov.f, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ov.d, cudaEventDisableTiming);
        }
        comp_s = ov.st; ev_cfork = ov.f; ev_cdone = ov.d;
        e = cudaEventRecord(ev_cfork, s); if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(comp_s, ev_cfork, 0); if (e != cudaSuccess) return e;
        __nv_bfloat16 *lb_ov = im->cur_prov_comp_kv(bank);
        __nv_bfloat16 *ik_ov = im->cur_prov_index_k(bank);
        e = gemm_bf16_f32(ws.cublas(), x, attn.comp_wkv, im->d_cval_, M, HEAD_DIM, HIDDEN_DIM, 1.f, comp_s);
        if (e != cudaSuccess) return e;
        if (attn.comp_wgate) {
            e = gemm_bf16_f32(ws.cublas(), x, attn.comp_wgate, im->d_cgate_, M, HEAD_DIM, HIDDEN_DIM, 1.f, comp_s);
            if (e != cudaSuccess) return e;
        }
        k_group_positions<<<(M + 127) / 128, 128, 0, comp_s>>>(grp_pos, M, ratio, start_pos, step);
        k_pool_comp_tree<<<dim3(M, (HEAD_DIM + 127) / 128), 128, 0, comp_s>>>(
            im->d_cval_, attn.comp_wgate ? im->d_cgate_ : nullptr, lb_ov,
            im->cur_kv_tail(), im->cur_score_tail(),
            im->cur_prov_cval(bank), im->cur_prov_cgate(bank), M, ratio, bank, step);
        nsa_detail::launch_rmsnorm_inplace(lb_ov, attn.comp_norm, M, HEAD_DIM, comp_s);
        if (attn.owns_index_k) {
            e = gemm_bf16_bf16(ws.cublas(), lb_ov, attn.idx_wk, ik_ov, M, INDEX_HEAD_DIM, HEAD_DIM, comp_s);
            if (e != cudaSuccess) return e;
            w51::finish_key<true>(true, ik_ov, attn.idx_k_norm, freq, grp_pos, M, comp_s);
        }
        w51::finish_key<false>(true, lb_ov, nullptr, freq, grp_pos, M, comp_s);
        e = gemm_bf16_f32(ws.cublas(), x, attn.idx_weights_proj, im->d_iw_, M, INDEX_HEADS, HIDDEN_DIM, 1.f / 64.f, comp_s, step, skip_max_sp);
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(ev_cdone, comp_s); if (e != cudaSuccess) return e;
    }
    if (attn.wqkv_a.weight && !checkpoint_prefill) {
        if (!sp_projected) {
            if (M <= 16 && attn.dec_fp4 && attn.dec_fp4->active) {
                e = qkv_fp8
                    ? v2_dec_fp4::dec_fp4_gemm_prequant_bf16_out(attn.dec_fp4->wqkv_a, qkv_fp8, qkv_scale, im->d_qkv_a_, M, 1, s)
                    : v2_dec_fp4::dec_fp4_gemm_bf16_out(attn.dec_fp4->wqkv_a, x, im->d_qkv_a_, M, 1, reinterpret_cast<__half*>(ws.act_fp8_buf()), s);
            } else {
                e = qkv_fp8 ? ws.gemm_prequant_bf16_out(qkv_fp8, qkv_scale, attn.wqkv_a, im->d_qkv_a_, M, s)
                            : ws.gemm_bf16_out(x, attn.wqkv_a, im->d_qkv_a_, M, s);
            }
            if (e != cudaSuccess) return e;
        }
        if (w54_fuse_qr) {
            if (w54::w66_split_fast_enabled())
                w54::k_split_norm_qkv_quant_fast_w66<<<dim3(M, 2), 320, 0, s>>>(
                    im->d_qkv_a_, attn.q_norm, attn.kv_norm, im->d_qr_,
                    ws.act_fp8_buf(), ws.act_scale_buf(), im->d_kv_,
                    im->cur_saved_rings(), freq, step, layer_id, M);
            else
                w54::k_split_norm_qkv_quant<<<dim3(M, 2), 256, 0, s>>>(
                    im->d_qkv_a_, attn.q_norm, attn.kv_norm, im->d_qr_,
                    ws.act_fp8_buf(), ws.act_scale_buf(), im->d_kv_,
                    im->cur_saved_rings(), freq, step, layer_id, M);
        } else {
            k_split_norm_qkv<<<dim3(M, 2), 256, 0, s>>>(
                sp_projected ? x : im->d_qkv_a_, attn.q_norm, attn.kv_norm, im->d_qr_, im->d_kv_,
                im->cur_saved_rings(), freq, step, layer_id, M,
                sp_projected ? NsaMhcState::sp_attn_units(attn) : Q_LORA_RANK + HEAD_DIM,
                sp_projected && attn.has_indexer ? iw_rows : nullptr,
                sp_projected && attn.has_compressor ? im->d_cval_ : nullptr,
                sp_projected && attn.comp_wgate ? im->d_cgate_ : nullptr,
                sp_index ? im->tp_rank : -1);
        }
    } else {
        e = ws.gemm_bf16_out(x, attn.wq_a, im->d_qr_, M, s); if (e != cudaSuccess) return e;
        e = ws.gemm_bf16_out_reuse(attn.wkv, im->d_kv_, M, s); if (e != cudaSuccess) return e;
        if (checkpoint_prefill) {
            checkpoint_math::normalize<Q_LORA_RANK>(im->d_qr_,attn.q_norm,im->d_qr_,M,s);
            checkpoint_math::normalize<HEAD_DIM>(im->d_kv_,attn.kv_norm,im->d_kv_,M,s);
        } else {
            nsa_detail::launch_rmsnorm_inplace(im->d_qr_, attn.q_norm, M, Q_LORA_RANK, s);
            nsa_detail::launch_rmsnorm_inplace(im->d_kv_, attn.kv_norm, M, HEAD_DIM, s);
        }
        if (step) {
            nsa_detail::launch_rope_tail64(im->d_kv_, freq, M, 1, HEAD_DIM, start_pos, 1, dpos, false, s, checkpoint_prefill!=nullptr);
            e = Fp8GemmWorkspace::quantize_inplace_fp8_grid(im->d_kv_, M, HEAD_DIM, s); if (e != cudaSuccess) return e;
            if (layer_id < NUM_LAYERS) {
                cudaMemcpyAsync(im->cur_saved_rings() + (size_t)layer_id * MAX_VERIFY_ROWS * HEAD_DIM,
                                im->d_kv_, (size_t)M * HEAD_DIM * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, s);
            }
        }
    }
    // QKV-A, Q-B and shared-expert FP8 GEMMs already consume all M.
    // Only the output projection was physically sliced for early transfer.
    const bool wide = !step && heads == 16 && im->full_wo &&
                      (M == 8192 || M == 16384 || M == 24576 || M == 32768);
    const bool fused = !step && M > 64 && heads == 16 &&
                       im->fuse_attn_fp8 && (!early_attn || wide);
    if (!keys_only) {
        if (M <= 16 && !checkpoint_prefill && attn.dec_fp4 && attn.dec_fp4->active)
            e = v2_dec_fp4::dec_fp4_gemm_bf16_out(attn.dec_fp4->wq_b, im->d_qr_, im->d_q_, M, 1, reinterpret_cast<__half*>(ws.act_fp8_buf()), s);
        else if (w54_fuse_qr)
            e = ws.gemm_bf16_out_reuse(attn.wq_b, im->d_q_, M, s);
        else
            e = ws.gemm_bf16_out(im->d_qr_, attn.wq_b, im->d_q_, M, s);
        if (e != cudaSuccess) return e;
        if (ratio > 0 && attn.has_indexer && !prefill_all_visible) {
            e = project_index_query(ws,attn.idx_wq_b,im->d_qr_,im->d_qkv_a_,im->d_iq_,
                                    panel,step,skip_max_sp,s,w54_fuse_qr);
            if (e != cudaSuccess) return e;
        }
        if (!fused && !decode_fuse) nsa_detail::launch_rope_tail64(im->d_q_, freq, M, heads, HEAD_DIM, start_pos, 1, dpos, false, s, checkpoint_prefill!=nullptr);
    }
    if (!step) {
        nsa_detail::launch_rope_tail64(im->d_kv_, freq, M, 1, HEAD_DIM, start_pos, 1, dpos, false, s, checkpoint_prefill!=nullptr);
        e = Fp8GemmWorkspace::quantize_inplace_fp8_grid(im->d_kv_, M, HEAD_DIM, s); if (e != cudaSuccess) return e;
        k_copy_ring<<<WINDOW_SIZE * HEAD_DIM / 256, 256, 0, s>>>(im->d_window_cat_, ring);
        k_ring_prepare<<<(M * HEAD_DIM + 255) / 256, 256, 0, s>>>(ring, im->d_window_cat_, im->d_kv_,
            im->cur_saved_rings(), M, start_pos, nullptr, layer_id);
    }
    __nv_bfloat16 *comp_kv = bank >= 0 ? im->cur_comp_kv(bank) : nullptr;
    __nv_bfloat16 *prov_comp_kv = (step && bank >= 0) ? im->cur_prov_comp_kv(bank) : nullptr;
    __nv_bfloat16 *prov_index_k = (step && bank >= 0) ? im->cur_prov_index_k(bank) : nullptr;
    __nv_bfloat16 *latent_buf = (step && bank >= 0) ? prov_comp_kv : im->d_latent_;
    __nv_bfloat16 *ik_buf     = (step && bank >= 0) ? prov_index_k : im->d_ik_;
    if (ratio > 0) {
        if (attn.has_compressor && !do_comp_ov) {
            if (!sp_projected) {
                if (ratio == 1 && (im->canonical_attn || checkpoint_prefill) && (step || M <= 16)) {
                    cudaError_t le = launch_comp_ratio1_k320_staged(x, attn.comp_wkv, im->d_cval_, M, s);
                    if (le == cudaSuccess) {
                        e = cudaGetLastError();
                    } else if (le == cudaErrorInvalidValue) {
                        k_comp_ratio1_k320<<<dim3(HEAD_DIM/8, (M+7)/8), 256, 0, s>>>(
                            x, attn.comp_wkv, im->d_cval_, M);
                        e = cudaGetLastError();
                    } else {
                        e = le;
                    }
                } else {
                    e = project(M, [&](int first, int count) {
                        return gemm_bf16_f32(ws.cublas(), x + size_t(first) * HIDDEN_DIM, attn.comp_wkv,
                                             im->d_cval_ + size_t(first) * HEAD_DIM, count, HEAD_DIM, HIDDEN_DIM, 1.f, s);
                    });
                }
                if (e != cudaSuccess) return e;
                if (ratio == 2 && attn.comp_wgate) {
                    e = project(M, [&](int first, int count) {
                        return gemm_bf16_f32(ws.cublas(), x + size_t(first) * HIDDEN_DIM, attn.comp_wgate,
                                             im->d_cgate_ + size_t(first) * HEAD_DIM, count, HEAD_DIM, HIDDEN_DIM, 1.f, s);
                    });
                    if (e != cudaSuccess) return e;
                }
            }
            k_group_positions<<<(M + 127) / 128, 128, 0, s>>>(grp_pos, M, ratio, start_pos, step);
            if (step) {
                float *pcv = (ratio == 2 && bank >= 0 && bank < 3) ? im->cur_prov_cval(bank) : nullptr;
                float *pcg = (ratio == 2 && bank >= 0 && bank < 3) ? im->cur_prov_cgate(bank) : nullptr;
                k_pool_comp_tree<<<dim3(M, (HEAD_DIM + 127) / 128), 128, 0, s>>>(
                    im->d_cval_, ratio == 2 ? im->d_cgate_ : nullptr, latent_buf,
                    im->cur_kv_tail(), im->cur_score_tail(), pcv, pcg, M, ratio, bank, step);
            } else {
                k_pool_comp_prefill_rows<<<dim3(M, (HEAD_DIM + 127) / 128), 128, 0, s>>>(
                    im->d_cval_, ratio == 2 ? im->d_cgate_ : nullptr, latent_buf,
                    im->cur_kv_tail(), im->cur_score_tail(), start_pos, M, ratio, bank);
                if (ratio == 2 && bank >= 0 && bank < 3) {
                    k_pool_comp_update_tail<<<(HEAD_DIM + 127) / 128, 128, 0, s>>>(
                        im->d_cval_, attn.comp_wgate ? im->d_cgate_ : nullptr,
                        im->cur_kv_tail(), im->cur_score_tail(), start_pos, M, bank);
                }
            }
            nsa_detail::launch_rmsnorm_inplace(latent_buf, attn.comp_norm, M, HEAD_DIM, s);
        }
        if (attn.has_indexer) {
            if (attn.owns_index_k && attn.has_compressor && !do_comp_ov) {
                e = project(M, [&](int first, int count) {
                    return gemm_bf16_bf16(ws.cublas(), latent_buf + size_t(first) * HEAD_DIM, attn.idx_wk,
                                          ik_buf + size_t(first) * INDEX_HEAD_DIM, count, INDEX_HEAD_DIM, HEAD_DIM, s);
                });
                if (e != cudaSuccess) return e;
                w51::finish_key<true>(step && w51_attn_fast(), ik_buf, attn.idx_k_norm, freq, grp_pos, M, s);
                if (!step) {
                    k_store_comp<<<(M * INDEX_HEAD_DIM + 255) / 256, 256, 0, s>>>(
                        ik_buf, im->cur_index_k(bank), M, ratio, INDEX_HEAD_DIM, start_pos, nullptr);
                    k_store_index_fp4<<<(M + 7) / 8, 256, 0, s>>>(
                        ik_buf, im->cur_index_nib(bank), im->cur_index_scale(bank),
                        M, ratio, start_pos);
                }
            }
            if (!keys_only && !prefill_all_visible) {
                const long long iq_groups = (long long)panel.count * INDEX_HEADS * (INDEX_HEAD_DIM / 32);
                k_iq_rope_fp4_fused<<<(int)((iq_groups + 7) / 8), 256, 0, s>>>(
                    im->d_iq_, freq, panel.count, panel.first, step, skip_max_sp, panel.step,
                    V2RowPos::linear(panel.first, panel.step));
                if (sp_index && !sp_projected) {
                    e = unprojected_index_weights(ws,x,attn.idx_weights_proj,
                        reinterpret_cast<float*>(im->d_qkv_a_),iw_rows,M,panel,s);
                    if (e != cudaSuccess) return e;
                } else if (!sp_projected && !do_comp_ov) {
                    // A cropped x is a suffix view of the original x_norm
                    // allocation. Restore the full column count. Only the
                    // suffix of the result is live, never the stale prefix.
                    const auto* full_x = x - size_t(iw_prefix) * HIDDEN_DIM;
                    e = project(M + iw_prefix, [&](int first, int count) {
                        return gemm_bf16_f32(ws.cublas(), full_x + size_t(first) * HIDDEN_DIM, attn.idx_weights_proj,
                                             im->d_iw_ + size_t(first) * INDEX_HEADS, count, INDEX_HEADS, HIDDEN_DIM,
                                             1.f / 64.f, s, step, skip_max_sp);
                    });
                    if (e != cudaSuccess) return e;
                }
            }
            if (!keys_only) {
                if (do_comp_ov) { e = cudaStreamWaitEvent(s, ev_cdone, 0); if (e != cudaSuccess) return e; }
                const bool fp4_idx = step != nullptr && !sp_index && w44_fp4_index_k_on() &&
                    bank >= 0 && im->cur_index_nib(bank) && im->cur_index_scale(bank);
                if (fp4_idx) {
                    static const bool par_force = [] {
                        const char* v = std::getenv("DSV41_W65_PAR_TOPK_FORCE");
                        return v && v[0] == '1' && !v[1];
                    }();
                    const bool allow_par = par_force ||
                        (im->par_topk_pos_hint_ >= 0 && ((im->par_topk_pos_hint_ + 1) / ratio) >= w65_par_topk_min_vis());
                    e = w51::index_single(
                        im->d_iq_, iw_rows,
                        im->cur_index_nib(bank), im->cur_index_scale(bank), prov_index_k,
                        im->d_scores_, im->score_words, candidate_rows, topk_rows,
                        im->max_seq_len, layer_id, ratio, start_pos, step,
                        M, panel.mask_bytes, s,
                        im->d_par_topk_scratch_, im->par_topk_max_rows_, allow_par);
                } else {
                    e = select_index_rows(panel,layer_id,ratio,im->max_seq_len,step,im->d_iq_,iw_rows,
                        im->cur_index_k(bank),prov_index_k,im->d_scores_,im->score_words,candidate_rows,
                        topk_rows,im->index_bound,im->d_attn_out_,
                        im->attn_out_elems * sizeof(__nv_bfloat16),s);
                }
                if (e != cudaSuccess) return e;
                if (sp_index) {
                    // All ranks decide from the global panel end, even when
                    // only one rank crosses the candidate limit on the tail.
                    const bool mask = layer_id == CANDIDATE_SOURCE_L &&
                                      (start_pos+M)/ratio > CANDIDATE_LIMIT;
                    e = gather_index_rows(*sp_index,s,M,topk_rows,candidate_rows,mask ? panel.mask_bytes : 0);
                    if (e != cudaSuccess) return e;
                }
            }
        }
        if (attn.has_compressor && !do_comp_ov) {
            w51::finish_key<false>(step && w51_attn_fast(), latent_buf, nullptr, freq, grp_pos, M, s);
            if (!step) {
                k_store_comp<<<(M * HEAD_DIM + 255) / 256, 256, 0, s>>>(
                    latent_buf, comp_kv, M, ratio, HEAD_DIM, start_pos, nullptr);
            }
        }
    }
    if (keys_only) return cudaGetLastError();
    bool fused_quant = false;
    if (fused) {
        tp4fast::sparse_attn_p16_fused_fp8(im->d_q_, im->d_window_cat_, comp_kv,
            ratio > 0 ? topk_rows : nullptr, attn.attn_sink, freq, M, start_pos,
            ws.act_fp8_buf(), ws.act_scale_buf(), s, checkpoint_prefill!=nullptr);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    } else {
        if ((im->canonical_attn || checkpoint_prefill) && (step || M <= 16)) {
            k_sparse_attn_canonical<<<dim3(M, (heads+15)/16), 256, sizeof(CanonicalTile), s>>>(
                im->d_q_, ring, im->d_window_cat_, im->d_kv_, comp_kv, prov_comp_kv,
                topk_rows, attn.attn_sink, im->d_attn_out_, M, heads, start_pos, ratio, step);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        } else {
            fused_quant = launch_sparse_attn(im->d_q_, ring, im->d_window_cat_, im->d_kv_, comp_kv, prov_comp_kv,
                topk_rows, attn.attn_sink, im->d_attn_out_, M, heads, start_pos, ratio, step,
                im->d_attn_partial_m_, im->d_attn_partial_l_, im->d_attn_partial_acc_, s,
                decode_fuse ? ws.act_fp8_buf() : nullptr,
                decode_fuse ? ws.act_scale_buf() : nullptr, freq, decode_fuse, e,
                &im->union_scratch_);
            if (e != cudaSuccess) return e;
        }
    }
    // Each slice preserves the complete K dimension. Advance the RoPE
    // position with the input rows, recycling the FP8 and WO_A scratch.
    const int slices = early_attn ? Tp3RdmaComm::attn_slices(M) : 1;
    auto *projected = early_attn ? early_attn->attn_tx(M) : out_partial;
    const bool use_dtx = (wo_b_dtx != nullptr && wo_b_dtx->active() &&
                          !early_attn && !checkpoint_prefill && slices == 1 && M <= 32);
    if (!projected && !use_dtx) return cudaErrorInvalidValue;
    static const int w73_woa_fuse_q_min = []() {
        const char* v = std::getenv("DSV41_W73_WOA_FUSE_Q");
        if (!v || !*v) return 0;
        const int m = std::atoi(v);
        return (m <= 0) ? 0 : m;
    }();
    // Keep two wire messages per projection when individual row tiles
    // would be too small to fill the device.
    const int batch = wide ? slices : (early_attn && M < slices * 448 ? 2 : 1);
    for (int i = 0; i < slices; i += batch) {
        const int first = early_attn ? Tp3RdmaComm::attn_begin(M, i) : 0;
        const int rows = early_attn ? Tp3RdmaComm::attn_begin(M, i + batch) - first : M;
        if (!fused && !fused_quant) {
            const long long total_blk = (long long)rows * heads * (HEAD_DIM / 32);
            k_inv_rope_to_fp8_act<<<(int)((total_blk + 7) / 8), 256, 0, s>>>(
                im->d_attn_out_ + size_t(first) * heads * HEAD_DIM, ws.act_fp8_buf(), ws.act_scale_buf(),
                freq, rows, heads, start_pos + first, dpos, checkpoint_prefill!=nullptr);
        }
        if (rows <= 16 && !checkpoint_prefill && attn.dec_fp4 && attn.dec_fp4->active) {
            e = v2_dec_fp4::dec_fp4_gemm_prequant_bf16_out(attn.dec_fp4->wo_a, ws.act_fp8_buf(), ws.act_scale_buf(), im->d_og_, rows, groups, s);
            if (e != cudaSuccess) return e;
            e = v2_dec_fp4::dec_fp4_gemm_bf16_out(attn.dec_fp4->wo_b, im->d_og_, projected + size_t(first) * HIDDEN_DIM, rows, 1, reinterpret_cast<__half*>(ws.act_fp8_buf()), s);
        } else {
            bool woa_q_done = false;
            if (w73_woa_fuse_q_min > 0 && !checkpoint_prefill && rows >= w73_woa_fuse_q_min && rows <= 64) {
                uint8_t* og_fp8 = reinterpret_cast<uint8_t*>(im->d_og_);
                uint8_t* og_sc  = og_fp8 + size_t(rows) * size_t(attn.wo_a.rows);
                if (ws.grouped_woa_prequant_fp8(attn.wo_a, og_fp8, og_sc, rows, groups, s) == cudaSuccess) {
                    if (use_dtx) {
                        e = ws.gemm_prequant_bf16_out_direct_tx(og_fp8, og_sc, attn.wo_b, rows, *wo_b_dtx, s);
                    } else {
                        e = ws.gemm_prequant_bf16_out(og_fp8, og_sc, attn.wo_b, projected + size_t(first) * HIDDEN_DIM, rows, s);
                    }
                    woa_q_done = true;
                }
            }
            if (!woa_q_done) {
                e = ws.grouped_woa_prequant_bf16(attn.wo_a, im->d_og_, rows, groups, s);
                if (e != cudaSuccess) return e;
                if (use_dtx) {
                    e = ws.gemm_bf16_out_direct_tx(im->d_og_, attn.wo_b, rows, *wo_b_dtx, s);
                } else {
                    e = ws.gemm_bf16_out(im->d_og_, attn.wo_b, projected + size_t(first) * HIDDEN_DIM, rows, s);
                }
            }
        }
        if (e != cudaSuccess) return e;
        if (early_attn) {
            for (int j = 0; j < batch; ++j) {
                e = early_attn->submit_attn(M, i + j, s);
                if (e != cudaSuccess) return e;
            }
        }
    }
    return cudaGetLastError();
}


// ----------------------------------------------------------------------------
// ALDRISE DSV41 V2: TP4 token-owner SP-64 attention helpers
// ----------------------------------------------------------------------------
__global__ void k_v2_comp_pack_half(const float* __restrict__ src, float* __restrict__ dst,
                                    int rows, int pad, int half) {
    const int r = blockIdx.x;
    if (r >= pad) return;
    const int c = threadIdx.x;
    if (c >= 256) return;
    dst[(size_t)r * 256 + c] = (r < rows) ? src[(size_t)r * 512 + half * 256 + c] : 0.f;
}
__global__ void k_v2_comp_unpack_half(const float* __restrict__ src, float* __restrict__ dst,
                                      int M, int half) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const int c = threadIdx.x;
    if (c >= 256) return;
    dst[(size_t)r * 512 + half * 256 + c] = src[(size_t)r * 256 + c];
}
// Exact-width compressor pack: ratio 2 -> [512 cval][512 cgate] = 4096 B;
// ratio 1 -> [512 cval] = 2048 B. No 5328-byte padding wire waste.
__global__ void k_v2_comp_pack4(const float* __restrict__ cval, const float* __restrict__ cgate,
                                uint8_t* __restrict__ dst, int local_valid, int local_pad,
                                int ratio, int src_row_off) {
    const int r = blockIdx.x;
    if (r >= local_pad) return;
    const int width = (ratio == 2) ? 4096 : 2048;
    uint4* o = reinterpret_cast<uint4*>(dst + (size_t)r * width);
    if (r >= local_valid) {
        for (int i = threadIdx.x; i < width / 16; i += blockDim.x) o[i] = make_uint4(0,0,0,0);
        return;
    }
    const int sr = r + src_row_off;
    const uint4* cv = reinterpret_cast<const uint4*>(cval + (size_t)sr * 512);
    const uint4* cg = (ratio == 2 && cgate) ? reinterpret_cast<const uint4*>(cgate + (size_t)sr * 512) : nullptr;
    for (int i = threadIdx.x; i < width / 16; i += blockDim.x) {
        if (i < 128) o[i] = cv[i];
        else if (i < 256 && cg) o[i] = cg[i - 128];
        else o[i] = make_uint4(0,0,0,0);
    }
}
__global__ void k_v2_comp_unpack4(const uint8_t* __restrict__ packed, float* __restrict__ cval,
                                  float* __restrict__ cgate, int M, int ratio, int dst_row_off) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const int width = (ratio == 2) ? 4096 : 2048;
    const uint4* in = reinterpret_cast<const uint4*>(packed + (size_t)r * width);
    const int dr = r + dst_row_off;
    uint4* cv = reinterpret_cast<uint4*>(cval + (size_t)dr * 512);
    uint4* cg = (ratio == 2 && cgate) ? reinterpret_cast<uint4*>(cgate + (size_t)dr * 512) : nullptr;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        cv[i] = in[i];
        if (cg) cg[i] = in[128 + i];
    }
}
// Wave 43B: batched packed-KV allgather unpacks slot rows from a shared
// ag_full buffer starting at src_row_off (slot global row offset G[s]).
__global__ void k_v2_comp_unpack4_src(const uint8_t* __restrict__ packed, float* __restrict__ cval,
                                      float* __restrict__ cgate, int M, int ratio, int dst_row_off,
                                      int src_row_off) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const int width = (ratio == 2) ? 4096 : 2048;
    const uint4* in = reinterpret_cast<const uint4*>(packed + (size_t)(r + src_row_off) * width);
    const int dr = r + dst_row_off;
    uint4* cv = reinterpret_cast<uint4*>(cval + (size_t)dr * 512);
    uint4* cg = (ratio == 2 && cgate) ? reinterpret_cast<uint4*>(cgate + (size_t)dr * 512) : nullptr;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        cv[i] = in[i];
        if (cg) cg[i] = in[128 + i];
    }
}
__global__ void k_v2_window_old(__nv_bfloat16* __restrict__ win, const __nv_bfloat16* __restrict__ ring,
                                int lo, int old) {
    const int r = blockIdx.x;
    if (r >= old) return;
    const int slot = (lo + r) & (WINDOW_SIZE - 1);
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x)
        win[(size_t)r * HEAD_DIM + d] = ring[(size_t)slot * HEAD_DIM + d];
}
__global__ void k_v2_window_cur(__nv_bfloat16* __restrict__ win, const __nv_bfloat16* __restrict__ kv,
                                int old, int M) {
    const int r = blockIdx.x;
    if (r >= M) return;
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x)
        win[(size_t)(old + r) * HEAD_DIM + d] = kv[(size_t)r * HEAD_DIM + d];
}
__global__ void k_v2_ring_update(__nv_bfloat16* __restrict__ ring, const __nv_bfloat16* __restrict__ kv,
                                 int chunk_start, int M) {
    const int first = M > WINDOW_SIZE ? M - WINDOW_SIZE : 0;
    const int r = first + (int)blockIdx.x;
    if (r >= M) return;
    const int slot = (chunk_start + r) & (WINDOW_SIZE - 1);
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x)
        ring[(size_t)slot * HEAD_DIM + d] = kv[(size_t)r * HEAD_DIM + d];
}
__global__ void k_v2_cand_scatter(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                  int rows, int bytes, V2RowPos rp) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    uint8_t* out = dst + (size_t)rp.mask_row(r) * bytes;
    const uint8_t* in = src + (size_t)r * bytes;
    for (int i = threadIdx.x; i < bytes; i += blockDim.x) out[i] = in[i];
}

// Standalone verification hook: run the legacy select_index_rows path on
// caller-owned buffers with V2 cyclic-row (step=4) semantics.
cudaError_t v2_test_select_index_rows(int layer_id, int ratio, int max_seq_len,
                                      int first, int local_valid, int rank, int mask_bytes,
                                      bool index_bound, const __nv_bfloat16* iq,
                                      const float* iw, const __nv_bfloat16* ik,
                                      float* scores, size_t score_words, uint8_t* cand_mask,
                                      uint8_t* cand_local, int32_t* topk, void* scratch,
                                      size_t scratch_bytes, cudaStream_t s) {
    const bool source = (layer_id == CANDIDATE_SOURCE_L);
    IndexPanel panel{first, local_valid, 4, rank, mask_bytes};
    uint8_t* cand = source ? cand_local : cand_mask;
    cudaError_t e = select_index_rows(panel, layer_id, ratio, max_seq_len, nullptr, iq, iw, ik,
                                      nullptr, scores, score_words, cand, topk, index_bound,
                                      scratch, scratch_bytes, s);
    if (e != cudaSuccess) return e;
    if (source) {
        k_v2_cand_scatter<<<local_valid, 128, 0, s>>>(cand_local, cand_mask, local_valid,
                                                      mask_bytes, V2RowPos::linear(first, 4, rank));
        e = cudaGetLastError();
    }
    return e;
}

void NsaMhcState::v2_verify_set_save(__nv_bfloat16* kv, float* cval, float* cgate, int cap) {
    if (!impl_) return;
    impl_->v2_verify_save_kv = kv;
    impl_->v2_verify_save_cval = cval;
    impl_->v2_verify_save_cgate = cgate;
    impl_->v2_verify_save_cap = (kv && cap > 0) ? cap : 0;
}

bool NsaMhcState::v2_verify_save_active() const {
    return impl_ && impl_->v2_verify_save_kv != nullptr;
}

NsaMhcState::V2Buffers NsaMhcState::v2_buffers() const {
    V2Buffers b;
    if (!impl_) return b;
    b.kv_local = impl_->d_kv_;
    b.kv_full = impl_->v2.kv_full;
    b.ag_local = impl_->v2.ag_local;
    b.ag_full = impl_->v2.ag_full;
    b.kv_stage = impl_->v2.kv_stage;
    b.comp_stage = impl_->v2.comp_stage;
    b.max_rows_pad = impl_->v2.max_rows_pad;
    b.local_cap = impl_->v2.local_cap;
    return b;
}

NsaMhcState::V2StateBuffers NsaMhcState::v2_state_buffers() const {
    V2StateBuffers b;
    if (!impl_) return b;
    for (int i = 0; i < 4; ++i) {
        b.comp_kv[i] = impl_->cur_comp_kv(i);
        b.index_k[i] = impl_->cur_index_k(i);
    }
    b.win = impl_->v2.win;
    return b;
}

cudaError_t NsaMhcState::v2_attn_prep(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                      int chunk_start, int tp_rank, int local_valid, int local_pad,
                                      bool keys_only, const __nv_bfloat16* x_local, cudaStream_t s,
                                      __nv_bfloat16* kv_out, int local_row_off,
                                      const uint8_t* xq4, const uint8_t* xs4, bool x_fp8_reuse) {
    if (!impl_ || !impl_->v2.kv_full || local_valid < 0 || local_pad < local_valid ||
        local_row_off < 0 || local_row_off + local_valid > impl_->v2.local_cap ||
        (local_valid && !x_local)) return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    im->v2.qr_fp8_lt_rows = 0;
    im->v2.qr_fp8_lt_gemm_m = 0;
    im->v2.qr_norm_pending = 0;
    im->v2.comp_ag_packed_rows = 0;
    const int rank = tp_rank;
    const int ratio = attn.compress_ratio;
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    __nv_bfloat16* kv_dst = kv_out ? kv_out : im->d_kv_;
    const bool kv_pack = kv_ag_fp8_layer(layer_id) && !im->v2_verify_save_kv &&
                         kv_out != nullptr && im->v2.kv_stage != nullptr &&
                         local_pad <= impl_->v2.local_cap;
    __nv_bfloat16* kv_bf = kv_pack ? im->v2.kv_stage : kv_dst;
    __nv_bfloat16* qr_dst = im->d_qr_ + (size_t)local_row_off * Q_LORA_RANK;
    __nv_bfloat16* iq_dst = im->d_iq_ + (size_t)local_row_off * INDEX_HEADS * INDEX_HEAD_DIM;
    float* iw_dst = im->d_iw_ + (size_t)local_row_off * INDEX_HEADS;
    float* cval_dst = im->v2.cval_local + (size_t)local_row_off * HEAD_DIM;
    float* cgate_dst = im->v2.cgate_local + (size_t)local_row_off * HEAD_DIM;
    cudaError_t e = cudaSuccess;
    if (local_valid > 0) {
        if (!attn.wqkv_a.weight || attn.wqkv_a.rows != Q_LORA_RANK + HEAD_DIM ||
            attn.wqkv_a.cols != HIDDEN_DIM) return cudaErrorInvalidValue;
        if (xq4 && xs4 && local_valid > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
            e = v2_pf_dense::pf_dense_mxfp4_gemm(xq4, xs4, HIDDEN_DIM / 2, HIDDEN_DIM / 32,
                                                 attn.pf_dense_fp4->wqkv_a, local_valid,
                                                 Q_LORA_RANK + HEAD_DIM, im->d_qkv_a_,
                                                 Q_LORA_RANK + HEAD_DIM, s);
        else if (local_valid > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
            e = v2_pf_dense::pf_dense_gemm_bf16(attn.pf_dense_fp4->wqkv_a, x_local, im->d_qkv_a_,
                                                local_valid, ws.act_fp8_buf(), s);
        else if (x_fp8_reuse)
            e = ws.gemm_bf16_out_reuse_lt(attn.wqkv_a, im->d_qkv_a_, local_valid, s);
        else
            e = ws.gemm_bf16_out(x_local, attn.wqkv_a, im->d_qkv_a_, local_valid, s);
        if (e != cudaSuccess) return e;
        k_split_norm_qkv<<<dim3(local_valid, 2), 256, 0, s>>>(
            im->d_qkv_a_, attn.q_norm, attn.kv_norm, qr_dst, kv_bf, nullptr,
            freq, nullptr, layer_id, local_valid, Q_LORA_RANK + HEAD_DIM,
            nullptr, nullptr, nullptr, -1);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        V2RowPos kv_rp = v2_row_pos_for(im->v2.rank_map, chunk_start, rank,
                                        chunk_start + rank, 4);
        nsa_detail::launch_rope_tail64(kv_bf, freq, local_valid, 1, HEAD_DIM,
                                       chunk_start + rank, 4, nullptr, false, s, false, &kv_rp);
        if (!kv_pack) {
            e = Fp8GemmWorkspace::quantize_inplace_fp8_grid(kv_bf, local_valid, HEAD_DIM, s);
            if (e != cudaSuccess) return e;
        }
        if (attn.has_compressor) {
            if (!attn.comp_wkv) return cudaErrorInvalidValue;
            e = gemm_bf16_f32_v2(ws.cublas(), x_local, attn.comp_wkv, cval_dst,
                                 local_valid, HEAD_DIM, HIDDEN_DIM, 1.f, s);
            if (e != cudaSuccess) return e;
            if (ratio == 2 && attn.comp_wgate) {
                e = gemm_bf16_f32_v2(ws.cublas(), x_local, attn.comp_wgate, cgate_dst,
                                     local_valid, HEAD_DIM, HIDDEN_DIM, 1.f, s);
                if (e != cudaSuccess) return e;
            } else if (ratio == 2) {
                cudaMemsetAsync(cgate_dst, 0, (size_t)local_valid * HEAD_DIM * sizeof(float), s);
            }
        }
        if (attn.has_indexer && !keys_only) {
            if (!attn.idx_wq_b.weight || !attn.idx_weights_proj) return cudaErrorInvalidValue;
            e = ws.gemm_bf16_out(qr_dst, attn.idx_wq_b, iq_dst, local_valid, s);
            if (e != cudaSuccess) return e;
            const long long iq_groups = (long long)local_valid * INDEX_HEADS * (INDEX_HEAD_DIM / 32);
            V2RowPos iq_rp = v2_row_pos_for(im->v2.rank_map, chunk_start, rank,
                                            chunk_start + rank, 4);
            k_iq_rope_fp4_fused<<<(int)((iq_groups + 7) / 8), 256, 0, s>>>(
                iq_dst, freq, local_valid, chunk_start + rank, nullptr, -1, 4, iq_rp);
            e = gemm_bf16_f32_v2(ws.cublas(), x_local, attn.idx_weights_proj, iw_dst,
                                 local_valid, INDEX_HEADS, HIDDEN_DIM, 1.f / 64.f, s);
            if (e != cudaSuccess) return e;
        }
    }
    if (kv_pack) {
        e = sp64::kvfp4::pack_kv_mxfp8_544(kv_bf, reinterpret_cast<uint8_t*>(kv_dst),
                                           local_valid, local_pad, s);
        if (e != cudaSuccess) return e;
    } else if (kv_dst && local_pad > local_valid)
        cudaMemsetAsync(kv_dst + (size_t)local_valid * HEAD_DIM, 0,
                        (size_t)(local_pad - local_valid) * HEAD_DIM * 2, s);
    if (attn.has_compressor && local_pad > local_valid &&
        local_row_off + local_pad <= impl_->v2.local_cap) {
        cudaMemsetAsync(cval_dst + (size_t)local_valid * HEAD_DIM, 0,
                        (size_t)(local_pad - local_valid) * HEAD_DIM * sizeof(float), s);
        if (ratio == 2) cudaMemsetAsync(cgate_dst + (size_t)local_valid * HEAD_DIM, 0,
                        (size_t)(local_pad - local_valid) * HEAD_DIM * sizeof(float), s);
    }
    return cudaGetLastError();
}


// Wave 73 (r27): Fused 4->1 prep_kv kernel (k_split_norm_qkv + nsa_rope_tail64 +
// pack_kv_mxfp8_544 + quantize_aligned_lt(qr)) at literal 0-BIT exactness.
// Eliminates kv_stage BF16 round-trip, d_qr_ re-read in idx_wq_b/wq_b, and 3 launches/layer.
// Wave 73 (r27/r32): Fused prep_kv modes (0-BIT exact):
//   0: off (legacy)
//   1: single fused kernel (qr + kv before kick_allgather)
//   2: split KV-first (normal vectorized stores to tx_mr before kick_allgather,
//      zero qr blocking RDMA kick, skip qr on keys_only) + fused qr norm+quant_lt
//      at v2_attn_prep_rest entry (100% overlapped with KV RDMA, qr_fp8 L2-hot for wq_b!)
//   3: same KV-first before kick + qr norm-only after kick (no emit_qr_lt, A/B diagnostic)
static int w73_fuse_prep_kv_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_FUSE_PREP_KV");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    return mode;
}

static int w73_fuse_state_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_FUSE_STATE");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    return mode;
}

static bool w73_pf_any_m_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_PF_ANY_M");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}
static bool w73_tail_opt_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_TAIL_OPT");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}

static __device__ __forceinline__ float w73_prep_ue8m0_to_f(uint8_t e) {
    return __uint_as_float(uint32_t(e) << 23);
}

static __device__ __forceinline__ uint8_t w73_prep_float_to_ue8m0_ceil(float amax, float inv_max) {
    const float s = fmaxf(amax, 1e-30f) * inv_max;
    const uint32_t bits = __float_as_uint(s);
    int e = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return static_cast<uint8_t>(e);
}

template <bool EmitQrLt>
__global__ __launch_bounds__(256)
void k_v2_split_norm_qkv_rope_pack_lt(
        const __nv_bfloat16* __restrict__ qkv,
        const __nv_bfloat16* __restrict__ q_norm,
        const __nv_bfloat16* __restrict__ kv_norm,
        const float* __restrict__ freq,
        __nv_bfloat16* __restrict__ qr_out,
        uint8_t* __restrict__ qr_fp8,
        uint8_t* __restrict__ qr_sc,
        uint8_t* __restrict__ qr_lt,
        uint8_t* __restrict__ kv_pack_out,
        int local_valid,
        int local_pad,
        V2RowPos kv_rp) {
    const int row = blockIdx.x;
    const int is_kv = blockIdx.y; // 0 = qr (1280), 1 = kv (512)
    const int tid = threadIdx.x;
    if (row >= local_pad) return;
    if (row >= local_valid) {
        if (is_kv && kv_pack_out && tid < sp64::kvfp4::KVAG8_ROW_BYTES / 16) {
            uint4* o = reinterpret_cast<uint4*>(
                kv_pack_out + (size_t)row * sp64::kvfp4::KVAG8_ROW_BYTES);
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(o + tid), "r"(z.x), "r"(z.y), "r"(z.z), "r"(z.w) : "memory");
        }
        return;
    }

    const int dim = is_kv ? HEAD_DIM : Q_LORA_RANK;
    const __nv_bfloat16* src = qkv + (size_t)row * (Q_LORA_RANK + HEAD_DIM) +
                               (is_kv ? Q_LORA_RANK : 0);
    const __nv_bfloat16* w = is_kv ? kv_norm : q_norm;

    float sum = 0.f;
    #pragma unroll
    for (int j = tid; j < dim; j += 256) {
        const float v = __bfloat162float(src[j]);
        sum += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float ws[8];
    __shared__ union {
        struct {
            float kv_f[HEAD_DIM];
            uint8_t kv_p[sp64::kvfp4::KVAG8_ROW_BYTES];
        } kv;
        struct {
            __nv_bfloat16 bf[Q_LORA_RANK];
            uint8_t fp8[Q_LORA_RANK];
            uint8_t sc[Q_LORA_RANK / 32];
        } qr;
    } sm;
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? ws[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) ws[0] = rsqrtf(t / (float)dim + 1e-20f);
    }
    __syncthreads();
    const float inv = ws[0];

    if (is_kv) {
        #pragma unroll
        for (int j = tid; j < HEAD_DIM; j += 256) {
            const __nv_bfloat16 b = __float2bfloat16(
                __bfloat162float(src[j]) * inv * __bfloat162float(w[j]));
            sm.kv.kv_f[j] = __bfloat162float(b);
        }
        __syncthreads();
        if (tid < 32) {
            const int pos = kv_rp.pos(row);
            const float* t = freq + (size_t)pos * 64;
            const auto z = nsa_detail::rope_pair(
                sm.kv.kv_f[HEAD_DIM - 64 + 2 * tid],
                sm.kv.kv_f[HEAD_DIM - 64 + 2 * tid + 1],
                t[2 * tid], t[2 * tid + 1], false);
            sm.kv.kv_f[HEAD_DIM - 64 + 2 * tid]     = __bfloat162float(z.x);
            sm.kv.kv_f[HEAD_DIM - 64 + 2 * tid + 1] = __bfloat162float(z.y);
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int blk = pass * 8 + wid;
            const float val = sm.kv.kv_f[blk * 32 + lane];
            float m = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const uint8_t ue = w73_prep_float_to_ue8m0_ceil(fmaxf(m, 1e-4f), 1.0f / 448.0f);
            const float inv_s = 1.0f / w73_prep_ue8m0_to_f(ue);
            const float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
            sm.kv.kv_p[blk * 32 + lane] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) sm.kv.kv_p[512 + blk] = ue;
        }
        if (tid < 16) sm.kv.kv_p[528 + tid] = 0;
        __syncthreads();
        if (tid < sp64::kvfp4::KVAG8_ROW_BYTES / 16) {
            const uint4 v = reinterpret_cast<const uint4*>(sm.kv.kv_p)[tid];
            uint4* o = reinterpret_cast<uint4*>(
                kv_pack_out + (size_t)row * sp64::kvfp4::KVAG8_ROW_BYTES);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(o + tid), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
        return;
    }

    // is_kv == 0: qr (1280 dims)
    if constexpr (!EmitQrLt) {
        __nv_bfloat16* dst = qr_out + (size_t)row * Q_LORA_RANK;
        #pragma unroll
        for (int j = tid; j < Q_LORA_RANK; j += 256) {
            dst[j] = __float2bfloat16(__bfloat162float(src[j]) * inv * __bfloat162float(w[j]));
        }
    } else {
        #pragma unroll
        for (int j = tid; j < Q_LORA_RANK; j += 256) {
            sm.qr.bf[j] = __float2bfloat16(
                __bfloat162float(src[j]) * inv * __bfloat162float(w[j]));
        }
        __syncthreads();
        // Streaming 16B stores keep d_qr_ 100% valid for any fallback (e.g. post_state_clip)
        // without polluting L2 cache.
        if (qr_out && tid < (Q_LORA_RANK * 2) / 16) {
            const uint4 v = reinterpret_cast<const uint4*>(sm.qr.bf)[tid];
            uint4* o = reinterpret_cast<uint4*>(qr_out + (size_t)row * Q_LORA_RANK);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(o + tid), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
        #pragma unroll
        for (int pass = 0; pass < 5; ++pass) {
            const int kb = pass * 8 + wid;
            const float val = __bfloat162float(sm.qr.bf[kb * 32 + lane]);
            float mag = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, o));
            const uint8_t ue = w73_prep_float_to_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
            const float inv_s = 1.f / w73_prep_ue8m0_to_f(ue);
            const float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
            sm.qr.fp8[kb * 32 + lane] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) sm.qr.sc[kb] = ue;
        }
        __syncthreads();
        if (tid < Q_LORA_RANK / 16) {
            reinterpret_cast<uint4*>(qr_fp8 + (size_t)row * Q_LORA_RANK)[tid] =
                reinterpret_cast<const uint4*>(sm.qr.fp8)[tid];
        }
        if (tid < 10) {
            const uint32_t sc4 = reinterpret_cast<const uint32_t*>(sm.qr.sc)[tid];
            reinterpret_cast<uint32_t*>(qr_sc + (size_t)row * 40)[tid] = sc4;
            const size_t lt_off = ((size_t)(row >> 7) * 10u + (size_t)tid) * 512u
                                + (size_t)(row & 31) * 16u
                                + (size_t)((row >> 5) & 3) * 4u;
            *reinterpret_cast<uint32_t*>(qr_lt + lt_off) = sc4;
        }
    }
}

// Wave 73 (r32 Cut E): KV-only norm + RoPE + MXFP8-544 pack (runs BEFORE ring.kick_allgather
// with normal cached 16B stores so KV RDMA kicks ~2x earlier with zero qr blocking!).
__global__ __launch_bounds__(256)
void k_v2_kv_norm_rope_pack_544(
        const __nv_bfloat16* __restrict__ qkv,
        const __nv_bfloat16* __restrict__ kv_norm,
        const float* __restrict__ freq,
        uint8_t* __restrict__ kv_pack_out,
        int local_valid,
        int local_pad,
        V2RowPos kv_rp) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= local_pad) return;
    if (row >= local_valid) {
        if (kv_pack_out && tid < sp64::kvfp4::KVAG8_ROW_BYTES / 16) {
            reinterpret_cast<uint4*>(kv_pack_out + (size_t)row * sp64::kvfp4::KVAG8_ROW_BYTES)[tid] =
                make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const __nv_bfloat16* src = qkv + (size_t)row * (Q_LORA_RANK + HEAD_DIM) + Q_LORA_RANK;
    float sum = 0.f;
    #pragma unroll
    for (int j = tid; j < HEAD_DIM; j += 256) {
        const float v = __bfloat162float(src[j]);
        sum += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float ws[8];
    __shared__ float kv_f[HEAD_DIM];
    __shared__ __align__(16) uint8_t kv_p[sp64::kvfp4::KVAG8_ROW_BYTES];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? ws[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) ws[0] = rsqrtf(t / (float)HEAD_DIM + 1e-20f);
    }
    __syncthreads();
    const float inv = ws[0];
    #pragma unroll
    for (int j = tid; j < HEAD_DIM; j += 256) {
        const __nv_bfloat16 b = __float2bfloat16(
            __bfloat162float(src[j]) * inv * __bfloat162float(kv_norm[j]));
        kv_f[j] = __bfloat162float(b);
    }
    __syncthreads();
    if (tid < 32) {
        const int pos = kv_rp.pos(row);
        const float* t = freq + (size_t)pos * 64;
        const auto z = nsa_detail::rope_pair(
            kv_f[HEAD_DIM - 64 + 2 * tid], kv_f[HEAD_DIM - 64 + 2 * tid + 1],
            t[2 * tid], t[2 * tid + 1], false);
        kv_f[HEAD_DIM - 64 + 2 * tid]     = __bfloat162float(z.x);
        kv_f[HEAD_DIM - 64 + 2 * tid + 1] = __bfloat162float(z.y);
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int blk = pass * 8 + wid;
        const float val = kv_f[blk * 32 + lane];
        float m = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const uint8_t ue = w73_prep_float_to_ue8m0_ceil(fmaxf(m, 1e-4f), 1.0f / 448.0f);
        const float inv_s = 1.0f / w73_prep_ue8m0_to_f(ue);
        const float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
        kv_p[blk * 32 + lane] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) kv_p[512 + blk] = ue;
    }
    if (tid < 16) kv_p[528 + tid] = 0;
    __syncthreads();
    if (tid < sp64::kvfp4::KVAG8_ROW_BYTES / 16) {
        reinterpret_cast<uint4*>(kv_pack_out + (size_t)row * sp64::kvfp4::KVAG8_ROW_BYTES)[tid] =
            reinterpret_cast<const uint4*>(kv_p)[tid];
    }
}

// Wave 73 (r32 Cut E): QR norm + optional MXFP8+LT quant (runs AFTER ring.kick_allgather
// inside v2_attn_prep_rest, 100% overlapped with KV RDMA and keeping qr_fp8 L2-hot for wq_b!).
template <bool EmitQrLt>
__global__ __launch_bounds__(256)
void k_v2_qr_norm_quant_lt(
        const __nv_bfloat16* __restrict__ qkv,
        const __nv_bfloat16* __restrict__ q_norm,
        __nv_bfloat16* __restrict__ qr_out,
        uint8_t* __restrict__ qr_fp8,
        uint8_t* __restrict__ qr_sc,
        uint8_t* __restrict__ qr_lt,
        int local_valid,
        int gemm_m = 0) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= local_valid) {
        if constexpr (EmitQrLt) {
            const int fp8_end = ((gemm_m > local_valid ? gemm_m : local_valid) + 31) & ~31;
            if (row < fp8_end) {
                if (tid < Q_LORA_RANK / 16) {
                    reinterpret_cast<uint4*>(qr_fp8 + (size_t)row * Q_LORA_RANK)[tid] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tid < 10) {
                    reinterpret_cast<uint32_t*>(qr_sc + (size_t)row * 40)[tid] = 0x7f7f7f7fu;
                }
            }
            if (tid < 10) {
                const size_t lt_off = ((size_t)(row >> 7) * 10u + (size_t)tid) * 512u
                                    + (size_t)(row & 31) * 16u
                                    + (size_t)((row >> 5) & 3) * 4u;
                *reinterpret_cast<uint32_t*>(qr_lt + lt_off) = 0x7f7f7f7fu;
            }
        }
        return;
    }
    const __nv_bfloat16* src = qkv + (size_t)row * (Q_LORA_RANK + HEAD_DIM);
    float sum = 0.f;
    #pragma unroll
    for (int j = tid; j < Q_LORA_RANK; j += 256) {
        const float v = __bfloat162float(src[j]);
        sum += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float ws[8];
    __shared__ __align__(16) __nv_bfloat16 s_bf[Q_LORA_RANK];
    __shared__ __align__(16) uint8_t s_fp8[Q_LORA_RANK];
    __shared__ __align__(4) uint8_t s_sc[Q_LORA_RANK / 32];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? ws[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) ws[0] = rsqrtf(t / (float)Q_LORA_RANK + 1e-20f);
    }
    __syncthreads();
    const float inv = ws[0];
    if constexpr (!EmitQrLt) {
        __nv_bfloat16* dst = qr_out + (size_t)row * Q_LORA_RANK;
        #pragma unroll
        for (int j = tid; j < Q_LORA_RANK; j += 256) {
            dst[j] = __float2bfloat16(__bfloat162float(src[j]) * inv * __bfloat162float(q_norm[j]));
        }
    } else {
        #pragma unroll
        for (int j = tid; j < Q_LORA_RANK; j += 256) {
            s_bf[j] = __float2bfloat16(__bfloat162float(src[j]) * inv * __bfloat162float(q_norm[j]));
        }
        __syncthreads();
        if (qr_out && tid < (Q_LORA_RANK * 2) / 16) {
            const uint4 v = reinterpret_cast<const uint4*>(s_bf)[tid];
            uint4* o = reinterpret_cast<uint4*>(qr_out + (size_t)row * Q_LORA_RANK);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(o + tid), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
        #pragma unroll
        for (int pass = 0; pass < 5; ++pass) {
            const int kb = pass * 8 + wid;
            const float val = __bfloat162float(s_bf[kb * 32 + lane]);
            float mag = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, o));
            const uint8_t ue = w73_prep_float_to_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
            const float inv_s = 1.f / w73_prep_ue8m0_to_f(ue);
            const float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
            s_fp8[kb * 32 + lane] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) s_sc[kb] = ue;
        }
        __syncthreads();
        if (tid < Q_LORA_RANK / 16) {
            reinterpret_cast<uint4*>(qr_fp8 + (size_t)row * Q_LORA_RANK)[tid] =
                reinterpret_cast<const uint4*>(s_fp8)[tid];
        }
        if (tid < 10) {
            const uint32_t sc4 = reinterpret_cast<const uint32_t*>(s_sc)[tid];
            reinterpret_cast<uint32_t*>(qr_sc + (size_t)row * 40)[tid] = sc4;
            const size_t lt_off = ((size_t)(row >> 7) * 10u + (size_t)tid) * 512u
                                + (size_t)(row & 31) * 16u
                                + (size_t)((row >> 5) & 3) * 4u;
            *reinterpret_cast<uint32_t*>(qr_lt + lt_off) = sc4;
        }
    }
}

// Wave 73 (r32 Cut D): Compact 0-BIT fused v2_attn_state kernels (11 -> 4 launches,
// 2x fewer rows & 2x smaller idx_wk GEMM on ratio==2 compressor layers L2/L8/L14!).
__global__ __launch_bounds__(256)
void k_w73_pool_comp_rmsnorm(const float* __restrict__ cval,
                             const float* __restrict__ cgate,
                             const __nv_bfloat16* __restrict__ comp_norm,
                             __nv_bfloat16* __restrict__ latent_compact,
                             const float* __restrict__ kv_tail,
                             const float* __restrict__ sc_tail,
                             int start_pos, int n_out, int g0, int ratio, int bank) {
    const int gl = blockIdx.x;
    if (gl >= n_out) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int g = g0 + gl;
    const int r = (ratio == 2) ? (2 * g + 1 - start_pos) : gl;
    const int b = (bank >= 0 && bank < 3) ? bank : 0;
    __shared__ __nv_bfloat16 s_lat[HEAD_DIM];
    __shared__ float ws[8];
    float sum = 0.f;
    #pragma unroll
    for (int d = tid; d < HEAD_DIM; d += 256) {
        __nv_bfloat16 bv;
        if (ratio == 2) {
            const float v0 = (r > 0) ? cval[(size_t)(r - 1) * HEAD_DIM + d]
                                     : kv_tail[(size_t)b * 2 * HEAD_DIM + d];
            const float s0 = (r > 0) ? (cgate ? cgate[(size_t)(r - 1) * HEAD_DIM + d] : 0.f)
                                     : sc_tail[(size_t)b * 2 * HEAD_DIM + d];
            const float v1 = cval[(size_t)r * HEAD_DIM + d];
            const float s1 = cgate ? cgate[(size_t)r * HEAD_DIM + d] : 0.f;
            const float mx = fmaxf(s0, s1);
            float w0 = s0 <= -1e29f ? 0.f : expf(s0 - mx);
            float w1 = s1 <= -1e29f ? 0.f : expf(s1 - mx);
            float den = w0 + w1;
            if (den <= 0.f) { w0 = 1.f; w1 = 0.f; den = 1.f; }
            bv = __float2bfloat16((w0 * v0 + w1 * v1) / den);
        } else {
            bv = __float2bfloat16(cval[(size_t)r * HEAD_DIM + d]);
        }
        s_lat[d] = bv;
        const float vf = __bfloat162float(bv);
        sum += vf * vf;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? ws[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) ws[0] = tot;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(ws[0] / (float)HEAD_DIM + 1e-20f);
    __nv_bfloat16* dst = latent_compact + (size_t)gl * HEAD_DIM;
    #pragma unroll
    for (int d = tid; d < HEAD_DIM; d += 256) {
        dst[d] = __float2bfloat16((__bfloat162float(s_lat[d]) * inv_rms) * __bfloat162float(comp_norm[d]));
    }
}

// Wave 73 (r37 Cut 2): Direct packed ag_full reader for FUSE_STATE=2.
// Reads cval/cgate straight from nv.ag_full (stride = 1024 floats for ratio==2,
// 512 floats for ratio==1), deleting v2_comp_unpack4 (470 MB/16K DRAM + 4 launches)
// at literal 0-BIT exactness.
__global__ __launch_bounds__(256)
void k_w73_pool_comp_rmsnorm_packed(const float* __restrict__ packed_f,
                                    bool has_gate,
                                    const __nv_bfloat16* __restrict__ comp_norm,
                                    __nv_bfloat16* __restrict__ latent_compact,
                                    const float* __restrict__ kv_tail,
                                    const float* __restrict__ sc_tail,
                                    int start_pos, int n_out, int g0, int ratio, int bank) {
    const int gl = blockIdx.x;
    if (gl >= n_out) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int g = g0 + gl;
    const int r = (ratio == 2) ? (2 * g + 1 - start_pos) : gl;
    const int b = (bank >= 0 && bank < 3) ? bank : 0;
    const size_t rstride = (ratio == 2) ? 1024u : 512u;
    __shared__ __nv_bfloat16 s_lat[HEAD_DIM];
    __shared__ float ws[8];
    float sum = 0.f;
    #pragma unroll
    for (int d = tid; d < HEAD_DIM; d += 256) {
        __nv_bfloat16 bv;
        if (ratio == 2) {
            const float v0 = (r > 0) ? packed_f[(size_t)(r - 1) * rstride + d]
                                     : kv_tail[(size_t)b * 2 * HEAD_DIM + d];
            const float s0 = (r > 0) ? (has_gate ? packed_f[(size_t)(r - 1) * rstride + HEAD_DIM + d] : 0.f)
                                     : sc_tail[(size_t)b * 2 * HEAD_DIM + d];
            const float v1 = packed_f[(size_t)r * rstride + d];
            const float s1 = has_gate ? packed_f[(size_t)r * rstride + HEAD_DIM + d] : 0.f;
            const float mx = fmaxf(s0, s1);
            float w0 = s0 <= -1e29f ? 0.f : expf(s0 - mx);
            float w1 = s1 <= -1e29f ? 0.f : expf(s1 - mx);
            float den = w0 + w1;
            if (den <= 0.f) { w0 = 1.f; w1 = 0.f; den = 1.f; }
            bv = __float2bfloat16((w0 * v0 + w1 * v1) / den);
        } else {
            bv = __float2bfloat16(packed_f[(size_t)r * rstride + d]);
        }
        s_lat[d] = bv;
        const float vf = __bfloat162float(bv);
        sum += vf * vf;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? ws[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) ws[0] = tot;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(ws[0] / (float)HEAD_DIM + 1e-20f);
    __nv_bfloat16* dst = latent_compact + (size_t)gl * HEAD_DIM;
    #pragma unroll
    for (int d = tid; d < HEAD_DIM; d += 256) {
        dst[d] = __float2bfloat16((__bfloat162float(s_lat[d]) * inv_rms) * __bfloat162float(comp_norm[d]));
    }
}

__global__ __launch_bounds__(128)
void k_w73_pool_comp_update_tail_packed(const float* __restrict__ packed_f,
                                        bool has_gate,
                                        float* __restrict__ kv_tail,
                                        float* __restrict__ sc_tail,
                                        int start_pos, int M, int bank) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HEAD_DIM || M <= 0 || bank >= 3) return;
    float* kt = kv_tail + (size_t)bank * 2 * HEAD_DIM;
    float* st = sc_tail + (size_t)bank * 2 * HEAD_DIM;
    const int last_pos = start_pos + M - 1;
    if ((last_pos & 1) == 0) {
        kt[d] = packed_f[(size_t)(M - 1) * 1024u + d];
        st[d] = has_gate ? packed_f[(size_t)(M - 1) * 1024u + HEAD_DIM + d] : 0.f;
        kt[HEAD_DIM + d] = 0.f;
        st[HEAD_DIM + d] = -1e30f;
    } else {
        if (M >= 2) {
            kt[HEAD_DIM + d] = packed_f[(size_t)(M - 2) * 1024u + d];
            st[HEAD_DIM + d] = has_gate ? packed_f[(size_t)(M - 2) * 1024u + HEAD_DIM + d] : 0.f;
        } else {
            kt[HEAD_DIM + d] = kt[d];
            st[HEAD_DIM + d] = st[d];
        }
        kt[d] = 0.f;
        st[d] = -1e30f;
    }
}

__global__ __launch_bounds__(128)
void k_w73_ik_norm_rope_fp4_store(const __nv_bfloat16* __restrict__ ik_compact,
                                  const __nv_bfloat16* __restrict__ ik_norm,
                                  const float* __restrict__ freq,
                                  __nv_bfloat16* __restrict__ dst_ik,
                                  uint8_t* __restrict__ dst_nib,
                                  uint8_t* __restrict__ dst_sc,
                                  int n_out, int g0, int ratio) {
    const int gl = blockIdx.x;
    if (gl >= n_out) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int g = g0 + gl;
    const __nv_bfloat16* src = ik_compact + (size_t)gl * INDEX_HEAD_DIM;
    __shared__ __nv_bfloat16 s_ik[INDEX_HEAD_DIM];
    __shared__ float ws[4];
    const float v0 = __bfloat162float(src[tid]);
    float sum = v0 * v0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? ws[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) ws[0] = tot;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(ws[0] / (float)INDEX_HEAD_DIM + 1e-20f);
    s_ik[tid] = __float2bfloat16((v0 * inv_rms) * __bfloat162float(ik_norm[tid]));
    __syncthreads();
    if (tid < 32) {
        const float* t = freq + (size_t)(g * ratio) * 64;
        const auto z = nsa_detail::rope_pair(
            __bfloat162float(s_ik[64 + 2 * tid]),
            __bfloat162float(s_ik[64 + 2 * tid + 1]),
            t[2 * tid], t[2 * tid + 1], false);
        s_ik[64 + 2 * tid] = z.x;
        s_ik[64 + 2 * tid + 1] = z.y;
    }
    __syncthreads();
    const float vr = __bfloat162float(s_ik[tid]);
    float amax = fabsf(vr);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
    amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
    const float scale = nsa_detail::nsa_ue8m0_ceil_scale(amax);
    const __nv_bfloat16 q = __float2bfloat16(nsa_detail::nsa_e2m1_round(vr / scale) * scale);
    s_ik[tid] = q;
    dst_ik[(size_t)g * INDEX_HEAD_DIM + tid] = q;
    __syncthreads();
    if (tid < 32 && dst_nib && dst_sc) {
        w43kv::pack_index_row_fp4_warp(s_ik, dst_nib + (size_t)g * 64, dst_sc + (size_t)g * 4, tid);
    }
}

__global__ __launch_bounds__(256)
void k_w73_latent_rope_fp4_store(const __nv_bfloat16* __restrict__ latent_compact,
                                 const float* __restrict__ freq,
                                 __nv_bfloat16* __restrict__ dst_comp_kv,
                                 int n_out, int g0, int ratio) {
    const int gl = blockIdx.x;
    if (gl >= n_out) return;
    const int tid = threadIdx.x;
    const int g = g0 + gl;
    const __nv_bfloat16* src = latent_compact + (size_t)gl * HEAD_DIM;
    __shared__ __nv_bfloat16 s_lat[HEAD_DIM];
    #pragma unroll
    for (int d = tid; d < HEAD_DIM; d += 256) s_lat[d] = src[d];
    __syncthreads();
    if (tid < 32) {
        const float* t = freq + (size_t)(g * ratio) * 64;
        const auto z = nsa_detail::rope_pair(
            __bfloat162float(s_lat[HEAD_DIM - 64 + 2 * tid]),
            __bfloat162float(s_lat[HEAD_DIM - 64 + 2 * tid + 1]),
            t[2 * tid], t[2 * tid + 1], false);
        s_lat[HEAD_DIM - 64 + 2 * tid] = z.x;
        s_lat[HEAD_DIM - 64 + 2 * tid + 1] = z.y;
    }
    __syncthreads();
    __nv_bfloat16* dst = dst_comp_kv + (size_t)g * HEAD_DIM;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * 256 + tid;
        const float vr = __bfloat162float(s_lat[idx]);
        float amax = fabsf(vr);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
        amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -9));
        const uint8_t sb = __nv_cvt_float_to_fp8(__fdiv_rn(amax, 6.0f), __NV_SATFINITE, __NV_E4M3);
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(sb, __NV_E4M3);
        const float scale = __half2float(*reinterpret_cast<const __half*>(&hr));
        dst[idx] = __float2bfloat16(nsa_detail::nsa_e2m1_round(__fdiv_rn(vr, scale)) * scale);
    }
}

// Wave 17: split v2_attn_prep into KV-ready and rest (compressor/indexer) so
// the KV allgather RDMA can run concurrently with comp_wkv + idx_wq_b + wq_b.
cudaError_t NsaMhcState::v2_attn_prep_kv(int layer_id, const LayerAttnWeights& attn,
                                         Fp8GemmWorkspace& ws, int chunk_start, int tp_rank,
                                         int local_valid, int local_pad, bool keys_only,
                                         const __nv_bfloat16* x_local, cudaStream_t s,
                                         __nv_bfloat16* kv_out, int local_row_off,
                                         const uint8_t* xq4, const uint8_t* xs4, bool x_fp8_reuse) {
    if (!impl_ || !impl_->v2.kv_full || local_valid < 0 || local_pad < local_valid ||
        local_row_off < 0 || local_row_off + local_valid > impl_->v2.local_cap ||
        (local_valid && !x_local)) return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    im->v2.qr_fp8_lt_rows = 0;
    im->v2.qr_fp8_lt_gemm_m = 0;
    im->v2.qr_norm_pending = 0;
    im->v2.comp_ag_packed_rows = 0;
    const int rank = tp_rank;
    const int ratio = attn.compress_ratio;
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    __nv_bfloat16* kv_dst = kv_out ? kv_out : im->d_kv_;
    const bool kv_pack = kv_ag_fp8_layer(layer_id) && !im->v2_verify_save_kv &&
                         kv_out != nullptr && im->v2.kv_stage != nullptr &&
                         local_pad <= impl_->v2.local_cap;
    __nv_bfloat16* kv_bf = kv_pack ? im->v2.kv_stage : kv_dst;
    __nv_bfloat16* qr_dst = im->d_qr_ + (size_t)local_row_off * Q_LORA_RANK;
    cudaError_t e = cudaSuccess;
    if (local_valid > 0) {
        if (!attn.wqkv_a.weight || attn.wqkv_a.rows != Q_LORA_RANK + HEAD_DIM ||
            attn.wqkv_a.cols != HIDDEN_DIM) return cudaErrorInvalidValue;
        if (xq4 && xs4 && local_valid > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
            e = v2_pf_dense::pf_dense_mxfp4_gemm(xq4, xs4, HIDDEN_DIM / 2, HIDDEN_DIM / 32,
                                                 attn.pf_dense_fp4->wqkv_a, local_valid,
                                                 Q_LORA_RANK + HEAD_DIM, im->d_qkv_a_,
                                                 Q_LORA_RANK + HEAD_DIM, s);
        else if (local_valid > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
            e = v2_pf_dense::pf_dense_gemm_bf16(attn.pf_dense_fp4->wqkv_a, x_local, im->d_qkv_a_,
                                                local_valid, ws.act_fp8_buf(), s);
        else if (x_fp8_reuse)
            e = ws.gemm_bf16_out_reuse_lt(attn.wqkv_a, im->d_qkv_a_, local_valid, s);
        else
            e = ws.gemm_bf16_out(x_local, attn.wqkv_a, im->d_qkv_a_, local_valid, s);
        if (e != cudaSuccess) return e;
        V2RowPos kv_rp = v2_row_pos_for(im->v2.rank_map, chunk_start, rank,
                                        chunk_start + rank, 4);
        const int fpk_mode = w73_fuse_prep_kv_mode();
        const bool use_fpk_split = (fpk_mode >= 2) && (fpk_mode < 4 || local_valid >= 512);
        if (use_fpk_split && kv_pack && local_row_off == 0 && !(attn.pf_dense_fp4 && attn.pf_dense_fp4->active)) {
            k_v2_kv_norm_rope_pack_544<<<local_pad, 256, 0, s>>>(
                im->d_qkv_a_, attn.kv_norm, freq,
                reinterpret_cast<uint8_t*>(kv_dst), local_valid, local_pad, kv_rp);
            im->v2.qr_norm_pending = (!keys_only && local_valid > 0) ? 1 : 0;
            return cudaGetLastError();
        }
        if ((fpk_mode == 1 || (fpk_mode >= 4 && local_valid < 512)) && kv_pack && !(attn.pf_dense_fp4 && attn.pf_dense_fp4->active)) {
            const bool emit_qr_lt = (local_valid > 64 && (local_valid & 127) == 0 &&
                                     local_row_off == 0 && ws.act_fp8_buf() &&
                                     ws.act_scale_buf() && ws.act_lt_scale_buf());
            if (emit_qr_lt) {
                k_v2_split_norm_qkv_rope_pack_lt<true><<<dim3(local_pad, 2), 256, 0, s>>>(
                    im->d_qkv_a_, attn.q_norm, attn.kv_norm, freq, qr_dst,
                    ws.act_fp8_buf(), ws.act_scale_buf(), ws.act_lt_scale_buf(),
                    reinterpret_cast<uint8_t*>(kv_dst), local_valid, local_pad, kv_rp);
                im->v2.qr_fp8_lt_rows = local_valid;
            } else {
                k_v2_split_norm_qkv_rope_pack_lt<false><<<dim3(local_pad, 2), 256, 0, s>>>(
                    im->d_qkv_a_, attn.q_norm, attn.kv_norm, freq, qr_dst,
                    nullptr, nullptr, nullptr,
                    reinterpret_cast<uint8_t*>(kv_dst), local_valid, local_pad, kv_rp);
            }
            return cudaGetLastError();
        }
        k_split_norm_qkv<<<dim3(local_valid, 2), 256, 0, s>>>(
            im->d_qkv_a_, attn.q_norm, attn.kv_norm, qr_dst, kv_bf, nullptr,
            freq, nullptr, layer_id, local_valid, Q_LORA_RANK + HEAD_DIM,
            nullptr, nullptr, nullptr, -1);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        nsa_detail::launch_rope_tail64(kv_bf, freq, local_valid, 1, HEAD_DIM,
                                       chunk_start + rank, 4, nullptr, false, s, false, &kv_rp);
        if (!kv_pack) {
            e = Fp8GemmWorkspace::quantize_inplace_fp8_grid(kv_bf, local_valid, HEAD_DIM, s);
            if (e != cudaSuccess) return e;
        }
    }
    if (kv_pack) {
        e = sp64::kvfp4::pack_kv_mxfp8_544(kv_bf, reinterpret_cast<uint8_t*>(kv_dst),
                                           local_valid, local_pad, s);
        if (e != cudaSuccess) return e;
    } else if (kv_dst && local_pad > local_valid)
        cudaMemsetAsync(kv_dst + (size_t)local_valid * HEAD_DIM, 0,
                        (size_t)(local_pad - local_valid) * HEAD_DIM * 2, s);
    return cudaGetLastError();
}

cudaError_t NsaMhcState::v2_attn_prep_qr_pending(const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                                 int local_valid, bool keys_only,
                                                 int idx_skip_local, bool need_qr_bf16,
                                                 cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    Impl* im = impl_;
    const int fpk_mode = w73_fuse_prep_kv_mode();
    if (fpk_mode < 4 || !im->v2.qr_norm_pending) return cudaSuccess;
    im->v2.qr_norm_pending = 0;
    if (keys_only || local_valid <= 0) return cudaSuccess;
    const bool clip_idx = (idx_skip_local > 0 && idx_skip_local < local_valid &&
                           im->v2.rank_map.balanced);
    const int gemm_m = v2_prefill_gemm_pad(local_valid);
    const bool any_m = w73_pf_any_m_on();
    const bool emit_qr_lt = (!clip_idx && local_valid > 64 && gemm_m <= im->v2.local_cap &&
                             ((local_valid & 127) == 0 || any_m) &&
                             ws.act_fp8_buf() && ws.act_scale_buf() && ws.act_lt_scale_buf());
    if (emit_qr_lt) {
        const bool skip_qr_bf16 = (fpk_mode == 4) && !need_qr_bf16 && !checkpoint_prefill &&
                                  !(attn.pf_dense_fp4 && attn.pf_dense_fp4->active);
        const int launch_m = (gemm_m + 127) & ~127;
        k_v2_qr_norm_quant_lt<true><<<launch_m, 256, 0, s>>>(
            im->d_qkv_a_, attn.q_norm, skip_qr_bf16 ? nullptr : im->d_qr_,
            ws.act_fp8_buf(), ws.act_scale_buf(), ws.act_lt_scale_buf(), local_valid, gemm_m);
        im->v2.qr_fp8_lt_rows = local_valid;
        im->v2.qr_fp8_lt_gemm_m = gemm_m;
    } else if (clip_idx && w73_tail_opt_on()) {
        const int tail_n = local_valid - idx_skip_local;
        k_v2_qr_norm_quant_lt<false><<<tail_n, 256, 0, s>>>(
            im->d_qkv_a_ + (size_t)idx_skip_local * (Q_LORA_RANK + HEAD_DIM),
            attn.q_norm,
            im->d_qr_ + (size_t)idx_skip_local * Q_LORA_RANK,
            nullptr, nullptr, nullptr, tail_n);
    } else {
        k_v2_qr_norm_quant_lt<false><<<local_valid, 256, 0, s>>>(
            im->d_qkv_a_, attn.q_norm, im->d_qr_,
            nullptr, nullptr, nullptr, local_valid);
    }
    return cudaGetLastError();
}

__global__ void k_w72_build_fused_prep_w(__nv_bfloat16* __restrict__ dst,
                                         const __nv_bfloat16* __restrict__ wkv,
                                         const __nv_bfloat16* __restrict__ wgate,
                                         const __nv_bfloat16* __restrict__ widx,
                                         int n_kv, int n_gate, int n_idx, int K) {
    const int n_tot = n_kv + n_gate + n_idx;
    const size_t total = (size_t)n_tot * (size_t)K;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / (size_t)K);
        const int c = (int)(i - (size_t)r * (size_t)K);
        if (r < n_kv) {
            dst[i] = wkv[(size_t)r * (size_t)K + c];
        } else if (r < n_kv + n_gate) {
            dst[i] = wgate[(size_t)(r - n_kv) * (size_t)K + c];
        } else {
            const float v = __bfloat162float(widx[(size_t)(r - n_kv - n_gate) * (size_t)K + c]);
            dst[i] = __float2bfloat16_rn(v * (1.f / 64.f));
        }
    }
}

__global__ void k_w72_split_prep_fused(const float* __restrict__ src,
                                       float* __restrict__ cval,
                                       float* __restrict__ cgate,
                                       float* __restrict__ iw,
                                       int M, int n_tot, int n_kv, int n_gate, int n_idx) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const float* srow = src + (size_t)r * (size_t)n_tot;
    const int tid = threadIdx.x;
    const float4* s4 = reinterpret_cast<const float4*>(srow);
    float4* cv4 = reinterpret_cast<float4*>(cval + (size_t)r * (size_t)n_kv);
    if (tid < (n_kv >> 2)) cv4[tid] = s4[tid];
    if (cgate && n_gate > 0 && tid >= 128 && tid < 128 + (n_gate >> 2)) {
        float4* cg4 = reinterpret_cast<float4*>(cgate + (size_t)r * (size_t)n_gate);
        const int j = tid - 128;
        cg4[j] = s4[(n_kv >> 2) + j];
    }
    if (iw && n_idx > 0 && tid < (n_idx >> 2)) {
        float4* iw4 = reinterpret_cast<float4*>(iw + (size_t)r * (size_t)n_idx);
        iw4[tid] = s4[((n_kv + n_gate) >> 2) + tid];
    }
}

cudaError_t NsaMhcState::v2_attn_prep_rest(int layer_id, const LayerAttnWeights& attn,
                                           Fp8GemmWorkspace& ws, int chunk_start, int tp_rank,
                                           int local_valid, int local_pad, bool keys_only,
                                           const __nv_bfloat16* x_local, cudaStream_t s,
                                           int local_row_off, int idx_skip_local) {
    if (!impl_ || local_valid < 0 || local_pad < local_valid || local_row_off < 0 ||
        local_row_off + local_valid > impl_->v2.local_cap ||
        (local_valid && !x_local)) return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    const int rank = tp_rank;
    const int ratio = attn.compress_ratio;
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    __nv_bfloat16* qr_dst = im->d_qr_ + (size_t)local_row_off * Q_LORA_RANK;
    __nv_bfloat16* iq_dst = im->d_iq_ + (size_t)local_row_off * INDEX_HEADS * INDEX_HEAD_DIM;
    float* iw_dst = im->d_iw_ + (size_t)local_row_off * INDEX_HEADS;
    float* cval_dst = im->v2.cval_local + (size_t)local_row_off * HEAD_DIM;
    float* cgate_dst = im->v2.cgate_local + (size_t)local_row_off * HEAD_DIM;
    // Wave 73: Post-state clip (e.g. L20 last_chunk) still projects comp_wkv
    // across all local_valid rows, while indexer projections (idx_wq_b,
    // iq RoPE/FP4, idx_weights_proj) only need the retained suffix
    // [idx_skip_local, local_valid), packed compactly at iq_dst/iw_dst offset 0.
    const bool clip_idx = (idx_skip_local > 0 && idx_skip_local < local_valid &&
                           im->v2.rank_map.balanced);
    const int idx_off = clip_idx ? idx_skip_local : 0;
    const int idx_rows = clip_idx ? (local_valid - idx_skip_local) : local_valid;
    cudaError_t e = cudaSuccess;
    if (local_valid > 0) {
        if (im->v2.qr_norm_pending) {
            im->v2.qr_norm_pending = 0;
            if (!keys_only) {
                const int fpk_mode = w73_fuse_prep_kv_mode();
                const bool emit_qr_lt = (fpk_mode == 2 && !clip_idx && local_valid > 64 &&
                                         (local_valid & 127) == 0 && local_row_off == 0 &&
                                         ws.act_fp8_buf() && ws.act_scale_buf() && ws.act_lt_scale_buf());
                if (emit_qr_lt) {
                    k_v2_qr_norm_quant_lt<true><<<local_valid, 256, 0, s>>>(
                        im->d_qkv_a_, attn.q_norm, qr_dst,
                        ws.act_fp8_buf(), ws.act_scale_buf(), ws.act_lt_scale_buf(), local_valid);
                    im->v2.qr_fp8_lt_rows = local_valid;
                } else {
                    k_v2_qr_norm_quant_lt<false><<<local_valid, 256, 0, s>>>(
                        im->d_qkv_a_, attn.q_norm, qr_dst,
                        nullptr, nullptr, nullptr, local_valid);
                }
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            }
        }
        static const bool w72_fuse_prep = [] {
            const char* v = std::getenv("DSV41_W72_FUSE_PREP_GEMM");
            return v && v[0] == '1' && !v[1];
        }();
        bool fused_x_done = false;
        const bool can_fuse = w72_fuse_prep && !clip_idx && attn.has_compressor && attn.comp_wkv &&
                              im->d_og_ && local_valid >= 64 && layer_id >= 0 && layer_id < 40 &&
                              ((ratio == 2 && attn.comp_wgate != nullptr) ||
                               (attn.has_indexer && !keys_only && attn.idx_weights_proj != nullptr));
        if (can_fuse) {
            auto& fp = im->v2.fused_prep[layer_id];
            const __nv_bfloat16* want_g = (ratio == 2) ? attn.comp_wgate : nullptr;
            const __nv_bfloat16* want_i = attn.has_indexer ? attn.idx_weights_proj : nullptr;
            const int n_kv = HEAD_DIM;
            const int n_gate = want_g ? HEAD_DIM : 0;
            const int n_idx = want_i ? INDEX_HEADS : 0;
            const int n_tot = n_kv + n_gate + n_idx;
            if (!fp.w || fp.k_ptr != attn.comp_wkv || fp.g_ptr != want_g || fp.i_ptr != want_i || fp.n_tot != n_tot) {
                if (fp.w) { cudaFree(fp.w); fp.w = nullptr; }
                const size_t bytes = (size_t)n_tot * (size_t)HIDDEN_DIM * sizeof(__nv_bfloat16);
                if (cudaMalloc(&fp.w, bytes) == cudaSuccess) {
                    k_w72_build_fused_prep_w<<<256, 256, 0, s>>>(
                        fp.w, attn.comp_wkv, want_g, want_i, n_kv, n_gate, n_idx, HIDDEN_DIM);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) return e;
                    fp.k_ptr = attn.comp_wkv;
                    fp.g_ptr = want_g;
                    fp.i_ptr = want_i;
                    fp.n_tot = n_tot;
                    fp.has_gate = (n_gate > 0);
                    fp.has_idx = (n_idx > 0);
                }
            }
            if (fp.w) {
                float* tmp_f32 = reinterpret_cast<float*>(im->d_og_);
                e = gemm_bf16_f32_v2(ws.cublas(), x_local, fp.w, tmp_f32,
                                     local_valid, fp.n_tot, HIDDEN_DIM, 1.f, s);
                if (e != cudaSuccess) return e;
                k_w72_split_prep_fused<<<local_valid, 256, 0, s>>>(
                    tmp_f32, cval_dst,
                    fp.has_gate ? cgate_dst : nullptr,
                    (fp.has_idx && !keys_only) ? iw_dst : nullptr,
                    local_valid, fp.n_tot, n_kv, n_gate, n_idx);
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
                if (ratio == 2 && !fp.has_gate) {
                    cudaMemsetAsync(cgate_dst, 0, (size_t)local_valid * HEAD_DIM * sizeof(float), s);
                }
                fused_x_done = true;
            }
        }
        if (attn.has_compressor && !fused_x_done) {
            if (!attn.comp_wkv) return cudaErrorInvalidValue;
            e = gemm_bf16_f32_v2(ws.cublas(), x_local, attn.comp_wkv, cval_dst,
                                 local_valid, HEAD_DIM, HIDDEN_DIM, 1.f, s);
            if (e != cudaSuccess) return e;
            if (ratio == 2 && attn.comp_wgate) {
                e = gemm_bf16_f32_v2(ws.cublas(), x_local, attn.comp_wgate, cgate_dst,
                                     local_valid, HEAD_DIM, HIDDEN_DIM, 1.f, s);
                if (e != cudaSuccess) return e;
            } else if (ratio == 2) {
                cudaMemsetAsync(cgate_dst, 0, (size_t)local_valid * HEAD_DIM * sizeof(float), s);
            }
        }
        if (attn.has_indexer && !keys_only && idx_rows > 0) {
            if (!attn.idx_wq_b.weight || !attn.idx_weights_proj) return cudaErrorInvalidValue;
            const __nv_bfloat16* qr_idx = qr_dst + (size_t)idx_off * Q_LORA_RANK;
            const __nv_bfloat16* x_idx = x_local + (size_t)idx_off * HIDDEN_DIM;
            if (!clip_idx && local_row_off == 0 && im->v2.qr_fp8_lt_rows == idx_rows) {
                e = ws.gemm_bf16_out_reuse_lt(attn.idx_wq_b, iq_dst, idx_rows, s);
            } else {
                im->v2.qr_fp8_lt_rows = 0;
                im->v2.qr_fp8_lt_gemm_m = 0;
                e = ws.gemm_bf16_out(qr_idx, attn.idx_wq_b, iq_dst, idx_rows, s);
            }
            if (e != cudaSuccess) return e;
            const long long iq_groups = (long long)idx_rows * INDEX_HEADS * (INDEX_HEAD_DIM / 32);
            const int idx_chunk_start = chunk_start + 4 * idx_off;
            V2RowPos iq_rp = v2_row_pos_for(im->v2.rank_map, idx_chunk_start, rank,
                                            idx_chunk_start + rank, 4);
            k_iq_rope_fp4_fused<<<(int)((iq_groups + 7) / 8), 256, 0, s>>>(
                iq_dst, freq, idx_rows, idx_chunk_start + rank, nullptr, -1, 4, iq_rp);
            if (!fused_x_done || !im->v2.fused_prep[layer_id].has_idx) {
                e = gemm_bf16_f32_v2(ws.cublas(), x_idx, attn.idx_weights_proj, iw_dst,
                                     idx_rows, INDEX_HEADS, HIDDEN_DIM, 1.f / 64.f, s);
                if (e != cudaSuccess) return e;
            }
        }
    }
    if (attn.has_compressor && local_pad > local_valid &&
        local_row_off + local_pad <= impl_->v2.local_cap) {
        cudaMemsetAsync(cval_dst + (size_t)local_valid * HEAD_DIM, 0,
                        (size_t)(local_pad - local_valid) * HEAD_DIM * sizeof(float), s);
        if (ratio == 2) cudaMemsetAsync(cgate_dst + (size_t)local_valid * HEAD_DIM, 0,
                        (size_t)(local_pad - local_valid) * HEAD_DIM * sizeof(float), s);
    }
    return cudaGetLastError();
}

cudaError_t NsaMhcState::v2_attn_wq_b(int layer_id, const LayerAttnWeights& attn,
                                      Fp8GemmWorkspace& ws, int chunk_start, int tp_rank,
                                      int local_valid, cudaStream_t s, int local_row_off,
                                      bool qr_reuse) {
    if (!impl_ || local_valid < 0 || local_row_off < 0 ||
        local_row_off + local_valid > impl_->v2.local_cap)
        return cudaErrorInvalidValue;
    if (local_valid == 0) return cudaSuccess;
    if (!attn.wq_b_full.weight) return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    const int ratio = attn.compress_ratio;
    const int bank = layer_kv_bank(layer_id);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    __nv_bfloat16* q_buf = im->d_attn_out_;
    const __nv_bfloat16* qr = im->d_qr_ + (size_t)local_row_off * Q_LORA_RANK;
    if ((size_t)local_valid * NUM_HEADS * HEAD_DIM > im->attn_out_elems)
        return cudaErrorInvalidValue;
    const int gemm_m = v2_prefill_gemm_pad(local_valid);
    if (local_row_off + gemm_m > impl_->v2.local_cap ||
        (size_t)gemm_m * NUM_HEADS * HEAD_DIM > im->attn_out_elems)
        return cudaErrorInvalidValue;
    const bool qr_lt_hit = (local_row_off == 0 && im->v2.qr_fp8_lt_rows == local_valid &&
                            (gemm_m == local_valid || im->v2.qr_fp8_lt_gemm_m == gemm_m));
    if (gemm_m > local_valid && !qr_lt_hit)
        cudaMemsetAsync(const_cast<__nv_bfloat16*>(qr) + (size_t)local_valid * Q_LORA_RANK, 0,
                        (size_t)(gemm_m - local_valid) * Q_LORA_RANK * 2, s);
    V2RowPos attn_rp = v2_row_pos_for(im->v2.rank_map, chunk_start, tp_rank,
                                      chunk_start + tp_rank, 4);
    const bool use_kvfp4 = pf_attn_kvfp4_enabled() && !im->v2_verify_save_kv && local_valid > 64 && ratio > 0 && bank >= 0 &&
                           layer_id >= 2 && layer_id <= pf_attn_kvfp4_max_l() &&
                           im->cur_comp_kv_fp4(bank) && im->v2.win_fp4;
    const bool use_wqbq = use_kvfp4 && pf_wqb_nvf4_q_enabled() && attn.pf_dense_fp4 &&
                          attn.pf_dense_fp4->active && q_buf;
    im->v2.qr_fp8_lt_rows = 0;
    im->v2.qr_fp8_lt_gemm_m = 0;
    cudaError_t e;
    if (use_wqbq)
        e = v2_pf_dense::pf_dense_wqb_nvf4_q(attn.pf_dense_fp4->wq_b, qr,
                                             reinterpret_cast<uint8_t*>(q_buf),
                                             local_valid, ws.act_fp8_buf(), freq, attn_rp, s);
    else if (local_valid > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
        e = v2_pf_dense::pf_dense_gemm_bf16(attn.pf_dense_fp4->wq_b, qr, q_buf, local_valid, ws.act_fp8_buf(), s);
    else if (qr_lt_hit && !checkpoint_prefill)
        e = ws.gemm_bf16_out_reuse_lt(attn.wq_b_full, q_buf, gemm_m, s);
    else if (qr_reuse && gemm_m == local_valid && !checkpoint_prefill)
        e = ws.gemm_bf16_out_reuse(attn.wq_b_full, q_buf, gemm_m, s);
    else
        e = ws.gemm_bf16_out(qr, attn.wq_b_full, q_buf, gemm_m, s);
    if (e != cudaSuccess) return e;
    return cudaGetLastError();
}

cudaError_t NsaMhcState::v2_comp_pack(int which, int half, int local_valid, int local_pad, cudaStream_t s) {
    if (!impl_ || !impl_->v2.ag_local || local_valid < 0 || local_pad < local_valid ||
        local_pad > impl_->v2.local_cap || half < 0 || half > 1) return cudaErrorInvalidValue;
    const float* src = which ? impl_->v2.cgate_local : impl_->v2.cval_local;
    if (!src) return cudaErrorInvalidValue;
    k_v2_comp_pack_half<<<local_pad, 256, 0, s>>>(src, static_cast<float*>(impl_->v2.ag_local),
                                                  local_valid, local_pad, half);
    return cudaGetLastError();
}

cudaError_t NsaMhcState::v2_comp_unpack(int which, int half, int M, int M_pad, cudaStream_t s) {
    if (!impl_ || !impl_->v2.ag_full || M <= 0 || M > M_pad || half < 0 || half > 1)
        return cudaErrorInvalidValue;
    float* dst = which ? impl_->d_cgate_ : impl_->d_cval_;
    if (!dst) return cudaErrorInvalidValue;
    k_v2_comp_unpack_half<<<M, 256, 0, s>>>(static_cast<const float*>(impl_->v2.ag_full), dst, M, half);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::v2_comp_pack4(int ratio, int local_valid, int local_pad, void* dst,
                                       cudaStream_t s, int src_row_off) {
    if (!impl_ || !impl_->v2.cval_local || !dst || local_valid < 0 || local_pad < local_valid ||
        src_row_off < 0 || src_row_off + local_valid > impl_->v2.local_cap ||
        (ratio != 1 && ratio != 2))
        return cudaErrorInvalidValue;
    k_v2_comp_pack4<<<local_pad, 256, 0, s>>>(impl_->v2.cval_local,
        ratio == 2 ? impl_->v2.cgate_local : nullptr, static_cast<uint8_t*>(dst),
        local_valid, local_pad, ratio, src_row_off);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::v2_comp_unpack4(int ratio, int M, int M_pad, cudaStream_t s,
                                         int dst_row_off, int src_row_off) {
    if (!impl_ || !impl_->v2.ag_full || !impl_->d_cval_ || M <= 0 || M > M_pad ||
        dst_row_off < 0 || src_row_off < 0 || src_row_off + M > impl_->v2.max_rows_pad ||
        (ratio != 1 && ratio != 2))
        return cudaErrorInvalidValue;
    Impl* im = impl_;
    if (w73_fuse_state_mode() >= 2 && !im->v2_verify_save_kv && !w72_nvfp4_kv_enabled() &&
        !pf_attn_kvfp4_enabled() && dst_row_off == 0 && src_row_off == 0 &&
        M <= im->v2.max_rows_pad) {
        im->v2.comp_ag_packed_rows = M;
        im->v2.comp_ag_packed_ratio = ratio;
        return cudaSuccess;
    }
    im->v2.comp_ag_packed_rows = 0;
    im->v2.comp_ag_packed_ratio = 0;
    if (src_row_off == 0) {
        k_v2_comp_unpack4<<<M, 128, 0, s>>>(static_cast<const uint8_t*>(impl_->v2.ag_full),
            impl_->d_cval_, ratio == 2 ? impl_->d_cgate_ : nullptr, M, ratio, dst_row_off);
    } else {
        k_v2_comp_unpack4_src<<<M, 128, 0, s>>>(static_cast<const uint8_t*>(impl_->v2.ag_full),
            impl_->d_cval_, ratio == 2 ? impl_->d_cgate_ : nullptr, M, ratio, dst_row_off,
            src_row_off);
    }
    return cudaGetLastError();
}

cudaError_t NsaMhcState::v2_attn_state(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                       int chunk_start, int tp_rank, int M, int M_pad,
                                       int local_valid, int local_pad, bool keys_only, bool index_bound,
                                       cudaStream_t s, int kv_row_off, int cval_row_off) {
    if (!impl_ || !impl_->v2.kv_full || M <= 0 || M_pad < M || (M_pad & 3) ||
        kv_row_off < 0 || kv_row_off + M > impl_->v2.max_rows_pad ||
        M > impl_->max_rows || M_pad > impl_->v2.max_rows_pad ||
        cval_row_off < 0 || cval_row_off + M > impl_->max_rows ||
        local_valid < 0 || local_pad < local_valid || local_valid > impl_->v2.local_cap)
        return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    const __nv_bfloat16* kv = im->v2.kv_full + (size_t)kv_row_off * HEAD_DIM;
    const bool kv_packed = kv_ag_fp8_layer(layer_id) && !im->v2_verify_save_kv &&
                           im->v2.kv_stage != nullptr &&
                           local_pad <= impl_->v2.local_cap;
    // Wave 43B: batched KV allgather places slot s at global rows
    // [G[s], G[s]+P[s]) in kv_full; packed rows are 544 B each.
    const uint8_t* kvp = reinterpret_cast<const uint8_t*>(im->v2.kv_full) +
                         (size_t)kv_row_off * 544;
    const float* cval = im->d_cval_ + (size_t)cval_row_off * HEAD_DIM;
    const float* cgate = im->d_cgate_ + (size_t)cval_row_off * HEAD_DIM;
    const int ratio = attn.compress_ratio;
    if (im->v2_verify_save_kv && M > 0 && M <= im->v2_verify_save_cap &&
        layer_id >= 0 && layer_id < NUM_LAYERS && kv_row_off == 0) {
        cudaMemcpyAsync(im->v2_verify_save_kv +
                            ((size_t)layer_id * im->v2_verify_save_cap) * HEAD_DIM,
                        kv, (size_t)M * HEAD_DIM * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, s);
        const int sbank = layer_kv_bank(layer_id);
        if (attn.has_compressor && ratio == 2 && sbank >= 0 && sbank < 3 &&
            im->v2_verify_save_cval && im->v2_verify_save_cgate && cval_row_off == 0) {
            const size_t off = (size_t)sbank * im->v2_verify_save_cap * HEAD_DIM;
            cudaMemcpyAsync(im->v2_verify_save_cval + off, cval,
                            (size_t)M * HEAD_DIM * sizeof(float),
                            cudaMemcpyDeviceToDevice, s);
            cudaMemcpyAsync(im->v2_verify_save_cgate + off, cgate,
                            (size_t)M * HEAD_DIM * sizeof(float),
                            cudaMemcpyDeviceToDevice, s);
        }
    }
    cudaError_t e = cudaSuccess;
    // 1. Window ring and contiguous absolute-indexed window buffer.
    __nv_bfloat16* ring = im->cur_window_rings() + (size_t)layer_id * WINDOW_SIZE * HEAD_DIM;
    const int lo = chunk_start >= WINDOW_SIZE - 1 ? chunk_start - (WINDOW_SIZE - 1) : 0;
    const int old = chunk_start - lo;
    im->v2.win_lo = lo;
    im->v2.win_old = old;
    const bool kvfp4_layer = pf_attn_kvfp4_enabled() && !im->v2_verify_save_kv && ratio > 0 && layer_id >= 2 &&
                             layer_id <= pf_attn_kvfp4_max_l() && layer_kv_bank(layer_id) >= 0;
    if (old > 0) k_v2_window_old<<<old, 128, 0, s>>>(im->v2.win, ring, lo, old);
    if (kv_packed) {
        // Wave 24-B: decode the 544 B/row MXFP8 KV allgather back to the exact
        // BF16 grid values (and emit the 288 B NVFP4 shadow from the same regs).
        if (kvfp4_layer && im->v2.win_fp4)
            e = sp64::kvfp4::decode_win_cur_fp4_packed(kvp, im->v2.win, im->v2.win_fp4, old, M, s);
        else
            e = sp64::kvfp4::decode_win_cur_bf16_packed(kvp, im->v2.win, old, M, s);
        if (e != cudaSuccess) return e;
    } else if (kvfp4_layer && im->v2.win_fp4) {
        // Wave 21: fused window copy + NVFP4 shadow quantization (rows [0,old)
        // come from win copied above; current rows are copied from kv_full and
        // quantized from the same registers).
        e = sp64::kvfp4::quantize_win_cur_fp4(kv, im->v2.win, im->v2.win_fp4, old, M, s);
        if (e != cudaSuccess) return e;
    } else {
        k_v2_window_cur<<<M, 128, 0, s>>>(im->v2.win, kv, old, M);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    const int ring_rows = M > WINDOW_SIZE ? WINDOW_SIZE : M;
    const __nv_bfloat16* ring_src = kv_packed ? (im->v2.win + (size_t)old * HEAD_DIM) : kv;
    k_v2_ring_update<<<ring_rows, 128, 0, s>>>(ring, ring_src, chunk_start, M);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    // 2. Compressor / compressed KV and index K persistence.
    if (attn.has_compressor) {
        const int bank = layer_kv_bank(layer_id);
        const int pending_rows = im->v2.comp_ag_packed_rows;
        const int pending_ratio = im->v2.comp_ag_packed_ratio;
        const bool use_packed_ag = (pending_rows == M &&
                                    pending_ratio == ratio &&
                                    cval_row_off == 0 && im->v2.ag_full != nullptr);
        im->v2.comp_ag_packed_rows = 0;
        im->v2.comp_ag_packed_ratio = 0;
        if (pending_rows > 0 && !use_packed_ag) return cudaErrorInvalidValue;
        if (w73_fuse_state_mode() >= 1 && !w72_nvfp4_kv_enabled() && !kvfp4_layer &&
            bank >= 0 && (ratio == 1 || ratio == 2)) {
            const int g0 = (ratio == 2) ? (chunk_start / 2) : chunk_start;
            const int n_out = (ratio == 2) ? (((chunk_start + M) / 2) - (chunk_start / 2)) : M;
            if (n_out > 0) {
                if (use_packed_ag) {
                    k_w73_pool_comp_rmsnorm_packed<<<n_out, 256, 0, s>>>(
                        static_cast<const float*>(im->v2.ag_full),
                        ratio == 2 && (attn.comp_wgate != nullptr),
                        attn.comp_norm, im->d_latent_, im->cur_kv_tail(), im->cur_score_tail(),
                        chunk_start, n_out, g0, ratio, bank);
                } else {
                    k_w73_pool_comp_rmsnorm<<<n_out, 256, 0, s>>>(
                        cval, ratio == 2 ? cgate : nullptr, attn.comp_norm,
                        im->d_latent_, im->cur_kv_tail(), im->cur_score_tail(),
                        chunk_start, n_out, g0, ratio, bank);
                }
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            }
            if (ratio == 2 && bank < 3) {
                if (use_packed_ag) {
                    k_w73_pool_comp_update_tail_packed<<<(HEAD_DIM + 127) / 128, 128, 0, s>>>(
                        static_cast<const float*>(im->v2.ag_full),
                        attn.comp_wgate != nullptr,
                        im->cur_kv_tail(), im->cur_score_tail(), chunk_start, M, bank);
                } else {
                    k_pool_comp_update_tail<<<(HEAD_DIM + 127) / 128, 128, 0, s>>>(
                        cval, attn.comp_wgate ? cgate : nullptr,
                        im->cur_kv_tail(), im->cur_score_tail(), chunk_start, M, bank);
                }
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            }
            if (n_out > 0) {
                if (attn.has_indexer && attn.owns_index_k) {
                    e = gemm_bf16_bf16_v2(ws.cublas(), im->d_latent_, attn.idx_wk, im->d_ik_,
                                          n_out, INDEX_HEAD_DIM, HEAD_DIM, s);
                    if (e != cudaSuccess) return e;
                    k_w73_ik_norm_rope_fp4_store<<<n_out, 128, 0, s>>>(
                        im->d_ik_, attn.idx_k_norm, im->d_freqs_[1],
                        im->cur_index_k(bank), im->cur_index_nib(bank), im->cur_index_scale(bank),
                        n_out, g0, ratio);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) return e;
                }
                k_w73_latent_rope_fp4_store<<<n_out, 256, 0, s>>>(
                    im->d_latent_, im->d_freqs_[1], im->cur_comp_kv(bank), n_out, g0, ratio);
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            }
            return cudaGetLastError();
        }
        if (use_packed_ag) {
            k_v2_comp_unpack4<<<M, 128, 0, s>>>(static_cast<const uint8_t*>(im->v2.ag_full),
                im->d_cval_, ratio == 2 ? im->d_cgate_ : nullptr, M, ratio, 0);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        int32_t* grp_pos = reinterpret_cast<int32_t*>(im->d_og_);
        k_group_positions<<<(M + 127) / 128, 128, 0, s>>>(grp_pos, M, ratio, chunk_start, nullptr);
        k_pool_comp_prefill_rows<<<dim3(M, (HEAD_DIM + 127) / 128), 128, 0, s>>>(
            cval, ratio == 2 ? cgate : nullptr, im->d_latent_,
            im->cur_kv_tail(), im->cur_score_tail(), chunk_start, M, ratio, bank);
        if (ratio == 2 && bank >= 0 && bank < 3)
            k_pool_comp_update_tail<<<(HEAD_DIM + 127) / 128, 128, 0, s>>>(
                cval, attn.comp_wgate ? cgate : nullptr,
                im->cur_kv_tail(), im->cur_score_tail(), chunk_start, M, bank);
        nsa_detail::launch_rmsnorm_inplace(im->d_latent_, attn.comp_norm, M, HEAD_DIM, s);
        if (attn.has_indexer && attn.owns_index_k && bank >= 0) {
            e = gemm_bf16_bf16_v2(ws.cublas(), im->d_latent_, attn.idx_wk, im->d_ik_,
                                  M, INDEX_HEAD_DIM, HEAD_DIM, s);
            if (e != cudaSuccess) return e;
            nsa_detail::launch_rmsnorm_inplace(im->d_ik_, attn.idx_k_norm, M, INDEX_HEAD_DIM, s);
            nsa_detail::launch_rope_tail64(im->d_ik_, im->d_freqs_[1], M, 1, INDEX_HEAD_DIM,
                                           0, 1, grp_pos, false, s, false);
            nsa_detail::launch_fp4_inplace_grid(im->d_ik_, M, INDEX_HEAD_DIM, 32, false, s);
            k_store_comp<<<(M * INDEX_HEAD_DIM + 255) / 256, 256, 0, s>>>(
                im->d_ik_, im->cur_index_k(bank), M, ratio, INDEX_HEAD_DIM, chunk_start, nullptr);
            k_store_index_fp4<<<(M + 7) / 8, 256, 0, s>>>(
                im->d_ik_, im->cur_index_nib(bank), im->cur_index_scale(bank),
                M, ratio, chunk_start);
        }
        nsa_detail::launch_rope_tail64(im->d_latent_, im->d_freqs_[1], M, 1, HEAD_DIM,
                                       0, 1, grp_pos, false, s, false);
        // Wave 15 / Wave 72: build the 288 B/row NVFP4 shadow before in-place FP4 rounding so the
        // shadow nibbles/scales match d_comp_kv_[bank] bit-for-bit.
        if (w72_nvfp4_kv_enabled() && !im->v2_verify_save_kv && bank >= 0 && im->cur_comp_kv_fp4(bank)) {
            e = w72_kv::launch_pack_kv_comp_nvfp4_288(im->d_latent_, im->cur_comp_kv_fp4(bank),
                                                      M, s, HEAD_DIM, ratio, chunk_start);
            if (e != cudaSuccess) return e;
        } else if (kvfp4_layer && bank >= 0 && im->cur_comp_kv_fp4(bank)) {
            e = sp64::kvfp4::quantize_comp_kv_fp4(im->d_latent_, im->cur_comp_kv_fp4(bank),
                                                  M, ratio, chunk_start, s);
            if (e != cudaSuccess) return e;
        }
        nsa_detail::launch_fp4_inplace_grid(im->d_latent_, M, HEAD_DIM, 16, true, s);
        if (bank >= 0)
            k_store_comp<<<(M * HEAD_DIM + 255) / 256, 256, 0, s>>>(
                im->d_latent_, im->cur_comp_kv(bank), M, ratio, HEAD_DIM, chunk_start, nullptr);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return cudaGetLastError();
}

NsaMhcState::V2IndexView NsaMhcState::v2_index_view(int layer_id) const {
    V2IndexView v;
    if (!impl_) return v;
    const Impl* im = impl_;
    const int bank = layer_kv_bank(layer_id);
    v.iq = im->d_iq_;
    v.iw = im->d_iw_;
    v.index_k = (bank >= 0) ? impl_->cur_index_k(bank) : nullptr;
    v.scores = im->d_scores_;
    v.score_words = im->score_words;
    v.cand_mask = im->d_cand_mask_;
    v.cand_local = im->v2.cand_local;
    v.topk = im->d_topk_idxs_;
    v.max_rows = im->max_rows;
    v.max_seq_len = im->max_seq_len;
    v.tp_rank = im->tp_rank;
    v.tp_size = im->tp_size;
    return v;
}

cudaError_t NsaMhcState::v2_index_legacy(int layer_id, const LayerAttnWeights& attn,
                                         int chunk_start, int tp_rank, int M, int local_valid,
                                         bool keys_only, bool index_bound, cudaStream_t s,
                                         int row_skip, int full_end, int local_row_off,
                                         int topk_row_off) {
    if (!impl_) return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    if (!attn.has_indexer || keys_only || local_valid <= 0) return cudaSuccess;
    Impl* im = impl_;
    const int ratio = attn.compress_ratio;
    const int bank = layer_kv_bank(layer_id);
    if (bank < 0 || !im->cur_index_k(bank)) return cudaErrorInvalidValue;
    const int topk_off = (topk_row_off >= 0) ? topk_row_off : local_row_off;
    if (local_row_off < 0 || local_row_off + local_valid > im->v2.local_cap ||
        topk_off < 0 || topk_off + local_valid > im->v2.local_cap)
        return cudaErrorInvalidValue;
    const int mask_bytes = sp_mask_bytes(full_end >= 0 ? full_end : chunk_start + M);
    const bool source = (layer_id == CANDIDATE_SOURCE_L);
    IndexPanel panel{chunk_start + tp_rank, local_valid, 4, tp_rank, mask_bytes};
    panel.rp = v2_row_pos_for(im->v2.rank_map, chunk_start, tp_rank,
                              chunk_start + tp_rank, 4);
    uint8_t* cand = source ? im->v2.cand_local
                           : im->d_cand_mask_ + (size_t)row_skip * mask_bytes;
    const __nv_bfloat16* iq = im->d_iq_ + (size_t)local_row_off * INDEX_HEADS * INDEX_HEAD_DIM;
    const float* iw = im->d_iw_ + (size_t)local_row_off * INDEX_HEADS;
    int32_t* topk = im->d_topk_idxs_ + (size_t)topk_off * INDEX_TOPK;
    const size_t scratch_bytes = im->attn_out_elems * sizeof(__nv_bfloat16);
    cudaError_t e = select_index_rows(panel, layer_id, ratio, im->max_seq_len, nullptr,
                                      iq, iw, im->cur_index_k(bank), nullptr,
                                      im->d_scores_, im->score_words, cand, topk,
                                      index_bound, im->d_attn_out_, scratch_bytes, s);
    if (e != cudaSuccess) return e;
    if (source) {
        k_v2_cand_scatter<<<local_valid, 128, 0, s>>>(
            im->v2.cand_local, im->d_cand_mask_ + (size_t)row_skip * mask_bytes,
            local_valid, mask_bytes, panel.rp);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return e;
}

cudaError_t NsaMhcState::v2_attn_apply(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                       int chunk_start, int tp_rank, int local_valid,
                                       __nv_bfloat16* out_local, cudaStream_t s, int local_row_off,
                                       bool q_precomputed, int topk_row_off) {
    const int ids_off = (topk_row_off >= 0) ? topk_row_off : local_row_off;
    if (!impl_ || local_valid < 0 || local_row_off < 0 ||
        local_row_off + local_valid > impl_->v2.local_cap ||
        ids_off < 0 || ids_off + local_valid > impl_->v2.local_cap)
        return cudaErrorInvalidValue;
    if (local_valid == 0) return cudaSuccess;
    if (!out_local || !attn.wq_b_full.weight || !attn.wo_a_full.weight || !attn.wo_b_full.weight)
        return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    const int ratio = attn.compress_ratio;
    const int bank = layer_kv_bank(layer_id);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    __nv_bfloat16* q_buf = q_precomputed
        ? (im->d_attn_out_ + (size_t)local_row_off * NUM_HEADS * HEAD_DIM)
        : im->d_attn_out_;
    const __nv_bfloat16* qr = im->d_qr_ + (size_t)local_row_off * Q_LORA_RANK;
    const int gemm_m = v2_prefill_gemm_pad(local_valid);
    if (q_precomputed) {
        if ((size_t)(local_row_off + local_valid) * NUM_HEADS * HEAD_DIM > im->attn_out_elems)
            return cudaErrorInvalidValue;
    } else {
        if ((size_t)local_valid * NUM_HEADS * HEAD_DIM > im->attn_out_elems)
            return cudaErrorInvalidValue;
        if (local_row_off + gemm_m > impl_->v2.local_cap ||
            (size_t)gemm_m * NUM_HEADS * HEAD_DIM > im->attn_out_elems)
            return cudaErrorInvalidValue;
    }
    const bool qr_lt_hit_app = (!q_precomputed && local_row_off == 0 &&
                                im->v2.qr_fp8_lt_rows == local_valid &&
                                (gemm_m == local_valid || im->v2.qr_fp8_lt_gemm_m == gemm_m));
    if (!q_precomputed && gemm_m > local_valid && !qr_lt_hit_app)
        cudaMemsetAsync(const_cast<__nv_bfloat16*>(qr) + (size_t)local_valid * Q_LORA_RANK, 0,
                        (size_t)(gemm_m - local_valid) * Q_LORA_RANK * 2, s);
    const int32_t* ids = (ratio > 0) ? im->d_topk_idxs_ + (size_t)ids_off * INDEX_TOPK : nullptr;
    V2RowPos attn_rp = v2_row_pos_for(im->v2.rank_map, chunk_start, tp_rank,
                                      chunk_start + tp_rank, 4);
    static const int pf_woa_fp4_max_l = [] {
        const char* e = std::getenv("DSV41_PF_WOA_FP4");
        if (e && e[0] && std::atoi(e) == 0) return -1;
        const char* m = std::getenv("DSV41_PF_WOA_FP4_MAX_L");
        return (m && m[0]) ? std::atoi(m) : 35;
    }();
    const bool use_kvfp4 = pf_attn_kvfp4_enabled() && !im->v2_verify_save_kv && local_valid > 64 && ratio > 0 && bank >= 0 &&
                           layer_id >= 2 && layer_id <= pf_attn_kvfp4_max_l() &&
                           im->cur_comp_kv_fp4(bank) && im->v2.win_fp4;
    const bool use_wqbq = use_kvfp4 && pf_wqb_nvf4_q_enabled() && attn.pf_dense_fp4 &&
                          attn.pf_dense_fp4->active && q_buf;
    static const bool apply_prof = [] {
        const char* v = std::getenv("DSV41_W72_APPLY_PROF");
        return v && v[0] == '1' && !v[1];
    }();
    static cudaEvent_t ap_ev[5] = {};
    static bool ap_init = false;
    static double ap_wqb = 0.0, ap_sp64 = 0.0, ap_woa = 0.0, ap_wob = 0.0;
    static int ap_cnt = 0;
    const bool do_ap = apply_prof && tp_rank == 0 && local_valid >= 2048;
    if (do_ap && !ap_init) {
        for (int i = 0; i < 5; ++i) cudaEventCreate(&ap_ev[i]);
        ap_init = true;
    }
    if (do_ap) cudaEventRecord(ap_ev[0], s);
    cudaError_t e = cudaSuccess;
    if (!q_precomputed) {
        const bool qr_lt_hit = qr_lt_hit_app;
        im->v2.qr_fp8_lt_rows = 0;
        im->v2.qr_fp8_lt_gemm_m = 0;
        if (use_wqbq)
            e = v2_pf_dense::pf_dense_wqb_nvf4_q(attn.pf_dense_fp4->wq_b, qr,
                                                 reinterpret_cast<uint8_t*>(q_buf),
                                                 local_valid, ws.act_fp8_buf(), freq, attn_rp, s);
        else if (local_valid > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
            e = v2_pf_dense::pf_dense_gemm_bf16(attn.pf_dense_fp4->wq_b, qr, q_buf, local_valid, ws.act_fp8_buf(), s);
        else if (qr_lt_hit && !checkpoint_prefill)
            e = ws.gemm_bf16_out_reuse_lt(attn.wq_b_full, q_buf, gemm_m, s);
        else
            e = ws.gemm_bf16_out(qr, attn.wq_b_full, q_buf, gemm_m, s);
        if (e != cudaSuccess) return e;
    } else {
        im->v2.qr_fp8_lt_rows = 0;
        im->v2.qr_fp8_lt_gemm_m = 0;
    }
    if (do_ap) cudaEventRecord(ap_ev[1], s);
    const bool use_w72_nvfp4 = w72_nvfp4_kv_enabled() && !im->v2_verify_save_kv &&
                               ratio > 0 && bank >= 0 && im->cur_comp_kv_fp4(bank) != nullptr;
    const __nv_bfloat16* cache = (ratio > 0 && bank >= 0) ? im->cur_comp_kv(bank) : im->v2.kv_full;
    const float* sink = attn.attn_sink_full ? attn.attn_sink_full : attn.attn_sink;
    bool wo_b_done = false;
    if (local_valid > 64 && layer_id <= pf_woa_fp4_max_l && attn.pf_dense_fp4 &&
        attn.pf_dense_fp4->active && attn.pf_dense_fp4->wo_a.valid()) {
        // Wave 13: direct sp64 -> MXFP4 epilogue (zero extra DRAM conversion)
        // feeding the 128x128x128 MXFP4 wo_a GEMM.
        if (use_wqbq)
            e = sp64::kvfp4::sparse_attn_p64_fused_kvfp4_preq_map<false, true, true>(
                reinterpret_cast<const uint8_t*>(q_buf), im->v2.win_fp4, im->cur_comp_kv_fp4(bank), ids, sink, freq,
                local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
        else if (use_kvfp4)
            e = sp64::kvfp4::sparse_attn_p64_fused_kvfp4_map<false, true, true>(
                q_buf, im->v2.win_fp4, im->cur_comp_kv_fp4(bank), ids, sink, freq,
                local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
        else
            e = sp64::sparse_attn_p64_fused_mxfp4_map<true>(
                q_buf, im->v2.win, cache, ids, sink, freq,
                local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
        if (e != cudaSuccess) return e;
        if (do_ap) cudaEventRecord(ap_ev[2], s);
        // Wave 21: wo_a directly emits quantized MXFP4 og into the (otherwise
        // unused 67 MB BF16) d_og_ scratch, feeding wo_b MXFP4 with zero
        // BF16 og round trip and no separate activation quantization kernel.
        uint8_t* og_q4 = reinterpret_cast<uint8_t*>(im->d_og_);
        uint8_t* og_s4 = og_q4 + (size_t)local_valid * ((O_GROUPS * O_LORA_RANK) / 2);
        e = v2_pf_dense::pf_dense_grouped_woa_mxfp4_q(attn.pf_dense_fp4->wo_a,
                                                      ws.act_fp8_buf(), ws.act_scale_buf(),
                                                      og_q4, og_s4, local_valid, O_GROUPS, s);
        if (e != cudaSuccess) return e;
        if (do_ap) cudaEventRecord(ap_ev[3], s);
        e = v2_pf_dense::pf_dense_mxfp4_gemm(og_q4, og_s4,
                                             (O_GROUPS * O_LORA_RANK) / 2,
                                             (O_GROUPS * O_LORA_RANK) / 32,
                                             attn.pf_dense_fp4->wo_b, local_valid, HIDDEN_DIM,
                                             out_local, HIDDEN_DIM, s);
        wo_b_done = true;
    } else if (local_valid > 64) {
        if (use_wqbq)
            e = sp64::kvfp4::sparse_attn_p64_fused_kvfp4_preq_map<true, true, false>(
                reinterpret_cast<const uint8_t*>(q_buf), im->v2.win_fp4, im->cur_comp_kv_fp4(bank), ids, sink, freq,
                local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
        else if (use_kvfp4)
            e = sp64::kvfp4::sparse_attn_p64_fused_kvfp4_map<true, true, false>(
                q_buf, im->v2.win_fp4, im->cur_comp_kv_fp4(bank), ids, sink, freq,
                local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
        else if (use_w72_nvfp4)
            e = sp64::sparse_attn_p64_fused_fp8_map<true, true, true, true>(
                q_buf, im->v2.win, reinterpret_cast<const __nv_bfloat16*>(im->cur_comp_kv_fp4(bank)),
                ids, sink, freq, local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
        else
            e = sp64::sparse_attn_p64_fused_fp8_map<true, true, true>(
                q_buf, im->v2.win, cache, ids, sink, freq,
                local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
        if (e != cudaSuccess) return e;
        if (do_ap) cudaEventRecord(ap_ev[2], s);
        static const bool w72_woa_fp8_out = [] {
            const char* v = std::getenv("DSV41_W72_WOA_FP8_OUT");
            return !v || !*v || std::atoi(v) != 0;
        }();
        const int woa_min_m = (w73_tail_opt_on() && w73_pf_any_m_on()) ? 96 : 128;
        const bool try_woa_fp8 = w72_woa_fp8_out && !checkpoint_prefill &&
                                 ((local_valid & 127) == 0 || (w73_pf_any_m_on() && local_valid >= woa_min_m)) &&
                                 O_GROUPS == 8 && !(attn.pf_dense_fp4 && attn.pf_dense_fp4->active);
        if (try_woa_fp8) {
            uint8_t* og_fp8 = reinterpret_cast<uint8_t*>(im->d_og_);
            uint8_t* sd_tmp = og_fp8 + (size_t)local_valid * (O_GROUPS * O_LORA_RANK);
            e = ws.grouped_woa_prequant_lt_fp8(attn.wo_a_full, ws.act_scale_buf(),
                                               og_fp8, sd_tmp, local_valid, O_GROUPS, s);
            if (e == cudaSuccess) {
                if (do_ap) cudaEventRecord(ap_ev[3], s);
                e = ws.gemm_prequant_lt_bf16_out(og_fp8, nullptr, attn.wo_b_full,
                                                 out_local, local_valid, s);
                if (e != cudaSuccess) return e;
                wo_b_done = true;
            } else {
                e = ws.grouped_woa_prequant_lt_bf16(attn.wo_a_full, ws.act_scale_buf(), im->d_og_,
                                                    local_valid, O_GROUPS, s);
            }
        } else {
            e = ws.grouped_woa_prequant_lt_bf16(attn.wo_a_full, ws.act_scale_buf(), im->d_og_,
                                                local_valid, O_GROUPS, s);
        }
    } else {
        if (use_w72_nvfp4)
            e = sp64::sparse_attn_p64_fused_fp8_map<false, true, true, true>(
                q_buf, im->v2.win, reinterpret_cast<const __nv_bfloat16*>(im->cur_comp_kv_fp4(bank)),
                ids, sink, freq, local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
        else
            e = sp64::sparse_attn_p64_fused_fp8_map<false, true, true>(
                q_buf, im->v2.win, cache, ids, sink, freq,
                local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
        if (e != cudaSuccess) return e;
        if (do_ap) cudaEventRecord(ap_ev[2], s);
        e = ws.grouped_woa_prequant_bf16(attn.wo_a_full, im->d_og_, local_valid, O_GROUPS, s);
    }
    if (e != cudaSuccess) return e;
    if (!wo_b_done) {
        if (do_ap) cudaEventRecord(ap_ev[3], s);
        if (local_valid > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
            e = v2_pf_dense::pf_dense_gemm_bf16(attn.pf_dense_fp4->wo_b, im->d_og_, out_local, local_valid, ws.act_fp8_buf(), s);
        else
            e = ws.gemm_bf16_out(im->d_og_, attn.wo_b_full, out_local, local_valid, s);
        if (e != cudaSuccess) return e;
    }
    if (do_ap) {
        cudaEventRecord(ap_ev[4], s);
        cudaEventSynchronize(ap_ev[4]);
        float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
        cudaEventElapsedTime(&t0, ap_ev[0], ap_ev[1]);
        cudaEventElapsedTime(&t1, ap_ev[1], ap_ev[2]);
        cudaEventElapsedTime(&t2, ap_ev[2], ap_ev[3]);
        cudaEventElapsedTime(&t3, ap_ev[3], ap_ev[4]);
        ap_wqb += t0; ap_sp64 += t1; ap_woa += t2; ap_wob += t3; ++ap_cnt;
        if (layer_id == 20 || layer_id == 39) {
            fprintf(stderr, "[W72_APPLY_PROF] L=%d cnt=%d lv=%d wq_b=%.2f sp64=%.2f wo_a=%.2f wo_b=%.2f sum=%.2f ms\n",
                    layer_id, ap_cnt, local_valid, ap_wqb, ap_sp64, ap_woa, ap_wob,
                    ap_wqb + ap_sp64 + ap_woa + ap_wob);
            ap_wqb = ap_sp64 = ap_woa = ap_wob = 0.0; ap_cnt = 0;
        }
    }
    return cudaGetLastError();
}

// Wave 73: Split-wo_b attention apply for 2-half / 4-slice wo_b + mHC-A + route -> streaming FP8-AG.
// Runs wq_b (if needed) + sp64 + wo_a ONCE across all local_valid rows (zero sp64/wo_a weight re-reads,
// preserves WOA_FP8_OUT=1 in d_og_ + ws.act_lt_scale_buf()). Caller then invokes v2_attn_apply_wob_slice
// per slice interleaved with mHC-A + route_sp + patch_route + publish_gather_band.
cudaError_t NsaMhcState::v2_attn_apply_to_woa(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                              int chunk_start, int tp_rank, int local_valid,
                                              cudaStream_t s, int local_row_off,
                                              bool q_precomputed, int topk_row_off,
                                              bool* out_og_fp8) {
    if (out_og_fp8) *out_og_fp8 = false;
    const int ids_off = (topk_row_off >= 0) ? topk_row_off : local_row_off;
    if (!impl_ || local_valid <= 64 || local_row_off < 0 ||
        local_row_off + local_valid > impl_->v2.local_cap ||
        ids_off < 0 || ids_off + local_valid > impl_->v2.local_cap || !out_og_fp8)
        return cudaErrorInvalidValue;
    if (!attn.wq_b_full.weight || !attn.wo_a_full.weight || !attn.wo_b_full.weight)
        return cudaErrorInvalidValue;
    if (checkpoint_prefill || (attn.pf_dense_fp4 && attn.pf_dense_fp4->active))
        return cudaErrorInvalidValue;
    Impl* im = impl_;
    const int ratio = attn.compress_ratio;
    const int bank = layer_kv_bank(layer_id);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    __nv_bfloat16* q_buf = q_precomputed
        ? (im->d_attn_out_ + (size_t)local_row_off * NUM_HEADS * HEAD_DIM)
        : im->d_attn_out_;
    const __nv_bfloat16* qr = im->d_qr_ + (size_t)local_row_off * Q_LORA_RANK;
    const int gemm_m = v2_prefill_gemm_pad(local_valid);
    if (q_precomputed) {
        if ((size_t)(local_row_off + local_valid) * NUM_HEADS * HEAD_DIM > im->attn_out_elems)
            return cudaErrorInvalidValue;
    } else {
        if ((size_t)local_valid * NUM_HEADS * HEAD_DIM > im->attn_out_elems)
            return cudaErrorInvalidValue;
        if (local_row_off + gemm_m > impl_->v2.local_cap ||
            (size_t)gemm_m * NUM_HEADS * HEAD_DIM > im->attn_out_elems)
            return cudaErrorInvalidValue;
    }
    const bool qr_lt_hit_woa = (!q_precomputed && local_row_off == 0 &&
                                im->v2.qr_fp8_lt_rows == local_valid &&
                                (gemm_m == local_valid || im->v2.qr_fp8_lt_gemm_m == gemm_m));
    if (!q_precomputed && gemm_m > local_valid && !qr_lt_hit_woa)
        cudaMemsetAsync(const_cast<__nv_bfloat16*>(qr) + (size_t)local_valid * Q_LORA_RANK, 0,
                        (size_t)(gemm_m - local_valid) * Q_LORA_RANK * 2, s);
    const int32_t* ids = (ratio > 0) ? im->d_topk_idxs_ + (size_t)ids_off * INDEX_TOPK : nullptr;
    V2RowPos attn_rp = v2_row_pos_for(im->v2.rank_map, chunk_start, tp_rank,
                                      chunk_start + tp_rank, 4);
    const bool use_kvfp4 = pf_attn_kvfp4_enabled() && !im->v2_verify_save_kv && ratio > 0 && bank >= 0 &&
                           layer_id >= 2 && layer_id <= pf_attn_kvfp4_max_l() &&
                           im->cur_comp_kv_fp4(bank) && im->v2.win_fp4;
    cudaError_t e = cudaSuccess;
    if (!q_precomputed) {
        const bool qr_lt_hit = qr_lt_hit_woa;
        im->v2.qr_fp8_lt_rows = 0;
        im->v2.qr_fp8_lt_gemm_m = 0;
        e = qr_lt_hit
            ? ws.gemm_bf16_out_reuse_lt(attn.wq_b_full, q_buf, gemm_m, s)
            : ws.gemm_bf16_out(qr, attn.wq_b_full, q_buf, gemm_m, s);
        if (e != cudaSuccess) return e;
    } else {
        im->v2.qr_fp8_lt_rows = 0;
        im->v2.qr_fp8_lt_gemm_m = 0;
    }
    const bool use_w72_nvfp4 = w72_nvfp4_kv_enabled() && !im->v2_verify_save_kv &&
                               ratio > 0 && bank >= 0 && im->cur_comp_kv_fp4(bank) != nullptr;
    const __nv_bfloat16* cache = (ratio > 0 && bank >= 0) ? im->cur_comp_kv(bank) : im->v2.kv_full;
    const float* sink = attn.attn_sink_full ? attn.attn_sink_full : attn.attn_sink;
    if (use_kvfp4)
        e = sp64::kvfp4::sparse_attn_p64_fused_kvfp4_map<true, true, false>(
            q_buf, im->v2.win_fp4, im->cur_comp_kv_fp4(bank), ids, sink, freq,
            local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
    else if (use_w72_nvfp4)
        e = sp64::sparse_attn_p64_fused_fp8_map<true, true, true, true>(
            q_buf, im->v2.win, reinterpret_cast<const __nv_bfloat16*>(im->cur_comp_kv_fp4(bank)),
            ids, sink, freq, local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
    else
        e = sp64::sparse_attn_p64_fused_fp8_map<true, true, true>(
            q_buf, im->v2.win, cache, ids, sink, freq,
            local_valid, attn_rp, ws.act_fp8_buf(), ws.act_scale_buf(), s, im->v2.win_lo);
    if (e != cudaSuccess) return e;

    static const bool w72_woa_fp8_out = [] {
        const char* v = std::getenv("DSV41_W72_WOA_FP8_OUT");
        return !v || !*v || std::atoi(v) != 0;
    }();
    const int woa_min_m = (w73_tail_opt_on() && w73_pf_any_m_on()) ? 96 : 128;
    const bool try_woa_fp8 = w72_woa_fp8_out &&
                             ((local_valid & 127) == 0 || (w73_pf_any_m_on() && local_valid >= woa_min_m)) &&
                             O_GROUPS == 8;
    if (try_woa_fp8) {
        uint8_t* og_fp8 = reinterpret_cast<uint8_t*>(im->d_og_);
        uint8_t* sd_tmp = og_fp8 + (size_t)local_valid * (O_GROUPS * O_LORA_RANK);
        e = ws.grouped_woa_prequant_lt_fp8(attn.wo_a_full, ws.act_scale_buf(),
                                           og_fp8, sd_tmp, local_valid, O_GROUPS, s);
        if (e == cudaSuccess) {
            *out_og_fp8 = true;
            return cudaGetLastError();
        }
    }
    e = ws.grouped_woa_prequant_lt_bf16(attn.wo_a_full, ws.act_scale_buf(), im->d_og_,
                                        local_valid, O_GROUPS, s);
    if (e != cudaSuccess) return e;
    *out_og_fp8 = false;
    return cudaGetLastError();
}

cudaError_t NsaMhcState::v2_attn_apply_wob_slice(const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                                 int row_off, int slice_rows, bool og_fp8,
                                                 __nv_bfloat16* out_local, cudaStream_t s) {
    if (!impl_ || row_off < 0 || slice_rows <= 0 || row_off + slice_rows > impl_->v2.local_cap ||
        !out_local || !attn.wo_b_full.weight)
        return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    constexpr int kOgCols = O_GROUPS * O_LORA_RANK;
    __nv_bfloat16* dst = out_local + (size_t)row_off * HIDDEN_DIM;
    if (og_fp8) {
        if ((row_off & 127) != 0 || slice_rows <= 64 || !ws.act_lt_scale_buf())
            return cudaErrorInvalidValue;
        const uint8_t* x_fp8 = reinterpret_cast<const uint8_t*>(im->d_og_) + (size_t)row_off * kOgCols;
        const uint8_t* x_lt = ws.act_lt_scale_buf() +
                              Fp8GemmWorkspace::lt_packed_scale_bytes(row_off, kOgCols);
        return ws.gemm_prequant_lt_bf16_out(x_fp8, x_lt, attn.wo_b_full, dst, slice_rows, s);
    }
    return ws.gemm_bf16_out(im->d_og_ + (size_t)row_off * kOgCols, attn.wo_b_full, dst, slice_rows, s);
}


// ============================================================================
// Wave 42: packed short-prompt prefill batched dense attention projections.
// Each slot s owns local packed rows [J[s], J[s]+lp[s]); dense projections
// run ONCE across all local rows (weight streamed once) while KV/comp/indexer
// state and sparse attention stay per slot.
// ============================================================================
cudaError_t NsaMhcState::v2_packed_attn_dense(int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int tp_rank, int nslots, const int* slot_J, const int* slot_lv,
        int total_rows, const __nv_bfloat16* x_all, cudaStream_t s) {
    if (!impl_ || !x_all || total_rows <= 0 || total_rows > impl_->v2.local_cap ||
        nslots <= 0 || nslots > 8 || !slot_J || !slot_lv) return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    im->v2.qr_fp8_lt_rows = 0;
    im->v2.qr_fp8_lt_gemm_m = 0;
    im->v2.qr_norm_pending = 0;
    im->v2.comp_ag_packed_rows = 0;
    const int ratio = attn.compress_ratio;
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    cudaError_t e = cudaSuccess;
    // 1. wqkv_a once for all packed local rows.
    if (total_rows > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
        e = v2_pf_dense::pf_dense_gemm_bf16(attn.pf_dense_fp4->wqkv_a, x_all, im->d_qkv_a_,
                                            total_rows, ws.act_fp8_buf(), s);
    else
        e = ws.gemm_bf16_out(x_all, attn.wqkv_a, im->d_qkv_a_, total_rows, s);
    if (e != cudaSuccess) return e;
    // 2. Per-slot norm split + KV RoPE (+ FP8 grid when BF16 KV wire) into
    //    kv_stage row slices (staged later per slot into the RDMA TX buffer).
    const V2RowPos kv_rp = v2_row_pos_for(im->v2.rank_map, 0, tp_rank, tp_rank, 4);
    for (int sl = 0; sl < nslots; ++sl) {
        const int Js = slot_J[sl], lv = slot_lv[sl];
        if (lv <= 0) continue;
        __nv_bfloat16* kv_bf = im->v2.kv_stage + (size_t)Js * HEAD_DIM;
        k_split_norm_qkv<<<dim3(lv, 2), 256, 0, s>>>(
            im->d_qkv_a_ + (size_t)Js * (Q_LORA_RANK + HEAD_DIM),
            attn.q_norm, attn.kv_norm, im->d_qr_ + (size_t)Js * Q_LORA_RANK,
            kv_bf, nullptr, freq, nullptr, layer_id, lv,
            Q_LORA_RANK + HEAD_DIM, nullptr, nullptr, nullptr, -1);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        nsa_detail::launch_rope_tail64(kv_bf, freq, lv, 1, HEAD_DIM, tp_rank, 4,
                                       nullptr, false, s, false, &kv_rp);
        const bool kv_pack = kv_ag_fp8_layer(layer_id) && !im->v2_verify_save_kv &&
                             im->v2.kv_stage != nullptr && lv <= im->v2.local_cap;
        if (!kv_pack) {
            e = Fp8GemmWorkspace::quantize_inplace_fp8_grid(kv_bf, lv, HEAD_DIM, s);
            if (e != cudaSuccess) return e;
        }
    }
    // 3. Compressor locals once for all rows.
    if (attn.has_compressor) {
        if (!attn.comp_wkv) return cudaErrorInvalidValue;
        e = gemm_bf16_f32_v2(ws.cublas(), x_all, attn.comp_wkv, im->v2.cval_local,
                             total_rows, HEAD_DIM, HIDDEN_DIM, 1.f, s);
        if (e != cudaSuccess) return e;
        if (ratio == 2 && attn.comp_wgate) {
            e = gemm_bf16_f32_v2(ws.cublas(), x_all, attn.comp_wgate, im->v2.cgate_local,
                                 total_rows, HEAD_DIM, HIDDEN_DIM, 1.f, s);
            if (e != cudaSuccess) return e;
        } else if (ratio == 2) {
            cudaMemsetAsync(im->v2.cgate_local, 0,
                            (size_t)total_rows * HEAD_DIM * sizeof(float), s);
        }
    }
    // 4. In a short packed prompt select_index_rows emits every visible
    // index directly. Preserve that path, its source masks and all K stores.
    static const bool skip_visible = [] {
        const char* v = std::getenv("DSV41_W48_PACK_VISIBLE");
        return v && v[0] == '1' && !v[1];
    }();
    bool needs_scores = !skip_visible || ratio <= 0 || !im->v2.rank_map.balanced;
    if (attn.has_indexer && !needs_scores) {
        for (int sl = 0; sl < nslots; ++sl) {
            const int lv = slot_lv[sl];
            if (lv > 0 && (kv_rp.pos(lv - 1) + 1) / ratio > INDEX_TOPK)
                needs_scores = true;
        }
    }
    if (attn.has_indexer && needs_scores) {
        if (!attn.idx_wq_b.weight || !attn.idx_weights_proj) return cudaErrorInvalidValue;
        e = ws.gemm_bf16_out(im->d_qr_, attn.idx_wq_b, im->d_iq_, total_rows, s);
        if (e != cudaSuccess) return e;
        for (int sl = 0; sl < nslots; ++sl) {
            const int Js = slot_J[sl], lv = slot_lv[sl];
            if (lv <= 0) continue;
            const long long iq_groups = (long long)lv * INDEX_HEADS * (INDEX_HEAD_DIM / 32);
            k_iq_rope_fp4_fused<<<(int)((iq_groups + 7) / 8), 256, 0, s>>>(
                im->d_iq_ + (size_t)Js * INDEX_HEADS * INDEX_HEAD_DIM,
                freq, lv, tp_rank, nullptr, -1, 4, kv_rp);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        e = gemm_bf16_f32_v2(ws.cublas(), x_all, attn.idx_weights_proj, im->d_iw_,
                             total_rows, INDEX_HEADS, HIDDEN_DIM, 1.f / 64.f, s);
        if (e != cudaSuccess) return e;
    }
    return cudaGetLastError();
}

cudaError_t NsaMhcState::v2_packed_attn_kv_pack(int layer_id, const LayerAttnWeights& attn,
        int lv, int lp, int Js, void* kv_tx, cudaStream_t s) {
    if (!impl_ || !kv_tx || lv <= 0 || lp < lv || Js < 0 ||
        Js + lp > impl_->v2.local_cap || lp > impl_->v2.local_cap) return cudaErrorInvalidValue;
    Impl* im = impl_;
    __nv_bfloat16* src = im->v2.kv_stage + (size_t)Js * HEAD_DIM;
    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(kv_tx);
    const bool kv_pack = kv_ag_fp8_layer(layer_id) && !im->v2_verify_save_kv &&
                         im->v2.kv_stage != nullptr && lp <= im->v2.local_cap;
    if (kv_pack) {
        cudaError_t e = sp64::kvfp4::pack_kv_mxfp8_544(src, reinterpret_cast<uint8_t*>(dst),
                                                       lv, lp, s);
        if (e != cudaSuccess) return e;
    } else {
        cudaError_t e = cudaMemcpyAsync(dst, src, (size_t)lv * HEAD_DIM * sizeof(__nv_bfloat16),
                                        cudaMemcpyDeviceToDevice, s);
        if (e != cudaSuccess) return e;
        if (lp > lv) cudaMemsetAsync(dst + (size_t)lv * HEAD_DIM, 0,
                                     (size_t)(lp - lv) * HEAD_DIM * sizeof(__nv_bfloat16), s);
    }
    return cudaGetLastError();
}

cudaError_t NsaMhcState::v2_packed_attn_wq_b(int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int total_rows, cudaStream_t s) {
    if (!impl_ || total_rows <= 0 || total_rows > impl_->v2.local_cap) return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    if (!attn.wq_b_full.weight) return cudaErrorInvalidValue;
    const int gemm_m = v2_prefill_gemm_pad(total_rows);
    if (gemm_m > impl_->v2.local_cap ||
        (size_t)gemm_m * NUM_HEADS * HEAD_DIM > im->attn_out_elems)
        return cudaErrorInvalidValue;
    if (gemm_m > total_rows)
        cudaMemsetAsync(im->d_qr_ + (size_t)total_rows * Q_LORA_RANK, 0,
                        (size_t)(gemm_m - total_rows) * Q_LORA_RANK * 2, s);
    __nv_bfloat16* q_buf = im->d_attn_out_;
    cudaError_t e;
    if (total_rows > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
        e = v2_pf_dense::pf_dense_gemm_bf16(attn.pf_dense_fp4->wq_b, im->d_qr_, q_buf,
                                            total_rows, ws.act_fp8_buf(), s);
    else
        e = ws.gemm_bf16_out(im->d_qr_, attn.wq_b_full, q_buf, gemm_m, s);
    return e == cudaSuccess ? cudaGetLastError() : e;
}

cudaError_t NsaMhcState::v2_packed_attn_sparse(int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int lv, int Js, cudaStream_t s) {
    if (!impl_ || lv <= 0 || Js < 0 || Js + lv > impl_->v2.local_cap)
        return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    const int ratio = attn.compress_ratio;
    const int bank = layer_kv_bank(layer_id);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    const __nv_bfloat16* q_buf = im->d_attn_out_ + (size_t)Js * NUM_HEADS * HEAD_DIM;
    const int32_t* ids = (ratio > 0) ? im->d_topk_idxs_ + (size_t)Js * INDEX_TOPK : nullptr;
    const __nv_bfloat16* cache = (ratio > 0 && bank >= 0) ? im->cur_comp_kv(bank) : im->v2.kv_full;
    const float* sink = attn.attn_sink_full ? attn.attn_sink_full : attn.attn_sink;
    const V2RowPos attn_rp = v2_row_pos_for(im->v2.rank_map, 0, im->tp_rank, im->tp_rank, 4);
    const size_t row_elems = (size_t)NUM_HEADS * HEAD_DIM;
    uint8_t* fp8_out = ws.act_fp8_buf() + (size_t)Js * row_elems;
    uint8_t* qscale = ws.act_scale_buf() + (size_t)Js * (row_elems / 32);
    if ((size_t)Js * row_elems + (size_t)lv * row_elems > (size_t)im->max_rows * row_elems)
        return cudaErrorInvalidValue;
    static const bool trim = [] {
        const char* v = std::getenv("DSV41_W48_PACK_TRIM");
        return v && v[0] == '1' && !v[1];
    }();
    if (trim && ids)
        return sp64::sparse_attn_p64_fused_fp8_map<false, true, true>(
            q_buf, im->v2.win, cache, ids, sink, freq, lv, attn_rp,
            fp8_out, qscale, s, im->v2.win_lo);
    cudaError_t e = sp64::sparse_attn_p64_fused_fp8_map<false, true>(
        q_buf, im->v2.win, cache, ids, sink, freq, lv, attn_rp,
        fp8_out, qscale, s, im->v2.win_lo);
    return e == cudaSuccess ? cudaGetLastError() : e;
}

cudaError_t NsaMhcState::v2_packed_attn_out_hoisted(const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int nslots, const int* slot_J, const int* slot_lv,
        const int* slot_lp, int total_rows, __nv_bfloat16* attn_partial, cudaStream_t s) {
    if (!impl_ || !attn_partial || total_rows <= 0 || total_rows > impl_->v2.local_cap ||
        nslots <= 0 || nslots > 8) return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    Impl* im = impl_;
    if (!attn.wo_a_full.weight || !attn.wo_b_full.weight) return cudaErrorInvalidValue;
    cudaError_t e = ws.grouped_woa_prequant_bf16(attn.wo_a_full, im->d_og_, total_rows,
                                                 O_GROUPS, s);
    if (e != cudaSuccess) return e;
    if (total_rows > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
        e = v2_pf_dense::pf_dense_gemm_bf16(attn.pf_dense_fp4->wo_b, im->d_og_, attn_partial,
                                            total_rows, ws.act_fp8_buf(), s);
    else
        e = ws.gemm_bf16_out(im->d_og_, attn.wo_b_full, attn_partial, total_rows, s);
    if (e != cudaSuccess) return e;
    // Restore zeroed padded rows exactly as the per-slot path (attn_partial is
    // memset to 0 at layer start and padded rows stay 0).
    for (int sl = 0; sl < nslots; ++sl) {
        const int Js = slot_J[sl], lv = slot_lv[sl], lp = slot_lp[sl];
        if (lp > lv) {
            cudaMemsetAsync(attn_partial + (size_t)(Js + lv) * HIDDEN_DIM, 0,
                            (size_t)(lp - lv) * HIDDEN_DIM * sizeof(__nv_bfloat16), s);
        }
    }
    return cudaGetLastError();
}

// ============================================================================
// Wave 70: Packed short-prefill vectorization (blockIdx.z = slot) + C4 packed
// chunk prefill (arbitrary per-slot chunk_start > 0).
// ============================================================================
static std::mutex& w70_nsa_map_mu() { static std::mutex mu; return mu; }
static std::unordered_map<const NsaMhcState*, W70NsaImplBase*>& w70_nsa_impl_map() {
    static std::unordered_map<const NsaMhcState*, W70NsaImplBase*> mp;
    return mp;
}
static inline W70NsaImplBase* w70_nsa_impl(const NsaMhcState* st) {
    std::lock_guard<std::mutex> lk(w70_nsa_map_mu());
    auto it = w70_nsa_impl_map().find(st);
    return it != w70_nsa_impl_map().end() ? it->second : nullptr;
}

struct W70PackedKvDesc {
    int nslots;
    int L[8];
    int Gs[8];
    __nv_bfloat16* rings[8];
};

template <bool KvPacked>
__global__ __launch_bounds__(256)
void k_w70_packed_kv_ring_vec(const void* __restrict__ kv_full,
                              __nv_bfloat16* __restrict__ win_base,
                              const __grid_constant__ W70PackedKvDesc desc) {
    const int s = blockIdx.y;
    if (s >= desc.nslots) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const int Ls = desc.L[s];
    if (r >= Ls) return;
    const int g = desc.Gs[s] + r;
    uint4 v0, v1;
    if constexpr (KvPacked) {
        const uint8_t* srow = reinterpret_cast<const uint8_t*>(kv_full) +
                              (size_t)g * sp64::kvfp4::KVAG8_ROW_BYTES;
        const float sc = sp64::kvfp4::kva8_ue8m0_to_f(srow[512 + (lane >> 1)]);
        const uint4 q = *reinterpret_cast<const uint4*>(srow + lane * 16);
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
        uint32_t ow[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            sp64::kvfp4::kva8_decode_pair((uint16_t)(w[j >> 1] >> (16 * (j & 1))), sc, ow[j]);
        v0 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        v1 = make_uint4(ow[4], ow[5], ow[6], ow[7]);
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(kv_full) + (size_t)g * HEAD_DIM + lane * 16);
        v0 = src[0];
        v1 = src[1];
    }
    uint4* dst = reinterpret_cast<uint4*>(win_base + (size_t)g * HEAD_DIM + lane * 16);
    dst[0] = v0;
    dst[1] = v1;
    if (r >= Ls - WINDOW_SIZE) {
        uint4* rdst = reinterpret_cast<uint4*>(
            desc.rings[s] + (size_t)(r & (WINDOW_SIZE - 1)) * HEAD_DIM + lane * 16);
        rdst[0] = v0;
        rdst[1] = v1;
    }
}

struct W70PackedSp64Desc {
    int nslots;
    int lv[8];
    int Js[8];
    int Gs[8];
    const __nv_bfloat16* cache[8];
};

template <bool TrimTail>
__global__ __launch_bounds__(256, 1)
void k_w70_packed_sp64_attn_vec(const __nv_bfloat16* __restrict__ q_base,
                                const __nv_bfloat16* __restrict__ win_base,
                                const int* __restrict__ ids_base,
                                const float* __restrict__ sink,
                                const float* __restrict__ freq,
                                uint8_t* __restrict__ out_base,
                                uint8_t* __restrict__ scales_base,
                                V2RowPos rp,
                                const __grid_constant__ W70PackedSp64Desc desc) {
    using namespace sp64::detail;
    const int sl = blockIdx.z;
    const int r = blockIdx.x;
    if (sl >= desc.nslots) return;
    int rows = 0, Js = 0, Gs = 0;
    const __nv_bfloat16* cache = nullptr;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i == sl) {
            rows = desc.lv[i];
            Js = desc.Js[i];
            Gs = desc.Gs[i];
            cache = desc.cache[i];
        }
    }
    if (r >= rows) return;
    const __nv_bfloat16* query = q_base + (size_t)Js * NUM_HEADS * HEAD_DIM;
    const __nv_bfloat16* win = win_base + (size_t)Gs * HEAD_DIM;
    const int* indices = ids_base ? (ids_base + (size_t)Js * INDEX_TOPK) : nullptr;
    uint8_t* out = out_base + (size_t)Js * NUM_HEADS * HEAD_DIM;
    uint8_t* scales = scales_base + (size_t)Js * (NUM_HEADS * HEAD_DIM / 32);

    extern __shared__ __align__(128) unsigned char raw[];
    Shared& s = *reinterpret_cast<Shared*>(raw);
    const int pos = rp.pos(r), tid = threadIdx.x;
    const int w = tid / 32, lane = tid % 32, g = w / 2, half = w % 2, a = lane / 4, b = lane % 4;
    const unsigned base = smaddr(raw);
    const float2* cs = reinterpret_cast<const float2*>(freq + (size_t)pos * sp64::rotary);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int h = tid / 64 + 4 * j, chunk = tid % 64;
        copy16(base + swizzle(h, chunk), query + ((size_t)r * 64 + h) * 512 + chunk * 8);
    }
    commit();
    if (tid < 128) {
        int i = pos - 127 + tid;
        int p = max(0, i);
        s.ptr[tid] = win + (size_t)p * 512;
        unsigned mask = __ballot_sync(~0u, i >= 0);
        if (!lane) s.mask[w] = mask;
    }
    const bool has_ids = indices != nullptr;
    #pragma unroll
    for (int j = 0; j < 512; j += 256) {
        int k = has_ids ? indices[(size_t)r * 512 + j + tid] : -1;
        s.ptr[128 + j + tid] = k < 0 ? win : cache + (size_t)k * 512;
        unsigned mask = __ballot_sync(~0u, k >= 0);
        if (!lane) s.mask[4 + j / 32 + w] = mask;
    }
    wait();
    __syncthreads();
    const unsigned ld = base + swizzle(lane % 16, half * 32 + lane / 16);
    const unsigned ldK = base + swizzle(lane % 8 + lane / 16 * 8, half * 32 + lane / 8 % 2);
    uint4 q[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) q[j] = matrix<false>(((ld ^ (j % 4 * 32)) + g * 16384 + j / 4 * 128));
    __syncthreads();
    unsigned goff[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) goff[j] = swizzle(tid / 64 + j * 4, tid % 64);
    auto gather = [&](int t) {
        unsigned dst = base + (t % 4) * 16384;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int key = tid / 64 + j * 4, chunk = tid % 64;
            copy16(dst + goff[j], s.ptr[t * 16 + key] + chunk * 8);
        }
        commit();
    };
    if (r + 32 < rows) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const __nv_bfloat16* p = query + (size_t)(r + 32) * 32768 + 64 * (tid + j * 256);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
        }
    }
    gather(0);
    gather(1);
    if (half) {
        #pragma unroll
        for (int j = 12; j < 16; ++j) {
            float2 c0 = cs[(j - 12) * 8 + b], c1 = cs[(j - 12) * 8 + b + 4];
            uint4& v = q[j];
            v.x = rotate(v.x, c0); v.y = rotate(v.y, c0);
            v.z = rotate(v.z, c1); v.w = rotate(v.w, c1);
        }
    }
    float acc[32][4] = {};
    float mx = -1.e30f, sum = 0.f;
    auto pv = [&](int t) {
        int slot = t & 1;
        uint2 p0 = s.prob[slot][g * 2][lane], p1 = s.prob[slot][g * 2 + 1][lane];
        uint4 p = make_uint4(p0.x, p1.x, p0.y, p1.y);
        float f0 = s.alpha[slot][g * 2][a], f1 = s.alpha[slot][g * 2 + 1][a];
        if (__any_sync(~0u, f0 != 1.f || f1 != 1.f)) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                acc[j][0] *= f0; acc[j][1] *= f0;
                acc[j][2] *= f1; acc[j][3] *= f1;
            }
        }
        #pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 4) {
            uint4 vs[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int j = j0 + u;
                vs[u] = matrix<true>(((ld ^ (j % 4 * 32)) + (t & 3) * 16384 + j / 4 * 128));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int j = j0 + u;
                uint4 v = vs[u];
                mma(acc[j * 2], p, v.x, v.y);
                mma(acc[j * 2 + 1], p, v.z, v.w);
            }
        }
    };
    wait();
    __syncthreads();
    int T = (!has_ids) ? 8 : 40;
    if constexpr (TrimTail) {
        if (has_ids) {
            int end = 20;
            while (end > 4 && s.mask[end - 1] == 0u) --end;
            T = min(40, 2 * (end + 1));
        }
    }
    #pragma unroll 2
    for (int t = 0; t < T; ++t) {
        int slot = t & 1;
        float z[2][4] = {};
        #pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 4) {
            uint4 ks[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int j = j0 + u;
                ks[u] = matrix<false>(((ldK ^ (j % 4 * 32)) + (t & 3) * 16384 + j / 4 * 128));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int j = j0 + u;
                uint4 k = ks[u];
                mma(z[0], q[j], k.x, k.y);
                mma(z[1], q[j], k.z, k.w);
            }
        }
        float4 lo = make_float4(z[0][0], z[0][1], z[1][0], z[1][1]);
        float4 hi = make_float4(z[0][2], z[0][3], z[1][2], z[1][3]);
        s.score[slot][w][lane] = half ? lo : hi;
        float4 own = half ? hi : lo;
        wait();
        __syncthreads();
        if (t + 2 < T) gather(t + 2);
        if (t) pv(t - 1);
        float4 v = s.score[slot][w ^ 1][lane];
        float sc[4] = {v.x + own.x, v.y + own.y, v.z + own.z, v.w + own.w};
        unsigned valid = s.mask[t / 2] >> ((t & 1) * 16 + 2 * b);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            sc[i] = (valid & (1u << ((i / 2) * 8 + i % 2))) ? sc[i] * (log2e * 0.044194173824f) : -CUDART_INF_F;
        float m = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        float prev = mx;
        mx = fmaxf(mx, m);
        float f = exp2f(prev - mx);
        #pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = exp2f(sc[i] - mx);
        sum = sum * f + ((sc[0] + sc[1]) + (sc[2] + sc[3]));
        s.prob[slot][w][lane] = make_uint2(pack(sc[0], sc[1]), pack(sc[2], sc[3]));
        if (!b) s.alpha[slot][w][a] = f;
    }
    sum += __shfl_xor_sync(~0u, sum, 2);
    sum += __shfl_xor_sync(~0u, sum, 1);
    if (!b) s.norm[w][a] = 1.f / (sum + exp2f(sink[w * 8 + a] * log2e - mx));
    __syncthreads();
    pv(T - 1);
    __syncthreads();
    uint16_t* tmp = reinterpret_cast<uint16_t*>(raw) + w * 2048;
    uint8_t* sf = raw + 32768 + w * 128;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float inv = s.norm[2 * g + h][a];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 x[4];
            float am = 1.e-4f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float* v = acc[j * 4 + i] + 2 * h;
                unsigned y = pack(v[0] * inv, v[1] * inv);
                if (j >= 6 && half) {
                    float2 c = cs[(j - 6) * 16 + i * 4 + b];
                    y = rotate(y, make_float2(c.x, -c.y));
                }
                x[i] = unpack(y);
                am = fmaxf(am, fmaxf(fabsf(x[i].x), fabsf(x[i].y)));
            }
            am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
            am = fmaxf(am, __shfl_xor_sync(~0u, am, 2));
            unsigned e = (__float_as_uint(am * (1.f / 448.f)) + 0x7fffffu) >> 23;
            if (!b) sf[(h * 8 + a) * 8 + j] = e;
            float mul = __uint_as_float((254u - e) << 23);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                tmp[(h * 8 + a) * 128 + ((j * 16 + i * 4 + b) ^ (a * 8))] = __nv_cvt_float2_to_fp8x2(
                    make_float2(x[i].x * mul, x[i].y * mul), __NV_SATFINITE, __NV_E4M3);
        }
    }
    __syncwarp();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int h = lane / 16 + j * 2;
        int c = lane % 16;
        auto* p = reinterpret_cast<uint4*>(out) + (r * 64 + g * 16 + h) * 32 + half * 16 + c;
        uint4 v = reinterpret_cast<uint4*>(tmp)[h * 16 + (c ^ (h & 7))];
        unsigned long long policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0],{%1,%2,%3,%4},%5;"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
    }
    int h = lane / 2, c = (lane % 2) * 4 + half * 8;
    int head = g * 16 + h;
    int off = (r * 64 + head) * 16 + c;
    *reinterpret_cast<unsigned*>(scales + off) = reinterpret_cast<unsigned*>(sf)[lane];
}

// Vectorized KV unpack + ring update across all short-prefill slots (chunk_start == 0, Mpack <= 4096).
cudaError_t w70_v2_packed_attn_kv_ring_vec(NsaMhcState& st, int layer_id, int nslots,
        const int* banks, const int* L, const int* Gs, const int* lp, cudaStream_t s) {
    W70NsaImplBase* im = w70_nsa_impl(&st);
    if (!im || !im->v2.kv_full || !im->v2.win || nslots <= 0 || nslots > 8)
        return cudaErrorInvalidValue;
    W70PackedKvDesc desc{};
    desc.nslots = nslots;
    int max_L = 0;
    bool all_packed = kv_ag_fp8_layer(layer_id) && !im->v2_verify_save_kv && im->v2.kv_stage != nullptr;
    const int saved = im->active_slot;
    for (int i = 0; i < nslots; ++i) {
        if (Gs[i] + L[i] > im->max_rows + WINDOW_SIZE) return cudaErrorInvalidValue;
        if (lp[i] > im->v2.local_cap) all_packed = false;
        desc.L[i] = L[i];
        desc.Gs[i] = Gs[i];
        if (L[i] > max_L) max_L = L[i];
        im->active_slot = banks[i];
        desc.rings[i] = im->cur_window_rings() + (size_t)layer_id * WINDOW_SIZE * HEAD_DIM;
    }
    im->active_slot = saved;
    if (max_L <= 0) return cudaSuccess;
    dim3 grid((max_L + 7) / 8, nslots);
    if (all_packed)
        k_w70_packed_kv_ring_vec<true><<<grid, 256, 0, s>>>(im->v2.kv_full, im->v2.win, desc);
    else
        k_w70_packed_kv_ring_vec<false><<<grid, 256, 0, s>>>(im->v2.kv_full, im->v2.win, desc);
    return cudaGetLastError();
}

// Vectorized blockIdx.z = slot sparse attention across all short-prefill slots (960 -> 120 launches).
cudaError_t w70_v2_packed_attn_sparse_vec(NsaMhcState& st, int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int nslots, const int* banks, const int* lv, const int* Js,
        const int* Gs, cudaStream_t s) {
    W70NsaImplBase* im = w70_nsa_impl(&st);
    if (!im || nslots <= 0 || nslots > 8) return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    const int ratio = attn.compress_ratio;
    const int kbank = layer_kv_bank(layer_id);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    const float* sink = attn.attn_sink_full ? attn.attn_sink_full : attn.attn_sink;
    if (!sink || !freq) return cudaErrorInvalidValue;
    W70PackedSp64Desc desc{};
    desc.nslots = nslots;
    int max_lv = 0;
    const int saved = im->active_slot;
    const V2RowPos rp0 = v2_row_pos_for(im->v2.rank_map, 0, im->tp_rank, im->tp_rank, 4);
    for (int i = 0; i < nslots; ++i) {
        if (lv[i] <= 0 || Js[i] < 0 || Js[i] + lv[i] > im->v2.local_cap)
            return cudaErrorInvalidValue;
        desc.lv[i] = lv[i];
        desc.Js[i] = Js[i];
        desc.Gs[i] = Gs[i];
        if (lv[i] > max_lv) max_lv = lv[i];
        im->active_slot = banks[i];
        desc.cache[i] = (ratio > 0 && kbank >= 0) ? im->cur_comp_kv(kbank) : (im->v2.win + (size_t)Gs[i] * HEAD_DIM);
    }
    im->active_slot = saved;
    const int32_t* ids = (ratio > 0) ? im->d_topk_idxs_ : nullptr;
    static const bool trim = [] {
        const char* v = std::getenv("DSV41_W48_PACK_TRIM");
        return v && v[0] == '1' && !v[1];
    }();
    constexpr int smem_bytes = sizeof(sp64::detail::Shared);
    static bool attr_ok = false;
    if (!attr_ok) {
        cudaError_t ae = cudaFuncSetAttribute(k_w70_packed_sp64_attn_vec<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (ae == cudaSuccess)
            ae = cudaFuncSetAttribute(k_w70_packed_sp64_attn_vec<true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (ae != cudaSuccess) return ae;
        attr_ok = true;
    }
    dim3 grid(max_lv, 1, nslots);
    if (trim && ids)
        k_w70_packed_sp64_attn_vec<true><<<grid, 256, smem_bytes, s>>>(
            im->d_attn_out_, im->v2.win, ids, sink, freq, ws.act_fp8_buf(), ws.act_scale_buf(), rp0, desc);
    else
        k_w70_packed_sp64_attn_vec<false><<<grid, 256, smem_bytes, s>>>(
            im->d_attn_out_, im->v2.win, ids, sink, freq, ws.act_fp8_buf(), ws.act_scale_buf(), rp0, desc);
    return cudaGetLastError();
}

// Wave 70: Packed chunk prefill helpers supporting arbitrary per-slot chunk_start >= 0 (C4).
cudaError_t w70_v2_packed_attn_dense_off(NsaMhcState& st, int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int tp_rank, int nslots, const int* slot_J, const int* slot_lv,
        const int* slot_start, int total_rows, const __nv_bfloat16* x_all, cudaStream_t s) {
    W70NsaImplBase* im = w70_nsa_impl(&st);
    if (!im || !x_all || total_rows <= 0 || total_rows > im->v2.local_cap ||
        nslots <= 0 || nslots > 8 || !slot_J || !slot_lv || !slot_start)
        return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    im->v2.qr_fp8_lt_rows = 0;
    im->v2.qr_fp8_lt_gemm_m = 0;
    im->v2.qr_norm_pending = 0;
    im->v2.comp_ag_packed_rows = 0;
    im->v2.comp_ag_packed_ratio = 0;
    const int ratio = attn.compress_ratio;
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    cudaError_t e = cudaSuccess;
    if (total_rows > 64 && attn.pf_dense_fp4 && attn.pf_dense_fp4->active)
        e = v2_pf_dense::pf_dense_gemm_bf16(attn.pf_dense_fp4->wqkv_a, x_all, im->d_qkv_a_,
                                            total_rows, ws.act_fp8_buf(), s);
    else
        e = ws.gemm_bf16_out(x_all, attn.wqkv_a, im->d_qkv_a_, total_rows, s);
    if (e != cudaSuccess) return e;
    for (int sl = 0; sl < nslots; ++sl) {
        const int Js = slot_J[sl], lv = slot_lv[sl], st_pos = slot_start[sl];
        if (lv <= 0) continue;
        const V2RowPos kv_rp = v2_row_pos_for(im->v2.rank_map, st_pos, tp_rank, st_pos + tp_rank, 4);
        __nv_bfloat16* kv_bf = im->v2.kv_stage + (size_t)Js * HEAD_DIM;
        k_split_norm_qkv<<<dim3(lv, 2), 256, 0, s>>>(
            im->d_qkv_a_ + (size_t)Js * (Q_LORA_RANK + HEAD_DIM),
            attn.q_norm, attn.kv_norm, im->d_qr_ + (size_t)Js * Q_LORA_RANK,
            kv_bf, nullptr, freq, nullptr, layer_id, lv,
            Q_LORA_RANK + HEAD_DIM, nullptr, nullptr, nullptr, -1);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        nsa_detail::launch_rope_tail64(kv_bf, freq, lv, 1, HEAD_DIM, st_pos + tp_rank, 4,
                                       nullptr, false, s, false, &kv_rp);
        const bool kv_pack = kv_ag_fp8_layer(layer_id) && !im->v2_verify_save_kv &&
                             im->v2.kv_stage != nullptr && lv <= im->v2.local_cap;
        if (!kv_pack) {
            e = Fp8GemmWorkspace::quantize_inplace_fp8_grid(kv_bf, lv, HEAD_DIM, s);
            if (e != cudaSuccess) return e;
        }
    }
    if (attn.has_compressor) {
        if (!attn.comp_wkv) return cudaErrorInvalidValue;
        e = gemm_bf16_f32_v2(ws.cublas(), x_all, attn.comp_wkv, im->v2.cval_local,
                             total_rows, HEAD_DIM, HIDDEN_DIM, 1.f, s);
        if (e != cudaSuccess) return e;
        if (ratio == 2 && attn.comp_wgate) {
            e = gemm_bf16_f32_v2(ws.cublas(), x_all, attn.comp_wgate, im->v2.cgate_local,
                                 total_rows, HEAD_DIM, HIDDEN_DIM, 1.f, s);
            if (e != cudaSuccess) return e;
        } else if (ratio == 2) {
            cudaMemsetAsync(im->v2.cgate_local, 0,
                            (size_t)total_rows * HEAD_DIM * sizeof(float), s);
        }
    }
    static const bool skip_visible = [] {
        const char* v = std::getenv("DSV41_W48_PACK_VISIBLE");
        return v && v[0] == '1' && !v[1];
    }();
    bool needs_scores = !skip_visible || ratio <= 0 || !im->v2.rank_map.balanced;
    if (attn.has_indexer && !needs_scores) {
        for (int sl = 0; sl < nslots; ++sl) {
            const int lv = slot_lv[sl], st_pos = slot_start[sl];
            const V2RowPos kv_rp = v2_row_pos_for(im->v2.rank_map, st_pos, tp_rank, st_pos + tp_rank, 4);
            if (lv > 0 && (kv_rp.pos(lv - 1) + 1) / ratio > INDEX_TOPK)
                needs_scores = true;
        }
    }
    if (attn.has_indexer && needs_scores) {
        if (!attn.idx_wq_b.weight || !attn.idx_weights_proj) return cudaErrorInvalidValue;
        e = ws.gemm_bf16_out(im->d_qr_, attn.idx_wq_b, im->d_iq_, total_rows, s);
        if (e != cudaSuccess) return e;
        for (int sl = 0; sl < nslots; ++sl) {
            const int Js = slot_J[sl], lv = slot_lv[sl], st_pos = slot_start[sl];
            if (lv <= 0) continue;
            const V2RowPos kv_rp = v2_row_pos_for(im->v2.rank_map, st_pos, tp_rank, st_pos + tp_rank, 4);
            const long long iq_groups = (long long)lv * INDEX_HEADS * (INDEX_HEAD_DIM / 32);
            k_iq_rope_fp4_fused<<<(int)((iq_groups + 7) / 8), 256, 0, s>>>(
                im->d_iq_ + (size_t)Js * INDEX_HEADS * INDEX_HEAD_DIM,
                freq, lv, st_pos + tp_rank, nullptr, -1, 4, kv_rp);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        e = gemm_bf16_f32_v2(ws.cublas(), x_all, attn.idx_weights_proj, im->d_iw_,
                             total_rows, INDEX_HEADS, HIDDEN_DIM, 1.f / 64.f, s);
        if (e != cudaSuccess) return e;
    }
    return cudaGetLastError();
}

cudaError_t w70_v2_packed_attn_sparse_off(NsaMhcState& st, int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int lv, int Js, int chunk_start, cudaStream_t s) {
    W70NsaImplBase* im = w70_nsa_impl(&st);
    if (!im || lv <= 0 || Js < 0 || Js + lv > im->v2.local_cap || chunk_start < 0)
        return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    const int ratio = attn.compress_ratio;
    const int bank = layer_kv_bank(layer_id);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    const __nv_bfloat16* q_buf = im->d_attn_out_ + (size_t)Js * NUM_HEADS * HEAD_DIM;
    const int32_t* ids = (ratio > 0) ? im->d_topk_idxs_ + (size_t)Js * INDEX_TOPK : nullptr;
    const __nv_bfloat16* cache = (ratio > 0 && bank >= 0) ? im->cur_comp_kv(bank) : im->v2.kv_full;
    const float* sink = attn.attn_sink_full ? attn.attn_sink_full : attn.attn_sink;
    const V2RowPos attn_rp = v2_row_pos_for(im->v2.rank_map, chunk_start, im->tp_rank,
                                            chunk_start + im->tp_rank, 4);
    const size_t row_elems = (size_t)NUM_HEADS * HEAD_DIM;
    uint8_t* fp8_out = ws.act_fp8_buf() + (size_t)Js * row_elems;
    uint8_t* qscale = ws.act_scale_buf() + (size_t)Js * (row_elems / 32);
    if ((size_t)Js * row_elems + (size_t)lv * row_elems > (size_t)im->max_rows * row_elems)
        return cudaErrorInvalidValue;
    static const bool trim = [] {
        const char* v = std::getenv("DSV41_W48_PACK_TRIM");
        return v && v[0] == '1' && !v[1];
    }();
    if (trim && ids)
        return sp64::sparse_attn_p64_fused_fp8_map<false, true, true>(
            q_buf, im->v2.win, cache, ids, sink, freq, lv, attn_rp,
            fp8_out, qscale, s, im->v2.win_lo);
    cudaError_t e = sp64::sparse_attn_p64_fused_fp8_map<false, true>(
        q_buf, im->v2.win, cache, ids, sink, freq, lv, attn_rp,
        fp8_out, qscale, s, im->v2.win_lo);
    return e == cudaSuccess ? cudaGetLastError() : e;
}

// Helper to run compressor-only part of v2_attn_state when KV+ring were already
// updated by w70_v2_packed_attn_kv_ring_vec (for the 4 compressor layers in short prefill).
cudaError_t w70_v2_packed_comp_state_only(NsaMhcState& st, int layer_id, const LayerAttnWeights& attn,
        Fp8GemmWorkspace& ws, int M, cudaStream_t s) {
    W70NsaImplBase* im = w70_nsa_impl(&st);
    if (!im || !attn.has_compressor) return cudaSuccess;
    const int ratio = attn.compress_ratio;
    const int bank = layer_kv_bank(layer_id);
    const int pending_rows = im->v2.comp_ag_packed_rows;
    const int pending_ratio = im->v2.comp_ag_packed_ratio;
    const bool use_packed_ag = (pending_rows == M &&
                                pending_ratio == ratio &&
                                im->v2.ag_full != nullptr);
    im->v2.comp_ag_packed_rows = 0;
    im->v2.comp_ag_packed_ratio = 0;
    if (M <= 0) return cudaSuccess;
    if (pending_rows > 0 && !use_packed_ag) return cudaErrorInvalidValue;

    const float* cval = im->d_cval_;
    const float* cgate = im->d_cgate_;
    const bool kvfp4_layer = pf_attn_kvfp4_enabled() && !im->v2_verify_save_kv && ratio > 0 && layer_id >= 2 &&
                             layer_id <= pf_attn_kvfp4_max_l() && bank >= 0;
    cudaError_t e = cudaSuccess;
    // Mirror v2_attn_state's 0-BIT fused compressor path so FUSE_STATE=1|2 consumes
    // ag_full directly for Slot 0 (src_row_off == 0) and cval/cgate for Slots 1..7.
    if (w73_fuse_state_mode() >= 1 && !w72_nvfp4_kv_enabled() && !kvfp4_layer &&
        bank >= 0 && (ratio == 1 || ratio == 2)) {
        const int n_out = (ratio == 2) ? (M / 2) : M;
        if (n_out > 0) {
            if (use_packed_ag) {
                k_w73_pool_comp_rmsnorm_packed<<<n_out, 256, 0, s>>>(
                    static_cast<const float*>(im->v2.ag_full),
                    ratio == 2 && (attn.comp_wgate != nullptr),
                    attn.comp_norm, im->d_latent_, im->cur_kv_tail(), im->cur_score_tail(),
                    0, n_out, 0, ratio, bank);
            } else {
                k_w73_pool_comp_rmsnorm<<<n_out, 256, 0, s>>>(
                    cval, ratio == 2 ? cgate : nullptr, attn.comp_norm,
                    im->d_latent_, im->cur_kv_tail(), im->cur_score_tail(),
                    0, n_out, 0, ratio, bank);
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        if (ratio == 2 && bank < 3) {
            if (use_packed_ag) {
                k_w73_pool_comp_update_tail_packed<<<(HEAD_DIM + 127) / 128, 128, 0, s>>>(
                    static_cast<const float*>(im->v2.ag_full),
                    attn.comp_wgate != nullptr,
                    im->cur_kv_tail(), im->cur_score_tail(), 0, M, bank);
            } else {
                k_pool_comp_update_tail<<<(HEAD_DIM + 127) / 128, 128, 0, s>>>(
                    cval, attn.comp_wgate ? cgate : nullptr,
                    im->cur_kv_tail(), im->cur_score_tail(), 0, M, bank);
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        if (n_out > 0) {
            if (attn.has_indexer && attn.owns_index_k) {
                e = gemm_bf16_bf16_v2(ws.cublas(), im->d_latent_, attn.idx_wk, im->d_ik_,
                                      n_out, INDEX_HEAD_DIM, HEAD_DIM, s);
                if (e != cudaSuccess) return e;
                k_w73_ik_norm_rope_fp4_store<<<n_out, 128, 0, s>>>(
                    im->d_ik_, attn.idx_k_norm, im->d_freqs_[1],
                    im->cur_index_k(bank), im->cur_index_nib(bank), im->cur_index_scale(bank),
                    n_out, 0, ratio);
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            }
            k_w73_latent_rope_fp4_store<<<n_out, 256, 0, s>>>(
                im->d_latent_, im->d_freqs_[1], im->cur_comp_kv(bank), n_out, 0, ratio);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        return cudaGetLastError();
    }
    if (use_packed_ag) {
        k_v2_comp_unpack4<<<M, 128, 0, s>>>(static_cast<const uint8_t*>(im->v2.ag_full),
            im->d_cval_, ratio == 2 ? im->d_cgate_ : nullptr, M, ratio, 0);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    int32_t* grp_pos = reinterpret_cast<int32_t*>(im->d_og_);
    k_group_positions<<<(M + 127) / 128, 128, 0, s>>>(grp_pos, M, ratio, 0, nullptr);
    k_pool_comp_prefill_rows<<<dim3(M, (HEAD_DIM + 127) / 128), 128, 0, s>>>(
        cval, ratio == 2 ? cgate : nullptr, im->d_latent_,
        im->cur_kv_tail(), im->cur_score_tail(), 0, M, ratio, bank);
    if (ratio == 2 && bank >= 0 && bank < 3)
        k_pool_comp_update_tail<<<(HEAD_DIM + 127) / 128, 128, 0, s>>>(
            cval, attn.comp_wgate ? cgate : nullptr,
            im->cur_kv_tail(), im->cur_score_tail(), 0, M, bank);
    nsa_detail::launch_rmsnorm_inplace(im->d_latent_, attn.comp_norm, M, HEAD_DIM, s);
    if (attn.has_indexer && attn.owns_index_k && bank >= 0) {
        e = gemm_bf16_bf16_v2(ws.cublas(), im->d_latent_, attn.idx_wk, im->d_ik_,
                              M, INDEX_HEAD_DIM, HEAD_DIM, s);
        if (e != cudaSuccess) return e;
        nsa_detail::launch_rmsnorm_inplace(im->d_ik_, attn.idx_k_norm, M, INDEX_HEAD_DIM, s);
        nsa_detail::launch_rope_tail64(im->d_ik_, im->d_freqs_[1], M, 1, INDEX_HEAD_DIM,
                                       0, 1, grp_pos, false, s, false);
        nsa_detail::launch_fp4_inplace_grid(im->d_ik_, M, INDEX_HEAD_DIM, 32, false, s);
        k_store_comp<<<(M * INDEX_HEAD_DIM + 255) / 256, 256, 0, s>>>(
            im->d_ik_, im->cur_index_k(bank), M, ratio, INDEX_HEAD_DIM, 0, nullptr);
        k_store_index_fp4<<<(M + 7) / 8, 256, 0, s>>>(
            im->d_ik_, im->cur_index_nib(bank), im->cur_index_scale(bank), M, ratio, 0);
    }
    nsa_detail::launch_rope_tail64(im->d_latent_, im->d_freqs_[1], M, 1, HEAD_DIM,
                                   0, 1, grp_pos, false, s, false);
    if (w72_nvfp4_kv_enabled() && !im->v2_verify_save_kv && bank >= 0 && im->cur_comp_kv_fp4(bank)) {
        e = w72_kv::launch_pack_kv_comp_nvfp4_288(im->d_latent_, im->cur_comp_kv_fp4(bank),
                                                  M, s, HEAD_DIM, ratio, 0);
        if (e != cudaSuccess) return e;
    } else if (kvfp4_layer && im->cur_comp_kv_fp4(bank)) {
        e = sp64::kvfp4::quantize_comp_kv_fp4(im->d_latent_, im->cur_comp_kv_fp4(bank),
                                              M, ratio, 0, s);
        if (e != cudaSuccess) return e;
    }
    nsa_detail::launch_fp4_inplace_grid(im->d_latent_, M, HEAD_DIM, 16, true, s);
    if (bank >= 0)
        k_store_comp<<<(M * HEAD_DIM + 255) / 256, 256, 0, s>>>(
            im->d_latent_, im->cur_comp_kv(bank), M, ratio, HEAD_DIM, 0, nullptr);
    return cudaGetLastError();
}

NsaMhcState::NsaMhcState() : impl_(new Impl()), bytes_(0) {}
NsaMhcState::~NsaMhcState() { shutdown(); delete impl_; impl_ = nullptr; }

cudaError_t NsaMhcState::init(int tp_rank, int max_seq_len, int max_rows, int tp_size, bool v2_tight,
                              const V2RankMap* rank_map, int max_batch, int batch_slot_cap) {
    if (!impl_ || max_seq_len <= 0 || max_rows <= 0) return cudaErrorInvalidValue;
    if ((tp_size != 3 && tp_size != 4) || tp_rank < 0 || tp_rank >= tp_size) return cudaErrorInvalidValue;
    shutdown();
    {
        cudaError_t ce = comp_gemm_w10_ensure_attrs();
        if (ce != cudaSuccess) return ce;
        ce = v2_dec_fp4::ensure_dec_fp4_attrs();
        if (ce != cudaSuccess) return ce;
    }
    impl_->tp_rank = tp_rank;
    impl_->tp_size = tp_size;
    impl_->max_seq_len = max_seq_len;
    impl_->max_rows = max_rows;
    const int n_banks = std::max(1, std::min(8, max_batch));
    impl_->banks.clear();
    impl_->active_slot = 0;
    const bool tight = v2_tight && tp_size == 4;
    impl_->v2_tight = tight;
    impl_->v2.rank_map = rank_map ? *rank_map : v2_rank_map_from_env();
    const int pad_rows = (max_rows + 3) & ~3;
    int local_cap = (tp_size == 4 && !impl_->v2.rank_map.balanced)
        ? std::max(MAX_VERIFY_ROWS, impl_->v2.rank_map.local_rows(tp_rank, pad_rows))
        : std::max(1, pad_rows / 4);
    local_cap = v2_prefill_buf_rows(local_cap);
    const size_t v2_rows = size_t(tight ? std::max(local_cap, MAX_VERIFY_ROWS) : max_rows);
    const size_t step_rows = size_t(tight ? MAX_VERIFY_ROWS : max_rows);
    const size_t cat_rows = size_t(tight ? (WINDOW_SIZE + MAX_VERIFY_ROWS) : (WINDOW_SIZE + max_rows));
    size_t attn_out_elems = (size_t)max_rows * 24 * HEAD_DIM;
    if (tight) {
        const size_t q_need = size_t(local_cap) * NUM_HEADS * HEAD_DIM;
        const size_t step_need = size_t(MAX_VERIFY_ROWS) * 24 * HEAD_DIM;
        const size_t page_scratch = size_t((max_seq_len + 63) / 64);
        const size_t scratch_need =
            (page_scratch * (sizeof(PageEnvelope) + 1024) + sizeof(__nv_bfloat16) - 1) /
            sizeof(__nv_bfloat16);
        attn_out_elems = std::max(q_need, std::max(step_need, scratch_need));
    }
    impl_->attn_out_elems = attn_out_elems;
    auto enabled = [](const char *name) {
        const char *v = std::getenv(name);
        return v && v[0] == '1' && !v[1];
    };
    impl_->canonical_attn = enabled("DSV41_CANONICAL_ATTN");
    if (impl_->canonical_attn || enabled("DSV41_CHECKPOINT_MATH")) {
        const auto status = cudaFuncSetAttribute(k_sparse_attn_canonical,
            cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(CanonicalTile));
        if (status != cudaSuccess) return status;
    }
    impl_->fuse_attn_fp8 = tp_size == 4 && enabled("DSV41_FUSED_ATTN_FP8");
    impl_->full_wo = tp_size == 4 && enabled("DSV41_FULL_WO");
    impl_->index_bound = tp_size == 4 && enabled("DSV41_INDEX_PAGE_BOUND");
    auto alloc = [&](void **p, size_t n) -> cudaError_t {
        cudaError_t e = cudaMalloc(p, n);
        if (e == cudaSuccess) bytes_ += n;
        return e;
    };
    size_t nf = (size_t)max_seq_len * ROPE_DIM * sizeof(float);
    cudaError_t e=cudaSuccess;
    for(int i=0;i<2;++i) {
        e=alloc((void **)&impl_->d_freqs_[i],nf);
        if(e!=cudaSuccess) return e;
        if(tp_size==4 && enabled("DSV41_CHECKPOINT_MATH")) {
            checkpoint_frequencies<<<(max_seq_len*32+255)/256,256>>>(impl_->d_freqs_[i],max_seq_len,i!=0);
            e=cudaGetLastError();
            if(e==cudaSuccess) e=cudaStreamSynchronize(nullptr);
        } else {
            std::vector<float> hf;
            nsa_detail::build_yarn_cos_sin_host(hf,max_seq_len,i!=0);
            e=cudaMemcpy(impl_->d_freqs_[i],hf.data(),nf,cudaMemcpyHostToDevice);
        }
        if(e!=cudaSuccess) return e;
    }
    if (n_banks == 1) {
        e = alloc((void **)&impl_->d_window_rings_, (size_t)TOTAL_LAYERS * WINDOW_SIZE * HEAD_DIM * 2);
        if (e != cudaSuccess) return e;
        const bool alloc_kvfp4 = pf_attn_kvfp4_enabled() || w72_nvfp4_kv_enabled();
        for (int i = 0; i < 4; ++i) {
            e = alloc((void **)&impl_->d_comp_kv_[i], (size_t)max_seq_len * HEAD_DIM * 2);
            if (e != cudaSuccess) return e;
            if (alloc_kvfp4) {
                e = alloc((void **)&impl_->d_comp_kv_fp4_[i], (size_t)max_seq_len * sp64::kvfp4::ROW_BYTES);
                if (e != cudaSuccess) return e;
            }
            e = alloc((void **)&impl_->d_index_k_[i], (size_t)max_seq_len * INDEX_HEAD_DIM * 2);
            if (e != cudaSuccess) return e;
            e = alloc((void **)&impl_->d_index_nib_[i], (size_t)max_seq_len * 64);
            if (e != cudaSuccess) return e;
            e = alloc((void **)&impl_->d_index_scale_[i], (size_t)max_seq_len * 4);
            if (e != cudaSuccess) return e;
            e = alloc((void **)&impl_->d_prov_comp_kv_[i], (size_t)MAX_VERIFY_ROWS * HEAD_DIM * 2);
            if (e != cudaSuccess) return e;
            e = alloc((void **)&impl_->d_prov_index_k_[i], (size_t)MAX_VERIFY_ROWS * INDEX_HEAD_DIM * 2);
            if (e != cudaSuccess) return e;
        }
        for (int i = 0; i < 4; ++i) {
            if (impl_->d_comp_kv_fp4_[i])
                cudaMemset(impl_->d_comp_kv_fp4_[i], 0, (size_t)max_seq_len * sp64::kvfp4::ROW_BYTES);
            if (impl_->d_index_nib_[i])
                cudaMemset(impl_->d_index_nib_[i], 0, (size_t)max_seq_len * 64);
            if (impl_->d_index_scale_[i])
                cudaMemset(impl_->d_index_scale_[i], 0, (size_t)max_seq_len * 4);
        }
        for (int i = 0; i < 3; ++i) {
            e = alloc((void **)&impl_->d_prov_cval_[i], (size_t)MAX_VERIFY_ROWS * HEAD_DIM * sizeof(float));
            if (e != cudaSuccess) return e;
            e = alloc((void **)&impl_->d_prov_cgate_[i], (size_t)MAX_VERIFY_ROWS * HEAD_DIM * sizeof(float));
            if (e != cudaSuccess) return e;
        }
        e = alloc((void **)&impl_->d_commit_rows_, (size_t)MAX_VERIFY_ROWS * sizeof(int32_t));
        if (e != cudaSuccess) return e;
        e = alloc((void **)&impl_->d_comp_kv_tail_, (size_t)3 * 2 * HEAD_DIM * sizeof(float));
        if (e != cudaSuccess) return e;
        e = alloc((void **)&impl_->d_comp_score_tail_, (size_t)3 * 2 * HEAD_DIM * sizeof(float));
        if (e != cudaSuccess) return e;
        e = alloc((void **)&impl_->d_saved_rings_, (size_t)NUM_LAYERS * MAX_VERIFY_ROWS * HEAD_DIM * 2);
        if (e != cudaSuccess) return e;
    } else {
        // Wave 30 + FIX B: exact ratio-sized per-stream KV banks with
        // asymmetric capacity. Bank 0 keeps the full --max-seq-len (up to
        // 1,048,576); banks 1..max_batch-1 cap at min(max_seq_len,
        // batch_slot_cap) (default 135168, DSV41_BATCH_SLOT_MAX_SEQ).
        const int small_cap = (batch_slot_cap > 0) ? std::min(max_seq_len, batch_slot_cap)
                                                   : std::min(max_seq_len, 135168);
        impl_->banks.assign(size_t(n_banks), Impl::SlotBank{});
        size_t bank_bytes = 0, small_bank_bytes = 0, total_bytes = 0;
        for (int b = 0; b < n_banks; ++b) {
            auto& sb = impl_->banks[size_t(b)];
            const int bcap = (b == 0) ? max_seq_len : small_cap;
            sb.cap = bcap;
            const size_t nb = (size_t)bcap;
            const size_t rows_r2 = (nb + 1) / 2;
            const size_t rows_r1 = nb;
            const size_t total_rows = 3 * rows_r2 + rows_r1;
            const size_t per_bank_fixed =
                (size_t)TOTAL_LAYERS * WINDOW_SIZE * HEAD_DIM * 2
              + (size_t)4 * MAX_VERIFY_ROWS * (HEAD_DIM * 2 + INDEX_HEAD_DIM * 2)
              + (size_t)3 * MAX_VERIFY_ROWS * 2 * HEAD_DIM * sizeof(float)
              + (size_t)2 * 3 * 2 * HEAD_DIM * sizeof(float)
              + (size_t)NUM_LAYERS * MAX_VERIFY_ROWS * HEAD_DIM * 2;
            const bool alloc_kvfp4 = pf_attn_kvfp4_enabled() || w72_nvfp4_kv_enabled();
            const size_t per_bank_bytes = per_bank_fixed +
                total_rows * (HEAD_DIM * 2 + (alloc_kvfp4 ? sp64::kvfp4::ROW_BYTES : 0) + INDEX_HEAD_DIM * 2 + 68);
            if (b == 0) bank_bytes = per_bank_bytes;
            else if (b == 1 || small_bank_bytes == 0) small_bank_bytes = per_bank_bytes;
            total_bytes += per_bank_bytes;
            e = alloc((void **)&sb.window_rings, (size_t)TOTAL_LAYERS * WINDOW_SIZE * HEAD_DIM * 2);
            if (e != cudaSuccess) return e;
            for (int i = 0; i < 4; ++i) {
                const size_t rows = (i == 3) ? rows_r1 : rows_r2;
                e = alloc((void **)&sb.comp_kv[i], rows * HEAD_DIM * 2);
                if (e != cudaSuccess) return e;
                if (alloc_kvfp4) {
                    e = alloc((void **)&sb.comp_kv_fp4[i], rows * sp64::kvfp4::ROW_BYTES);
                    if (e != cudaSuccess) return e;
                }
                e = alloc((void **)&sb.index_k[i], rows * INDEX_HEAD_DIM * 2);
                if (e != cudaSuccess) return e;
                e = alloc((void **)&sb.index_nib[i], rows * 64);
                if (e != cudaSuccess) return e;
                e = alloc((void **)&sb.index_scale[i], rows * 4);
                if (e != cudaSuccess) return e;
                e = alloc((void **)&sb.prov_comp_kv[i], (size_t)MAX_VERIFY_ROWS * HEAD_DIM * 2);
                if (e != cudaSuccess) return e;
                e = alloc((void **)&sb.prov_index_k[i], (size_t)MAX_VERIFY_ROWS * INDEX_HEAD_DIM * 2);
                if (e != cudaSuccess) return e;
            }
            for (int i = 0; i < 4; ++i) {
                const size_t rows = (i == 3) ? rows_r1 : rows_r2;
                if (sb.comp_kv_fp4[i])
                    cudaMemset(sb.comp_kv_fp4[i], 0, rows * sp64::kvfp4::ROW_BYTES);
                if (sb.index_nib[i]) cudaMemset(sb.index_nib[i], 0, rows * 64);
                if (sb.index_scale[i]) cudaMemset(sb.index_scale[i], 0, rows * 4);
            }
            for (int i = 0; i < 3; ++i) {
                e = alloc((void **)&sb.prov_cval[i], (size_t)MAX_VERIFY_ROWS * HEAD_DIM * sizeof(float));
                if (e != cudaSuccess) return e;
                e = alloc((void **)&sb.prov_cgate[i], (size_t)MAX_VERIFY_ROWS * HEAD_DIM * sizeof(float));
                if (e != cudaSuccess) return e;
            }
            e = alloc((void **)&sb.comp_kv_tail, (size_t)3 * 2 * HEAD_DIM * sizeof(float));
            if (e != cudaSuccess) return e;
            e = alloc((void **)&sb.comp_score_tail, (size_t)3 * 2 * HEAD_DIM * sizeof(float));
            if (e != cudaSuccess) return e;
            e = alloc((void **)&sb.saved_rings, (size_t)NUM_LAYERS * MAX_VERIFY_ROWS * HEAD_DIM * 2);
            if (e != cudaSuccess) return e;
        }
        e = alloc((void **)&impl_->d_commit_rows_, (size_t)MAX_VERIFY_ROWS * sizeof(int32_t));
        if (e != cudaSuccess) return e;
        if (tp_rank == 0) {
            fprintf(stderr, "[dsv41-batch] NsaMhcState active banks=%d cap[0]=%d cap[1..]=%d "
                    "bank0=%.2f MiB (%.2f GiB) bank1+=%.2f MiB total=%.2f GiB/rank\n",
                    n_banks, max_seq_len, small_cap,
                    double(bank_bytes) / (1024.0 * 1024.0),
                    double(bank_bytes) / (1024.0 * 1024.0 * 1024.0),
                    double(small_bank_bytes) / (1024.0 * 1024.0),
                    double(total_bytes) / (1024.0 * 1024.0 * 1024.0));
        }
    }
    size_t st = (size_t)3 * (MAX_VERIFY_ROWS + 1) * 2 * HEAD_DIM * sizeof(float);
    e = alloc((void **)&impl_->d_saved_kv_tails_, st);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_saved_sc_tails_, st);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_qkv_a_, v2_rows * (Q_LORA_RANK + HEAD_DIM) * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_qr_, v2_rows * Q_LORA_RANK * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_q_, step_rows * 24 * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_kv_, step_rows * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_window_cat_, cat_rows * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_latent_, (size_t)max_rows * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_cval_, (size_t)max_rows * HEAD_DIM * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_cgate_, (size_t)max_rows * HEAD_DIM * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_ik_, (size_t)max_rows * INDEX_HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_iq_, v2_rows * INDEX_HEADS * INDEX_HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_iw_, v2_rows * INDEX_HEADS * sizeof(float));
    if (e != cudaSuccess) return e;
    impl_->score_words = index_score_words(tp_size,max_rows,max_seq_len);
    e = alloc((void **)&impl_->d_scores_, impl_->score_words * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_cand_mask_, (size_t)max_rows * (tp_size == 4 ? sp_mask_bytes(max_seq_len) : candidate_stride(max_seq_len)));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_topk_idxs_, v2_rows * INDEX_TOPK * sizeof(int32_t));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_attn_out_, attn_out_elems * 2);
    if (e != cudaSuccess) return e;
    size_t npartial = (size_t)MAX_VERIFY_ROWS * 24 * SPLIT_KV_MAX;
    e = alloc((void **)&impl_->d_attn_partial_m_, npartial * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_attn_partial_l_, npartial * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_attn_partial_acc_, npartial * HEAD_DIM * sizeof(float));
    if (e != cudaSuccess) return e;
    const size_t og_cols = tight ? (size_t)O_GROUPS * O_LORA_RANK : 3072u;
    e = alloc((void **)&impl_->d_og_, v2_rows * og_cols * 2);
    if (e != cudaSuccess) return e;
    {
        const char* v2env = std::getenv("DSV41_V2");
        const bool v2_on = tp_size == 4 && !(v2env && v2env[0] == '0' && !v2env[1]);
        if (v2_on) {
            auto& vb = impl_->v2;
            vb.max_rows_pad = (max_rows + 3) & ~3;
            vb.local_cap = local_cap;
            const size_t mask_bytes = (size_t)sp_mask_bytes(max_seq_len);
            e = alloc((void **)&vb.kv_full, (size_t)vb.max_rows_pad * HEAD_DIM * 2);
            if (e == cudaSuccess) e = alloc((void **)&vb.win,
                (size_t)(vb.max_rows_pad + WINDOW_SIZE) * HEAD_DIM * 2);
            if (e == cudaSuccess && pf_attn_kvfp4_enabled()) e = alloc((void **)&vb.win_fp4,
                (size_t)(vb.max_rows_pad + WINDOW_SIZE) * sp64::kvfp4::ROW_BYTES);
            if (e == cudaSuccess) e = alloc((void **)&vb.ag_local, (size_t)vb.local_cap * 5328);
            if (e == cudaSuccess) e = alloc((void **)&vb.ag_full, (size_t)vb.max_rows_pad * 5328);
            if (e == cudaSuccess) e = alloc((void **)&vb.cval_local, (size_t)vb.local_cap * HEAD_DIM * sizeof(float));
            if (e == cudaSuccess) e = alloc((void **)&vb.cgate_local, (size_t)vb.local_cap * HEAD_DIM * sizeof(float));
            if (e == cudaSuccess) e = alloc((void **)&vb.cand_local, (size_t)vb.local_cap * mask_bytes);
            if (e == cudaSuccess) e = alloc((void **)&vb.kv_stage, (size_t)vb.local_cap * HEAD_DIM * 2);
            if (e == cudaSuccess) e = alloc((void **)&vb.comp_stage, (size_t)vb.local_cap * 5328);
            if (e != cudaSuccess) return e;
            if (vb.kv_full) cudaMemset(vb.kv_full, 0, (size_t)vb.max_rows_pad * HEAD_DIM * 2);
            if (vb.win) cudaMemset(vb.win, 0, (size_t)(vb.max_rows_pad + WINDOW_SIZE) * HEAD_DIM * 2);
            if (vb.win_fp4) cudaMemset(vb.win_fp4, 0, (size_t)(vb.max_rows_pad + WINDOW_SIZE) * sp64::kvfp4::ROW_BYTES);
        }
    }
    size_t mhc_rows = (size_t)max_rows * 4 > (size_t)(8 * 64) ? (size_t)max_rows * 4 : (size_t)(8 * 64);
    e = alloc((void **)&impl_->d_mhc_rms_, mhc_rows * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_mhc_mix_, mhc_rows * HC_MIX_DIM * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_mhc_sink_ctr_, sizeof(int));
    if (e != cudaSuccess) return e;
    e = cudaMemset(impl_->d_mhc_sink_ctr_, 0, sizeof(int));
    if (e != cudaSuccess) return e;
    // Wave 65 Qwen4 V8.2 ports scratch (< 7 MiB total):
    impl_->par_topk_max_rows_ = 24;
    e = alloc((void **)&impl_->d_par_topk_scratch_,
              w65_topk::ParRadixLayout<32, 2048>::u32s(impl_->par_topk_max_rows_) * sizeof(uint32_t));
    if (e != cudaSuccess) return e;
    e = impl_->union_scratch_.alloc();
    if (e != cudaSuccess) return e;
    cudaFuncSetAttribute(k_sparse_attn_tc_prefill<16, true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(k_sparse_attn_tc_prefill<16>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(k_sparse_attn_tc_prefill<24>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    if (tight) {
        size_t diff = 0;
        auto sub = [&](size_t old_sz, size_t new_sz) { if (old_sz > new_sz) diff += old_sz - new_sz; };
        const size_t old_r = size_t(max_rows);
        sub(old_r * (Q_LORA_RANK + HEAD_DIM) * 2, v2_rows * (Q_LORA_RANK + HEAD_DIM) * 2);
        sub(old_r * Q_LORA_RANK * 2, v2_rows * Q_LORA_RANK * 2);
        sub(old_r * 24 * HEAD_DIM * 2, step_rows * 24 * HEAD_DIM * 2);
        sub(old_r * HEAD_DIM * 2, step_rows * HEAD_DIM * 2);
        sub((size_t(WINDOW_SIZE) + old_r) * HEAD_DIM * 2, cat_rows * HEAD_DIM * 2);
        sub(old_r * INDEX_HEADS * INDEX_HEAD_DIM * 2, v2_rows * INDEX_HEADS * INDEX_HEAD_DIM * 2);
        sub(old_r * INDEX_HEADS * sizeof(float), v2_rows * INDEX_HEADS * sizeof(float));
        sub(old_r * INDEX_TOPK * sizeof(int32_t), v2_rows * INDEX_TOPK * sizeof(int32_t));
        sub(old_r * 24 * HEAD_DIM * 2, attn_out_elems * 2);
        sub(old_r * 3072 * 2, v2_rows * og_cols * 2);
        size_t grow = 0;
        auto gadd = [&](size_t factor) {
            if (MAX_VERIFY_ROWS > 64) grow += factor * size_t(MAX_VERIFY_ROWS - 64);
        };
        gadd(4 * HEAD_DIM * 2);          // d_prov_comp_kv_[4]
        gadd(4 * INDEX_HEAD_DIM * 2);    // d_prov_index_k_[4]
        gadd(6 * HEAD_DIM * sizeof(float)); // 3 * (cval + cgate)
        gadd(sizeof(int32_t));           // d_commit_rows_
        gadd(size_t(NUM_LAYERS) * HEAD_DIM * 2); // d_saved_rings_
        gadd(2 * size_t(3) * 2 * HEAD_DIM * sizeof(float)); // d_saved_kv_tails_ + sc
        gadd(2 * 24 * SPLIT_KV_MAX * sizeof(float)); // partial_m + partial_l
        gadd(size_t(24) * SPLIT_KV_MAX * HEAD_DIM * sizeof(float)); // partial_acc
        impl_->saved_bytes = diff > grow ? diff - grow : 0;
    }
    saved_ = impl_->saved_bytes;
    if (tight) {
        fprintf(stderr, "[dsv41-v2] NsaMhcState V2 tight: q/qr/iq/og rows=%zu q/kv rows=%zu "
                "%.1f MiB (saved %.1f MiB)\n", v2_rows, step_rows,
                double(bytes_) / (1024.0 * 1024.0), double(saved_) / (1024.0 * 1024.0));
    }
    e = reset(nullptr);
    if (e == cudaSuccess) {
        std::lock_guard<std::mutex> lk(w70_nsa_map_mu());
        w70_nsa_impl_map()[this] = impl_;
    }
    return e;
}

void NsaMhcState::shutdown() {
    {
        std::lock_guard<std::mutex> lk(w70_nsa_map_mu());
        w70_nsa_impl_map().erase(this);
    }
    if (!impl_) { bytes_ = 0; return; }
    auto freep = [](auto *&p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(impl_->d_freqs_[0]); freep(impl_->d_freqs_[1]);
    freep(impl_->d_window_rings_);
    for (int i = 0; i < 4; ++i) {
        freep(impl_->d_comp_kv_[i]); freep(impl_->d_comp_kv_fp4_[i]); freep(impl_->d_index_k_[i]);
        freep(impl_->d_index_nib_[i]); freep(impl_->d_index_scale_[i]);
        freep(impl_->d_prov_comp_kv_[i]); freep(impl_->d_prov_index_k_[i]);
    }
    for (int i = 0; i < 3; ++i) { freep(impl_->d_prov_cval_[i]); freep(impl_->d_prov_cgate_[i]); }
    freep(impl_->d_commit_rows_);
    freep(impl_->d_comp_kv_tail_); freep(impl_->d_comp_score_tail_);
    freep(impl_->d_saved_rings_); freep(impl_->d_saved_kv_tails_); freep(impl_->d_saved_sc_tails_);
    for (auto &sb : impl_->banks) {
        freep(sb.window_rings);
        for (int i = 0; i < 4; ++i) {
            freep(sb.comp_kv[i]); freep(sb.comp_kv_fp4[i]); freep(sb.index_k[i]);
            freep(sb.index_nib[i]); freep(sb.index_scale[i]);
            freep(sb.prov_comp_kv[i]); freep(sb.prov_index_k[i]);
        }
        for (int i = 0; i < 3; ++i) { freep(sb.prov_cval[i]); freep(sb.prov_cgate[i]); }
        freep(sb.saved_rings); freep(sb.comp_kv_tail); freep(sb.comp_score_tail);
    }
    impl_->banks.clear();
    freep(impl_->d_qkv_a_); freep(impl_->d_qr_); freep(impl_->d_q_); freep(impl_->d_kv_); freep(impl_->d_window_cat_);
    freep(impl_->d_latent_); freep(impl_->d_ik_); freep(impl_->d_iq_);
    freep(impl_->d_attn_out_); freep(impl_->d_og_);
    freep(impl_->d_attn_partial_m_); freep(impl_->d_attn_partial_l_); freep(impl_->d_attn_partial_acc_);
    freep(impl_->d_cval_); freep(impl_->d_cgate_); freep(impl_->d_iw_); freep(impl_->d_scores_);
    freep(impl_->d_mhc_rms_); freep(impl_->d_mhc_mix_); freep(impl_->d_mhc_sink_ctr_);
    freep(impl_->d_cand_mask_); freep(impl_->d_topk_idxs_);
    freep(impl_->d_par_topk_scratch_); impl_->par_topk_max_rows_ = 0;
    impl_->union_scratch_.free_all();
    freep(impl_->v2.kv_full); freep(impl_->v2.win);
    freep(impl_->v2.ag_local); freep(impl_->v2.ag_full);
    freep(impl_->v2.cval_local); freep(impl_->v2.cgate_local);
    freep(impl_->v2.cand_local);
    freep(impl_->v2.kv_stage); freep(impl_->v2.comp_stage); freep(impl_->v2.win_fp4);
    bytes_ = 0;
}

cudaError_t NsaMhcState::reset(cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    if (impl_->batch_banks()) {
        for (int b = 0; b < impl_->bank_count(); ++b) {
            cudaError_t e = reset_slot(b, s);
            if (e != cudaSuccess) return e;
        }
        return cudaGetLastError();
    }
    cudaMemsetAsync(impl_->d_window_rings_, 0, (size_t)TOTAL_LAYERS * WINDOW_SIZE * HEAD_DIM * 2, s);
    cudaMemsetAsync(impl_->d_comp_kv_tail_, 0, (size_t)3 * 2 * HEAD_DIM * sizeof(float), s);
    k_fill_f32<<<12, 256, 0, s>>>(impl_->d_comp_score_tail_, (size_t)3 * 2 * HEAD_DIM, -1e30f);
    return cudaGetLastError();
}

cudaError_t NsaMhcState::reset_slot(int slot, cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    if (!impl_->batch_banks()) {
        if (slot != 0) return cudaErrorInvalidValue;
        impl_->active_slot = 0;
        return reset(s);
    }
    if (slot < 0 || slot >= impl_->bank_count()) return cudaErrorInvalidValue;
    impl_->active_slot = slot;
    auto &sb = impl_->banks[size_t(slot)];
    const size_t n = (size_t)(sb.cap > 0 ? sb.cap : impl_->max_seq_len);
    cudaMemsetAsync(sb.window_rings, 0, (size_t)TOTAL_LAYERS * WINDOW_SIZE * HEAD_DIM * 2, s);
    static const bool fast_reset_slot = [] {
        const char* v = std::getenv("DSV41_W73_FAST_RESET_SLOT");
        return v && v[0] && std::atoi(v) != 0;
    }();
    if (!fast_reset_slot) {
        for (int i = 0; i < 4; ++i) {
            const size_t rows = (i == 3) ? n : ((n + 1) / 2);
            cudaMemsetAsync(sb.comp_kv[i], 0, rows * HEAD_DIM * 2, s);
            if (sb.comp_kv_fp4[i])
                cudaMemsetAsync(sb.comp_kv_fp4[i], 0, rows * sp64::kvfp4::ROW_BYTES, s);
            cudaMemsetAsync(sb.index_k[i], 0, rows * INDEX_HEAD_DIM * 2, s);
            cudaMemsetAsync(sb.index_nib[i], 0, rows * 64, s);
            cudaMemsetAsync(sb.index_scale[i], 0, rows * 4, s);
        }
    }
    cudaMemsetAsync(sb.comp_kv_tail, 0, (size_t)3 * 2 * HEAD_DIM * sizeof(float), s);
    k_fill_f32<<<12, 256, 0, s>>>(sb.comp_score_tail, (size_t)3 * 2 * HEAD_DIM, -1e30f);
    return cudaGetLastError();
}

void NsaMhcState::select_slot(int slot) {
    if (!impl_) return;
    if (!impl_->batch_banks()) { impl_->active_slot = 0; return; }
    if (slot < 0) slot = 0;
    if (slot >= impl_->bank_count()) slot = impl_->bank_count() - 1;
    impl_->active_slot = slot;
}

int NsaMhcState::selected_slot() const {
    return (impl_ && impl_->batch_banks()) ? impl_->active_slot : 0;
}

int NsaMhcState::slot_count() const {
    return impl_ ? impl_->bank_count() : 0;
}

void NsaMhcState::set_par_topk_hint(int max_pos) {
    if (impl_) impl_->par_topk_pos_hint_ = max_pos;
}

int NsaMhcState::slot_capacity(int slot) const {
    if (!impl_) return 0;
    if (!impl_->batch_banks()) return slot == 0 ? impl_->max_seq_len : 0;
    if (slot < 0 || slot >= impl_->bank_count()) return 0;
    const auto& sb = impl_->banks[size_t(slot)];
    return sb.cap > 0 ? sb.cap : impl_->max_seq_len;
}

size_t NsaMhcState::slot_vram_bytes() const {
    if (!impl_ || !impl_->batch_banks()) return 0;
    const size_t n = (size_t)impl_->max_seq_len;
    const size_t total_rows = 3u * ((n + 1) / 2) + n;
    return (size_t)TOTAL_LAYERS * WINDOW_SIZE * HEAD_DIM * 2
         + total_rows * (HEAD_DIM * 2 + sp64::kvfp4::ROW_BYTES + INDEX_HEAD_DIM * 2)
         + (size_t)4 * MAX_VERIFY_ROWS * (HEAD_DIM * 2 + INDEX_HEAD_DIM * 2)
         + (size_t)3 * MAX_VERIFY_ROWS * 2 * HEAD_DIM * sizeof(float)
         + (size_t)2 * 3 * 2 * HEAD_DIM * sizeof(float)
         + (size_t)NUM_LAYERS * MAX_VERIFY_ROWS * HEAD_DIM * 2;
}

cudaError_t NsaMhcState::init_identity_pre_mix(float *out, int rows, cudaStream_t s) {
    mhc_detail::launch_init_identity_pre_mix(out, rows, s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_compute_coeffs(const __nv_bfloat16 *x, const float *fn, const float *base,
                                            const float *scale, float *a, float *b, float *c,
                                            int rows, cudaStream_t s, bool allow_mtiled_wide) {
    if (auto* ctx=checkpoint_prefill) {
        float* r=impl_->d_mhc_rms_;
        float* mix=impl_->d_mhc_mix_;
        checkpoint_math::normalize<HC_FLAT_DIM>(x,nullptr,nullptr,rows,s,HC_FLAT_DIM,r);
        checkpoint_math::promote<<<rows*(HC_FLAT_DIM/256),256,0,s>>>(x,ctx->hidden,rows*HC_FLAT_DIM);
        auto status=checkpoint_math::linear(ctx->coefficients,ctx->hidden,fn,mix,rows,24,HC_FLAT_DIM,s);
        if (status!=cudaSuccess) return status;
        checkpoint_math::multiply_inverse<<<rows,24,0,s>>>(mix,r);
        mhc_detail::mhc_sinkhorn_kernel<<<rows,32,0,s>>>(mix,r,base,scale,a,b,c,rows,1);
        return cudaGetLastError();
    }
    mhc_detail::launch_mhc_compute_coeffs(x, fn, base, scale, impl_->d_mhc_rms_, impl_->d_mhc_mix_, nullptr,
                                          a, b, c, rows, s, impl_->d_mhc_sink_ctr_, allow_mtiled_wide);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_coeffs_and_collapse(const __nv_bfloat16 *x, const float *fn, const float *hc_scale,
                                                 const float *hc_base, const float *cur_pre_mix,
                                                 const __nv_bfloat16 *rms_weight,
                                                 float *out_next_pre, float *out_post, float *out_comb,
                                                 __nv_bfloat16 *out_x_norm, int rows, cudaStream_t s) {
    mhc_detail::launch_mhc_coeffs_and_collapse(x, fn, hc_scale, hc_base, cur_pre_mix, rms_weight,
                                               impl_->d_mhc_rms_, impl_->d_mhc_mix_,
                                               out_next_pre, out_post, out_comb, out_x_norm, rows, s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_collapse_rmsnorm(const __nv_bfloat16 *x, const float *mix, const __nv_bfloat16 *w,
                                              __nv_bfloat16 *out, int rows, cudaStream_t s) {
    mhc_detail::launch_mhc_collapse_rmsnorm(x, mix, checkpoint_prefill ? nullptr : w, out, rows, s);
    if (checkpoint_prefill && w) checkpoint_math::normalize<HIDDEN_DIM>(out,w,out,rows,s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_collapse_only(const __nv_bfloat16 *x, const float *mix, __nv_bfloat16 *out,
                                           int rows, cudaStream_t s) {
    mhc_detail::launch_mhc_collapse_rmsnorm(x, mix, nullptr, out, rows, s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_post_expand(const __nv_bfloat16 *x, const __nv_bfloat16 *r, const float *a,
                                         const float *b, __nv_bfloat16 *out, int rows, cudaStream_t s,
                                         const __nv_bfloat16 *addend) {
    mhc_detail::launch_mhc_post_expand(x, r, a, b, out, rows, s, addend);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_post_and_next_collapse(const __nv_bfloat16 *branch, const __nv_bfloat16 *residual,
                                                    const float *post, const float *comb, __nv_bfloat16 *out_h,
                                                    const float *next_pre_mix, const __nv_bfloat16 *next_rms_weight,
                                                    __nv_bfloat16 *out_next_x_norm,
                                                    __nv_bfloat16 *opt_tap_15360, int opt_tap_slot,
                                                    int rows, cudaStream_t s,
                                                    const __nv_bfloat16 *addend,
                                                    uint8_t* out_fp8, uint8_t* out_scale,
                                                    uint8_t* out_mx4, uint8_t* out_mxs,
                                                    int mx_pack_stride,
                                                    uint8_t* out_lt_scale, bool skip_write_x) {
    if (out_fp8 != nullptr || out_scale != nullptr) {
        if (!out_fp8 || !out_scale) return cudaErrorInvalidValue;
    }
    if (out_lt_scale != nullptr && (!out_fp8 || !out_scale)) return cudaErrorInvalidValue;
    if (mx_pack_stride > 0) {
        if (!out_mx4 || out_mxs) return cudaErrorInvalidValue;
    } else if (out_mx4 != nullptr || out_mxs != nullptr) {
        if (!out_mx4 || !out_mxs) return cudaErrorInvalidValue;
    }
    if (checkpoint_prefill) {
        if (addend || out_fp8 || out_mx4 || out_lt_scale) return cudaErrorInvalidValue;
        mhc_detail::launch_mhc_post_expand(branch,residual,post,comb,out_h,rows,s);
        if (opt_tap_15360)
            mhc_detail::launch_extract_dspark_tap(out_h,opt_tap_15360,opt_tap_slot,rows,s);
        return mhc_collapse_rmsnorm(out_h,next_pre_mix,next_rms_weight,out_next_x_norm,rows,s);
    }
    mhc_detail::launch_mhc_post_and_next_collapse(
        branch, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
        out_next_x_norm, opt_tap_15360, opt_tap_slot, rows, s, addend, out_fp8, out_scale,
        out_mx4, out_mxs, mx_pack_stride, out_lt_scale, skip_write_x);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_post_and_next_coeffs(
        const __nv_bfloat16 *branch, const __nv_bfloat16 *residual,
        const float *post, const float *comb, __nv_bfloat16 *out_h,
        const float *next_pre_mix, const __nv_bfloat16 *next_rms_weight,
        __nv_bfloat16 *out_next_x_norm,
        __nv_bfloat16 *opt_tap_15360, int opt_tap_slot,
        const float *next_hc_fn, const float *next_hc_scale, const float *next_hc_base,
        float *out_next_pre, float *out_next_post, float *out_next_comb,
        int rows, cudaStream_t s, const __nv_bfloat16 *addend,
        uint8_t *out_fp8, uint8_t *out_scale,
        uint8_t *out_mx4, uint8_t *out_mxs) {
    if (out_fp8 != nullptr || out_scale != nullptr) {
        if (!out_fp8 || !out_scale) return cudaErrorInvalidValue;
    }
    if (out_mx4 != nullptr || out_mxs != nullptr) {
        if (!out_mx4 || !out_mxs) return cudaErrorInvalidValue;
    }
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    static int fused_mode = -1;
    if (fused_mode < 0) {
        const char* v = std::getenv("DSV41_V2_FUSED_MHC");
        fused_mode = (v && v[0] == '1' && !v[1]) ? 1 : 0;
    }
    if (fused_mode) {
        mhc_detail::launch_mhc_post_and_next_coeffs(
            branch, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x_norm, opt_tap_15360, opt_tap_slot,
            next_hc_fn, next_hc_scale, next_hc_base,
            out_next_pre, out_next_post, out_next_comb, rows, s, addend,
            out_fp8, out_scale, out_mx4, out_mxs);
        return cudaGetLastError();
    }
    // Default: identical arithmetic using the existing 640-thread post+collapse
    // kernel plus the separate 24-mix projection.  DSV41_V2_FUSED_MHC=1 selects
    // the 0-ULP one-pass kernel, which also skips the second residual read and
    // can fuse the next FP8 activation quantization.
    mhc_detail::launch_mhc_post_and_next_collapse(
        branch, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
        out_next_x_norm, opt_tap_15360, opt_tap_slot, rows, s, addend,
        out_fp8, out_scale, out_mx4, out_mxs);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    mhc_detail::launch_mhc_compute_coeffs(
        out_h, next_hc_fn, next_hc_scale, next_hc_base,
        impl_->d_mhc_rms_, impl_->d_mhc_mix_, nullptr,
        out_next_pre, out_next_post, out_next_comb, rows, s, impl_->d_mhc_sink_ctr_);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::extract_dspark_tap(const __nv_bfloat16 *x, __nv_bfloat16 *out, int rows, int tap,
                                            cudaStream_t s) {
    mhc_detail::launch_extract_dspark_tap(x, out, rows, tap, s);
    return cudaGetLastError();
}


// ============================================================================
// Wave 35 (BUG 5): hoisted batched dense decode attention for continuous
// batching (B >= 2). Bit-identical to attention_decode_graph per row/slot;
// the original single-stream path above is untouched.
// ============================================================================
static constexpr size_t kDecodeAttnScratchOffset =
    size_t(MAX_VERIFY_ROWS) * 24 * HEAD_DIM; // reserved output region before scratch

template <class ImplT>
static cudaError_t run_attention_decode_qkv_batch(ImplT* im, int layer_id,
        const __nv_bfloat16* x, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
        const DeviceStepState* packed_step, int T, cudaStream_t s,
        const uint8_t* qkv_fp8 = nullptr, const uint8_t* qkv_scale = nullptr) {
    if (!im || !x || T <= 0 || T > im->max_rows) return cudaErrorInvalidValue;
    if (!attn.wqkv_a.weight) return cudaErrorInvalidValue;
    const int ratio = attn.compress_ratio;
    const int heads = tp_heads_count(im->tp_rank, im->tp_size);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    const int32_t* dpos = packed_step ? reinterpret_cast<const int32_t*>(
        reinterpret_cast<const uint8_t*>(packed_step) + offsetof(DeviceStepState, positions)) : nullptr;
    const int skip_max_sp = (ratio > 0) ? ((INDEX_TOPK + 1) * ratio - 1 - T) : -1;
    cudaError_t e;
    const bool wr45 = w45core::g.enabled;
    if (wr45) w45core::mark(9, s);
    const bool dec_fp4_t = attn.dec_fp4 && attn.dec_fp4->active && T <= 64;
    auto dec_fp4_chunked = [&](const v2_dec_fp4::Mxfp4DecMat& w, const __nv_bfloat16* xin,
                               __nv_bfloat16* yout, int rows, int Ktot) -> cudaError_t {
        for (int r0 = 0; r0 < rows; r0 += 16) {
            const int rc = rows - r0 < 16 ? rows - r0 : 16;
            cudaError_t ce = v2_dec_fp4::dec_fp4_gemm_bf16_out(
                w, xin + (size_t)r0 * Ktot, yout + (size_t)r0 * w.rows, rc, 1,
                reinterpret_cast<__half*>(ws.act_fp8_buf()), s);
            if (ce != cudaSuccess) return ce;
        }
        return cudaSuccess;
    };
    // 1. wqkv_a dense projection ONCE for all packed rows.
    if (dec_fp4_t) {
        e = dec_fp4_chunked(attn.dec_fp4->wqkv_a, x, im->d_qkv_a_, T, HIDDEN_DIM);
    } else if (qkv_fp8 && qkv_scale && !checkpoint_prefill) {
        e = ws.gemm_prequant_bf16_out(qkv_fp8, qkv_scale, attn.wqkv_a, im->d_qkv_a_, T, s);
    } else {
        e = ws.gemm_bf16_out(x, attn.wqkv_a, im->d_qkv_a_, T, s);
    }
    if (e != cudaSuccess) return e;
    if (wr45) w45core::mark(10, s);
    // 2. split + q_norm + kv_norm + KV RoPE + FP8 grid rounding (packed rows;
    //    saved_rings is per-bank and written by attention_decode_core_slot).
    const bool w54_fuse_qr_b = w54_attn_fast() && packed_step != nullptr &&
        !checkpoint_prefill && T <= 64 && !dec_fp4_t;
    if (w54_fuse_qr_b) {
        if (w54::w66_split_fast_enabled())
            w54::k_split_norm_qkv_quant_fast_w66<<<dim3(T, 2), 320, 0, s>>>(
                im->d_qkv_a_, attn.q_norm, attn.kv_norm, im->d_qr_,
                ws.act_fp8_buf(), ws.act_scale_buf(), im->d_kv_,
                nullptr, freq, packed_step, layer_id, T);
        else
            w54::k_split_norm_qkv_quant<<<dim3(T, 2), 256, 0, s>>>(
                im->d_qkv_a_, attn.q_norm, attn.kv_norm, im->d_qr_,
                ws.act_fp8_buf(), ws.act_scale_buf(), im->d_kv_,
                nullptr, freq, packed_step, layer_id, T);
    } else {
        k_split_norm_qkv<<<dim3(T, 2), 256, 0, s>>>(
            im->d_qkv_a_, attn.q_norm, attn.kv_norm, im->d_qr_, im->d_kv_,
            nullptr, freq, packed_step, layer_id, T,
            Q_LORA_RANK + HEAD_DIM, nullptr, nullptr, nullptr, -1);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (wr45) w45core::mark(11, s);
    // 3. wq_b dense projection ONCE for all packed rows.
    if (dec_fp4_t) {
        e = dec_fp4_chunked(attn.dec_fp4->wq_b, im->d_qr_, im->d_q_, T, Q_LORA_RANK);
    } else if (w54_fuse_qr_b) {
        e = ws.gemm_bf16_out_reuse(attn.wq_b, im->d_q_, T, s);
    } else {
        e = ws.gemm_bf16_out(im->d_qr_, attn.wq_b, im->d_q_, T, s);
    }
    if (e != cudaSuccess) return e;
    if (wr45) w45core::mark(12, s);
    // 4. Indexer query projection (dense) ONCE for all packed rows.
    if (ratio > 0 && attn.has_indexer) {
        const IndexPanel panel = IndexPanel::make(0, T, im->max_seq_len);
        e = project_index_query(ws, attn.idx_wq_b, im->d_qr_, im->d_qkv_a_, im->d_iq_,
                                panel, packed_step, skip_max_sp, s, w54_fuse_qr_b);
        if (e != cudaSuccess) return e;
    }
    if (wr45) w45core::mark(13, s);
    // 5. Q RoPE for ratio==0 layers (decode_fuse handles it in sparse attn).
    const bool decode_fuse = (packed_step != nullptr) && !im->canonical_attn && !checkpoint_prefill &&
        ratio > 0 && T <= MAX_VERIFY_ROWS && im->d_attn_partial_m_ && im->d_attn_partial_l_ &&
        im->d_attn_partial_acc_;
    if (!decode_fuse) {
        nsa_detail::launch_rope_tail64(im->d_q_, freq, T, heads, HEAD_DIM, 0, 1, dpos,
                                       false, s, checkpoint_prefill != nullptr);
    }
    if (wr45) w45core::mark(14, s);
    // 6. Compressor dense projections + packed group positions.
    if (ratio > 0) {
        if (attn.has_compressor) {
            e = gemm_bf16_f32(ws.cublas(), x, attn.comp_wkv, im->d_cval_, T, HEAD_DIM,
                              HIDDEN_DIM, 1.f, s);
            if (e != cudaSuccess) return e;
            if (ratio == 2 && attn.comp_wgate) {
                e = gemm_bf16_f32(ws.cublas(), x, attn.comp_wgate, im->d_cgate_, T, HEAD_DIM,
                                  HIDDEN_DIM, 1.f, s);
                if (e != cudaSuccess) return e;
            }
        }
        // Only compressor layers read group positions (4 of 38).
        if (attn.has_compressor || !w51_attn_fast()) {
            int32_t* grp_pos = reinterpret_cast<int32_t*>(im->d_og_);
            k_group_positions<<<(T + 127) / 128, 128, 0, s>>>(grp_pos, T, ratio, 0, packed_step);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
    }
    if (wr45) w45core::mark(15, s);
    // 7. Indexer query RoPE+FP4 and index weight projection ONCE for packed rows.
    if (ratio > 0 && attn.has_indexer) {
        const long long iq_groups = (long long)T * INDEX_HEADS * (INDEX_HEAD_DIM / 32);
        k_iq_rope_fp4_fused<<<(int)((iq_groups + 7) / 8), 256, 0, s>>>(
            im->d_iq_, freq, T, 0, packed_step, skip_max_sp, 1,
            V2RowPos::linear(0, 1));
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = gemm_bf16_f32(ws.cublas(), x, attn.idx_weights_proj, im->d_iw_, T,
                          INDEX_HEADS, HIDDEN_DIM, 1.f / 64.f, s, packed_step, skip_max_sp);
        if (e != cudaSuccess) return e;
    }
    if (wr45) w45core::mark(16, s);
    return cudaSuccess;
}

// Wave 37B: trivial all-visible top-k filler matching k_topk_row_w22's
// vis <= INDEX_TOPK early branch (0..vis-1 then -1), used to skip the full
// indexer scoring path at short decode context.
static __global__ void k_fill_topk_visible(const DeviceStepState* __restrict__ step,
                                           int32_t* __restrict__ topk, int M,
                                           int ratio, int max_seq) {
    const int r = blockIdx.x;
    if (r >= M) return;
    int vis = (step->positions[r] + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t* out = topk + (size_t)r * INDEX_TOPK;
    for (int i = threadIdx.x; i < INDEX_TOPK; i += blockDim.x)
        out[i] = (i < vis) ? i : -1;
}

// Wave 46: dynamic-row all-visible top-k filler.
static __global__ void k_fill_topk_visible_dyn(
        const DeviceStepState* __restrict__ steps,
        const int32_t* __restrict__ row_slot,
        const int32_t* __restrict__ row_local,
        int32_t* __restrict__ topk_base,
        int total_rows, int ratio, int max_seq) {
    const int grow = blockIdx.x;
    if (grow >= total_rows) return;
    const int bank = row_slot[grow];
    const int lr = row_local[grow];
    const DeviceStepState* step = steps + bank;
    int vis = (step->positions[lr] + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t* out = topk_base + (size_t)grow * INDEX_TOPK;
    for (int i = threadIdx.x; i < INDEX_TOPK; i += blockDim.x)
        out[i] = (i < vis) ? i : -1;
}

// Wave 46: dynamic-row legacy BF16 indexer scorer (fallback when FP4 index K off).
template <bool PRUNE>
__global__ void k_index_scores_scalar_dyn(
        const __nv_bfloat16* __restrict__ iq_base,
        const float* __restrict__ iw_base,
        BankDynPtrs ptrs,
        float* __restrict__ scores_base,
        const DeviceStepState* __restrict__ steps,
        const int32_t* __restrict__ row_slot,
        const int32_t* __restrict__ row_local,
        int total_rows, int max_seq, int ratio, int mask_pitch,
        const uint8_t* __restrict__ cmask_base) {
    constexpr int ILP = 8;
    const int grow = blockIdx.x;
    if (grow >= total_rows) return;
    const int bank = row_slot[grow];
    const int lr = row_local[grow];
    const DeviceStepState* step = steps + bank;
    const int pos = step->positions[lr];
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK || (int)blockIdx.y * 4 >= vis) return;
    const int sp = step->start_pos;
    const int committed_g = sp / ratio;
    const __nv_bfloat16* iq = iq_base + (size_t)grow * INDEX_HEADS * INDEX_HEAD_DIM;
    const float* iw = iw_base + (size_t)grow * INDEX_HEADS;
    const __nv_bfloat16* index_k = ptrs.index_k[bank];
    const __nv_bfloat16* prov_index_k = ptrs.prov_ik[bank];
    float* scores = scores_base + (size_t)grow * max_seq;
    const uint8_t* cmask = cmask_base + (size_t)grow * mask_pitch;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float s_iq[INDEX_HEADS][INDEX_HEAD_DIM];
    __shared__ float s_iw[INDEX_HEADS];
    __shared__ int s_g2row[MAX_VERIFY_ROWS];
    for (int idx = tid; idx < INDEX_HEADS * INDEX_HEAD_DIM; idx += blockDim.x) {
        const int h = idx >> 7;
        const int d = idx & 127;
        s_iq[h][d] = __bfloat162float(iq[(size_t)h * INDEX_HEAD_DIM + d]);
    }
    if (tid < INDEX_HEADS) s_iw[tid] = iw[tid];
    if (tid < MAX_VERIFY_ROWS) s_g2row[tid] = -1;
    __syncthreads();
    if (tid < MAX_VERIFY_ROWS) {
        const int M_step = step->rows;
        if (tid < M_step && step_visible(step, lr, tid)) {
            const int pc = step->positions[tid];
            if (ratio == 1 || (pc & 1) == 1) {
                const int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = tid;
            }
        }
    }
    __syncthreads();
    for (int g = (int)blockIdx.y * 4 + warp; g < vis; g += (int)gridDim.y * 4) {
        if constexpr (PRUNE) {
            if (vis > CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE &&
                !cmask[g / CANDIDATE_BLOCK_SIZE]) continue;
        }
        const __nv_bfloat16* kr = nullptr;
        if (g < committed_g) {
            kr = index_k + (size_t)g * INDEX_HEAD_DIM;
        } else {
            const int dg = g - committed_g;
            const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
            if (prow < 0 || !prov_index_k) {
                if (lane == 0) scores[g] = -1e30f;
                continue;
            }
            kr = prov_index_k + (size_t)prow * INDEX_HEAD_DIM;
        }
        const float kf0 = __bfloat162float(kr[lane + 0]);
        const float kf1 = __bfloat162float(kr[lane + 32]);
        const float kf2 = __bfloat162float(kr[lane + 64]);
        const float kf3 = __bfloat162float(kr[lane + 96]);
        float score = 0.f;
#pragma unroll
        for (int h0 = 0; h0 < INDEX_HEADS; h0 += ILP) {
            float d[ILP];
#pragma unroll
            for (int j = 0; j < ILP; ++j) {
                const int h = h0 + j;
                d[j] = s_iq[h][lane + 0]  * kf0 +
                       s_iq[h][lane + 32] * kf1 +
                       s_iq[h][lane + 64] * kf2 +
                       s_iq[h][lane + 96] * kf3;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int j = 0; j < ILP; ++j)
                    d[j] += __shfl_down_sync(0xffffffffu, d[j], off);
            }
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < ILP; ++j)
                    score += s_iw[h0 + j] * fmaxf(d[j], 0.f);
            }
        }
        if (lane == 0) scores[g] = score;
    }
}

// Wave 37B: single-kernel per-bank saved-ring scatter across all packed slots.
struct SavedRingBankPtrs { __nv_bfloat16* p[8]; };
static __global__ void k_save_saved_rings_batch(
        const __nv_bfloat16* __restrict__ kv, const __grid_constant__ SavedRingBankPtrs ptrs,
        const int32_t* __restrict__ row_slot, const int32_t* __restrict__ row_local,
        int layer_id, int total_rows) {
    const int r = blockIdx.x;
    if (r >= total_rows) return;
    const int slot = row_slot[r];
    const int local = row_local[r];
    if (slot < 0 || slot >= 8 || local < 0 || local >= MAX_VERIFY_ROWS) return;
    __nv_bfloat16* dst = ptrs.p[slot] +
        ((size_t)layer_id * MAX_VERIFY_ROWS + local) * HEAD_DIM;
    const __nv_bfloat16* src = kv + (size_t)r * HEAD_DIM;
    for (int i = threadIdx.x; i < 64; i += blockDim.x)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
}

template <class ImplT>
static cudaError_t run_attention_decode_core_slot(ImplT* im, int layer_id,
        const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
        const DeviceStepState* step, int row_offset, int M, cudaStream_t s,
        bool write_saved, int max_slot_pos) {
    if (!im || !step || M <= 0 || row_offset < 0 || row_offset + M > MAX_VERIFY_ROWS)
        return cudaErrorInvalidValue;
    const int bank = layer_kv_bank(layer_id);
    const int ratio = attn.compress_ratio;
    const int heads = tp_heads_count(im->tp_rank, im->tp_size);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    const bool decode_fuse = (step != nullptr) && !im->canonical_attn && !checkpoint_prefill &&
        ratio > 0 && M <= MAX_VERIFY_ROWS && im->d_attn_partial_m_ && im->d_attn_partial_l_ &&
        im->d_attn_partial_acc_;
    cudaError_t e;
    __nv_bfloat16* q_slice = im->d_q_ + (size_t)row_offset * heads * HEAD_DIM;
    __nv_bfloat16* kv_slice = im->d_kv_ + (size_t)row_offset * HEAD_DIM;
    __nv_bfloat16* iq_slice = im->d_iq_ + (size_t)row_offset * INDEX_HEADS * INDEX_HEAD_DIM;
    float* iw_slice = im->d_iw_ + (size_t)row_offset * INDEX_HEADS;
    __nv_bfloat16* out_slice = im->d_attn_out_ + (size_t)row_offset * heads * HEAD_DIM;
    int32_t* grp_pos = reinterpret_cast<int32_t*>(im->d_og_) + row_offset;
    int32_t* topk_rows = im->d_topk_idxs_ + (size_t)row_offset * INDEX_TOPK;
    __nv_bfloat16* ring = im->cur_window_rings() + (size_t)layer_id * WINDOW_SIZE * HEAD_DIM;
    // Per-bank saved KV ring copy (k_split_norm_qkv stored it directly in B=1).
    // In batched mode the caller batches this across slots via
    // attention_decode_save_rings_batch and passes write_saved=false.
    if (write_saved && layer_id < NUM_LAYERS) {
        __nv_bfloat16* saved = im->cur_saved_rings() +
            (size_t)layer_id * MAX_VERIFY_ROWS * HEAD_DIM;
        e = cudaMemcpyAsync(saved, kv_slice, (size_t)M * HEAD_DIM * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, s);
        if (e != cudaSuccess) return e;
    }
    __nv_bfloat16* comp_kv = bank >= 0 ? im->cur_comp_kv(bank) : nullptr;
    __nv_bfloat16* prov_comp_kv = (step && bank >= 0) ? im->cur_prov_comp_kv(bank) : nullptr;
    __nv_bfloat16* prov_index_k = (step && bank >= 0) ? im->cur_prov_index_k(bank) : nullptr;
    __nv_bfloat16* latent_buf = (step && bank >= 0) ? prov_comp_kv : im->d_latent_;
    __nv_bfloat16* ik_buf = (step && bank >= 0) ? prov_index_k : im->d_ik_;
    if (ratio > 0) {
        if (attn.has_compressor) {
            const float* cval = im->d_cval_ + (size_t)row_offset * HEAD_DIM;
            const float* cgate = im->d_cgate_ + (size_t)row_offset * HEAD_DIM;
            if (step) {
                float* pcv = (ratio == 2 && bank >= 0 && bank < 3)
                    ? im->cur_prov_cval(bank) : nullptr;
                float* pcg = (ratio == 2 && bank >= 0 && bank < 3)
                    ? im->cur_prov_cgate(bank) : nullptr;
                k_pool_comp_tree<<<dim3(M, (HEAD_DIM + 127) / 128), 128, 0, s>>>(
                    cval, ratio == 2 ? cgate : nullptr, latent_buf,
                    im->cur_kv_tail(), im->cur_score_tail(), pcv, pcg, M, ratio, bank, step);
            } else {
                k_pool_comp_prefill_rows<<<dim3(M, (HEAD_DIM + 127) / 128), 128, 0, s>>>(
                    cval, ratio == 2 ? cgate : nullptr, latent_buf,
                    im->cur_kv_tail(), im->cur_score_tail(), 0, M, ratio, bank);
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            nsa_detail::launch_rmsnorm_inplace(latent_buf, attn.comp_norm, M, HEAD_DIM, s);
        }
        if (attn.has_indexer) {
            if (attn.owns_index_k && attn.has_compressor) {
                e = gemm_bf16_bf16(ws.cublas(), latent_buf, attn.idx_wk, ik_buf, M,
                                   INDEX_HEAD_DIM, HEAD_DIM, s);
                if (e != cudaSuccess) return e;
                w51::finish_key<true>(step && w51_attn_fast(), ik_buf, attn.idx_k_norm, freq, grp_pos, M, s);
            }
            const IndexPanel panel = IndexPanel::make(0, M, im->max_seq_len);
            uint8_t* candidate_rows = im->d_cand_mask_ + (size_t)row_offset * panel.mask_bytes;
            const bool all_visible_short =
                max_slot_pos >= 0 &&
                ((max_slot_pos + 1) / ratio) <= INDEX_TOPK;
            if (all_visible_short) {
                // Exact match to k_topk_row_w22's vis <= INDEX_TOPK branch:
                // skip scoring/candidate masks entirely; topk = 0..vis-1, -1.
                k_fill_topk_visible<<<M, 128, 0, s>>>(
                    step, topk_rows, M, ratio, im->max_seq_len);
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            } else {
                if (kDecodeAttnScratchOffset >= im->attn_out_elems) return cudaErrorInvalidValue;
                void* scratch = im->d_attn_out_ + kDecodeAttnScratchOffset;
                const size_t scratch_bytes =
                    (im->attn_out_elems - kDecodeAttnScratchOffset) * sizeof(__nv_bfloat16);
                const bool fp4_idx = w44_fp4_index_k_on() && bank >= 0 &&
                    im->cur_index_nib(bank) && im->cur_index_scale(bank);
                if (fp4_idx) {
                    const bool allow_par = (max_slot_pos >= 0 && ((max_slot_pos + 1) / ratio) >= w65_par_topk_min_vis());
                    e = w51::index_single(
                        iq_slice, iw_slice,
                        im->cur_index_nib(bank), im->cur_index_scale(bank), prov_index_k,
                        im->d_scores_, im->score_words, candidate_rows, topk_rows,
                        im->max_seq_len, layer_id, ratio, 0, step,
                        M, panel.mask_bytes, s,
                        im->d_par_topk_scratch_, im->par_topk_max_rows_, allow_par);
                } else {
                    e = select_index_rows(panel, layer_id, ratio, im->max_seq_len, step,
                        iq_slice, iw_slice, im->cur_index_k(bank), prov_index_k,
                        im->d_scores_, im->score_words, candidate_rows, topk_rows,
                        im->index_bound, scratch, scratch_bytes, s);
                }
                if (e != cudaSuccess) return e;
            }
        }
        if (attn.has_compressor) {
            w51::finish_key<false>(step && w51_attn_fast(), latent_buf, nullptr, freq, grp_pos, M, s);
        }
    }
    // Sparse attention for this slot (reads/writes only the slot's KV state).
    if ((im->canonical_attn || checkpoint_prefill) && (step || M <= 16)) {
        k_sparse_attn_canonical<<<dim3(M, (heads + 15) / 16), 256, sizeof(CanonicalTile), s>>>(
            q_slice, ring, im->d_window_cat_, kv_slice, comp_kv, prov_comp_kv,
            topk_rows, attn.attn_sink, out_slice, M, heads, 0, ratio, step);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    } else {
        const size_t fp8_row_elems = (size_t)heads * HEAD_DIM;
        uint8_t* fp8_out = decode_fuse
            ? ws.act_fp8_buf() + (size_t)row_offset * fp8_row_elems : nullptr;
        uint8_t* qscale = decode_fuse
            ? ws.act_scale_buf() + (size_t)row_offset * (fp8_row_elems / 32) : nullptr;
        launch_sparse_attn(q_slice, ring, im->d_window_cat_, kv_slice, comp_kv, prov_comp_kv,
            topk_rows, attn.attn_sink, out_slice, M, heads, 0, ratio, step,
            im->d_attn_partial_m_, im->d_attn_partial_l_, im->d_attn_partial_acc_, s,
            fp8_out, qscale, freq, decode_fuse, e, &im->union_scratch_);
        if (e != cudaSuccess) return e;
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}


// Wave 42: multi-slot batched decode core. One launch handles all active slots
// for the indexer score/top-k, compressor state prep, and sparse attention
// (split + merge) instead of B serial per-slot launches.
template <class ImplT>
static cudaError_t run_attention_decode_core_multi(ImplT* im, int layer_id,
        const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
        const DecodeCoreSlotArg* args, int nslots, cudaStream_t s) {
    if (!im || !args || nslots <= 0 || nslots > 8) return cudaErrorInvalidValue;
    const bool w45p = w45core::g.enabled;
    if (w45p) { w45core::g.layers++; w45core::mark(0, s); }
    const int bankk = layer_kv_bank(layer_id);
    const int ratio = attn.compress_ratio;
    const int heads = tp_heads_count(im->tp_rank, im->tp_size);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    const bool decode_fuse = !im->canonical_attn && !checkpoint_prefill &&
        ratio > 0 && im->d_attn_partial_m_ && im->d_attn_partial_l_ && im->d_attn_partial_acc_;
    if (!im->canonical_attn && !checkpoint_prefill && ratio == 0 && nslots > 1) {
        MsRatio0Table tab{};
        tab.nslots = nslots;
        int total = 0;
        for (int i = 0; i < nslots; ++i) {
            const int bank = args[i].bank;
            im->active_slot = im->batch_banks() ? bank : 0;
            MsRatio0Slot& d = tab.s[i];
            d.ring = im->cur_window_rings() + (size_t)layer_id * WINDOW_SIZE * HEAD_DIM;
            d.step = args[i].step;
            d.prov_win = im->d_kv_ + (size_t)args[i].row_offset * HEAD_DIM;
            d.row_offset = args[i].row_offset;
            d.rows = args[i].rows;
            total += args[i].rows;
        }
        tab.total_rows = total;
        if (total > 0) {
            k_sparse_attn_ratio0_ms<<<dim3(total, (heads + 7) / 8), 256, 0, s>>>(
                im->d_q_, im->d_attn_out_, attn.attn_sink, tab, heads);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        if (w45p) w45core::mark(5, s);
        return cudaSuccess;
    }
    if (im->canonical_attn || checkpoint_prefill || ratio == 0) {
        for (int i = 0; i < nslots; ++i) {
            // Wave 45: per-slot bank must be selected before core_slot (ratio-0
            // layers read/write that bank's window rings).
            im->active_slot = im->batch_banks() ? args[i].bank : 0;
            cudaError_t e = run_attention_decode_core_slot(im, layer_id, attn, ws,
                args[i].step, args[i].row_offset, args[i].rows, s, false, args[i].max_slot_pos);
            if (e != cudaSuccess) return e;
        }
        if (w45p) w45core::mark(5, s);
        return cudaSuccess;
    }
    static const bool ms_idx_on = [] {
        const char* v = std::getenv("DSV41_DEC_MS_IDX");
        return !(v && *v && std::atoi(v) == 0);
    }();
    static const bool ms_sparse_on = [] {
        const char* v = std::getenv("DSV41_DEC_MS_SPARSE");
        return !(v && *v && std::atoi(v) == 0);
    }();
    struct SlotRt {
        int bank, row_offset, M;
        const DeviceStepState* step;
        __nv_bfloat16 *ring, *comp, *prov_comp, *prov_ik, *latent, *ik_buf;
        float *pcv, *pcg, *cval, *cgate, *pm, *pl, *pacc, *iw;
        __nv_bfloat16 *iq;
        int32_t *grp_pos, *topk;
        uint8_t *cand;
        __nv_bfloat16 *q, *kv, *out;
        uint8_t *fp8, *qscale;
        float* scores;
        int mask_bytes;
    };
    SlotRt rt[8];
    const int mask_bytes = candidate_stride(im->max_seq_len);
    int total_rows = 0;
    for (int i = 0; i < nslots; ++i) {
        const DecodeCoreSlotArg& a = args[i];
        if (a.bank < 0 || a.bank >= im->bank_count() || a.rows <= 0 ||
            a.row_offset < 0 || a.row_offset + a.rows > MAX_VERIFY_ROWS)
            return cudaErrorInvalidValue;
        im->active_slot = im->batch_banks() ? a.bank : 0;
        SlotRt& r = rt[i];
        r.bank = a.bank; r.row_offset = a.row_offset; r.M = a.rows; r.step = a.step;
        r.ring = im->cur_window_rings() + (size_t)layer_id * WINDOW_SIZE * HEAD_DIM;
        r.comp = bankk >= 0 ? im->cur_comp_kv(bankk) : nullptr;
        r.prov_comp = bankk >= 0 ? im->cur_prov_comp_kv(bankk) : nullptr;
        r.prov_ik = bankk >= 0 ? im->cur_prov_index_k(bankk) : nullptr;
        r.latent = r.prov_comp;
        r.ik_buf = r.prov_ik;
        r.pcv = (ratio == 2 && bankk >= 0 && bankk < 3) ? im->cur_prov_cval(bankk) : nullptr;
        r.pcg = (ratio == 2 && bankk >= 0 && bankk < 3) ? im->cur_prov_cgate(bankk) : nullptr;
        r.cval = im->d_cval_ + (size_t)a.row_offset * HEAD_DIM;
        r.cgate = im->d_cgate_ + (size_t)a.row_offset * HEAD_DIM;
        r.pm = im->d_attn_partial_m_;
        r.pl = im->d_attn_partial_l_;
        r.pacc = im->d_attn_partial_acc_;
        r.grp_pos = reinterpret_cast<int32_t*>(im->d_og_) + a.row_offset;
        r.topk = im->d_topk_idxs_ + (size_t)a.row_offset * INDEX_TOPK;
        r.iq = im->d_iq_ + (size_t)a.row_offset * INDEX_HEADS * INDEX_HEAD_DIM;
        r.iw = im->d_iw_ + (size_t)a.row_offset * INDEX_HEADS;
        r.cand = im->d_cand_mask_ + (size_t)a.row_offset * mask_bytes;
        r.q = im->d_q_ + (size_t)a.row_offset * heads * HEAD_DIM;
        r.kv = im->d_kv_ + (size_t)a.row_offset * HEAD_DIM;
        r.out = im->d_attn_out_ + (size_t)a.row_offset * heads * HEAD_DIM;
        r.fp8 = ws.act_fp8_buf() + (size_t)a.row_offset * heads * HEAD_DIM;
        r.qscale = ws.act_scale_buf() + (size_t)a.row_offset * (heads * HEAD_DIM / 32);
        r.scores = im->d_scores_ + (size_t)a.row_offset * im->max_seq_len;
        r.mask_bytes = mask_bytes;
        total_rows += a.rows;
    }
    // 1. Per-slot compressor + indexer K state prep (small kernels).
    for (int i = 0; i < nslots; ++i) {
        SlotRt& r = rt[i];
        const int M = r.M;
        im->active_slot = im->batch_banks() ? r.bank : 0;
        if (ratio > 0) {
            if (attn.has_compressor) {
                k_pool_comp_tree<<<dim3(M, (HEAD_DIM + 127) / 128), 128, 0, s>>>(
                    r.cval, ratio == 2 ? r.cgate : nullptr, r.latent,
                    im->cur_kv_tail(), im->cur_score_tail(), r.pcv, r.pcg, M, ratio, bankk, r.step);
                cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) return e;
                nsa_detail::launch_rmsnorm_inplace(r.latent, attn.comp_norm, M, HEAD_DIM, s);
            }
            if (attn.has_indexer && attn.owns_index_k && attn.has_compressor) {
                cudaError_t e = gemm_bf16_bf16(ws.cublas(), r.latent, attn.idx_wk, r.ik_buf, M,
                                               INDEX_HEAD_DIM, HEAD_DIM, s);
                if (e != cudaSuccess) return e;
                w51::finish_key<true>(w51_attn_fast(), r.ik_buf, attn.idx_k_norm, freq, r.grp_pos, M, s);
            }
        }
    }
    if (w45p) w45core::mark(1, s);
    // 2. Batched indexer scoring + top-k for non-visible slots; visible
    //    slots take the exact k_fill_topk_visible branch as per-slot core.
    if (ratio > 0 && attn.has_indexer) {
        bool all_vis[8] = {};
        int vis_rows = 0, idx_rows = 0;
        for (int i = 0; i < nslots; ++i) {
            all_vis[i] = args[i].max_slot_pos >= 0 &&
                ((args[i].max_slot_pos + 1) / ratio) <= INDEX_TOPK;
            if (all_vis[i]) vis_rows += rt[i].M; else idx_rows += rt[i].M;
        }
        for (int i = 0; i < nslots; ++i) {
            if (!all_vis[i]) continue;
            k_fill_topk_visible<<<rt[i].M, 128, 0, s>>>(
                rt[i].step, rt[i].topk, rt[i].M, ratio, im->max_seq_len);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        if (idx_rows > 0) {
            if (w44_fp4_index_k_on() && bankk >= 0) {
                w43kv::Fp4IdxTable it4{};
                int rb4 = 0;
                bool have4 = true;
                for (int i = 0; i < nslots; ++i) {
                    if (all_vis[i]) continue;
                    im->active_slot = im->batch_banks() ? rt[i].bank : 0;
                    const uint8_t* nib = im->cur_index_nib(bankk);
                    const uint8_t* sc = im->cur_index_scale(bankk);
                    if (!nib || !sc) { have4 = false; break; }
                    w43kv::Fp4IdxSlot& q = it4.s[it4.nslots];
                    q.iq = rt[i].iq; q.iw = rt[i].iw;
                    q.ik_nib = nib; q.ik_scale = sc;
                    q.prov_index_k = rt[i].prov_ik;
                    q.scores = rt[i].scores; q.cmask = rt[i].cand; q.topk = rt[i].topk;
                    q.step = rt[i].step; q.rows = rt[i].M; q.row_begin = rb4;
                    rb4 += rt[i].M;
                    ++it4.nslots;
                }
                if (have4) {
                    int max_vis_ms = 0;
                    for (int i = 0; i < nslots; ++i) {
                        if (!all_vis[i] && args[i].max_slot_pos >= 0)
                            max_vis_ms = std::max(max_vis_ms, (args[i].max_slot_pos + 1) / ratio);
                    }
                    const bool allow_par = (max_vis_ms >= w65_par_topk_min_vis());
                    cudaError_t e = w51_attn_fast()
                        ? w51::index_table<true>(it4, idx_rows, im->max_seq_len, layer_id, ratio, mask_bytes, s, 0,
                                                 im->d_par_topk_scratch_, im->par_topk_max_rows_, allow_par)
                        : w43kv::launch_index_scores_fp4_decode_ms(
                        it4, idx_rows, im->max_seq_len, layer_id, ratio, mask_bytes, s);
                    if (e != cudaSuccess) return e;
                    if (w45p) w45core::g.fp4_layers++;
                    goto w44_idx_done;
                }
            }
            {
            MsIdxTable it{};
            int rb = 0;
            for (int i = 0; i < nslots; ++i) {
                if (all_vis[i]) continue;
                im->active_slot = im->batch_banks() ? rt[i].bank : 0;
                MsIdxSlot& q = it.s[it.nslots];
                q.iq = rt[i].iq; q.iw = rt[i].iw;
                q.index_k = im->cur_index_k(bankk);
                q.prov_index_k = rt[i].prov_ik;
                q.scores = rt[i].scores; q.cmask = rt[i].cand; q.topk = rt[i].topk;
                q.step = rt[i].step; q.rows = rt[i].M; q.row_begin = rb;
                rb += rt[i].M;
                ++it.nslots;
            }
            static const int sms = []() {
                int dev = 0, n = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
                    return n;
                return 48;
            }();
            const int grid_y = std::min(512, std::max(32, (sms * 5) / std::max(1, idx_rows)));
            w22idx::W22Rows wr{};
            wr.step = 1; wr.mask_pitch = mask_bytes;
            const bool later = layer_id > CANDIDATE_SOURCE_L;
            const bool prune = later && ratio == 1 && im->max_seq_len > CANDIDATE_LIMIT;
            if (prune)
                w22idx::k_index_scores_w22<true, 8, true><<<dim3(idx_rows, grid_y), 128, 0, s>>>(
                    nullptr, nullptr, nullptr, nullptr, nullptr, idx_rows, 0,
                    im->max_seq_len, 0, ratio, nullptr, nullptr, wr, it);
            else
                w22idx::k_index_scores_w22<false, 8, true><<<dim3(idx_rows, grid_y), 128, 0, s>>>(
                    nullptr, nullptr, nullptr, nullptr, nullptr, idx_rows, 0,
                    im->max_seq_len, 0, ratio, nullptr, nullptr, wr, it);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            if (layer_id == CANDIDATE_SOURCE_L) {
                for (int i = 0; i < nslots; ++i) {
                    if (all_vis[i]) continue;
                    IndexRows ir{};
                    ir.step = 1; ir.mask_pitch = mask_bytes;
                    k_candidate_mask<<<rt[i].M, 128, 0, s>>>(
                        rt[i].scores, rt[i].cand, rt[i].M, 0, im->max_seq_len, 0,
                        ratio, rt[i].step, ir);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) return e;
                }
            }
            w22idx::k_topk_row_w22<16, true><<<idx_rows, 512, 0, s>>>(
                nullptr, nullptr, nullptr, idx_rows, 0, im->max_seq_len, 0, ratio,
                nullptr, later ? 1 : 0, wr, it);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            }
        }
    w44_idx_done:;
    }
    if (w45p) w45core::mark(2, s);
    // 3. Per-slot compressor latent rope + FP4 grid (after scoring as in original).
    if (ratio > 0 && attn.has_compressor) {
        for (int i = 0; i < nslots; ++i) {
            const int M = rt[i].M;
            w51::finish_key<false>(w51_attn_fast(), rt[i].latent, nullptr, freq, rt[i].grp_pos, M, s);
        }
    }
    if (w45p) w45core::mark(3, s);
    if (!ms_sparse_on) {
        for (int i = 0; i < nslots; ++i) {
            cudaError_t e = run_attention_decode_core_slot(im, layer_id, attn, ws,
                args[i].step, args[i].row_offset, args[i].rows, s, false, args[i].max_slot_pos);
            if (e != cudaSuccess) return e;
        }
        if (w45p) w45core::mark(5, s);
        return cudaSuccess;
    }
    // 4. Batched sparse attention, grouped by SP-width policy.
    if (w44_sparse_mma_on() && heads > 0 && heads <= 16 && attn.attn_sink) {
        w43sa::MmaSparseTable mm{};
        int total = 0, ngroups = 0;
        bool any_multi = false;
        for (int i = 0; i < nslots; ++i) {
            total += rt[i].M;
            ngroups += (rt[i].M + 3) / 4;
            if (rt[i].M >= 2) any_multi = true;
        }
        const int u_max = w73_sparse_union_max_m();
        const bool use_union = w65_sparse_union_on() && decode_fuse && w54_attn_fast() &&
            any_multi && (u_max == 0 || total <= u_max) &&
            im->union_scratch_.ready() && !std::getenv("DSV41_W49_MMA_SPLIT");
        int split;
        if (use_union) {
            split = w65_union::union_split_policy(ngroups, total, heads);
        } else {
            split = w54_attn_fast()
                ? w54::sparse_split_policy(total)
                : ((total >= 48) ? 1 : (total >= 24 ? 2 : (total >= 12 ? 4 : (total >= 4 ? 8 : 10))));
            const int cap_sp = (MAX_VERIFY_ROWS * 24 * SPLIT_KV_MAX) / (std::max(1, total) * heads);
            split = std::max(1, std::min({sparse_mma_split(split), 24, cap_sp}));
        }
        int rb = 0;
        mm.nslots = nslots;
        for (int i = 0; i < nslots; ++i) {
            const SlotRt& r = rt[i];
            mm.q[i] = r.q; mm.ring[i] = r.ring; mm.prov_win[i] = r.kv;
            mm.comp[i] = r.comp; mm.prov_comp[i] = r.prov_comp;
            mm.topk[i] = r.topk; mm.step[i] = r.step;
            mm.pm[i] = r.pm + (size_t)rb * heads * split;
            mm.pl[i] = r.pl + (size_t)rb * heads * split;
            mm.pacc[i] = r.pacc + (size_t)rb * heads * split * HEAD_DIM;
            mm.out_bf16[i] = r.out;
            mm.fp8[i] = decode_fuse ? r.fp8 : nullptr;
            mm.scale[i] = decode_fuse ? r.qscale : nullptr;
            mm.row_begin[i] = rb;
            mm.rows[i] = r.M;
            mm.start_pos[i] = 0;
            rb += r.M;
        }
        mm.total_rows = rb;
        mm.M_total = rb;
        cudaError_t e = (use_union && w54::has_merge(split))
            ? w54::sparse_ms_union(mm, attn.attn_sink, heads, ratio, freq, split, im->union_scratch_, s)
            : (w54_attn_fast()
                ? w54::sparse_ms(mm, attn.attn_sink, heads, ratio, freq, decode_fuse, split, s)
                : w51::sparse_ms(mm, attn.attn_sink, heads, ratio, freq, decode_fuse, split, s));
        if (e != cudaSuccess) return e;
        if (w45p) { w45core::g.mma_layers++; w45core::mark(4, s); }
        return cudaSuccess;
    }
    static const int env_sp = []() {
        const char* e = std::getenv("DSV41_DEC_SPLIT_KV");
        const int v = e ? std::atoi(e) : 0;
        return (v == 8 || v == 16 || v == 32) ? v : 0;
    }();
    int sp_of[8];
    for (int i = 0; i < nslots; ++i)
        sp_of[i] = env_sp ? env_sp : (rt[i].M <= 4 ? 32 : 16);
    for (int sp : {8, 16, 32}) {
        int sl_list[8], gcount = 0;
        for (int i = 0; i < nslots; ++i) if (sp_of[i] == sp) sl_list[gcount++] = i;
        if (!gcount) continue;
        MsSparseTable st{};
        st.nslots = gcount;
        int rb = 0;
        for (int gi = 0; gi < gcount; ++gi) {
            const SlotRt& r = rt[sl_list[gi]];
            st.q[gi] = r.q; st.ring[gi] = r.ring; st.prov_win[gi] = r.kv;
            st.comp[gi] = r.comp; st.prov_comp[gi] = r.prov_comp;
            st.topk[gi] = r.topk; st.step[gi] = r.step;
            st.pm[gi] = r.pm + (size_t)rb * heads * sp;
            st.pl[gi] = r.pl + (size_t)rb * heads * sp;
            st.pacc[gi] = r.pacc + (size_t)rb * heads * sp * HEAD_DIM;
            st.out_bf16[gi] = r.out;
            st.fp8[gi] = r.fp8;
            st.scale[gi] = r.qscale;
            st.row_begin[gi] = rb;
            st.rows[gi] = r.M;
            st.start_pos[gi] = 0;
            rb += r.M;
        }
        st.total_rows = rb;
        st.M_total = rb;
        const int heads_g = heads;
        if (decode_fuse) {
            auto launch = [&](auto sp_tag) {
                constexpr int SP = decltype(sp_tag)::value;
                k_sparse_attn_split<SP, true, true><<<dim3(rb, heads_g, SP), 32, 0, s>>>(
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    0, heads_g, 0, ratio, nullptr, nullptr, nullptr, nullptr, freq, st);
                k_sparse_attn_merge_fp8<SP, true><<<rb * heads_g, 128, 0, s>>>(
                    nullptr, nullptr, nullptr, attn.attn_sink, nullptr, nullptr,
                    freq, rb, heads_g, 0, nullptr, false, st);
            };
            if (sp == 32) launch(std::integral_constant<int, 32>{});
            else if (sp == 16) launch(std::integral_constant<int, 16>{});
            else launch(std::integral_constant<int, 8>{});
        } else {
            auto launch = [&](auto sp_tag) {
                constexpr int SP = decltype(sp_tag)::value;
                k_sparse_attn_split<SP, false, true><<<dim3(rb, heads_g, SP), 32, 0, s>>>(
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    0, heads_g, 0, ratio, nullptr, nullptr, nullptr, nullptr, freq, st);
                k_sparse_attn_merge<SP, true><<<rb * heads_g, 128, 0, s>>>(
                    nullptr, nullptr, nullptr, attn.attn_sink, nullptr, 0, heads_g, st);
            };
            if (sp == 32) launch(std::integral_constant<int, 32>{});
            else if (sp == 16) launch(std::integral_constant<int, 16>{});
            else launch(std::integral_constant<int, 8>{});
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    if (w45p) w45core::mark(4, s);
    return cudaSuccess;
}

// Wave 46: dynamic-row (water-filled) decode core. One fixed launch topology
// serves any per-slot row allocation because every kernel resolves its bank
// and local row from d_row_slot_/d_row_local_/d_batch_steps_ on device.
template <class ImplT>
static cudaError_t run_attention_decode_core_dyn(ImplT* im, int layer_id,
        const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
        const DeviceStepState* steps, const int32_t* row_slot,
        const int32_t* row_local, int total_rows, bool any_long_ctx, cudaStream_t s) {
    if (!im || !steps || !row_slot || !row_local || total_rows <= 0 ||
        total_rows > MAX_VERIFY_ROWS) return cudaErrorInvalidValue;
    if (im->canonical_attn || checkpoint_prefill) return cudaErrorNotSupported;
    const bool w45p = w45core::g.enabled;
    if (w45p) { w45core::g.layers++; w45core::mark(0, s); }
    const int bankk = layer_kv_bank(layer_id);
    const int ratio = attn.compress_ratio;
    const int heads = tp_heads_count(im->tp_rank, im->tp_size);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    const bool decode_fuse = !im->canonical_attn && !checkpoint_prefill &&
        ratio > 0 && im->d_attn_partial_m_ && im->d_attn_partial_l_ &&
        im->d_attn_partial_acc_;
    BankDynPtrs ptrs = im->dyn_ptrs(layer_id);
    cudaError_t e;
    if (ratio == 0) {
        if (heads > 0) {
            k_sparse_attn_ratio0_dyn<<<dim3(total_rows, (heads + 7) / 8), 256, 0, s>>>(
                im->d_q_, im->d_attn_out_, attn.attn_sink, ptrs, im->d_kv_,
                steps, row_slot, row_local, total_rows, heads);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        if (w45p) w45core::mark(5, s);
        return cudaSuccess;
    }
    // 1. Compressor pool (packed + per-bank) + packed rmsnorm.
    if (attn.has_compressor) {
        k_pool_comp_tree_dyn<<<dim3(total_rows, (HEAD_DIM + 127) / 128), 128, 0, s>>>(
            im->d_cval_, ratio == 2 ? im->d_cgate_ : nullptr,
            im->d_latent_, ptrs, steps, row_slot, row_local, total_rows, ratio, bankk);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        nsa_detail::launch_rmsnorm_inplace(im->d_latent_, attn.comp_norm, total_rows, HEAD_DIM, s);
    }
    // 2. Indexer K prep packed (one GEMM) + scatter to per-bank provisional K.
    const bool idx_prep = ratio > 0 && attn.has_indexer && attn.owns_index_k && attn.has_compressor;
    if (idx_prep) {
        e = gemm_bf16_bf16(ws.cublas(), im->d_latent_, attn.idx_wk, im->d_ik_, total_rows,
                           INDEX_HEAD_DIM, HEAD_DIM, s);
        if (e != cudaSuccess) return e;
        BankBfPtrs dst{};
        for (int b = 0; b < 8; ++b) dst.p[b] = ptrs.prov_ik[b];
        w51::finish_key<true>(w51_attn_fast(), im->d_ik_, attn.idx_k_norm, freq,
            reinterpret_cast<int32_t*>(im->d_og_), total_rows, s, dst, row_slot, row_local);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    if (w45p) w45core::mark(1, s);
    // 3. Indexer scoring + top-K.
    const int mask_bytes = candidate_stride(im->max_seq_len);
    if (ratio > 0 && attn.has_indexer) {
        if (!any_long_ctx) {
            k_fill_topk_visible_dyn<<<total_rows, 128, 0, s>>>(
                steps, row_slot, row_local, im->d_topk_idxs_, total_rows, ratio,
                im->max_seq_len);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        } else {
            bool have_fp4 = w44_fp4_index_k_on() && bankk >= 0;
            w43kv::Fp4DynBankPtrs idx{};
            if (have_fp4) {
                const int nb = std::min(8, im->bank_count());
                for (int b = 0; b < nb; ++b) {
                    if (!ptrs.ik_nib[b] || !ptrs.ik_scale[b] || !ptrs.prov_ik[b]) {
                        have_fp4 = false;
                        break;
                    }
                    idx.ik_nib[b] = ptrs.ik_nib[b];
                    idx.ik_scale[b] = ptrs.ik_scale[b];
                    idx.prov_index_k[b] = ptrs.prov_ik[b];
                }
            }
            if (have_fp4) {
                const bool allow_par = any_long_ctx && im->par_topk_pos_hint_ >= 0 &&
                    ((im->par_topk_pos_hint_ + 1) / ratio) >= w65_par_topk_min_vis();
                e = w51_attn_fast()
                    ? w51::index_dyn(im->d_iq_, im->d_iw_, idx, im->d_scores_, im->d_cand_mask_,
                        im->d_topk_idxs_, steps, row_slot, row_local, total_rows, im->max_seq_len,
                        layer_id, ratio, mask_bytes, s,
                        im->d_par_topk_scratch_, im->par_topk_max_rows_, allow_par,
                        im->union_scratch_.d_descs, im->union_scratch_.d_ngroups)
                    : w43kv::launch_index_scores_fp4_decode_dyn(
                    im->d_iq_, im->d_iw_, idx, im->d_scores_, im->d_cand_mask_,
                    im->d_topk_idxs_, steps, row_slot, row_local, total_rows,
                    im->max_seq_len, layer_id, ratio, mask_bytes, s);
                if (e != cudaSuccess) return e;
                if (w45p) w45core::g.fp4_layers++;
            } else {
                static const int sms = []() {
                    int dev = 0, n = 0;
                    if (cudaGetDevice(&dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
                        return n;
                    return 48;
                }();
                const int gy = std::min(512, std::max(32, (sms * 5) / std::max(1, total_rows)));
                const bool later = layer_id > CANDIDATE_SOURCE_L;
                const bool prune = later && ratio == 1 && im->max_seq_len > w43kv::kCandidateLimit;
                if (prune)
                    k_index_scores_scalar_dyn<true><<<dim3(total_rows, gy), 128, 0, s>>>(
                        im->d_iq_, im->d_iw_, ptrs, im->d_scores_, steps, row_slot,
                        row_local, total_rows, im->max_seq_len, ratio, mask_bytes,
                        im->d_cand_mask_);
                else
                    k_index_scores_scalar_dyn<false><<<dim3(total_rows, gy), 128, 0, s>>>(
                        im->d_iq_, im->d_iw_, ptrs, im->d_scores_, steps, row_slot,
                        row_local, total_rows, im->max_seq_len, ratio, mask_bytes,
                        im->d_cand_mask_);
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
                if (layer_id == CANDIDATE_SOURCE_L) {
                    w43kv::k_candidate_mask_fp4_dyn<<<total_rows, 128, 0, s>>>(
                        im->d_scores_, im->d_cand_mask_, steps, row_slot, row_local,
                        total_rows, im->max_seq_len, ratio, mask_bytes);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) return e;
                }
                w43kv::k_topk_row_fp4_dyn<16><<<total_rows, 512, 0, s>>>(
                    im->d_scores_, im->d_cand_mask_, im->d_topk_idxs_,
                    steps, row_slot, row_local, total_rows, im->max_seq_len, ratio,
                    later ? 1 : 0, mask_bytes);
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            }
        }
    }
    if (w45p) w45core::mark(2, s);
    // 4. Compressor latent rope + fp4 packed then scatter to per-bank comp.
    if (attn.has_compressor) {
        BankBfPtrs dst{};
        for (int b = 0; b < 8; ++b) dst.p[b] = ptrs.prov_comp[b];
        w51::finish_key<false>(w51_attn_fast(), im->d_latent_, nullptr, freq,
            reinterpret_cast<int32_t*>(im->d_og_), total_rows, s, dst, row_slot, row_local);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    if (w45p) w45core::mark(3, s);
    // 5. Sparse attention.
    if (w44_sparse_mma_on() && heads > 0 && heads <= 16 && attn.attn_sink) {
        w43sa::MmaSparseTable mm{};
        const int u_max = w73_sparse_union_max_m();
        const bool use_union = w65_sparse_union_on() && decode_fuse && w54_attn_fast() &&
            total_rows >= 2 && (u_max == 0 || total_rows <= u_max) &&
            im->union_scratch_.ready() && !std::getenv("DSV41_W49_MMA_SPLIT");
        int split;
        if (use_union) {
            const int est_ng = std::min(w65_union::kUnionMaxGroups, std::max(1, (total_rows + 2) / 3));
            split = w65_union::union_split_policy(est_ng, total_rows, heads);
        } else {
            split = w54_attn_fast()
                ? w54::sparse_split_policy(total_rows)
                : ((total_rows >= 48) ? 1 : (total_rows >= 24 ? 2 :
                        (total_rows >= 12 ? 4 : (total_rows >= 4 ? 8 : 10))));
            const int cap_sp = (MAX_VERIFY_ROWS * 24 * SPLIT_KV_MAX) /
                               (std::max(1, total_rows) * heads);
            split = std::max(1, std::min({sparse_mma_split(split), 24, cap_sp}));
        }
        mm.row_slot = row_slot; mm.row_local = row_local; mm.steps = steps;
        mm.q_base = im->d_q_; mm.prov_win_base = im->d_kv_;
        mm.topk_base = im->d_topk_idxs_;
        mm.out_base = im->d_attn_out_;
        mm.fp8_base = decode_fuse ? ws.act_fp8_buf() : nullptr;
        mm.scale_base = decode_fuse ? ws.act_scale_buf() : nullptr;
        mm.pm_base = im->d_attn_partial_m_;
        mm.pl_base = im->d_attn_partial_l_;
        mm.pacc_base = im->d_attn_partial_acc_;
        for (int b = 0; b < 8; ++b) {
            mm.ring_bank[b] = ptrs.ring[b];
            mm.comp_bank[b] = ptrs.comp[b];
            mm.prov_comp_bank[b] = ptrs.prov_comp[b];
        }
        mm.total_rows = total_rows;
        mm.M_total = total_rows;
        mm.nslots = 1;
        e = (use_union && w54::has_merge(split))
            ? w54::sparse_ms_union(mm, attn.attn_sink, heads, ratio, freq, split, im->union_scratch_, s)
            : (w54_attn_fast()
                ? w54::sparse_ms(mm, attn.attn_sink, heads, ratio, freq, decode_fuse, split, s)
                : w51::sparse_ms(mm, attn.attn_sink, heads, ratio, freq, decode_fuse, split, s));
        if (e != cudaSuccess) return e;
        if (w45p) { w45core::g.mma_layers++; w45core::mark(4, s); }
        return cudaSuccess;
    }
    static const int env_sp = []() {
        const char* e = std::getenv("DSV41_DEC_SPLIT_KV");
        const int v = e ? std::atoi(e) : 0;
        return (v == 8 || v == 16 || v == 32) ? v : 0;
    }();
    const int sp = env_sp ? env_sp : 16;
    MsSparseTable st{};
    st.row_slot = row_slot; st.row_local = row_local; st.steps = steps;
    st.q_base = im->d_q_; st.prov_win_base = im->d_kv_;
    st.topk_base = im->d_topk_idxs_;
    st.out_base = im->d_attn_out_;
    st.fp8_base = decode_fuse ? ws.act_fp8_buf() : nullptr;
    st.scale_base = decode_fuse ? ws.act_scale_buf() : nullptr;
    st.pm_base = im->d_attn_partial_m_;
    st.pl_base = im->d_attn_partial_l_;
    st.pacc_base = im->d_attn_partial_acc_;
    for (int b = 0; b < 8; ++b) {
        st.ring_bank[b] = ptrs.ring[b];
        st.comp_bank[b] = ptrs.comp[b];
        st.prov_comp_bank[b] = ptrs.prov_comp[b];
    }
    st.total_rows = total_rows;
    st.M_total = total_rows;
    st.nslots = 1;
    const int heads_g = heads;
    if (decode_fuse) {
        auto launch = [&](auto sp_tag) {
            constexpr int SP = decltype(sp_tag)::value;
            k_sparse_attn_split<SP, true, true><<<dim3(total_rows, heads_g, SP), 32, 0, s>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                0, heads_g, 0, ratio, nullptr, nullptr, nullptr, nullptr, freq, st);
            k_sparse_attn_merge_fp8<SP, true><<<total_rows * heads_g, 128, 0, s>>>(
                nullptr, nullptr, nullptr, attn.attn_sink, nullptr, nullptr,
                freq, total_rows, heads_g, 0, nullptr, false, st);
        };
        if (sp == 32) launch(std::integral_constant<int, 32>{});
        else if (sp == 16) launch(std::integral_constant<int, 16>{});
        else launch(std::integral_constant<int, 8>{});
    } else {
        auto launch = [&](auto sp_tag) {
            constexpr int SP = decltype(sp_tag)::value;
            k_sparse_attn_split<SP, false, true><<<dim3(total_rows, heads_g, SP), 32, 0, s>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                0, heads_g, 0, ratio, nullptr, nullptr, nullptr, nullptr, freq, st);
            k_sparse_attn_merge<SP, true><<<total_rows * heads_g, 128, 0, s>>>(
                nullptr, nullptr, nullptr, attn.attn_sink, nullptr, 0, heads_g, st);
        };
        if (sp == 32) launch(std::integral_constant<int, 32>{});
        else if (sp == 16) launch(std::integral_constant<int, 16>{});
        else launch(std::integral_constant<int, 8>{});
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (w45p) w45core::mark(4, s);
    return cudaSuccess;
}

template <class ImplT>
static cudaError_t run_attention_decode_out_batch(ImplT* im, int layer_id,
        const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
        const DeviceStepState* packed_step, int T, __nv_bfloat16* out_partial,
        cudaStream_t s, const DecodeDirectTx* wo_b_dtx = nullptr,
        const DecodeBandTx* wo_b_btx = nullptr) {
    const bool use_btx = (wo_b_btx != nullptr && wo_b_btx->active() &&
                          !checkpoint_prefill && T <= 64);
    const bool use_dtx = (!use_btx && wo_b_dtx != nullptr && wo_b_dtx->active() &&
                          !checkpoint_prefill && T <= 32);
    if (!im || (!out_partial && !use_dtx && !use_btx) || T <= 0 || T > im->max_rows)
        return cudaErrorInvalidValue;
    const int ratio = attn.compress_ratio;
    const int heads = tp_heads_count(im->tp_rank, im->tp_size);
    const int groups = tp_o_groups_count(im->tp_rank, im->tp_size);
    const float* freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    const int32_t* dpos = packed_step ? reinterpret_cast<const int32_t*>(
        reinterpret_cast<const uint8_t*>(packed_step) + offsetof(DeviceStepState, positions)) : nullptr;
    const bool wr45 = w45core::g.enabled;
    if (wr45) w45core::mark(20, s);
    const bool decode_fuse = (packed_step != nullptr) && !im->canonical_attn && !checkpoint_prefill &&
        ratio > 0 && T <= MAX_VERIFY_ROWS && im->d_attn_partial_m_ && im->d_attn_partial_l_ &&
        im->d_attn_partial_acc_;
    cudaError_t e;
    if (!decode_fuse) {
        const long long total_blk = (long long)T * heads * (HEAD_DIM / 32);
        k_inv_rope_to_fp8_act<<<(int)((total_blk + 7) / 8), 256, 0, s>>>(
            im->d_attn_out_, ws.act_fp8_buf(), ws.act_scale_buf(), freq, T, heads, 0,
            dpos, checkpoint_prefill != nullptr);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    if (wr45) w45core::mark(21, s);
    if (T <= 64 && !checkpoint_prefill && attn.dec_fp4 && attn.dec_fp4->active) {
        const int Ktot = attn.wo_a.cols * groups;
        const int og_stride = attn.wo_a.rows;
        for (int r0 = 0; r0 < T; r0 += 16) {
            const int rc = T - r0 < 16 ? T - r0 : 16;
            e = v2_dec_fp4::dec_fp4_gemm_prequant_bf16_out(attn.dec_fp4->wo_a,
                ws.act_fp8_buf() + (size_t)r0 * Ktot,
                ws.act_scale_buf() + (size_t)r0 * (Ktot / 32),
                im->d_og_ + (size_t)r0 * og_stride, rc, groups, s);
            if (e != cudaSuccess) return e;
        }
        if (wr45) w45core::mark(22, s);
        for (int r0 = 0; r0 < T; r0 += 16) {
            const int rc = T - r0 < 16 ? T - r0 : 16;
            e = v2_dec_fp4::dec_fp4_gemm_bf16_out(attn.dec_fp4->wo_b,
                im->d_og_ + (size_t)r0 * og_stride,
                out_partial + (size_t)r0 * HIDDEN_DIM,
                rc, 1, reinterpret_cast<__half*>(ws.act_fp8_buf()), s);
            if (e != cudaSuccess) return e;
        }
    } else {
        static const int w73_woa_fuse_q_min = []() {
            const char* v = std::getenv("DSV41_W73_WOA_FUSE_Q");
            if (!v || !*v) return 0;
            const int m = std::atoi(v);
            return (m <= 0) ? 0 : m;
        }();
        bool woa_q_done = false;
        if (w73_woa_fuse_q_min > 0 && !checkpoint_prefill && T >= w73_woa_fuse_q_min && T <= 64) {
            uint8_t* og_fp8 = reinterpret_cast<uint8_t*>(im->d_og_);
            uint8_t* og_sc  = og_fp8 + size_t(T) * size_t(attn.wo_a.rows);
            if (ws.grouped_woa_prequant_fp8(attn.wo_a, og_fp8, og_sc, T, groups, s) == cudaSuccess) {
                if (wr45) w45core::mark(22, s);
                if (use_btx) {
                    DecodeBandTx btx_eff = *wo_b_btx;
                    if (!btx_eff.out_buf) btx_eff.out_buf = out_partial;
                    e = ws.gemm_prequant_bf16_out_band_tx(og_fp8, og_sc, attn.wo_b, T, btx_eff, s);
                } else if (use_dtx) {
                    e = ws.gemm_prequant_bf16_out_direct_tx(og_fp8, og_sc, attn.wo_b, T, *wo_b_dtx, s);
                } else {
                    e = ws.gemm_prequant_bf16_out(og_fp8, og_sc, attn.wo_b, out_partial, T, s);
                }
                if (e != cudaSuccess) return e;
                woa_q_done = true;
            }
        }
        if (!woa_q_done) {
            e = ws.grouped_woa_prequant_bf16(attn.wo_a, im->d_og_, T, groups, s);
            if (e != cudaSuccess) return e;
            if (wr45) w45core::mark(22, s);
            if (use_btx) {
                DecodeBandTx btx_eff = *wo_b_btx;
                if (!btx_eff.out_buf) btx_eff.out_buf = out_partial;
                e = ws.gemm_bf16_out_band_tx(im->d_og_, attn.wo_b, T, btx_eff, s);
            } else if (use_dtx) {
                e = ws.gemm_bf16_out_direct_tx(im->d_og_, attn.wo_b, T, *wo_b_dtx, s);
            } else {
                e = ws.gemm_bf16_out(im->d_og_, attn.wo_b, out_partial, T, s);
            }
            if (e != cudaSuccess) return e;
        }
    }
    if (wr45) w45core::mark(23, s);
    return cudaSuccess;
}

cudaError_t NsaMhcState::attention_prefill(int layer_id, const __nv_bfloat16 *x, const LayerAttnWeights &attn,
                                           Fp8GemmWorkspace &ws, int start_pos, int M,
                                           __nv_bfloat16 *out_partial, cudaStream_t s,
                                           Tp3RdmaComm *early_attn, int row_offset, bool keys_only,
                                           const uint8_t *qkv_fp8, const uint8_t *qkv_scale, bool sp_projected,
                                           const SpIndex *sp_index) {
    return run_attention(impl_, layer_id, x, attn, ws, start_pos, M, nullptr, out_partial, s, early_attn, row_offset, keys_only, qkv_fp8, qkv_scale, sp_projected, sp_index);
}
cudaError_t NsaMhcState::attention_decode_graph(int layer_id, const __nv_bfloat16 *x, const LayerAttnWeights &attn,
                                                Fp8GemmWorkspace &ws, const DeviceStepState *d_step, int M,
                                                __nv_bfloat16 *out_partial, cudaStream_t s,
                                                const uint8_t *qkv_fp8, const uint8_t *qkv_scale,
                                                const DecodeDirectTx *wo_b_dtx) {
    return run_attention(impl_, layer_id, x, attn, ws, 0, M, d_step, out_partial, s,
                         nullptr, 0, false, qkv_fp8, qkv_scale, false, nullptr, wo_b_dtx);
}
cudaError_t NsaMhcState::attention_decode_qkv_batch(int layer_id, const __nv_bfloat16 *x_packed,
        const LayerAttnWeights &attn, Fp8GemmWorkspace &ws, const DeviceStepState *packed_step,
        int total_rows, cudaStream_t s, const uint8_t *qkv_fp8, const uint8_t *qkv_scale) {
    return run_attention_decode_qkv_batch(impl_, layer_id, x_packed, attn, ws, packed_step,
                                          total_rows, s, qkv_fp8, qkv_scale);
}
cudaError_t NsaMhcState::attention_decode_core_slot(int layer_id, const LayerAttnWeights &attn,
        Fp8GemmWorkspace &ws, const DeviceStepState *d_step_slot, int row_offset, int slot_rows,
        cudaStream_t s, bool write_saved, int max_slot_pos) {
    return run_attention_decode_core_slot(impl_, layer_id, attn, ws, d_step_slot,
                                          row_offset, slot_rows, s, write_saved, max_slot_pos);
}
cudaError_t NsaMhcState::attention_decode_core_batch_slots(int layer_id,
        const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
        const DecodeCoreSlotArg* args, int nslots, cudaStream_t s) {
    return run_attention_decode_core_multi(impl_, layer_id, attn, ws, args, nslots, s);
}
cudaError_t NsaMhcState::attention_decode_core_batch_dyn(int layer_id,
        const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
        const DeviceStepState* steps, const int32_t* row_slot,
        const int32_t* row_local, int total_rows, bool any_long_ctx,
        cudaStream_t s) {
    return run_attention_decode_core_dyn(impl_, layer_id, attn, ws, steps,
                                         row_slot, row_local, total_rows,
                                         any_long_ctx, s);
}

cudaError_t NsaMhcState::attention_decode_save_rings_batch(int layer_id,
        const int32_t *row_slot, const int32_t *row_local, int total_rows, cudaStream_t s) {
    if (!impl_ || layer_id < 0 || layer_id >= NUM_LAYERS || total_rows <= 0 ||
        !row_slot || !row_local) return cudaErrorInvalidValue;
    SavedRingBankPtrs ptrs{};
    if (impl_->batch_banks()) {
        const int nb = std::min(8, int(impl_->banks.size()));
        for (int i = 0; i < nb; ++i) ptrs.p[i] = impl_->banks[size_t(i)].saved_rings;
    } else {
        ptrs.p[0] = impl_->d_saved_rings_;
    }
    k_save_saved_rings_batch<<<total_rows, 64, 0, s>>>(
        impl_->d_kv_, ptrs, row_slot, row_local, layer_id, total_rows);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::attention_decode_out_batch(int layer_id, const LayerAttnWeights &attn,
        Fp8GemmWorkspace &ws, const DeviceStepState *packed_step, int total_rows,
        __nv_bfloat16 *out_partial, cudaStream_t s, const DecodeDirectTx *wo_b_dtx,
        const DecodeBandTx *wo_b_btx) {
    return run_attention_decode_out_batch(impl_, layer_id, attn, ws, packed_step,
                                          total_rows, out_partial, s, wo_b_dtx, wo_b_btx);
}
cudaError_t NsaMhcState::commit_verified_tree(int start_pos, const int32_t *accepted_row_ids,
                                              int accepted_count, cudaStream_t s) {
    if (!impl_ || accepted_count <= 0 || !accepted_row_ids) return cudaSuccess;
    if (accepted_count > MAX_VERIFY_ROWS) return cudaErrorInvalidValue;
    cudaError_t e = cudaMemcpyAsync(impl_->d_commit_rows_, accepted_row_ids,
                                    (size_t)accepted_count * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    k_commit_tree_state<<<NUM_LAYERS + 4, 256, 0, s>>>(
        impl_->cur_window_rings(), impl_->cur_saved_rings(),
        impl_->cur_comp_kv(0), impl_->cur_comp_kv(1), impl_->cur_comp_kv(2), impl_->cur_comp_kv(3),
        impl_->cur_comp_kv_fp4(0), impl_->cur_comp_kv_fp4(1), impl_->cur_comp_kv_fp4(2), impl_->cur_comp_kv_fp4(3),
        impl_->cur_prov_comp_kv(0), impl_->cur_prov_comp_kv(1), impl_->cur_prov_comp_kv(2), impl_->cur_prov_comp_kv(3),
        impl_->cur_index_k(0), impl_->cur_index_k(1), impl_->cur_index_k(2), impl_->cur_index_k(3),
        impl_->cur_index_nib(0), impl_->cur_index_nib(1), impl_->cur_index_nib(2), impl_->cur_index_nib(3),
        impl_->cur_index_scale(0), impl_->cur_index_scale(1), impl_->cur_index_scale(2), impl_->cur_index_scale(3),
        impl_->cur_prov_index_k(0), impl_->cur_prov_index_k(1), impl_->cur_prov_index_k(2), impl_->cur_prov_index_k(3),
        impl_->cur_kv_tail(), impl_->cur_score_tail(),
        impl_->cur_prov_cval(0), impl_->cur_prov_cval(1), impl_->cur_prov_cval(2),
        impl_->cur_prov_cgate(0), impl_->cur_prov_cgate(1), impl_->cur_prov_cgate(2),
        impl_->d_commit_rows_, start_pos, accepted_count);
    return cudaGetLastError();
}

// Wave 44: rebuild the packed index_k SoA pool from the restored committed
// BF16 index_k banks (used after cross-slot / snapshot state restore).
cudaError_t NsaMhcState::repack_index_k_fp4(int length, cudaStream_t s) {
    if (!impl_ || length <= 0) return cudaSuccess;
    const int bank_cap = impl_->batch_banks()
        ? impl_->banks[size_t(impl_->active_slot)].cap : impl_->max_seq_len;
    const int len = std::min(length, bank_cap);
    for (int b = 0; b < 4; ++b) {
        const __nv_bfloat16* src = impl_->cur_index_k(b);
        uint8_t* nib = impl_->cur_index_nib(b);
        uint8_t* sc = impl_->cur_index_scale(b);
        if (!src || !nib || !sc) continue;
        int rows = (b == 3) ? len : ((len + 1) / 2);
        const int cap_rows = (b == 3) ? bank_cap : ((bank_cap + 1) / 2);
        if (rows > cap_rows) rows = cap_rows;
        if (rows <= 0) continue;
        cudaError_t e = w43kv::pack_index_k_fp4_soa(src, nib, sc, rows, s);
        if (e != cudaSuccess) return e;
    }
    return cudaGetLastError();
}

cudaError_t NsaMhcState::commit_verified_chain(int start_pos, int verified_M, int accepted_rows, cudaStream_t s) {
    (void)verified_M;
    if (!impl_ || accepted_rows <= 0) return cudaSuccess;
    int32_t linear_ids[MAX_VERIFY_ROWS];
    int n = accepted_rows <= MAX_VERIFY_ROWS ? accepted_rows : MAX_VERIFY_ROWS;
    for (int i = 0; i < n; ++i) linear_ids[i] = i;
    return commit_verified_tree(start_pos, linear_ids, n, s);
}
__nv_bfloat16 *NsaMhcState::mtp_window_ring(int i) {
    if (!impl_ || !impl_->cur_window_rings()) return nullptr;
    return impl_->cur_window_rings() + (size_t)(NUM_LAYERS + i) * WINDOW_SIZE * HEAD_DIM;
}
const float *NsaMhcState::mtp_freqs_cos_sin() const {
    return impl_ ? impl_->d_freqs_[0] : nullptr;
}
} // namespace aldrise_dsv41
