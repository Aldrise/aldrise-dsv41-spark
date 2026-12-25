#pragma once
// ============================================================================
// ALDRISE Engine DSV41 — Pure C++17 / CUDA 13 Standalone Inference Engine
// Target: deepseek-ai/DeepSeek-V4.1-Flash-1214 on 3x or 4x NVIDIA DGX Spark (GB10 sm_121a)
// Pure C++17 / CUDA 13 runtime. Zero Python.
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include <array>
#include <atomic>
#include <memory>
#include "v2_rank_map.cuh"
#include "v2_batch_scheduler.h"
#include "v2_direct_tx.cuh"

namespace dsv41_v2 { class Ring; }

namespace v2_dec_fp4 { struct DecFp4DenseLayer; }
namespace v2_pf_dense { struct PfDenseFp4Layer; }
namespace v2_fp8x { struct Fp8xMat; }
namespace v2_fp8h { struct Fp8hMat; }
namespace v2_router_bf16x { struct RouterMat; }

namespace aldrise_dsv41 {

// ----------------------------------------------------------------------------
// 1. Model Architecture Constants (DeepSeek-V4.1-Flash-1214)
// ----------------------------------------------------------------------------
static constexpr int TP_WORLD              = 3;
static constexpr int MAX_TP_WORLD          = 4;
static constexpr int VOCAB_SIZE            = 129280;
static constexpr int VOCAB_TP_SHARD        = 43104;   // TP=3: 43104 * 3 = 129312; 43104 % 128 == 0
static constexpr int VOCAB_TP4_SHARD       = 32384;   // TP=4: 32384 * 4 = 129536; 32384 % 128 == 0
static constexpr int VOCAB_TP_PADDED       = 129312;
static constexpr int HIDDEN_DIM            = 5120;
static constexpr int MOE_INTER_DIM         = 2304;
static constexpr int MOE_INTER_TP          = 768;     // TP=3: 2304 / 3 = 768; 768 % 64 == 0
static constexpr int MOE_INTER_TP4         = 576;     // TP=4: 2304 / 4 = 576; 576 % 64 == 0
static constexpr int NUM_LAYERS            = 40;
static constexpr int NUM_MTP_LAYERS        = 3;       // indices 40, 41, 42
static constexpr int TOTAL_LAYERS          = 43;
static constexpr int NUM_HEADS             = 64;
static constexpr int HEAD_DIM              = 512;
static constexpr int ROPE_DIM              = 64;
static constexpr int Q_LORA_RANK           = 1280;
static constexpr int O_GROUPS              = 8;
static constexpr int O_LORA_RANK           = 1024;
static constexpr int WINDOW_SIZE           = 128;
static constexpr int MAX_VERIFY_ROWS       = 128;
static_assert(MAX_VERIFY_ROWS <= 128, "Check SAM, ancestry and Engram capacities before widening");
// Host dispatch only. Set during graph construction and the committed-tap
// projection, never during prefill (which can also have the same row count).
inline thread_local bool wide_verify_dispatch = false;
// Only for a complete short eager forward. Captured verification and
// speculative drafting must not depend on the number of prompt rows.
struct CheckpointWorkspace {
    cublasHandle_t coefficients = nullptr;
    float* hidden = nullptr;
    unsigned char* scratch = nullptr;
};
inline thread_local CheckpointWorkspace* checkpoint_prefill = nullptr;
struct CheckpointScope {
    CheckpointWorkspace* old;
    explicit CheckpointScope(CheckpointWorkspace* w): old(checkpoint_prefill) { checkpoint_prefill=w; }
    ~CheckpointScope() { checkpoint_prefill=old; }
};
static constexpr int MAX_PREFILL_CHUNK     = 4096;

static constexpr int NUM_ROUTED_EXPERTS    = 384;
static constexpr int TOPK_EXPERTS          = 6;
static constexpr int DSPARK_ROUTED_EXPERTS = 128;
static constexpr int DSPARK_TOPK_EXPERTS   = 3;
static constexpr int DSPARK_MAX_BLOCK      = 16; // compile-time workspace upper bound
static constexpr int DSPARK_MAX_DRAFT      = DSPARK_MAX_BLOCK - 1; // 15 active slots max
static constexpr int DSPARK_BLOCK_SIZE     = 7;  // stock 1214 default active block size
inline int dspark_resolve_block_size(int requested = 0) {
    // Wave 58: zero-cache-rebuild hot override (does not affect .pack cache hash).
    const char* hot = std::getenv("DSV41_DSPARK_BLOCK_SIZE_HOT");
    if (hot && *hot) {
        const int h = std::atoi(hot);
        if (h != 0) return h;
    }
    int b = requested;
    if (b <= 0) {
        const char* v = std::getenv("DSV41_DSPARK_BLOCK_SIZE");
        if (v && *v) b = std::atoi(v);
    }
    if (b <= 0) {
        const char* ov = std::getenv("DSV41_MTP_OVERLAY");
        b = (ov && *ov) ? DSPARK_MAX_DRAFT : DSPARK_BLOCK_SIZE;
    }
    return b;
}
static constexpr int DSPARK_NOISE_TOKEN    = 128799;
static constexpr int DSPARK_MARKOV_RANK    = 256;
static constexpr float ROUTED_SCALE_FACTOR = 1.5f;
static constexpr float SWIGLU_LIMIT        = 10.0f;
static constexpr float RMS_NORM_EPS        = 1e-20f;

static constexpr int HC_MULT               = 4;
static constexpr int HC_FLAT_DIM           = 20480;   // 4 * 5120
static constexpr int HC_MIX_DIM            = 24;      // (2 + 4) * 4 = 24
static constexpr int HC_SINKHORN_ITERS     = 20;
static constexpr float HC_EPS              = 1e-6f;

static constexpr int INDEX_HEADS           = 32;
static constexpr int INDEX_HEAD_DIM        = 128;
static constexpr int INDEX_TOPK            = 512;
static constexpr int CANDIDATE_SOURCE_L    = 20;
static constexpr int CANDIDATE_TOPK_BLOCKS = 2048;
static constexpr int CANDIDATE_BLOCK_SIZE  = 8;

static constexpr int ENGRAM_NUM_LAYERS     = 2;       // layers 1 and 14
static constexpr int ENGRAM_MAX_NGRAM      = 4;
static constexpr int ENGRAM_HEADS          = 8;
static constexpr int ENGRAM_HEAD_DIM       = 256;
static constexpr int ENGRAM_HASH_COLS      = 24;      // (4 - 1) * 8 = 24
static constexpr int ENGRAM_FLAT_DIM       = 6144;    // 24 * 256
static constexpr int ENGRAM_WKV_OUT        = 25600;   // (4 + 1) * 5120
static constexpr int ENGRAM_PAD_TOKEN      = 2;
static constexpr int ENGRAM_COMPRESSED_V   = 99092;

static constexpr int BOS_TOKEN_ID          = 0;
static constexpr int EOS_TOKEN_ID          = 1;
static constexpr int PAD_TOKEN_ID          = 2;
static constexpr int THINK_OPEN_TOKEN_ID   = 128821; // <think>
static constexpr int THINK_CLOSE_TOKEN_ID  = 128822; // </think>
static constexpr int CODE_FENCE_TOKEN_ID   = 9854;   // ```

// ----------------------------------------------------------------------------
// Wave 61-B: Opt-in Thinking Token Budget & Loop Guard (Qwen4 V8.2 parity)
// All env flags default OFF (0) so T=0.0 benchmarks remain 100% bit-exact.
// ----------------------------------------------------------------------------
struct ThinkGuardConfig {
    int  max_think_toks  = 0;     // DSV41_MAX_THINK_TOKS (default 0 = disabled)
    bool loop_break      = false; // DSV41_THINK_LOOP_BREAK (default 0 = disabled)
    int  min_think_break = 640;   // DSV41_MIN_THINK_BREAK (default 640, min 128)
    bool budget_cap      = false; // DSV41_THINK_BUDGET_CAP (default 0 = disabled; 50% of max_tokens >= 4096)
};

inline const ThinkGuardConfig& dsv41_think_guard_env_cfg() {
    static const ThinkGuardConfig cfg = []() {
        ThinkGuardConfig c;
        if (const char* e = std::getenv("DSV41_MAX_THINK_TOKS"); e && *e) {
            c.max_think_toks = std::max(0, std::atoi(e));
        }
        if (const char* e = std::getenv("DSV41_THINK_LOOP_BREAK"); e && *e) {
            c.loop_break = (std::strcmp(e, "0") != 0 && std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("DSV41_MIN_THINK_BREAK"); e && *e) {
            c.min_think_break = std::max(128, std::atoi(e));
        }
        if (const char* e = std::getenv("DSV41_THINK_BUDGET_CAP"); e && *e) {
            c.budget_cap = (std::strcmp(e, "0") != 0 && std::atoi(e) != 0);
        }
        return c;
    }();
    return cfg;
}

// Verified triple-backtick BPE token IDs from DeepSeek-V4.1-Flash-1214 tokenizer.json:
// 9854="```", 20759="```\n\n", 28986="```\n", 35739=" ```", 84154=" ```\n\n", 106931=" ```\n".
inline bool is_dsv41_code_fence_token(int32_t tok) {
    return tok == 9854 || tok == 20759 || tok == 28986 ||
           tok == 35739 || tok == 84154 || tok == 106931;
}

struct ThinkGuardState {
    bool in_think   = false;
    int  toks_cur   = 0;
    int  toks_total = 0;
    int  breaks_cnt = 0;

    void reset(bool starts_in_think = false) {
        in_think   = starts_in_think;
        toks_cur   = 0;
        toks_total = 0;
        breaks_cnt = 0;
    }

    void observe(int32_t tok) {
        if (tok == THINK_OPEN_TOKEN_ID) {
            in_think = true;
            toks_cur = 0;
        } else if (tok == THINK_CLOSE_TOKEN_ID) {
            in_think = false;
            toks_cur = 0;
        } else if (in_think) {
            ++toks_cur;
            ++toks_total;
        }
    }
};

// Pure deterministic thinking budget & repetition detector (identical across all TP ranks).
// Early-returns nullptr in ~2ns with zero allocations when disabled.
inline const char* detect_dsv41_think_guard(
    const int32_t* gen_ids, int gn,
    bool in_think, int think_toks_cur, int think_toks_total, int think_breaks_cnt,
    int req_max_think_tokens = 0,
    const ThinkGuardConfig* cfg_override = nullptr) {
    if (!in_think) return nullptr;
    const ThinkGuardConfig& cfg = cfg_override ? *cfg_override : dsv41_think_guard_env_cfg();
    int eff_cap = cfg.max_think_toks;
    if (req_max_think_tokens > 0) {
        eff_cap = (eff_cap > 0) ? std::min(eff_cap, req_max_think_tokens) : req_max_think_tokens;
    }
    if (eff_cap <= 0 && !cfg.loop_break) return nullptr;
    if (eff_cap > 0 && (think_toks_cur >= eff_cap || think_toks_total >= eff_cap)) {
        return "max_think_cap";
    }
    if (!cfg.loop_break || think_breaks_cnt >= 2) return nullptr;
    if (!gen_ids || gn <= 0) return nullptr;

    const int t_span = std::min(think_toks_cur, gn);
    constexpr int block = 24;
    if (t_span < block + 3) return nullptr;

    bool fence_open = false;
    int fence_open_pos = 0;
    for (int i = gn - t_span; i < gn; ++i) {
        if (is_dsv41_code_fence_token(gen_ids[i])) {
            fence_open = !fence_open;
            if (fence_open) fence_open_pos = i;
        }
    }
    if (!fence_open) {
        const int W_long = std::min({think_toks_cur, gn, 2048});
        const int32_t* tail = gen_ids + (gn - block);
        int copies = 1; // the trailing 24-token block itself
        for (int i = gn - W_long; i < gn - block; ++i) {
            if (gen_ids[i] == tail[0] &&
                std::equal(tail, tail + block, gen_ids + i) &&
                ++copies >= 4) {
                return "exact_24g_think";
            }
        }
    }

    const int min_break = std::max(128, cfg.min_think_break);
    if (think_toks_cur < min_break || (fence_open && (gn - fence_open_pos) < 1536)) {
        return nullptr;
    }

    const int W = std::min({think_toks_cur, gn, 512});
    if (W < 384) return nullptr;
    auto h4_fn = [](int32_t a, int32_t b, int32_t c, int32_t d) -> uint64_t {
        uint64_t h = 0x9e3779b97f4a7c15ull;
        auto mix = [&](int32_t v) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(v)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= (h >> 30); h *= 0xbf58476d1ce4e5b9ull;
            h ^= (h >> 27); h *= 0x94d049bb133111ebull;
            h ^= (h >> 31);
        };
        mix(a); mix(b); mix(c); mix(d);
        return h;
    };
    const int32_t* w = gen_ids + (gn - W);
    uint64_t h4[512];
    int n_g = 0;
    for (int i = 0; i <= W - 4; ++i) {
        const int32_t a = w[i], b = w[i + 1], c = w[i + 2], d = w[i + 3];
        if (a == b && b == c && c == d) continue;
        h4[n_g++] = h4_fn(a, b, c, d);
    }
    if (n_g < 128) return nullptr;
    std::sort(h4, h4 + n_g);
    int max4 = 1, rep_pos = 0, uniq4 = 0;
    for (int i = 0; i < n_g; ) {
        int j = i + 1;
        while (j < n_g && h4[j] == h4[i]) ++j;
        ++uniq4;
        const int cnt = j - i;
        if (cnt > max4) max4 = cnt;
        if (cnt >= 3) rep_pos += cnt;
        i = j;
    }
    if (max4 >= 24 && uniq4 * 100 < n_g * 38) return "tight_4g";
    if (max4 >= 12 && rep_pos * 100 >= W * 62) return "cycle_4g";
    if (think_toks_cur >= 1024 && W >= 512 &&
        ((max4 >= 8 && rep_pos * 100 >= W * 55) || uniq4 * 100 < n_g * 45)) {
        return "osc_4g";
    }
    if (W >= 256) {
        uint64_t h2[256];
        const int32_t* w2 = gen_ids + (gn - 256);
        for (int i = 0; i <= 256 - 4; ++i) {
            h2[i] = h4_fn(w2[i], w2[i + 1], w2[i + 2], w2[i + 3]);
        }
        std::sort(h2, h2 + 253);
        const int uniq256 = static_cast<int>(std::unique(h2, h2 + 253) - h2);
        if (uniq256 < 64) return "low_uniq";
    }
    return nullptr;
}

inline const char* detect_dsv41_think_guard(
    const std::vector<int32_t>& gen_ids,
    bool in_think, int think_toks_cur, int think_toks_total, int think_breaks_cnt,
    int req_max_think_tokens = 0,
    const ThinkGuardConfig* cfg_override = nullptr) {
    return detect_dsv41_think_guard(
        gen_ids.data(), static_cast<int>(gen_ids.size()),
        in_think, think_toks_cur, think_toks_total, think_breaks_cnt,
        req_max_think_tokens, cfg_override);
}

// TP=3 / TP=4 Sharding Helpers:
//   TP=3: [3, 3, 2] o_groups -> [24, 24, 16] heads, vocab_shard=43104, moe_inter=768
//   TP=4: [2, 2, 2, 2] o_groups -> [16, 16, 16, 16] heads, vocab_shard=32384, moe_inter=576
__host__ __device__ inline constexpr int tp_vocab_shard(int tp_size) {
    return tp_size == 4 ? VOCAB_TP4_SHARD : VOCAB_TP_SHARD;
}
__host__ __device__ inline constexpr int tp_moe_inter(int tp_size) {
    return tp_size == 4 ? MOE_INTER_TP4 : MOE_INTER_TP;
}
__host__ __device__ inline constexpr int tp_o_groups_start(int rank, int tp_size) {
    return tp_size == 4 ? (rank * 2) : (rank == 0 ? 0 : (rank == 1 ? 3 : 6));
}
__host__ __device__ inline constexpr int tp_o_groups_count(int rank, int tp_size) {
    return tp_size == 4 ? 2 : (rank < 2 ? 3 : 2);
}
__host__ __device__ inline constexpr int tp_heads_start(int rank, int tp_size) {
    return tp_o_groups_start(rank, tp_size) * 8;
}
__host__ __device__ inline constexpr int tp_heads_count(int rank, int tp_size) {
    return tp_o_groups_count(rank, tp_size) * 8;
}
__host__ __device__ inline constexpr int tp_wo_b_in_cols(int rank, int tp_size) {
    return tp_o_groups_count(rank, tp_size) * O_LORA_RANK;
}

__host__ __device__ inline constexpr int tp3_o_groups_start(int rank) { return tp_o_groups_start(rank, 3); }
__host__ __device__ inline constexpr int tp3_o_groups_count(int rank) { return tp_o_groups_count(rank, 3); }
__host__ __device__ inline constexpr int tp3_heads_start(int rank)    { return tp_heads_start(rank, 3); }
__host__ __device__ inline constexpr int tp3_heads_count(int rank)    { return tp_heads_count(rank, 3); }
__host__ __device__ inline constexpr int tp3_wo_b_in_cols(int rank)   { return tp_wo_b_in_cols(rank, 3); }

// Layer topology helpers (exact match to config.json)
__host__ __device__ inline constexpr int layer_compress_ratio(int l) {
    return (l < 2 || l >= 40) ? 0 : (l < 20 ? 2 : 1);
}
__host__ __device__ inline constexpr bool layer_is_kv_source(int l) {
    return l == 2 || l == 8 || l == 14 || l == 20;
}
__host__ __device__ inline constexpr int layer_kv_bank(int l) {
    if (l < 2 || l >= 40) return -1;
    if (l < 8)  return 0; // source L2  (ratio 2)
    if (l < 14) return 1; // source L8  (ratio 2)
    if (l < 20) return 2; // source L14 (ratio 2)
    return 3;             // source L20 (ratio 1)
}
__host__ __device__ inline constexpr bool layer_is_index_source(int l) {
    return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
}
__host__ __device__ inline constexpr int layer_engram_slot(int l) {
    return l == 1 ? 0 : (l == 14 ? 1 : -1);
}

// 100% Bit-Exact Official HF Engram Hash Constants (extracted directly from engram.py)
static constexpr int64_t ENGRAM_MULTIPLIERS[2][4] = {
    {76632096046245LL,  4839876093313LL, 35959672319349LL, 73987337458391LL}, // Layer 1
    {67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL}  // Layer 14
};
static constexpr uint32_t ENGRAM_PRIMES[2][3][8] = {
    { // Layer 1
        {16000057u, 16000079u, 16000081u, 16000097u, 16000121u, 16000129u, 16000133u, 16000183u},
        {16000189u, 16000207u, 16000211u, 16000253u, 16000277u, 16000289u, 16000307u, 16000321u},
        {16000339u, 16000381u, 16000393u, 16000399u, 16000403u, 16000409u, 16000447u, 16000463u}
    },
    { // Layer 14
        {16000477u, 16000487u, 16000499u, 16000507u, 16000511u, 16000573u, 16000609u, 16000627u},
        {16000667u, 16000669u, 16000693u, 16000697u, 16000711u, 16000729u, 16000759u, 16000769u},
        {16000781u, 16000799u, 16000813u, 16000819u, 16000841u, 16000877u, 16000879u, 16000889u}
    }
};
static constexpr uint64_t ENGRAM_NUM_ROWS[2] = {384006168ULL, 384016682ULL};

// ----------------------------------------------------------------------------
// 2. Native sm_121a / sm_120a Hardware Block-Scaled Tensor-Core Inline Helpers
//    Verified on GB10 silicon with `-gencode arch=compute_121a,code=sm_121a`
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t cvt_e2m1x4_to_e4m3x4(uint32_t packed_4nibbles) {
    // Converts low 16 bits (4 E2M1 nibbles: b0=bits[3:0], b1=bits[7:4], b2=bits[11:8], b3=bits[15:12])
    // into 4 E4M3 bytes in 4 ALU ops with zero memory lookups!
    // E2M1 magnitudes 0..7 in E4M3: {0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c}
    uint32_t n0 = (packed_4nibbles >>  0) & 0xfu;
    uint32_t n1 = (packed_4nibbles >>  4) & 0xfu;
    uint32_t n2 = (packed_4nibbles >>  8) & 0xfu;
    uint32_t n3 = (packed_4nibbles >> 12) & 0xfu;
    uint32_t sel = (n0 & 7u) | ((n1 & 7u) << 4) | ((n2 & 7u) << 8) | ((n3 & 7u) << 12);
    uint32_t signs = ((n0 & 8u) << 4) | ((n1 & 8u) << 12) | ((n2 & 8u) << 20) | ((n3 & 8u) << 28);
    return __byte_perm(0x3c383000u, 0x4c484440u, sel) | signs;
}

__device__ __forceinline__ void sm12x_mma_m16n8k32_fp8_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint8_t scale_a_row0, uint8_t scale_a_row8,
    uint8_t scale_b_col
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // In mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...ue8m0:
    // Each lane provides sa with byte0 = row (gid), byte1 = row (gid+8) (broadcast 0x01010101 or per-byte),
    // and sb with byte0 = col (gid). Packing (s0 | (s1 << 8) | (s0 << 16) | (s1 << 24)) satisfies both byte selectors {0,0}/{0,1}.
    uint32_t sa = uint32_t(scale_a_row0) | (uint32_t(scale_a_row8) << 8) |
                  (uint32_t(scale_a_row0) << 16) | (uint32_t(scale_a_row8) << 24);
    uint32_t sb = uint32_t(scale_b_col) * 0x01010101u;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,%16}, %17, {%18,%19};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0;(void)d1;(void)d2;(void)d3;(void)a0;(void)a1;(void)a2;(void)a3;(void)b0;(void)b1;
    (void)scale_a_row0;(void)scale_a_row8;(void)scale_b_col;
#endif
}

__device__ __forceinline__ uint8_t float_to_ue8m0_ceil(float amax, float inv_max_val) {
    float s = fmaxf(amax, 1e-30f) * inv_max_val;
    uint32_t bits = __float_as_uint(s);
    int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (exp_u < 0) exp_u = 0;
    if (exp_u > 254) exp_u = 254;
    return static_cast<uint8_t>(exp_u);
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u)   return __uint_as_float(0x00400000u); // 2^-127 subnormal
    return __uint_as_float(uint32_t(e) << 23);
}

// ----------------------------------------------------------------------------
// 3. Tensor Descriptors & Model Weight Structures (TP=3 Resident Layout)
// ----------------------------------------------------------------------------
struct Fp8Block32Mat {
    const uint8_t* weight = nullptr;      // [rows, cols] E4M3 row-major (row pitch ld if nonzero)
    const uint8_t* scale  = nullptr;      // [ceil(rows/32), ceil(cols/32)] UE8M0 row-major (row pitch ld_scale if nonzero)
    const uint8_t* lt_scale = nullptr;    // Pre-packed CUDA 13 cuBLASLt VEC32_UE8M0 scale tensor (optional, built at load!)
    int rows = 0;
    int cols = 0;
    // V2 TP4 full-tensor views: nonzero row pitch (elements for weight, bytes for scale).
    // Zero preserves the original dense row-major contract.
    int ld = 0;
    int ld_scale = 0;
    const v2_fp8x::Fp8xMat* fp8x = nullptr; // Wave 65-E: lossless FP8X-Bit6-Inline29 decode view
    const v2_fp8h::Fp8hMat* fp8h = nullptr; // Wave 66: lossless FP8H-P2144 zero-SMEM entropy decode view
};

// W10-A drafter-only MXFP4 (E2M1 + UE8M0 block-32) view. Present only on
// MTP layers 40..42 when DSV41_DRAFT_FP4=1; target layers stay FP8/BF16.
#ifndef ALDRISE_MXFP4_BLOCK32_MAT_DEFINED
#define ALDRISE_MXFP4_BLOCK32_MAT_DEFINED
struct Mxfp4Block32Mat {
    const uint8_t* weight = nullptr; // [rows, cols/2] E2M1 packed nibbles
    const uint8_t* scale  = nullptr; // [rows, cols/32] UE8M0 per-row block-32
    int rows = 0;
    int cols = 0;
    bool valid() const { return weight && scale && rows > 0 && cols > 0 && (cols % 32) == 0; }
};
#endif

struct Mxfp4LayerExperts {
    // I = 768 (TP3), 576 (TP4), or 2304 for locally owned TP4 EP experts.
    // num_experts counts local matrices. LayerMoeWeights keeps the global count.
    // The unconverted E2M1 layouts are [E, I, 5120/2] for W1/W3 and
    // [E, 5120, I/2] for W2. Each UE8M0 scale covers 32 inputs.
    const uint8_t* w1_weight = nullptr;
    const uint8_t* w1_scale  = nullptr;
    const uint8_t* w3_weight = nullptr;
    const uint8_t* w3_scale  = nullptr;
    const uint8_t* w2_weight = nullptr;
    const uint8_t* w2_scale  = nullptr;
    int num_experts = 0;
    int inter_dim   = MOE_INTER_TP; // 768
    int hidden_dim  = HIDDEN_DIM;   // 5120
    bool k_major = false; // packed scales, 256-input K blocks (192 for TP4 W2)
    bool scale3 = false;
    int first_expert = 0; // global ID of matrix zero in the local tensor
};

struct LayerAttnWeights {
    const float*         attn_sink = nullptr; // [heads_local] FP32 (24, 24, or 16)
    Fp8Block32Mat        wqkv_a;              // [1792, 5120] fused [wq_a (1280); wkv (512)]
    Fp8Block32Mat        wq_a;                // [1280, 5120] sub-view of wqkv_a
    const __nv_bfloat16* q_norm    = nullptr; // [1280] replicated
    Fp8Block32Mat        wq_b;                // [heads_local * 512, 1280] TP=3 sliced
    Fp8Block32Mat        wkv;                 // [512, 5120] sub-view of wqkv_a
    const __nv_bfloat16* kv_norm   = nullptr; // [512] replicated
    Fp8Block32Mat        wo_a;                // [groups_local * 1024, 4096] TP=3 sliced (grouped: groups_local x [1024, 4096])
    Fp8Block32Mat        wo_b;                // [5120, groups_local * 1024] TP=3 col-sliced
    // W10-A DSpark-only MXFP4 drafter views (empty unless DSV41_DRAFT_FP4=1
    // and layer_idx >= NUM_LAYERS; target layers never populate these).
    Mxfp4Block32Mat      wqkv_a_mx;
    Mxfp4Block32Mat      wq_b_mx;
    Mxfp4Block32Mat      wo_a_mx;
    Mxfp4Block32Mat      wo_b_mx;
    // ALDRISE DSV41 V2 (TP=4): full 64-head replication. The TP4 16-head
    // decode views above point directly into this rank's 1/4 slice below.
    Fp8Block32Mat        wq_b_full;           // [64*512, 1280] full 64 heads
    Fp8Block32Mat        wo_a_full;           // [8*1024, 4096] all 8 groups
    Fp8Block32Mat        wo_b_full;           // [5120, 8192] all 8 groups
    const float*         attn_sink_full = nullptr; // [64] FP32 (full); attn_sink is rank's slice

    // Compressor (only on kv_source layers: L2, L8, L14 with ratio=2; L20 with ratio=1)
    bool has_compressor = false;
    int  compress_ratio = 0;
    const __nv_bfloat16* comp_norm  = nullptr; // [512]
    const __nv_bfloat16* comp_wkv   = nullptr; // [512, 5120] BF16
    const __nv_bfloat16* comp_wgate = nullptr; // [512, 5120] BF16 (null when ratio == 1)

    // Indexer (only on index_source layers: L2, 8, 14, 20, 24, 28, 32, 36; replicated so topk_idxs needs 0 RDMA!)
    bool has_indexer = false;
    bool owns_index_k = false;                 // true on L2, 8, 14, 20
    Fp8Block32Mat        idx_wq_b;             // [4096, 1280] replicated (32 heads x 128)
    const __nv_bfloat16* idx_weights_proj = nullptr; // [32, 5120] BF16 replicated
    const __nv_bfloat16* idx_wk           = nullptr; // [128, 512] BF16 (only when owns_index_k)
    const __nv_bfloat16* idx_k_norm       = nullptr; // [128] BF16 (only when owns_index_k)
    const v2_dec_fp4::DecFp4DenseLayer* dec_fp4 = nullptr;
    const v2_pf_dense::PfDenseFp4Layer* pf_dense_fp4 = nullptr;
};

struct LayerMoeWeights {
    const __nv_bfloat16* gate_weight  = nullptr; // [E, 5120] BF16 replicated (384 or 128)
    const v2_router_bf16x::RouterMat* router_bf16x = nullptr; // Wave 66 lossless BF16X-A5 router
    const float*         gate_bias    = nullptr; // [E] FP32
    const float*         gate_bias_vl = nullptr; // [E] FP32 (optional)
    int num_experts   = 384;
    int topk          = 6;
    Mxfp4LayerExperts routed;                    // all experts sliced along the intermediate dimension
    Fp8Block32Mat     shared_w13;                // [1536, 5120] fused [shared_w1; shared_w3]
    Fp8Block32Mat     shared_w1;                 // [768, 5120] sub-view
    Fp8Block32Mat     shared_w3;                 // [768, 5120] sub-view
    Fp8Block32Mat     shared_w2;                 // [5120, 768] TP=3 col-sliced
    Mxfp4Block32Mat   shared_w13_mx;             // W10-A drafter-only MXFP4 views
    Mxfp4Block32Mat   shared_w2_mx;
    // P2 TP4 V2 prefill: replicated full shared expert [2*2304, 5120] and
    // [5120, 2304] so each rank can run the full shared expert on its owned
    // local rows overlapped behind the FP8 AllGather.  Decode keeps using
    // the tiny sharded shared_w13 / shared_w2 views unchanged.
    Fp8Block32Mat     shared_w13_full;
    Fp8Block32Mat     shared_w2_full;
    // Wave 18: optional MXFP4 views of the full shared expert (L2..L38),
    // allocated only when DSV41_PF_SHARED_FP4=1. Used by v2_shared_full_bf16
    // to cut shared-expert DRAM bytes (~267->190 MB/L) and FP8->MXFP4 tensor time.
    Mxfp4Block32Mat   shared_w13_full_mx;
    Mxfp4Block32Mat   shared_w2_full_mx;
    const v2_dec_fp4::DecFp4DenseLayer* dec_fp4 = nullptr;
};

struct LayerMhcWeights {
    const float* hc_attn_fn    = nullptr; // [24, 20480] FP32
    const float* hc_attn_base  = nullptr; // [24] FP32
    const float* hc_attn_scale = nullptr; // [3] FP32
    const float* hc_ffn_fn     = nullptr; // [24, 20480] FP32
    const float* hc_ffn_base   = nullptr; // [24] FP32
    const float* hc_ffn_scale  = nullptr; // [3] FP32
};

struct LayerEngramWeights {
    bool active = false;
    int  slot   = -1; // 0 for L1, 1 for L14
    Fp8Block32Mat        wkv;                 // [25600, 6144] FP8 replicated (or TP-sharded)
    const __nv_bfloat16* q_weight = nullptr;  // [4, 5120] BF16
    const __nv_bfloat16* k_weight = nullptr;  // [4, 5120] BF16
};

struct LayerWeights {
    const __nv_bfloat16* attn_norm = nullptr; // [5120]
    const __nv_bfloat16* ffn_norm  = nullptr; // [5120]
    LayerMhcWeights      mhc;
    LayerAttnWeights     attn;
    LayerMoeWeights      moe;
    LayerEngramWeights   engram;
};

struct DSparkExtraWeights {
    // mtp.0 extras
    Fp8Block32Mat        main_proj;           // [5120, 15360] FP8 replicated
    const __nv_bfloat16* main_norm = nullptr; // [5120] BF16
    // mtp.2 extras
    const __nv_bfloat16* final_norm       = nullptr; // [5120] BF16 (mtp.2.norm.weight)
    const __nv_bfloat16* markov_embed     = nullptr; // [129280, 256] BF16 replicated
    const __nv_bfloat16* markov_head_tp   = nullptr; // [43104, 256] BF16 TP=3 vocab-sharded!
    Mxfp4Block32Mat      markov_head_mx;             // [vocab_shard, 256] drafter-only MXFP4
    const __nv_bfloat16* confidence_proj  = nullptr; // [1, 5376] BF16 replicated
};

struct ResidentModelWeights {
    int tp_rank = 0;
    int tp_size = 3;
    const __nv_bfloat16* embed      = nullptr; // [129280, 5120] BF16 replicated (0 RDMA!)
    const __nv_bfloat16* final_norm = nullptr; // [5120] BF16
    Fp8Block32Mat        lm_head_tp;           // Auxiliary FP8 head for DSpark proposals
    const __nv_bfloat16* lm_head_bf16_tp = nullptr; // Stock target shard, also used for exact refinement
    LayerWeights         layers[TOTAL_LAYERS]; // 0..39 backbone, 40..42 MTP
    DSparkExtraWeights   dspark;
    size_t               total_device_bytes = 0;
};

// ----------------------------------------------------------------------------
// 4. CUDA-Graph-Safe Device Step State (Zero Recaptures, Device-Pointer Driven)
// ----------------------------------------------------------------------------
struct alignas(128) DeviceStepState {
    int32_t  start_pos;                        // Committed prefix length before this step
    int32_t  rows;                             // Active rows in this graph (1..MAX_VERIFY_ROWS)
    int32_t  tokens[MAX_VERIFY_ROWS];          // Token IDs for each row
    int32_t  positions[MAX_VERIFY_ROWS];       // start_pos + depth[r]
    int32_t  parent[MAX_VERIFY_ROWS];          // Tree/chain parent (-1 for root 0, r-1 for linear chain)
    uint64_t seed;
    float temperature;
    uint64_t anc_mask[MAX_VERIFY_ROWS];        // Bitmask of visible provisional rows 0..63
    uint64_t anc_mask_hi[MAX_VERIFY_ROWS];     // Bitmask of visible provisional rows 64..127
};

struct alignas(16) Top1Pair {
    float   logit;
    int32_t token_id;
};

struct alignas(64) StepControlCmd {
    uint32_t op;          // 0=STOP, 1=BEGIN, 2=PREFILL_CHUNK, 3=DECODE, 4=DECODE_CONTINUE
    int32_t  start_pos;   // BEGIN broadcasts the exact number of tokens to restore
    int32_t  rows;        // prompt length for BEGIN, chunk length for PREFILL_CHUNK
    int32_t  flags;
    int32_t  tokens[12];  // control parameters only. Ranks build verification rows locally.
};

// ----------------------------------------------------------------------------
// 5. Module 1: 4-HCA Dual-Rail 200G RoCE v2 Collectives (`src/rdma_tp3_dsv41.cu`)
// ----------------------------------------------------------------------------
class Tp3RdmaComm {
public:
    Tp3RdmaComm();
    ~Tp3RdmaComm();
    // Init real 3-node or 4-node 4-HCA verbs mesh (or single-GPU loopback sim when sim_loopback=true)
    bool init(int rank, const char* head_ip, int tcp_port, bool sim_loopback = false, int tp_size = 3,
              uint32_t* common_flags = nullptr, int prefill_rows = MAX_PREFILL_CHUNK);
    void shutdown();

    // Call on the engine thread after an existing stream sync and before
    // consuming results. A transport fault permanently retires this session.
    bool check_health();
    bool wait_model_ready();
    bool sp4() const;
    bool sp4_quarters() const;
    // EP shared is full, replicated BF16 in the original input layout.
    // It must not alias dst. Add once after the FP32 rank sum, before rounding.
    cudaError_t allreduce_rank_f32(const float* src, __nv_bfloat16* dst, int count, cudaStream_t s,
                                  const __nv_bfloat16* shared = nullptr);
    // ld_cols is the pitch of both matrices, in BF16 elements (0 means cols).
    cudaError_t reduce_scatter_bf16(const __nv_bfloat16* full, __nv_bfloat16* local,
                                    int rows, int cols, cudaStream_t s, int ld_cols = 0);
    cudaError_t reduce_scatter_f32(const float* full, __nv_bfloat16* local, int rows, int cols, cudaStream_t s,
                                   const __nv_bfloat16* shared = nullptr);
    cudaError_t allgather_rows(const void* local, void* full, int rows, int row_bytes, cudaStream_t s);
    cudaError_t allgather_fp8(const void* local_q, const void* local_s, const void* local_side,
                             void* full_q, void* full_s, void* full_side, int rows, int side_bytes, cudaStream_t s);

    // GPU-owned monotonic sequence. Use one ordered stream per rank.
    cudaError_t allreduce_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int count_elems, cudaStream_t s);
    cudaError_t allreduce_f32_to_bf16(const float* src, __nv_bfloat16* dst, int count_elems, cudaStream_t s);
    // Eager prefill on the TP3 hub or negotiated TP4 ring. Submit four consecutive
    // W2 quarters, then finish before issuing another collective.
    bool can_pipeline_w2(int rows) const;
    __nv_bfloat16* w2_tx(int rows) const;
    cudaError_t publish_w2(int rows, int slice, cudaStream_t s);
    // Direct gather leaves only the shared expert in the FP32 workspace.
    // Supply consecutive column slabs, then use the same finish_w2 as usual.
    void set_direct_w2(bool enable);
    // Called between synchronized chunks. Pass zero to restore decode mode.
    void set_prefill_rows(int rows);
    bool direct_w2() const { return direct_w2_; }
    // Use only when all six pair slots are dead after gather. A subsequent
    // slab must overwrite every slot it reads.
    void set_discard_w2(bool enable) { discard_w2_ = enable; }
    bool discard_w2() const { return discard_w2_; }
    cudaError_t gather_w2(const float* pairs, const float* shared, int rows, int topk,
                          int columns, int column_base, cudaStream_t s);
    cudaError_t submit_w2(const float* src, int rows, int slice, cudaStream_t s);
    cudaError_t finish_w2(__nv_bfloat16* dst, int rows, cudaStream_t s);
    // Hub or negotiated TP4 ring. Write one verification tensor to registered
    // memory and finish its collective before reusing the TX base.
    __nv_bfloat16* verify_tx(int rows) const;
    cudaError_t finish_verify(__nv_bfloat16* dst, int rows, cudaStream_t s);
    // Eager hub or negotiated TP4 ring prefill. Project each consecutive attention row range
    // directly into one registered TX slot. Finish before the next collective.
    bool can_pipeline_attn(int rows) const;
    static int attn_slices(int rows) { return rows >= 2048 ? 8 : 4; }
    static int attn_begin(int rows, int i) {
        const int n = attn_slices(rows);
        return i == n ? rows : ((rows * i / n) & ~31);
    }
    __nv_bfloat16* attn_tx(int rows) const;
    cudaError_t submit_attn(int rows, int slice, cudaStream_t s);
    cudaError_t finish_attn(__nv_bfloat16* dst, int rows, cudaStream_t s);
    cudaError_t allreduce_f32_inplace(float* buf, int count_elems, cudaStream_t s);
    cudaError_t allmax_top1(const Top1Pair* local_top1, Top1Pair* global_top1, int rows, cudaStream_t s);

    // Low-latency host control plane for rank0 -> rank1,2 lockstep step dispatch:
    bool broadcast_cmd(StepControlCmd* cmd);
    bool broadcast_prefill_tokens(int32_t* tokens, int count);
    // Wave 30: lockstep BatchStepCmd (ctrl type 5) + typed receive for workers.
    bool broadcast_batch_cmd(batch::BatchStepCmd* cmd);
    // kind: 1 = StepControlCmd, 2 = BatchStepCmd; returns false on close/error.
    bool recv_ctrl(StepControlCmd* cmd, batch::BatchStepCmd* bcmd, int* kind);
    // Metadata + tokens for the NEXT prefill chunk, sent to all ranks so every
    // node can chunk-ahead prefetch both Engram slots while chunk c executes.
    bool broadcast_prefetch_tokens(const int32_t* tokens, int start, int count,
                                   int32_t* recv, int recv_cap,
                                   int* out_start, int* out_count);

    int rank() const { return rank_; }
    bool is_sim() const { return sim_; }
    size_t saved_bytes() const;
private:
    struct Impl;
    Impl* impl_ = nullptr;
    int rank_ = 0;
    bool sim_ = false;
    bool direct_w2_ = false;
    bool discard_w2_ = false;
};

// W10-A drafter-only MXFP4 conversion bridge (implemented in src/dspark_drafter.cu).
// Weight loader (g++ TU) calls these only for MTP layers >= NUM_LAYERS when
// DSV41_DRAFT_FP4=1; target layers and lm_head_tp remain 100% untouched.
cudaError_t dsv41_launch_fp8_to_mxfp4(const uint8_t* fp8, const uint8_t* sc,
                                      uint8_t* packed, uint8_t* mxs,
                                      int N, int K, cudaStream_t s);
cudaError_t dsv41_launch_bf16_to_mxfp4(const __nv_bfloat16* src,
                                       uint8_t* packed, uint8_t* mxs,
                                       int N, int K, cudaStream_t s);

// ----------------------------------------------------------------------------
// 6. Module 2: Hardware Block-Scaled FP8 GEMM (`src/kernels_fp8_sm12x.cu`)
// ----------------------------------------------------------------------------
class Fp8GemmWorkspace {
public:
    Fp8GemmWorkspace();
    ~Fp8GemmWorkspace();
    cudaError_t init(int max_rows = MAX_PREFILL_CHUNK, int max_k = 15360, int max_n = 32768);
    void shutdown();

    // Startup-only. Tune the common TP4 shapes or reuse the compute
    // workspace's validated algorithms on the independent SP wire stream.
    cudaError_t prewarm_tp4(cudaStream_t s, const Fp8GemmWorkspace* source = nullptr);

    // Pre-pack static checkpoint [ceil(N/32), K/32] UE8M0 scale matrix into CUDA 13 cuBLASLt VEC32_UE8M0 layout
    static size_t lt_packed_scale_bytes(int rows, int cols);
    static cudaError_t pack_weight_scales_for_lt(const uint8_t* raw_scales, uint8_t* dst_lt_scales,
                                                 int rows, int cols, cudaStream_t s,
                                                 int raw_pitch = -1);

    // Fused BF16 -> [M, K] E4M3 + [M, K/32] UE8M0 power-of-2 activation quantization
    cudaError_t quantize_act(const __nv_bfloat16* x_bf16, uint8_t* x_fp8, uint8_t* x_ue8m0,
                             int M, int K, cudaStream_t s);

    // In-place BF16 -> E4M3(UE8M0 block-32) -> BF16 grid rounding (used on raw KV & attn output o before wo_a)
    static cudaError_t quantize_inplace_fp8_grid(__nv_bfloat16* x, int M, int K, cudaStream_t s);

    // C[M, N] = X_bf16[M, K] @ W_fp8[N, K]^T (verification and M <= 32 use native sm_121a MMA, larger prefill uses cuBLASLt)
    cudaError_t gemm_bf16_out(const __nv_bfloat16* x, const Fp8Block32Mat& w, __nv_bfloat16* y,
                              int M, cudaStream_t s);
    // Strided-output BF16 GEMM: writes C[M, N] with row pitch ld_y >= N (0-BIT identical for N-sliced GEMMs)
    cudaError_t gemm_bf16_out_strided(const __nv_bfloat16* x, const Fp8Block32Mat& w, __nv_bfloat16* y,
                                      int M, int ld_y, cudaStream_t s);
    bool can_fp8h_direct_tx(const Fp8Block32Mat& w, int M) const;
    cudaError_t gemm_bf16_out_direct_tx(const __nv_bfloat16* x, const Fp8Block32Mat& w,
                                        int M, const DecodeDirectTx& dtx, cudaStream_t s);
    uint32_t direct_tx_wo_b_ctas(const Fp8Block32Mat& w, int M) const;
    cudaError_t gemm_prequant_bf16_out_direct_tx(const uint8_t* x_fp8, const uint8_t* x_ue8m0,
                                                 const Fp8Block32Mat& w, int M,
                                                 const DecodeDirectTx& dtx, cudaStream_t s);
    uint32_t band_tx_wo_b_ctas_per_band(const Fp8Block32Mat& w, int M) const;
    cudaError_t gemm_prequant_bf16_out_band_tx(const uint8_t* x_fp8, const uint8_t* x_ue8m0,
                                               const Fp8Block32Mat& w, int M,
                                               const DecodeBandTx& btx, cudaStream_t s);
    cudaError_t gemm_bf16_out_band_tx(const __nv_bfloat16* x, const Fp8Block32Mat& w,
                                      int M, const DecodeBandTx& btx, cudaStream_t s);
    cudaError_t gemm_f32_out(const __nv_bfloat16* x, const Fp8Block32Mat& w, float* y,
                             int M, cudaStream_t s);
    // Reuse already-quantized internal activation buffer from the immediately preceding gemm_* call with identical (x, M, K)
    cudaError_t gemm_bf16_out_reuse(const Fp8Block32Mat& w, __nv_bfloat16* y,
                                    int M, cudaStream_t s);
    cudaError_t gemm_bf16_out_reuse_lt(const Fp8Block32Mat& w, __nv_bfloat16* y,
                                       int M, cudaStream_t s);
    cudaError_t gemm_bf16_out_reuse_if_needed(const Fp8Block32Mat& w, __nv_bfloat16* y,
                                              int M, const DeviceStepState* skip_step,
                                              int skip_max_start_pos, cudaStream_t s);
    cudaError_t gemm_f32_out_reuse(const Fp8Block32Mat& w, float* y,
                                   int M, cudaStream_t s);
    uint8_t* act_fp8_buf() const;
    uint8_t* act_scale_buf() const;
    uint8_t* act_lt_scale_buf() const;
    // Run FP8 GEMM using caller-provided pre-quantized (x_fp8, x_ue8m0)
    cudaError_t gemm_prequant_bf16_out(const uint8_t* x_fp8, const uint8_t* x_ue8m0,
                                     const Fp8Block32Mat& w, __nv_bfloat16* y, int M, cudaStream_t s);
    cudaError_t gemm_prequant_f32_out(const uint8_t* x_fp8, const uint8_t* x_ue8m0,
                                      const Fp8Block32Mat& w, float* y,
                                      int M, cudaStream_t s);
    // D2 prefill: activation rows are packed at pitch bytes with FP8 at +0 and
    // UE8M0 scales at +scale_off (e.g. 5328/5120). Skips dense row unpack.
    cudaError_t gemm_prequant_f32_out_rows(const uint8_t* x_rows, int pitch, int scale_off,
                                           const Fp8Block32Mat& w, float* y,
                                           int M, cudaStream_t s);
    // Grouped wo_a: X[M, G_local, 4096] @ W[G_local, 1024, 4096]^T -> Y[M, G_local * 1024] BF16
    cudaError_t grouped_woa_bf16(const __nv_bfloat16* x, const Fp8Block32Mat& wo_a, __nv_bfloat16* y,
                                 int M, int g_local, cudaStream_t s);
    cudaError_t grouped_woa_prequant_bf16(const Fp8Block32Mat& wo_a, __nv_bfloat16* y,
                                          int M, int g_local, cudaStream_t s);
    // Wave 73-r19 (Cut A): Fused decode grouped wo_a -> MXFP8 (fp8 + UE8M0) for wo_b
    // (0-ULP exact via L2-resident split-K reduction + BF16-rounded block-32 quant).
    cudaError_t grouped_woa_prequant_fp8(const Fp8Block32Mat& wo_a, uint8_t* out_fp8,
                                         uint8_t* out_scale, int M, int g_local, cudaStream_t s);
    // D2 prefill: consume SP-64 Lt-layout scales directly (zero scale pack kernels).
    // act_lt holds g_local consecutive Lt-layout scale matrices for [M, K] (K=4096).
    cudaError_t grouped_woa_prequant_lt_bf16(const Fp8Block32Mat& wo_a, const uint8_t* act_lt,
                                             __nv_bfloat16* y, int M, int g_local, cudaStream_t s);
    // Wave 72-r11: native Blackwell D_OUT_SCALE_MODE VEC32_UE8M0 FP8 output for wo_a -> wo_b,
    // skipping 67 MB BF16 d_og_ round-trip + launch_quant + launch_pack.
    cudaError_t grouped_woa_prequant_lt_fp8(const Fp8Block32Mat& wo_a, const uint8_t* act_lt,
                                            uint8_t* out_fp8, uint8_t* sd_scratch,
                                            int M, int g_local, cudaStream_t s);
    cudaError_t gemm_prequant_lt_bf16_out(const uint8_t* x_fp8, const uint8_t* x_lt_scale,
                                          const Fp8Block32Mat& w, __nv_bfloat16* y,
                                          int M, cudaStream_t s);
    // Sharded FP8 LM head -> local Top-1 (logit, global_token_id) per row (ZERO 43,104-float global write if desired!)
    cudaError_t head_top1(const __nv_bfloat16* x, const Fp8Block32Mat& head_tp,
                          float* logits_scratch, Top1Pair* out_local_top1,
                          int M, int vocab_offset, int valid_rows_in_shard, cudaStream_t s);

    cublasHandle_t cublas() const;
    size_t allocated_bytes() const { return bytes_; }
private:
    struct Impl;
    Impl* impl_ = nullptr;
    size_t bytes_ = 0;
};

// Stock BF16 LM head GEMM -> FP32 logits [M, head_rows] and local Top-1 (logit, global_token_id) per row.
// M <= 16 uses native sm_121a BF16 MMA kernel (double-buffered shared staging, 216 GB/s);
// M > 16 falls back to cuBLAS GEMV/GEMM (CUDA_R_16BF -> CUDA_R_32F).
cudaError_t head_gemm_bf16_f32(const __nv_bfloat16* x, const __nv_bfloat16* head_bf16,
                               int head_rows, float* logits, int M, cudaStream_t s);
cudaError_t head_top1_bf16(const __nv_bfloat16* x, const __nv_bfloat16* head_bf16,
                           int head_rows, float* logits, Top1Pair* out,
                           int M, int vocab_offset, int valid, cudaStream_t s);

// ----------------------------------------------------------------------------
// 7. Module 3: Hardware Block-Scaled TP3/TP4 MXFP4 MoE (`src/kernels_mxfp4_moe.cu`)
// ----------------------------------------------------------------------------
// Historical name. Dispatches on model.tp_size for TP3 and TP4.
cudaError_t pack_tp3_routed(ResidentModelWeights& model, cudaStream_t stream);
cudaError_t pack_tp3_routed_mtp(ResidentModelWeights& model, cudaStream_t stream);

class Mxfp4MoeWorkspace {
public:
    Mxfp4MoeWorkspace();
    ~Mxfp4MoeWorkspace();
    cudaError_t init(int max_rows = MAX_PREFILL_CHUNK, int tp_size = 3, bool v2_tight = false);
    void shutdown();

    cudaError_t route_sp(const __nv_bfloat16* x, const LayerMoeWeights& moe, void* local_routes, int rows, cudaStream_t s, int m_block = 0, bool force_mma_split = false, void* opt_plan = nullptr, int opt_plan_w = 4);
    // Only DSpark can request block-shared routing. Ordinary TP calls
    // always use the checkpoint's router width.
    cudaError_t forward_mtp(const __nv_bfloat16* x, const LayerMoeWeights& moe,
                            Fp8GemmWorkspace& fp8, float* out, int rows, cudaStream_t s,
                            bool shared_route, int slot_pool_rows = 0);
    // Wave 20-B / Wave 73-r36 / Wave 73-r43: run the replicated MTP shared expert on a side stream
    // behind router + routed MoE. Optional out_bf16 writes BF16 directly (skips f32->bf16).
    // Optional slot_pool_rows enables opt-in per-slot pooled MTP routing (DSV41_W73_MTP_SLOT_POOL).
    cudaError_t forward_mtp_overlap(const __nv_bfloat16* x, const LayerMoeWeights& moe,
                                    Fp8GemmWorkspace& fp8, float* out, int rows, cudaStream_t s,
                                    cudaStream_t shared_stream, cudaEvent_t ev_fork,
                                    cudaEvent_t ev_done, __nv_bfloat16* out_bf16 = nullptr,
                                    int slot_pool_rows = 0);
    // TP adds the local routed and shared contributions in FP32. With a
    // separate BF16 destination (verify TX or SP panel), out_partial_f32
    // holds shared scratch only. SP supplies quantized rows and routes.
    // SP routes must come from route_sp (six distinct, ascending experts).
    // Optional TP4 benchmark controls. Zero band selects the production width.
    // routed_start and w2_start timestamp the two routed projections.
    // For trimmed prefill, x_norm points router_skip rows into a valid
    // router_rows-row allocation. Only the final M rows enter the FFN.
    cudaError_t forward_tp3(const __nv_bfloat16* x_norm,
                            const LayerMoeWeights& moe,
                            Fp8GemmWorkspace& fp8_ws,
                            float* out_partial_f32,
                            int M,
                            cudaStream_t s,
                            Tp3RdmaComm* w2_comm = nullptr,
                            __nv_bfloat16* out_partial_bf16 = nullptr,
                            int router_rows = 0, int router_skip = 0,
                            const uint8_t* input_fp8 = nullptr, const uint8_t* input_ue8m0 = nullptr,
                            const void* routes = nullptr, __nv_bfloat16* shared_out = nullptr, bool shared_sp = false,
                            cudaEvent_t routed_start = nullptr, cudaEvent_t w2_start = nullptr, int w2_band = 0,
                            const cudaEvent_t* w2_quarter_done = nullptr, bool pool_mtp = false,
                            cudaStream_t shared_stream = nullptr, cudaEvent_t ev_shared_fork = nullptr,
                            cudaEvent_t ev_shared_done = nullptr, int slot_pool_rows = 0);
    // V2 TP4 token-owner prefill shared-expert helper (local I-slice FP32
    // [rows, 5120] from full gathered FP8 activations).
    cudaError_t v2_shared_fp32(const uint8_t* input_fp8, const uint8_t* input_ue8m0,
                               const LayerMoeWeights& moe, Fp8GemmWorkspace& fp8_ws,
                               float* shared_out, int rows, cudaStream_t s);
    // D2 prefill: consume packed activation rows [rows, pitch] (FP8 +5120 scales).
    cudaError_t v2_shared_fp32_rows(const uint8_t* input_rows, int pitch, int scale_off,
                                    const LayerMoeWeights& moe, Fp8GemmWorkspace& fp8_ws,
                                    float* shared_out, int rows, cudaStream_t s);
    // P2 TP4 V2 prefill: full replicated shared expert on this rank's owned
    // local rows -> BF16 [rows, 5120].  Uses shared_w13_full / shared_w2_full.
    cudaError_t v2_shared_full_bf16(const uint8_t* input_fp8, const uint8_t* input_ue8m0,
                                    const LayerMoeWeights& moe, Fp8GemmWorkspace& fp8_ws,
                                    __nv_bfloat16* shared_out, int rows, cudaStream_t s,
                                    size_t input_row_stride = 0);
    // Wave 73 (r23): Split 2-stage full shared expert (zero extra FLOPs/reads, 0-ULP).
    // Stage 1: shared_w13_full + SwiGLU (+ optional direct LT scale) -> fp8_ws act scratch.
    // Stage 2: shared_w2_full -> shared_out (runs during P_RS idle RoCE wait window).
    cudaError_t v2_shared_full_stage1(const uint8_t* input_fp8, const uint8_t* input_ue8m0,
                                      const LayerMoeWeights& moe, Fp8GemmWorkspace& fp8_ws,
                                      int rows, cudaStream_t s, bool* out_lt_ready,
                                      size_t input_row_stride = 0);
    cudaError_t v2_shared_full_stage2(const LayerMoeWeights& moe, Fp8GemmWorkspace& fp8_ws,
                                      __nv_bfloat16* shared_out, int rows, bool lt_ready,
                                      cudaStream_t s);
    size_t allocated_bytes() const { return bytes_; }
    size_t saved_bytes() const { return saved_; }
private:
    struct Impl;
    Impl* impl_ = nullptr;
    size_t bytes_ = 0;
    size_t saved_ = 0;
};

// ----------------------------------------------------------------------------
// 8. Module 4: Fused mHC + YaRN + Compressor + Indexer + Sparse NSA (`src/kernels_nsa_mhc.cu`)
// ----------------------------------------------------------------------------
struct DecodeCoreSlotArg {
    int bank = -1;
    int row_offset = 0;
    int rows = 0;
    int max_slot_pos = 0;
    const DeviceStepState* step = nullptr;
};

class NsaMhcState {
public:
    NsaMhcState();
    ~NsaMhcState();
    cudaError_t init(int tp_rank, int max_seq_len = 33792, int max_rows = MAX_PREFILL_CHUNK, int tp_size = 3,
                     bool v2_tight = false, const V2RankMap* rank_map = nullptr, int max_batch = 1,
                     int batch_slot_cap = 0);
    void shutdown();
    cudaError_t reset(cudaStream_t s);
    // Wave 30 continuous batching: active per-stream KV/NSA banks.
    cudaError_t reset_slot(int slot, cudaStream_t s);
    void select_slot(int slot);
    int  selected_slot() const;
    int  slot_count() const;
    int  slot_capacity(int slot) const;
    // Wave 65 Qwen4 V8.2 Port #1: hint max position for multi-CTA parallel Top-512 radix.
    void set_par_topk_hint(int max_pos);
    size_t slot_vram_bytes() const;

    // Initialize pre_mix to identity [1, 0, 0, 0] for M rows
    cudaError_t init_identity_pre_mix(float* pre_mix, int M, cudaStream_t s);

    // Fused mHC coefficients (20480 RMS + [24, 20480] proj + 20-iter Sinkhorn) -> next_pre[M,4], post[M,4], comb[M,4,4]
    cudaError_t mhc_compute_coeffs(const __nv_bfloat16* h_stream,
                                   const float* hc_fn, const float* hc_scale, const float* hc_base,
                                   float* out_next_pre, float* out_post, float* out_comb,
                                   int M, cudaStream_t s, bool allow_mtiled_wide = false);
    // Fused mHC coefficients + Sinkhorn + current-sublayer hc_pre collapse + RMSNorm (saves 1 kernel launch per sublayer = 86 launches/step!)
    cudaError_t mhc_coeffs_and_collapse(const __nv_bfloat16* h_stream,
                                        const float* hc_fn, const float* hc_scale, const float* hc_base,
                                        const float* cur_pre_mix, const __nv_bfloat16* rms_weight,
                                        float* out_next_pre, float* out_post, float* out_comb,
                                        __nv_bfloat16* out_x_norm, int M, cudaStream_t s);
    // Fused hc_pre collapse [M, 4, 5120] x pre_mix[M, 4] -> RMSNorm -> x_norm[M, 5120] BF16 (and optional unnormed collapse)
    cudaError_t mhc_collapse_rmsnorm(const __nv_bfloat16* h_stream, const float* pre_mix,
                                     const __nv_bfloat16* rms_weight, __nv_bfloat16* out_x_norm,
                                     int M, cudaStream_t s);
    cudaError_t mhc_collapse_only(const __nv_bfloat16* h_stream, const float* pre_mix,
                                  __nv_bfloat16* out_x, int M, cudaStream_t s);
    // Fused hc_post expand: out_h[M, 4, 5120] = post * branch + comb @ residual
    cudaError_t mhc_post_expand(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                const float* post, const float* comb, __nv_bfloat16* out_h,
                                int M, cudaStream_t s, const __nv_bfloat16* addend = nullptr);
    // Fused hc_post expand + next-sublayer hc_pre collapse + RMSNorm (+ optional DSpark tap extraction):
    // keeps out_h[0..3] in registers to compute out_next_x_norm without re-reading out_h from DRAM!
    cudaError_t mhc_post_and_next_collapse(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                           const float* post, const float* comb, __nv_bfloat16* out_h,
                                           const float* next_pre_mix, const __nv_bfloat16* next_rms_weight,
                                           __nv_bfloat16* out_next_x_norm,
                                           __nv_bfloat16* opt_tap_15360, int opt_tap_slot,
                                           int M, cudaStream_t s, const __nv_bfloat16* addend = nullptr,
                                           uint8_t* out_fp8 = nullptr, uint8_t* out_scale = nullptr,
                                           uint8_t* out_mx4 = nullptr, uint8_t* out_mxs = nullptr,
                                           int mx_pack_stride = 0,
                                           uint8_t* out_lt_scale = nullptr, bool skip_write_x = false);
    // P4 fused 1-pass mHC: post expand + next collapse + next-subLayer
    // coeffs projection + Sinkhorn in a single read of the residual stream.
    // All arithmetic matches the separate mhc_post_and_next_collapse +
    // mhc_compute_coeffs sequence bit-for-bit (0 ULP).
    cudaError_t mhc_post_and_next_coeffs(
        const __nv_bfloat16* branch, const __nv_bfloat16* residual,
        const float* post, const float* comb, __nv_bfloat16* out_h,
        const float* next_pre_mix, const __nv_bfloat16* next_rms_weight,
        __nv_bfloat16* out_next_x_norm,
        __nv_bfloat16* opt_tap_15360, int opt_tap_slot,
        const float* next_hc_fn, const float* next_hc_scale, const float* next_hc_base,
        float* out_next_pre, float* out_next_post, float* out_next_comb,
        int M, cudaStream_t s, const __nv_bfloat16* addend = nullptr,
        uint8_t* out_fp8 = nullptr, uint8_t* out_scale = nullptr,
        uint8_t* out_mx4 = nullptr, uint8_t* out_mxs = nullptr);
    // Mean over hc=4 of h_stream [M, 4, 5120] into DSpark tap slice (`tap_dst + slot * 5120`, stride 15360)
    cudaError_t extract_dspark_tap(const __nv_bfloat16* h_stream, __nv_bfloat16* tap_15360,
                                   int slot_0_to_2, int M, cudaStream_t s);

    // TP4 sequence-parallel attention wire row, expressed in BF16 units.
    // [QKV-A BF16, index weights FP32, compressor values and gates FP32].
    static int sp_attn_units(const LayerAttnWeights& a) {
        return Q_LORA_RANK + HEAD_DIM + (a.has_indexer ? 2*INDEX_HEADS : 0) +
               (a.has_compressor ? 2*HEAD_DIM*(1 + (a.comp_wgate != nullptr)) : 0);
    }
    // n global rows, k cyclically owned rows (may differ by one per rank).
    // Scratch holds n * HIDDEN_DIM BF16 entries, compact ceil(n/4) * 5280 bytes. local_x
    // can be reused as the packed send plane after projection.
    static cudaError_t pack_attn_sp(const LayerAttnWeights& a, Fp8GemmWorkspace& ws,
                                    __nv_bfloat16* local_x, uint8_t* compact,
                                    __nv_bfloat16* scratch, int n, int k,
                                    const void*& send, cudaStream_t s);

    // SP4 index collectives share the ordered wire stream. The chunk end
    // fixes the candidate pitch across both panels and any trimmed suffix.
    struct SpIndex {
        Tp3RdmaComm& comm;
        cudaStream_t wire;
        cudaEvent_t ready, done;
        int chunk_end;
    };

    // Full Attention sublayer (Prefill mode: host `start_pos`, `M` contiguous tokens):
    // With early_attn active, the local output goes to its TX buffer and
    // the caller must use finish_attn. Otherwise reduce out_partial_bf16.
    // start_pos is absolute. row_offset indexes shared rows within this chunk.
    cudaError_t attention_prefill(int layer_id, const __nv_bfloat16* x_norm,
                                  const LayerAttnWeights& attn, Fp8GemmWorkspace& fp8_ws,
                                  int start_pos, int M, __nv_bfloat16* out_partial_bf16, cudaStream_t s,
                                  Tp3RdmaComm* early_attn = nullptr, int row_offset = 0,
                                  bool keys_only = false, const uint8_t* qkv_fp8 = nullptr,
                                  const uint8_t* qkv_scale = nullptr,
                                  bool sp_projected = false, const SpIndex* sp_index = nullptr);

    // Full Attention sublayer (Decode / Speculative Tree Verify mode: 100% CUDA-Graph capturable via `d_step`!):
    // Zero in-place mutation of committed rings/compressed KV during verify!
    cudaError_t attention_decode_graph(int layer_id, const __nv_bfloat16* x_norm,
                                       const LayerAttnWeights& attn, Fp8GemmWorkspace& fp8_ws,
                                       const DeviceStepState* d_step, int M_graph,
                                       __nv_bfloat16* out_partial_bf16, cudaStream_t s,
                                       const uint8_t* qkv_fp8 = nullptr,
                                       const uint8_t* qkv_scale = nullptr,
                                       const DecodeDirectTx* wo_b_dtx = nullptr);

    // Wave 35 (BUG 5): hoisted batched dense attention for B>=2 continuous
    // batching. All per-row dense projections (wqkv_a, q/kv norm+RoPE+quant,
    // wq_b, indexer query/weights, compressor cval/cgate, Q rope) run ONCE
    // over `total_rows` packed rows; per-slot KV/ring/indexer/attention work
    // runs in attention_decode_core_slot (caller selects the bank slot before
    // each call); wo_a/wo_b run ONCE over all packed rows in
    // attention_decode_out_batch. The original attention_decode_graph is
    // unchanged and remains the B=1 bit-exact path.
    cudaError_t attention_decode_qkv_batch(int layer_id, const __nv_bfloat16* x_packed,
                                           const LayerAttnWeights& attn, Fp8GemmWorkspace& fp8_ws,
                                           const DeviceStepState* packed_step, int total_rows,
                                           cudaStream_t s,
                                           const uint8_t* qkv_fp8 = nullptr,
                                           const uint8_t* qkv_scale = nullptr);
    cudaError_t attention_decode_core_slot(int layer_id, const LayerAttnWeights& attn,
                                           Fp8GemmWorkspace& fp8_ws,
                                           const DeviceStepState* d_step_slot, int row_offset,
                                           int slot_rows, cudaStream_t s,
                                           bool write_saved = true, int max_slot_pos = -1);
    cudaError_t attention_decode_core_batch_slots(int layer_id, const LayerAttnWeights& attn,
                                           Fp8GemmWorkspace& fp8_ws,
                                           const DecodeCoreSlotArg* args, int nslots,
                                           cudaStream_t s);
    // Wave 46: dynamic-row decode core. Every packed row resolves its bank and
    // local row from device maps so one captured CUDA graph serves any
    // water-filled row allocation. `any_long_ctx` selects the indexer path
    // mixture (false => single all-visible top-k fill launch).
    cudaError_t attention_decode_core_batch_dyn(int layer_id,
                                           const LayerAttnWeights& attn,
                                           Fp8GemmWorkspace& fp8_ws,
                                           const DeviceStepState* steps,
                                           const int32_t* row_slot,
                                           const int32_t* row_local,
                                           int total_rows, bool any_long_ctx,
                                           cudaStream_t s);
    cudaError_t attention_decode_out_batch(int layer_id, const LayerAttnWeights& attn,
                                           Fp8GemmWorkspace& fp8_ws,
                                           const DeviceStepState* packed_step, int total_rows,
                                           __nv_bfloat16* out_partial_bf16, cudaStream_t s,
                                           const DecodeDirectTx* wo_b_dtx = nullptr,
                                           const DecodeBandTx* wo_b_btx = nullptr);
    // Wave 37B: single batched saved-ring scatter for every packed slot
    // (replaces B separate D2D cudaMemcpyAsync calls per layer).
    cudaError_t attention_decode_save_rings_batch(int layer_id,
                                                  const int32_t* row_slot,
                                                  const int32_t* row_local,
                                                  int total_rows, cudaStream_t s);

    // Commit `accepted_rows` (1..M) along an accepted linear chain or speculative tree path (`accepted_row_ids[0..accepted_count-1]`)
    cudaError_t commit_verified_chain(int start_pos, int verified_M, int accepted_rows, cudaStream_t s);
    cudaError_t commit_verified_tree(int start_pos, const int32_t* accepted_row_ids, int accepted_count, cudaStream_t s);
    // Wave 44: rebuild the packed SoA MXFP4 index_k pool after a cross-slot /
    // snapshot restore of the committed BF16 index_k banks.
    cudaError_t repack_index_k_fp4(int length, cudaStream_t s);

    // Non-owning view of the recurrent state, including all three MTP rings.
    struct PrefixBuffers { __nv_bfloat16* windows; float* kv_tail; float* score_tail; };
    PrefixBuffers prefix_buffers();
    // Wave 28: append-only prefix state needed by multi-slot LRU isolation.
    struct FullPrefixBuffers {
        __nv_bfloat16* windows = nullptr;
        float* kv_tail = nullptr;
        float* score_tail = nullptr;
        __nv_bfloat16* comp_kv[4] = {};
        uint8_t* comp_kv_fp4[4] = {};
        __nv_bfloat16* index_k[4] = {};
    };
    FullPrefixBuffers prefix_full_buffers();

    // Access 128-slot KV rings for MTP layers 40..42 (`[512]` BF16 per slot)
    __nv_bfloat16* mtp_window_ring(int mtp_idx_0_to_2);
    const float*   mtp_freqs_cos_sin() const; // precomputed [max_seq_len, 64] cos/sin

    // ALDRISE DSV41 V2 (TP4 token-owner SP-64) attention helpers.
    // Buffers owned by NsaMhcState: kv_full [max_rows_pad,512] BF16,
    // ag_local [max_rows_pad/4, 1024 bytes], ag_full [max_rows_pad, 1024 bytes].
    struct V2Buffers {
        __nv_bfloat16* kv_local = nullptr;
        __nv_bfloat16* kv_full = nullptr;
        void* ag_local = nullptr;
        void* ag_full = nullptr;
        __nv_bfloat16* kv_stage = nullptr;
        void* comp_stage = nullptr;
        int max_rows_pad = 0;
        int local_cap = 0;
    };
    V2Buffers v2_buffers() const;
    // Wave 24: optional per-layer KV / ratio-2 compressor save hook used by
    // prefill-backed wide CopySam verification for exact rollback. Pass
    // kv = nullptr to disable after the prefill call returns.
    void v2_verify_set_save(__nv_bfloat16* kv, float* cval, float* cgate, int cap);
    // Wave 24-B: true while a prefill-backed wide verify save buffer is armed
    // (KV allgather must stay BF16-1024 in that mode).
    bool v2_verify_save_active() const;
    // Non-owning view of persisted per-layer V2 attention state (debug/tests).
    struct V2StateBuffers {
        const __nv_bfloat16* comp_kv[4] = {};
        const __nv_bfloat16* index_k[4] = {};
        const __nv_bfloat16* win = nullptr;
    };
    V2StateBuffers v2_state_buffers() const;
    // Non-owning view of the V2 indexer working buffers for a layer.
    struct V2IndexView {
        const __nv_bfloat16* iq = nullptr;
        const float* iw = nullptr;
        const __nv_bfloat16* index_k = nullptr;
        float* scores = nullptr;
        size_t score_words = 0;
        uint8_t* cand_mask = nullptr; // owner-local rows; mask bytes per row vary per call
        size_t cand_bytes = 0;
        int32_t* topk = nullptr;
        int max_rows = 0;
        int max_seq_len = 0;
        int tp_rank = 0;
        int tp_size = 0;
    };
    V2IndexView v2_index_view(int layer_id) const;
    // Legacy Higham-screened page indexer (select_index_rows path).
    cudaError_t v2_index_legacy(int layer_id, const LayerAttnWeights& attn, int chunk_start,
                                int tp_rank, int M, int local_valid, bool keys_only,
                                bool index_bound, cudaStream_t s, int mask_row_off = 0,
                                int full_end = -1, int local_row_off = 0, int topk_row_off = -1);
    // Local cyclic-row projections: wqkv_a, norm split, KV RoPE+FP8 grid,
    // optional compressor FP32 locals, optional index Q/weights locals.
    cudaError_t v2_attn_prep(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                             int chunk_start, int tp_rank, int local_valid, int local_pad,
                             bool keys_only, const __nv_bfloat16* x_local, cudaStream_t s,
                             __nv_bfloat16* kv_out = nullptr, int local_row_off = 0,
                             const uint8_t* xq4 = nullptr, const uint8_t* xs4 = nullptr,
                             bool x_fp8_reuse = false);
    // Wave 17: split prep for KV-allgather overlap. prep_kv computes wqkv_a,
    // Q/KV norms, KV RoPE + FP8 grid and KV padding (ready to kick_allgather);
    // prep_rest computes compressor locals and indexer Q/weights (no KV_full
    // dependency); wq_b computes only the full Q projection into d_attn_out_.
    cudaError_t v2_attn_prep_kv(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                int chunk_start, int tp_rank, int local_valid, int local_pad,
                                bool keys_only, const __nv_bfloat16* x_local, cudaStream_t s,
                                __nv_bfloat16* kv_out = nullptr, int local_row_off = 0,
                                const uint8_t* xq4 = nullptr, const uint8_t* xs4 = nullptr,
                                bool x_fp8_reuse = false);
    // Wave 73 (r37): Flush deferred qr norm+quant_lt immediately after kick_allgather(kv)
    // and BEFORE mhc_compute_coeffs forks on mhc_stream (DSV41_W73_FUSE_PREP_KV=4|5).
    cudaError_t v2_attn_prep_qr_pending(const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                        int local_valid, bool keys_only,
                                        int idx_skip_local, bool need_qr_bf16,
                                        cudaStream_t s);
    cudaError_t v2_attn_prep_rest(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                  int chunk_start, int tp_rank, int local_valid, int local_pad,
                                  bool keys_only, const __nv_bfloat16* x_local, cudaStream_t s,
                                  int local_row_off = 0, int idx_skip_local = 0);
    cudaError_t v2_attn_wq_b(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                             int chunk_start, int tp_rank, int local_valid, cudaStream_t s,
                             int local_row_off = 0, bool qr_reuse = false);
    cudaError_t v2_comp_pack(int which, int half, int local_valid, int local_pad, cudaStream_t s);
    cudaError_t v2_comp_unpack(int which, int half, int M, int M_pad, cudaStream_t s);
    // D2 prefill: one 5328-byte packed AllGather row carrying all four
    // compressor halves (cval 512 floats + cgate 512 floats + padding).
    cudaError_t v2_comp_pack4(int ratio, int local_valid, int local_pad, void* dst, cudaStream_t s,
                              int src_row_off = 0);
    cudaError_t v2_comp_unpack4(int ratio, int M, int M_pad, cudaStream_t s,
                                int dst_row_off = 0, int src_row_off = 0);
    // Window ring/win, compressor persistence, index K storage and local indexer
    // top-k selection after the full KV/compressor gather.
    cudaError_t v2_attn_state(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                              int chunk_start, int tp_rank, int M, int M_pad,
                              int local_valid, int local_pad, bool keys_only, bool index_bound,
                              cudaStream_t s, int kv_row_off = 0, int cval_row_off = 0);
    // Full 64-head Q, SP-64 sparse attention, wo_a, wo_b -> local BF16 [local_valid,5120].
    cudaError_t v2_attn_apply(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                              int chunk_start, int tp_rank, int local_valid,
                              __nv_bfloat16* out_local, cudaStream_t s, int local_row_off = 0,
                              bool q_precomputed = false, int topk_row_off = -1);
    // Wave 73: Split-wo_b path for 2-half / 4-slice wo_b + mHC-A + route -> streaming FP8-AG overlap.
    // v2_attn_apply_to_woa runs wq_b (if needed) + sp64 + wo_a ONCE on all local_valid rows (preserving
    // WOA_FP8_OUT=1 in d_og_ + ws.act_lt_scale_buf()), and v2_attn_apply_wob_slice projects rows
    // [row_off, row_off + slice_rows) of wo_b_full -> out_local + row_off * HIDDEN_DIM (0-ULP exact).
    cudaError_t v2_attn_apply_to_woa(int layer_id, const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                     int chunk_start, int tp_rank, int local_valid,
                                     cudaStream_t s, int local_row_off = 0,
                                     bool q_precomputed = false, int topk_row_off = -1,
                                     bool* out_og_fp8 = nullptr);
    cudaError_t v2_attn_apply_wob_slice(const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                        int row_off, int slice_rows, bool og_fp8,
                                        __nv_bfloat16* out_local, cudaStream_t s);
    // Wave 42: packed short-prompt prefill helpers. Hoist the dense attention
    // projections across all slots into one GEMM per layer while preserving the
    // per-slot sparse/KV state path and exact row layout (slot s owns local
    // rows [Js, Js+lp)).
    cudaError_t v2_packed_attn_dense(int layer_id, const LayerAttnWeights& attn,
                                     Fp8GemmWorkspace& ws, int tp_rank, int nslots,
                                     const int* slot_J, const int* slot_lv, int total_rows,
                                     const __nv_bfloat16* x_all, cudaStream_t s);
    cudaError_t v2_packed_attn_kv_pack(int layer_id, const LayerAttnWeights& attn,
                                       int lv, int lp, int Js, void* kv_tx, cudaStream_t s);
    cudaError_t v2_packed_attn_wq_b(int layer_id, const LayerAttnWeights& attn,
                                    Fp8GemmWorkspace& ws, int total_rows, cudaStream_t s);
    cudaError_t v2_packed_attn_sparse(int layer_id, const LayerAttnWeights& attn,
                                      Fp8GemmWorkspace& ws, int lv, int Js, cudaStream_t s);
    cudaError_t v2_packed_attn_out_hoisted(const LayerAttnWeights& attn, Fp8GemmWorkspace& ws,
                                           int nslots, const int* slot_J, const int* slot_lv,
                                           const int* slot_lp, int total_rows,
                                           __nv_bfloat16* attn_partial, cudaStream_t s);

    size_t allocated_bytes() const { return bytes_; }
    size_t saved_bytes() const { return saved_; }
private:
    struct Impl;
    Impl* impl_ = nullptr;
    size_t bytes_ = 0;
    size_t saved_ = 0;
};

// ----------------------------------------------------------------------------
// 9. Module 5: Local-NVMe 1/3-Sharded Packed Engram + GPU Hot Cache (`src/engram_tp3.cu`)
// ----------------------------------------------------------------------------
struct alignas(64) EngramStagingPatch {
    static constexpr int MAX_PATCHES = MAX_VERIFY_ROWS * ENGRAM_HASH_COLS; // 128 rows * 24 cols worst-case
    uint32_t count;
    uint32_t slot_idx[MAX_PATCHES];         // slot in GPU open-addressed cache
    uint64_t row_tag[MAX_PATCHES];          // global row_id + 1
    uint8_t  fp8_data[MAX_PATCHES][256];
    uint8_t  scales[MAX_PATCHES][8];
};

class EngramTp3Runtime {
public:
    EngramTp3Runtime();
    ~EngramTp3Runtime();
    // Loads compressed token map (`assets/engram_tokmap.bin`), opens local NVMe
    // `<engram-dir>/engram-l{1,14}-r{rank}of{tp}.bin` shards,
    // and allocates open-addressed GPU hot cache (`hot_mib` MiB total across L1 & L14).
    bool init(int tp_rank, const char* packed_engram_dir, const char* tokmap_bin_path,
              int max_seq_len = 33792, int hot_mib = 1536, int tp_size = 3, uint32_t shard_flags = ~0u,
              int max_rows = MAX_PREFILL_CHUNK, bool v2_tight = false, int max_batch = 1,
              int batch_slot_cap = 0);
    void shutdown();
    void reset();
    // Wave 30: per-stream compressed token histories + batched verify lookup.
    void select_slot(int slot);
    int  selected_slot() const;
    int  hist_slots() const;
    cudaError_t reset_slot_history(int slot, cudaStream_t s);
    bool prepare_step_patch_batch(const DeviceStepState* slot_steps,
                                  const int32_t* row_slot, const int32_t* row_local,
                                  int n_steps, int total_rows, cudaStream_t s);
    cudaError_t forward_engram_graph_batch(int layer_slot,
                                           const LayerEngramWeights& weights,
                                           Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                           const DeviceStepState* slot_steps,
                                           const int32_t* row_slot, const int32_t* row_local,
                                           int total_rows, __nv_bfloat16* h_stream,
                                           cudaStream_t s);

    // Prefill path (eager): updates compressed token history `[start_pos .. start_pos + M)`,
    // computes 24 hash IDs, fetches any local-shard cold misses via 16-thread sorted `pread`,
    // allreduces `[M, 6144]` BF16 via `comm`, runs FP8 `wkv` + signed-sqrt gate into `h_stream` `[M, 4, 5120]`!
    void prefetch_draft(int32_t anchor, int start_pos);
    // Chunk-ahead (c+1) NVMe prefetch for both Engram slots. Tokens for the
    // next chunk are known at chunk c start; the next record_tokens() swaps
    // the completed pinned buffers in with zero wait.
    void prefetch_next_chunk_nvme(const int32_t* next_tokens, int next_start, int next_M);
    cudaError_t prefill_record_tokens(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s);
    // On while one step holds several users' prompts: each user's table rows are
    // then fetched on its own turn.
    void set_packed(bool on);
    // Wave 28: export/import compressed token history for multi-slot prefix isolation.
    bool prefix_export(std::vector<int32_t>& out, int length) const;
    cudaError_t prefix_import(const std::vector<int32_t>& src, int length, cudaStream_t s);
    // Sequence-parallel prefill. Lookup and WKV only depend on token IDs.
    // Consume the resulting local projection at the next layer, in stream order.
    cudaError_t project_sp(int slot, const LayerEngramWeights& weights, Fp8GemmWorkspace& ws,
                           Tp3RdmaComm& comm, int start, int M, int local, cudaStream_t s,
                           dsv41_v2::Ring* v2_ring = nullptr);
    // W5 split V2 Engram project: lookup + ring reduce-scatter, then the
    // FP8 WKV GEMM, callable on separate streams to overlap adjacent MoE work.
    cudaError_t project_sp_rs(int slot, const LayerEngramWeights& weights, Fp8GemmWorkspace& ws,
                              Tp3RdmaComm& comm, int start, int M, int local, cudaStream_t s,
                              dsv41_v2::Ring* v2_ring = nullptr);
    cudaError_t wkv_gemm_sp(const LayerEngramWeights& weights, Fp8GemmWorkspace& ws,
                            int local, cudaStream_t s);
    // Wave 73-r37: 0-BIT exact row-sliced WKV GEMM [row_off, row_off+slice_rows)
    // to hide L14/L1 WKV compute inside idle P_FP8 RoCE bubbles without racing W2.
    cudaError_t wkv_gemm_sp_slice(const LayerEngramWeights& weights, Fp8GemmWorkspace& ws,
                                  int row_off, int slice_rows, cudaStream_t s);
    // Wave 73-r39: 0-BIT exact N-sliced WKV GEMM (slice_count x 5120 cols at
    // slice_start x 5120 into ldC=25600) for 1.00x weight reads at any M >= 4096.
    cudaError_t wkv_gemm_sp_nslice(const LayerEngramWeights& weights, Fp8GemmWorkspace& ws,
                                   int slice_start, int slice_count, int local, cudaStream_t s);
    // W6 zero-stall split: prepare local SP rows (wait NVMe prefetch + GPU
    // table patch + lookup/dequant into d_embed_local) with zero RDMA and
    // zero d_embed_global touch; reduce_scatter_sp then moves them into
    // d_embed_global (ring Engram RS ~1.5 ms).  kick/wait run prepare on a
    // background CPU worker + side stream so main layers overlap it.
    cudaError_t prepare_sp_local(int slot, int start, int M, cudaStream_t s);
    bool kick_prepare_sp_async(int slot, int start, int M, cudaStream_t main_s);
    cudaError_t wait_prepare_sp(int slot, cudaStream_t consumer_s);
    cudaError_t reduce_scatter_sp(int slot, Tp3RdmaComm& comm, int M, int local,
                                  cudaStream_t s, dsv41_v2::Ring* v2_ring = nullptr);
    // P3 async engram prefill: run NVMe lookup + legacy RDMA reduce-scatter for
    // both slots on a dedicated stream/worker while layers execute; only the
    // ~3 ms wkv FP8 GEMM runs on the main stream right before gate_sp.
    bool kick_project_pair_async(const LayerEngramWeights* w_slot0,
                                 const LayerEngramWeights* w_slot1,
                                 Tp3RdmaComm& comm, int start, int M, int local, int layers_run);
    cudaError_t wait_project_slot_on_stream(int slot, cudaStream_t s);
    cudaError_t finish_project_sp(int slot, const LayerEngramWeights& weights,
                                  Fp8GemmWorkspace& ws, int local, cudaStream_t s);
    cudaError_t join_project_async();
    cudaError_t gate_sp(const LayerEngramWeights& weights, __nv_bfloat16* h, int local, cudaStream_t s);
    cudaError_t forward_engram_prefill(int slot_0_or_1, const LayerEngramWeights& weights,
                                       Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                       int start_pos, int M, __nv_bfloat16* h_stream, cudaStream_t s);

    // Decode / Verify CUDA-Graph path:
    // 1. Before `cudaGraphLaunch`, `prepare_step_patch` hashes `host_tokens[0..M-1]` on CPU in `<10 us`,
    //    preads any cold local-shard misses from local NVMe into `host_patch` (`count == 0` on hot hit!),
    //    and uploads `host_patch` to fixed device buffer `d_patch_buf_`.
    // 2. Inside the captured CUDA Graph, `forward_engram_graph` applies `d_patch_buf_`, probes the GPU hot table
    //    using `d_step`, allreduces `[M_graph, 6144]` BF16 via `comm`, runs FP8 `wkv` + gate into `h_stream`!
    bool prepare_step_patch(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s);
    bool prepare_step_patch_tree(const DeviceStepState& hs, cudaStream_t s);
    void commit_tokens_host(const int32_t* accepted_tokens, int start_pos, int accepted_count,
                            cudaStream_t s = 0);
    cudaError_t forward_engram_graph(int slot_0_or_1, const LayerEngramWeights& weights,
                                     Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                     const DeviceStepState* d_step, int M_graph,
                                     __nv_bfloat16* h_stream, cudaStream_t s);
    // Route the captured decode Engram all-reduce through the V2 lean ring.
    // Call after init() and before verify graphs are captured.
    void set_v2_comm(dsv41_v2::Ring* ring);

    size_t allocated_bytes() const { return bytes_; }
    size_t saved_bytes() const { return saved_; }
private:
    struct Impl;
    Impl* impl_ = nullptr;
    size_t bytes_ = 0;
    size_t saved_ = 0;
    dsv41_v2::Ring* v2_ring_ = nullptr;
};

// ----------------------------------------------------------------------------
// 10. Module 6: Parallel TP=3 Safetensors Loader (`src/weight_loader_tp3.cpp`)
// ----------------------------------------------------------------------------
class Tp3WeightLoader {
public:
    Tp3WeightLoader();
    ~Tp3WeightLoader();
    // Multi-threaded (16-thread) direct mmap/pread safetensors TP=3 slicer + GPU uploader.
    // Enforces hard `min_free_gib` MemAvailable UMA safety check on GB10!
    // Optionally loads only `num_layers_override` (e.g. 2 for fast smoke tests, 40 for full model).
    bool load(const char* model_dir, int tp_rank, ResidentModelWeights* out_weights,
              cudaStream_t upload_stream, int num_layers_override = 40,
              bool load_mtp = true, double min_free_gib = 10.0, int tp_size = 3);
    void free_all();
private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// ----------------------------------------------------------------------------
// 11. Module 7: CUDA-Graph TP=3 DSpark + Dual-SAM Drafter (`src/dspark_drafter.cu`, `src/dual_sam.cpp`)
// ----------------------------------------------------------------------------
class DualSamDrafter {
public:
    DualSamDrafter();
    ~DualSamDrafter();
    void reset();
    void sync_history(const int32_t* history, int len);
    // Returns number of proposed continuation tokens (0 if no >=4-gram suffix match; up to max_draft if matched)
    int propose(const int32_t* history_plus_anchor, int total_len, int32_t* out_draft_tokens, int max_draft = 8,
                int* match_len = nullptr);
private:
    struct Impl;
    Impl* impl_ = nullptr;
};

struct DSparkV2Comm {
    void* ring = nullptr;
    void* amax_local = nullptr;
    void* amax_global = nullptr;
};

class DSparkTp3Drafter {
public:
    DSparkTp3Drafter();
    ~DSparkTp3Drafter();
    cudaError_t init_low_rank(const __nv_bfloat16* w,cudaStream_t s);
    // Route the three MTP draft collectives through V2's lean RDMA ring.
    // Call after init() and before the draft graph is first captured.
    cudaError_t set_v2_comm(const DSparkV2Comm& c);
    cudaError_t init(int tp_rank, int max_seq_len = 33792, int tp_size = 3,
                     int block_size = 0);
    int block_size() const;
    // Wave 65-B: prepare FP8 Markov head early & return its device span for GB10 L2 pinning.
    cudaError_t prepare_markov_l2_pin(const ResidentModelWeights& model, cudaStream_t s,
                                      const void** out_ptr, size_t* out_bytes);
    void shutdown();
    cudaError_t reset(cudaStream_t s);
    // Wave 12-B: previous verify step accepted-draft count for DSV41_DRAFT_DYN.
    void set_accept_feedback(int accepted_drafts);

    // Seed MTP 0..2 128-slot KV rings from backbone layers 37..39 concatenated taps `[M, 15360]`
    // Only processes the final `min(M, 128)` rows during prefill!
    cudaError_t seed_rings(const __nv_bfloat16* taps_15360,
                           const ResidentModelWeights& model,
                           NsaMhcState& nsa_state,
                           Fp8GemmWorkspace& fp8_ws,
                           int start_pos, int M, cudaStream_t s);

    // Wave 37B: batched MTP ring seeding for continuous batching. Packs every
    // slot's accepted taps into one contiguous GEMM so main_proj (78.6 MB) and
    // the 3x wkv weights stream once per round instead of once per slot.
    // `slot_banks[i]` selects each slot's NsaMhcState bank; `taps_ptrs[i]`
    // points to that slot's accepted tap rows [accepted_rows[i], 15360].
    // Bit-exact with per-slot seed_rings.
    cudaError_t seed_rings_batch(int n_slots,
                                 const int32_t* slot_banks,
                                 const __nv_bfloat16* const* taps_ptrs,
                                 const int32_t* start_pos,
                                 const int32_t* accepted_rows,
                                 const ResidentModelWeights& model,
                                 NsaMhcState& nsa_state,
                                 Fp8GemmWorkspace& fp8_ws,
                                 cudaStream_t s);

    // Propose up to active block_size (7 stock / 15 overlay) draft tokens + confidence scores `[0..1]` in ONE CUDA-Graph-captured TP=3 pass!
    // `anchor_tap_15360` is the single `[1, 15360]` tap of the anchor token at `anchor_pos` (which is seeded first).
    cudaError_t draft_block5(int32_t anchor_token, int anchor_pos,
                             const __nv_bfloat16* anchor_tap_15360,
                             const ResidentModelWeights& model,
                             NsaMhcState& nsa_state,
                             Fp8GemmWorkspace& fp8_ws,
                             Mxfp4MoeWorkspace& moe_ws,
                             Tp3RdmaComm& comm,
                             int32_t out_tokens[DSPARK_MAX_BLOCK],
                             float   out_conf[DSPARK_MAX_BLOCK],
                             cudaStream_t s,
                             int32_t* out_top2_tokens = nullptr,
                             float*   out_top2_gap = nullptr,
                             int32_t* out_top2_next = nullptr,
                             int32_t* out_top2_next2 = nullptr, int32_t* out_top2_next3 = nullptr,
                             float* out_fork_gaps = nullptr, int fork_depth = 0,
                             uint64_t seed = 0, float temperature = 0, bool use_svd = true,
                             float* out_top1_prob = nullptr, float* out_top2_prob = nullptr);

    // Wave 35 / Wave 62: batched MTP draft for B continuous-batch streams.
    // Packs n_slots draft blocks (n_slots * rows_per_slot <= 56 rows) into ONE
    // shared pass of MTP dense + MTP MoE + head4 + Markov; only the tiny
    // per-slot sparse attention runs per slot. Supports both T=0 greedy and
    // coupled Gumbel T>0 via optional per-slot seeds/temperatures.
    // `slot_banks` gives each slot's NsaMhcState active bank (for MTP rings).
    // out_tokens receives [n_slots][rows_per_slot] draft tokens (slot-major).
    // Wave 73-r27: Optional zero-cost auxiliary outputs from draft_block_batch
    // (DSV41_W73_BATCH_TREE_FORK=1): root top-3 sibling (all B=1..8) + parallel
    // 2nd-beam Markov chain under root top-2 using idle m16n8k16 MMA lanes (B<=4).
    struct BatchTreeAuxOut {
        int32_t* out_top3 = nullptr;      // [n_slots] root 3rd-best token (-1 if none)
        float*   out_top3_gap = nullptr;  // [n_slots] logit(top1[0]) - logit(top3[0])
        int32_t* out_fork_toks = nullptr; // [n_slots * rows_per_slot] 2nd-beam chain: [sl*rows + d], d=0..rows-2
        float*   out_fork_gaps = nullptr; // [n_slots * rows_per_slot] 2nd-beam logit gaps
    };
    cudaError_t draft_block_batch(int n_slots,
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
                                  bool use_svd = true,
                                  float* out_gaps = nullptr,
                                  int32_t* out_top2 = nullptr,
                                  const uint64_t* slot_seeds = nullptr,
                                  const float* slot_temps = nullptr,
                                  BatchTreeAuxOut* out_tree_aux = nullptr);

    // Wave 50 Lever 3A: overlapped MTP tap projection into scratch [M, 3, HEAD_DIM]
    // BF16 using an isolated Fp8GemmWorkspace (zero hazard with lm_head!).
    struct SeedScatterItem {
        int32_t row_idx;
        int32_t dst_pos;
        int32_t bank;
    };
    cudaError_t ensure_seed_overlap_ready(int max_banks = 8);
    cudaError_t ensure_seed_fp4_ready(const ResidentModelWeights& model, cudaStream_t s);
    __nv_bfloat16* seed_scratch_buf() const;
    cudaStream_t seed_overlap_stream() const;
    cudaError_t seed_scratch(const __nv_bfloat16* taps_15360,
                             const ResidentModelWeights& model,
                             __nv_bfloat16* out_scratch,
                             int M, cudaStream_t s);
    cudaError_t scatter_seed_scratch_batch(const __nv_bfloat16* scratch,
                                           const SeedScatterItem* h_items,
                                           int n_items,
                                           int M_total,
                                           NsaMhcState& nsa_state,
                                           cudaStream_t s);

    // Wave 14-B: one-time load-time conversion of model.lm_head_tp FP8 block-32
    // into FP16-scale tiled MXFP4 (v2_dec_fp4 layout 1) when DSV41_DRAFT_HEAD4=1.
    cudaError_t init_head4(const Fp8Block32Mat& lm_head_tp, cudaStream_t s);

    // Wave 16-B: selective bitmask DSV41_DRAFT_FP4 (e.g. =79 / =15). Converts
    // only the selected MTP layers 40..42 projections from FP8 block-32 into
    // FP16-scale tiled MXFP4 (v2_dec_fp4 layout 1) at init time, executing via
    // the fused BF16 tensor-core GEMV. wqkv_a (bit4) and markov_head (bit5)
    // stay pure FP8; bit6 routes lm_head through head4. =0 pure FP8 MTP,
    // =1 preserves the legacy W10-A all-UE8M0 path.
    cudaError_t init_draft_fp4(const ResidentModelWeights& model, cudaStream_t s);

    // Wave 71-B / Wave 72: Zero-RDMA L2-resident pruned drafter lm_head + dynamic OOV tail slots
    // (DSV41_W71_DRAFT_VOCAB_PRUNE=1 MXFP4 / =2 FP8; target verifier always uses exact 129,280 head).
    cudaError_t init_pruned_head(const ResidentModelWeights& model, Tp3RdmaComm& comm, cudaStream_t s);
    cudaError_t inject_pruned_oov(const int32_t* tok_ids, int count,
                                  const ResidentModelWeights& model, Tp3RdmaComm& comm,
                                  cudaStream_t s, bool reset_dyn);

    // Wave 14-B CF-MLP host views from the most recent draft_block5 pass:
    // raw (pre-sigmoid) confidence logits [DSPARK_MAX_BLOCK] and gathered
    // per-rank CF records [tp_size][block_size][4], plus the number of
    // rows actually produced (0 when DSV41_DRAFT_HEAD4 is off).
    const float* last_conf_logits() const;
    const float* last_cf_records() const;
    // Wave 15-B: rank-0 consensus confidence logits included in the single CF
    // rank-sum allreduce ([4][block_size][4] + 8 floats tail). Every
    // rank reads these identical bits so the CF-MLP ratio gate and verify row
    // count are provably bit-identical across all TP ranks.
    const float* last_cf_conf_logits() const;
    int last_cf_nd() const;

    // Wave 66 PCTree: on-demand batched parent-conditioned Markov query (Q <= 8)
    // reusing L2-pinned d_markov_packed, d_base_logits, d_gumbel, and scratch
    // buffers (0 extra MiB VRAM, 0 extra SMEM, 0 draft_block5 graph recapture).
    cudaError_t query_pctree_markov(int n_queries,
                                    const int32_t* rows,
                                    const int32_t* parent_toks,
                                    int32_t* out_top1,
                                    float* out_gap,
                                    int32_t* out_top2,
                                    float* out_top1_logit,
                                    Tp3RdmaComm& comm,
                                    cudaStream_t s,
                                    int32_t* out_top3 = nullptr,
                                    float* out_gap13 = nullptr);

    // Zero-overhead provisional MTP KV ring push/pop for 2-block DSpark-5x2 chaining (backs up & restores 15 KiB)
    cudaError_t push_provisional_rings(int anchor_pos, NsaMhcState& nsa_state, cudaStream_t s);
    cudaError_t pop_provisional_rings(int anchor_pos, NsaMhcState& nsa_state, cudaStream_t s);
private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// ----------------------------------------------------------------------------
// 12. Module 8: Persistent CUDA-Graph Engine & C++17 OpenAI Server (`src/engine_tp3.cu`, `src/http_server.cpp`)
// ----------------------------------------------------------------------------
#ifndef ALDRISE_FIRST_TOKEN_LOGPROBS_DEFINED
#define ALDRISE_FIRST_TOKEN_LOGPROBS_DEFINED
struct FirstTokenLogprobs {
    int32_t chosen_id = -1;
    float chosen_logprob = 0.0f;
    int num_top = 0; // 0..20
    int32_t top_ids[20]{};
    float top_logprobs[20]{};
    bool valid = false;
};
#endif

struct GenerationParams {
    int   max_tokens           = 256;
    float temperature          = 0.0f; // coupled Gumbel-Max for T>0
    float top_p                = 1.0f; // nucleus sampling in (0, 1] when T>0
    int   top_k                = 0;    // top-k truncation (0 = disabled) when T>0
    uint64_t seed = 0;
    int fork_depth = 0;
    bool verify_cut = false;
    bool draft_svd = false;
    bool  use_dspark           = true;
    bool  use_dual_sam         = true;
    float confidence_threshold = 0.35f;
    int   min_draft            = 1;
    int   max_draft            = 12;   // up to 15 normally, 127 for long adaptive suffixes
    int   eos_token_id         = EOS_TOKEN_ID;
    bool  ignore_eos           = false;
    bool  adaptive_draft       = false; // adaptive greedy tree width, calibrated on TP3
    bool  prefix_cache         = true;  // per-request bypass when false
    std::string cache_salt;             // optional LRU slot isolation tag
    bool  echo_logprobs        = false; // exact prompt token logprobs (TP4 V2, echo=true)
    bool  anchor_already_emitted = false; // internal: first anchor streamed before decode_loop
    std::vector<float>* out_logprobs = nullptr; // [prompt_tokens], index 0 unused
    int   chat_top_logprobs    = -1;    // -1 = off, 0..20 = exact first-token logprob + top-K
    FirstTokenLogprobs* out_first_logprobs = nullptr;
    bool  starts_in_think      = false; // true when prompt ends inside open <think>
    int   max_think_tokens     = 0;     // > 0 = per-request reasoning token cap
    bool (*cancelled)(void*)   = nullptr; // checked on rank zero with generate's user_ctx
};

struct GenerationMetrics {
    int    prompt_tokens   = 0;
    int    output_tokens   = 0;
    int    decode_rounds   = 0;
    int    drafted_tokens  = 0;
    int    pruned_rows=0, fork_rows=0, fork_accepts=0;
    int    accepted_tokens = 0;
    int    sam_hits        = 0;
    double prefill_ms      = 0.0;
    double decode_ms       = 0.0;
    double draft_ms        = 0.0;
    double verify_ms       = 0.0;
    int    prefix_cached_tokens = 0;
    double tokenize_ms     = 0.0;
    double cache_prepare_ms = 0.0; // optional post-decode reply prefill
};

class AldriseDsv41Engine {
public:
    AldriseDsv41Engine();
    ~AldriseDsv41Engine();

    struct Config {
        int         tp_size           = 3;
        int         tp_rank           = 0;
        std::string head_ip           = "127.0.0.1";
        int         rdma_tcp_port     = 29540;
        std::string model_dir         = "./models/DeepSeek-V4.1-Flash-1214";
        std::string packed_engram_dir = "./engram";
        std::string tokmap_path       = "assets/engram_tokmap.bin";
        int         max_seq_len       = 33792;
        int         prefill_chunk     = 4096;
        int         engram_hot_mib    = 1536;
        int         num_layers        = 40;
        bool        enable_dspark     = true;
        bool        sim_loopback      = false;
        bool        head_screen       = false; // INT8 candidate selection with BF16 refinement
        bool        bounded_prefill   = false; // Full prompts with no exported prefix state
        bool        pack_routed       = false; // Repack compatible TP3/TP4 weights in the resident slab
        bool        spark_fast        = false;
        bool        tune_prefill      = false; // TP4 --spark-fast startup tuning
        bool        bounded_rows      = false; // Also enables bounded_prefill
        int         prefill_slice     = 0; // optional scheduling cap, zero keeps the chunk cap
        std::string mtp_overlay;           // optional MTP-only safetensors overlay (e.g. B15)
        int         dspark_block_size = 0; // 0 auto: 15 with overlay, else 7 stock
        std::string specialist_pool_dir;   // optional DSpark16 MXFP4 specialist pool sidecar
        std::string tokenizer_path;        // optional tokenizer.json for router classification
    };

    bool init(const Config& cfg);
    void shutdown();
    // Wave 44: optional Slot-SAM vocabulary decoder (call before init()).
    void init_slot_sam_vocab(const std::function<std::string(int)>& decode_fn);

    // Worker loop for nonzero ranks (runs in lockstep with rank 0 via `Tp3RdmaComm::broadcast_cmd`)
    void run_worker_loop();
    int max_seq_len() const;
    GenerationParams request_defaults() const;

    // Rank 0 generation entry point (streams tokens via optional callback)
    bool generate(const std::vector<int32_t>& prompt_ids,
                  const GenerationParams& params,
                  std::vector<int32_t>* out_ids,
                  GenerationMetrics* out_metrics,
                  void (*on_token)(int32_t tok, void* user) = nullptr,
                  void* user_ctx = nullptr);

    // Wave 30 continuous batching (enabled by DSV41_MAX_BATCH=2..8).
    bool batch_service_enabled() const;
    int  batch_max_slots() const;
    bool batch_submit(batch::RequestPtr req);
    void run_batch_service(std::atomic<bool>* stop_flag);
    void shutdown_batch_service();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

class BpeTokenizer {
public:
    BpeTokenizer();
    ~BpeTokenizer();
    bool load(const char* tokenizer_json_path);
    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;
    std::vector<int32_t> encode_chat(const std::vector<std::pair<std::string, std::string>>& messages,
                                     bool enable_thinking = false) const;
    std::string decode_token(int32_t token_id) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    int vocab_size() const;
private:
    struct Impl;
    Impl* impl_ = nullptr;
};

int run_http_server(AldriseDsv41Engine& engine, const BpeTokenizer& tokenizer,
                    const char* bind_host, int port);

// Wave 45: env-gated per-layer decode-core sub-phase profiler (eager batch
// decode only, implemented in kernels_nsa_mhc.cu).
void w45_core_prof_enable(bool on);
void w45_core_prof_begin();
// out_ms[0..4] = {coreprep, score, latent, sparse, coreother};
// out_ms[6..12] = {wqkv_a, split_norm, wq_b, indexer_q, rope0, comp_gemm, iq_rope};
// out_ms[13..15] = {inv_rope, wo_a, wo_b};
// fired = {fp4_layers, mma_layers, layers}.
void w45_core_prof_end(double out_ms[16], int fired[3]);

} // namespace aldrise_dsv41
