#pragma once
// ============================================================================
// ALDRISE DSV41 V2 — Wave 37A: DSpark16 MXFP4 4-Specialist Drafter Pool
// Public API + Online Domain Router (header-only).
//
// Target: Blackwell GB10 (sm_121a). 4-layer dense MXFP4 drafter with hidden=1536,
// GQA 12Q/4KV head_dim=128, FFN=4096 SwiGLU, block_size=16, num_draft_tokens=15,
// context_window=256, tap_dim=15360, embed_input_dim=5120 (reuses backbone embed).
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cctype>

namespace aldrise_dsv41 {

// ----------------------------------------------------------------------------
// Domain IDs & config
// ----------------------------------------------------------------------------
enum class DomainId : int {
    PROSE  = 0,
    CODE   = 1,
    STRUCT = 2,
    THINK  = 3,
    COUNT  = 4,
};

inline const char* dspark16_domain_name(int id) {
    switch (id) {
        case 0: return "prose";
        case 1: return "code";
        case 2: return "struct";
        case 3: return "think";
        default: return "unknown";
    }
}

struct DSpark16Config {
    int vocab_size = 129280;
    int head_vocab_size = 32768;
    int hidden_size = 1536;
    int num_hidden_layers = 4;
    int num_attention_heads = 12;
    int num_key_value_heads = 4;
    int head_dim = 128;
    int intermediate_size = 4096;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int block_size = 16;
    int num_draft_tokens = 15;
    int context_window = 256;
    int tap_dim = 15360;
    int tap_slices = 3;
    int tap_slice_dim = 5120;
    int embed_input_dim = 5120;
};

// ----------------------------------------------------------------------------
// Online Domain Router (deterministic; token-ID / text-piece driven)
// ----------------------------------------------------------------------------
class SpecialistRouter {
public:
    static constexpr int kWindow = 128;
    static constexpr int kMinSwitchTokens = 16;
    static constexpr int kStructThreshold = 8;
    static constexpr int kCodeThreshold = 8;

    SpecialistRouter() { init(129280); }

    void init(int vocab_size = 129280) {
        if (vocab_size < 1) vocab_size = 1;
        code_seed_.assign((size_t)vocab_size, 0);
        struct_seed_.assign((size_t)vocab_size, 0);
        reset();
        think_open_id_ = -1;
        think_close_id_ = -1;
        think_open_marker_.clear();
        think_close_marker_.clear();
        forced_ = parse_force_env();
    }

    void clear_history() {
        if ((int)hist_c_.size() != kWindow) {
            hist_c_.assign(kWindow, 0);
            hist_s_.assign(kWindow, 0);
        } else {
            std::fill(hist_c_.begin(), hist_c_.end(), (int16_t)0);
            std::fill(hist_s_.begin(), hist_s_.end(), (int16_t)0);
        }
        hist_pos_ = 0;
        hist_fill_ = 0;
        sum_c_ = 0;
        sum_s_ = 0;
    }

    void reset() {
        clear_history();
        inside_think_ = false;
        current_ = (int)DomainId::PROSE;
        tokens_since_switch_ = kMinSwitchTokens;
    }

    static int parse_domain_name(const char* s) {
        if (!s || !*s) return -1;
        std::string t;
        for (const char* p = s; *p; ++p) t.push_back((char)std::tolower((unsigned char)*p));
        if (t == "prose" || t == "0") return (int)DomainId::PROSE;
        if (t == "code" || t == "1") return (int)DomainId::CODE;
        if (t == "struct" || t == "2") return (int)DomainId::STRUCT;
        if (t == "think" || t == "3") return (int)DomainId::THINK;
        return -1;
    }

    static int parse_force_env() {
        const char* v = std::getenv("DSV41_SPECIALIST_FORCE_DOMAIN");
        if (!v || !*v) return -1;
        return parse_domain_name(v);
    }

    void set_forced_domain(int domain) { forced_ = domain; }
    int forced_domain() const { return forced_; }

    void set_think_token_ids(int32_t open_id, int32_t close_id) {
        think_open_id_ = open_id;
        think_close_id_ = close_id;
    }
    void set_think_markers(const std::string& open_marker, const std::string& close_marker) {
        think_open_marker_ = open_marker;
        think_close_marker_ = close_marker;
    }

    // One-time classification of tokenizer vocabulary pieces.
    void seed_token_piece(int32_t tok_id, const char* piece, int len) {
        if (tok_id < 0) return;
        if ((size_t)tok_id >= code_seed_.size()) {
            size_t ns = (size_t)tok_id + 1;
            code_seed_.resize(ns, 0);
            struct_seed_.resize(ns, 0);
        }
        int cw = 0, sw = 0;
        classify_piece(piece, len, &cw, &sw);
        code_seed_[(size_t)tok_id] = (int8_t)std::min(cw, 127);
        struct_seed_[(size_t)tok_id] = (int8_t)std::min(sw, 127);
    }

    // Static piece classifier: returns weights for CODE and STRUCT markers.
    static void classify_piece(const char* piece, int len, int* code_score, int* struct_score) {
        int cw = 0, sw = 0;
        if (!piece || len == 0) { *code_score = 0; *struct_score = 0; return; }
        if (len < 0) len = (int)std::strlen(piece);
        if (len <= 0) { *code_score = 0; *struct_score = 0; return; }
        std::string s(piece, (size_t)len);

        // STRUCT / JSON / YAML / XML / Markdown table indicators.
        for (int i = 0; i < len; ++i) {
            char c = piece[i];
            if (c == '{' || c == '}') sw += 2;
            else if (c == '[' || c == ']') sw += 1;
            else if (c == '|') sw += 1;
            else if (c == '<') {
                if (i + 1 < len) {
                    char n = piece[i + 1];
                    if (std::isalpha((unsigned char)n) || n == '/' || n == '!') sw += 2;
                }
            }
        }
        auto add_pat = [&](const char* pat, int w, int* dst) {
            if (!pat || !*pat) return;
            size_t pl = std::strlen(pat);
            size_t pos = 0;
            while ((pos = s.find(pat, pos)) != std::string::npos) {
                *dst += w;
                pos += pl;
            }
        };
        add_pat("\":", 4, &sw);
        add_pat("\": ", 4, &sw);
        add_pat("</", 3, &sw);
        add_pat("/>", 2, &sw);
        add_pat("|---", 4, &sw);
        add_pat("| ---", 4, &sw);
        add_pat(": ", 1, &sw);

        // CODE indicators.
        add_pat("def ", 5, &cw);
        add_pat("func ", 5, &cw);
        add_pat("struct ", 5, &cw);
        add_pat("class ", 5, &cw);
        add_pat("import ", 5, &cw);
        add_pat("return", 4, &cw);
        add_pat("=>", 3, &cw);
        add_pat("::", 3, &cw);
        add_pat("->", 3, &cw);
        add_pat("!=", 3, &cw);
        add_pat("==", 3, &cw);
        add_pat("&&", 3, &cw);
        add_pat("||", 3, &cw);
        add_pat(";", 2, &cw);
        add_pat("```", 5, &cw);
        add_pat("#include", 5, &cw);
        add_pat("#define", 5, &cw);
        add_pat("pub ", 3, &cw);
        add_pat("fn ", 4, &cw);
        add_pat("let ", 3, &cw);
        add_pat("var ", 3, &cw);
        add_pat("const ", 3, &cw);
        add_pat("static ", 3, &cw);
        add_pat("void ", 3, &cw);
        add_pat("function ", 5, &cw);
        add_pat("async ", 4, &cw);
        add_pat("await ", 4, &cw);
        add_pat("lambda", 4, &cw);
        add_pat("try:", 3, &cw);
        add_pat("except", 3, &cw);
        add_pat("self.", 3, &cw);
        add_pat("std::", 4, &cw);
        add_pat("printf", 4, &cw);
        add_pat("console.", 4, &cw);
        add_pat("elif ", 3, &cw);
        add_pat("else:", 3, &cw);
        add_pat("public ", 3, &cw);
        add_pat("private ", 3, &cw);
        add_pat("int ", 2, &cw);

        // Indented code block line.
        if (len >= 4 && (piece[0] == '\t' || (piece[0] == ' ' && piece[1] == ' ' &&
                                               piece[2] == ' ' && piece[3] == ' '))) {
            bool nonspace = false;
            for (int i = 0; i < len; ++i) {
                if (piece[i] != ' ' && piece[i] != '\t' && piece[i] != '\n' && piece[i] != '\r') {
                    nonspace = true;
                    break;
                }
            }
            if (nonspace) cw += 1;
        }

        if (cw > 8) cw = 8;
        if (sw > 8) sw = 8;
        *code_score = cw;
        *struct_score = sw;
    }

    // Observe one token with optional decoded piece.
    // Returns current routed domain (0..3).
    int observe(int32_t tok_id, const char* piece = nullptr, int len = -1) {
        int cw = 0, sw = 0;
        if (piece && (len != 0)) {
            classify_piece(piece, len, &cw, &sw);
        } else if (tok_id >= 0 && (size_t)tok_id < code_seed_.size()) {
            cw = code_seed_[(size_t)tok_id];
            sw = struct_seed_[(size_t)tok_id];
        }

        // Push scores into rolling window.
        if ((int)hist_c_.size() != kWindow) reset();
        sum_c_ -= hist_c_[hist_pos_];
        sum_s_ -= hist_s_[hist_pos_];
        hist_c_[hist_pos_] = (int16_t)cw;
        hist_s_[hist_pos_] = (int16_t)sw;
        sum_c_ += cw;
        sum_s_ += sw;
        hist_pos_ = (hist_pos_ + 1) % kWindow;
        if (hist_fill_ < kWindow) ++hist_fill_;

        bool is_open = false, is_close = false;
        if (think_open_id_ >= 0 && tok_id == think_open_id_) is_open = true;
        if (think_close_id_ >= 0 && tok_id == think_close_id_) is_close = true;
        if (piece && len != 0) {
            std::string ps(piece, len < 0 ? std::strlen(piece) : (size_t)len);
            if (!think_open_marker_.empty() && ps.find(think_open_marker_) != std::string::npos)
                is_open = true;
            if (!think_close_marker_.empty() && ps.find(think_close_marker_) != std::string::npos)
                is_close = true;
        }

        if (forced_ >= 0 && forced_ < (int)DomainId::COUNT) {
            // Still maintain think state for consistency, but forced wins.
            if (is_open) inside_think_ = true;
            else if (is_close) inside_think_ = false;
            current_ = forced_;
            tokens_since_switch_ = kMinSwitchTokens;
            return current_;
        }

        if (inside_think_) {
            if (is_close) {
                inside_think_ = false;
                clear_history();
                current_ = (int)DomainId::PROSE;
                tokens_since_switch_ = kMinSwitchTokens;
                return current_;
            } else {
                current_ = (int)DomainId::THINK;
                tokens_since_switch_ = 0;
                return current_;
            }
        }
        if (is_open) {
            inside_think_ = true;
            current_ = (int)DomainId::THINK;
            tokens_since_switch_ = 0;
            return current_;
        }

        int cand = decide_candidate();
        ++tokens_since_switch_;
        if (cand != current_ &&
            (tokens_since_switch_ >= kMinSwitchTokens || current_ == (int)DomainId::THINK)) {
            current_ = cand;
            tokens_since_switch_ = 0;
        }
        return current_;
    }

    int observe_token(int32_t tok_id) { return observe(tok_id, nullptr, -1); }

    int observe_piece(const char* piece, int len = -1) { return observe(-1, piece, len); }

    int current_domain() const { return current_; }
    bool inside_think() const { return inside_think_; }
    int window_code_score() const { return sum_c_; }
    int window_struct_score() const { return sum_s_; }
    int tokens_since_switch() const { return tokens_since_switch_; }

private:
    int decide_candidate() const {
        if (sum_s_ >= kStructThreshold && sum_s_ >= sum_c_) return (int)DomainId::STRUCT;
        if (sum_c_ >= kCodeThreshold) return (int)DomainId::CODE;
        return (int)DomainId::PROSE;
    }

    std::vector<int8_t> code_seed_;
    std::vector<int8_t> struct_seed_;
    std::vector<int16_t> hist_c_, hist_s_;
    int hist_pos_ = 0;
    int hist_fill_ = 0;
    int sum_c_ = 0, sum_s_ = 0;
    bool inside_think_ = false;
    int current_ = (int)DomainId::PROSE;
    int tokens_since_switch_ = kMinSwitchTokens;
    int forced_ = -1;
    int32_t think_open_id_ = -1;
    int32_t think_close_id_ = -1;
    std::string think_open_marker_;
    std::string think_close_marker_;
};

// ----------------------------------------------------------------------------
// DSpark16Pool public API
// ----------------------------------------------------------------------------
struct DSpark16SeedItem {
    int bank = 0;
    int domain_id = 0;
    const __nv_bfloat16* taps_bf16 = nullptr; // device [n_rows, 15360]
    const int32_t* tok_ids = nullptr;         // device [n_rows]
    int start_pos = 0;
    int n_rows = 0;
};

struct DSpark16DraftOutputs {
    int32_t* tok = nullptr;  // device [n_slots, 15] required
    int32_t* top2 = nullptr; // device [n_slots, 15] optional
    float* conf = nullptr;   // device [n_slots, 15] optional (top1 - top2 margin)
};

class DSpark16Pool {
public:
    DSpark16Pool();
    ~DSpark16Pool();
    DSpark16Pool(const DSpark16Pool&) = delete;
    DSpark16Pool& operator=(const DSpark16Pool&) = delete;

    // Loads pool_dir/spec_<domain>_mxfp4.safetensors for any present domains.
    // d_stock_embed_bf16: backbone weights.embed BF16 [vocab_size, 5120] on device.
    cudaError_t init(const std::string& pool_dir,
                     const __nv_bfloat16* d_stock_embed_bf16,
                     int max_batch,
                     cudaStream_t stream = nullptr);

    void shutdown();
    bool initialized() const;
    const DSpark16Config& config() const;
    int num_specialists() const;
    int loaded_domain_mask() const;
    int specialist_for_domain(int domain_id) const;

    void set_use_graphs(bool enable);
    bool use_graphs() const;
    void set_debug_logits_output(float* d_logits);
    float* debug_logits_output() const;

    cudaError_t reset_bank(int bank, cudaStream_t stream = nullptr);

    // Seed committed anchors into bank's circular ring and update context x_anchor/KV.
    // Incremental same-domain contiguous appends only process the new rows.
    cudaError_t seed_anchors(int bank, int domain_id,
                             const __nv_bfloat16* d_taps_bf16,
                             const int32_t* d_tok_ids,
                             int start_pos, int n_rows,
                             cudaStream_t stream = nullptr);

    cudaError_t seed_anchors_batch(const DSpark16SeedItem* items, int n_items,
                                   cudaStream_t stream = nullptr);

    // Force recomputation of context x_anchor + K/V for the valid ring window
    // using the requested domain's specialist weights.
    cudaError_t rebuild_context_kv(int bank, int domain_id, cudaStream_t stream = nullptr);

    // Graph-cached (or eager) 16-slot draft. Writes [1,15] tokens.
    cudaError_t draft_block16(int bank, int domain_id,
                              const DSpark16DraftOutputs& out,
                              cudaStream_t stream = nullptr);

    // Batched draft for n_slots in [1, max_batch]; slots may mix domains.
    cudaError_t draft_block16_batch(int n_slots,
                                    const int* banks,
                                    const int* domain_ids,
                                    const DSpark16DraftOutputs& out,
                                    cudaStream_t stream = nullptr);

    // Debug: copy bank ring context state (may be null to skip each output).
    // xanchor: [256,1536] float; k/v: [4,4,256,128] half.
    cudaError_t debug_copy_bank_context(int bank,
                                        float* d_xanchor,
                                        __half* d_k,
                                        __half* d_v,
                                        cudaStream_t stream = nullptr);

    // Debug getters for bank bookkeeping.
    int bank_anchor_pos(int bank) const;
    int bank_first_pos(int bank) const;
    int bank_active_specialist(int bank) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace aldrise_dsv41
