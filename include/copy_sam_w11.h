#pragma once
// ALDRISE DSV41 W11-A + Wave 19-B CopySam (host only).
//
// Models the Wave 4 copy-draft machinery (CopyIndex/CopyCorpus/CopySrc in
// bonelli_ref/base/copy.h + wave4-ds1214-ratchet.patch 5e511d4):
//   * separate prompt + self-generated corpora (COPY_SELF=1) and an
//     optional client prediction corpus (set_prediction)
//   * longest-suffix reverse 4-gram chain match (up to kBack=64 tokens)
//   * Wave 4 3-anchor fallback lookup: when the immediate suffix is novel
//     (a single-token edit / variation in a repeated code or prose span),
//     anchors one and two tokens back are looked up and the intervening
//     tokens are aligned with a tiny substitution/insertion/deletion walk
//   * hysteresis: requires COPY_ENTER matched tokens to enter copy mode and
//     COPY_EXIT idle steps to leave it (keeps short prose coincidences from
//     wasting verify rows)
//   * COPY_SW productive/unproductive visit accounting: an unproductive
//     visit (fewer than COPY_ENTER accepted copied tokens) ends at its first
//     no-copy step and doubles the required match of the next visit (up to
//     8x); a productive visit resets the penalty
//   * adaptive width: starts at COPY_N0=15 drafts, grows to 2*w+1 (max
//     COPY_ROWS) after a copy is accepted whole, resets/backs off on a miss
//   * failure backoff: each consecutive non-whole copy doubles the required
//     match (up to 8x) so half-repeating text stops paying for rejected rows
//   * optional short-match consensus (for template repetitions) preserved
//     from the existing DualSamDrafter.
// All proposals are checked by the stock target verifier: target output tokens
// and distribution are bit-exact.  Only the number/shape of speculative rows
// changes.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace aldrise_dsv41 {
namespace w11_copy {

struct CopyKnobsW11 {
    int n0 = 15;          // first copy step width
    int rows = 64;        // maximum copy rows/step (<= MAX_VERIFY_ROWS-1)
    int match = 6;        // minimum suffix match tokens
    int enter = 10;       // matched tokens to enter copy mode (solo hysteresis)
    int exit = 24;        // copy-less steps to leave copy mode
    int backoff = 1;      // double required match after a non-whole copy (up to 8x)
    int reset = 0;        // 1: halve width on a miss instead of reset to n0
    int consensus_short = 1; // cap copy to peer agreement for matches <= 7
    int mintok = 0;       // never copy before this many committed generated tokens
    int anchors = 3;      // 1: immediate suffix only; 3: 3-anchor fallback
    int sw = 1;           // 1: COPY_SW productive/unproductive visit accounting
    int self_copy = 1;    // 1: separate prompt + generated corpora
    int self_slack = 4;   // self corpus lookup ends before the last N generated tokens
    // Wave 23: ramp/wide enhancements (default preserves legacy behavior).
    int fast_after = 0;   // consecutive whole accepts before jumping to rows (0=off)
    int anchor_wide = 1;  // 1: widen after a 3-anchor resync match (prompt source)
    int anchor_min = 24;  // minimum match length for anchor_wide
    int anchor_mul = 3;   // width floor = match * anchor_mul
    int cap_by_match = 0; // 1: cap proposal to max(width, match*cap_mul) when match < kBack
    int cap_mul = 2;      // multiplier for cap_by_match
    int match_wide = 1;   // 1: widen whenever suffix match >= match_min (prompt source)
    int match_min = 32;   // minimum match length for match_wide
    int match_mul = 3;    // width floor = match * match_mul
    int wide_max = 4096;  // cap for anchor/match/prefill width floors (engine clamps to WIDE_K_MAX)
    int wide_prompt_only = 1; // 1: widen only when source is the prompt (src 0)
    // Wave 23: separate self-corpus thresholds (unique 4-gram code replay).
    int self_match = 0;    // 0 = use match; else min match for self corpus hits
    int self_enter = 0;    // 0 = use enter; else enter threshold for self corpus
    int self_unique = 0;   // 1: require the self-corpus 4-gram to be unique
    // Wave 24: prefill-backed ultra-wide copy verification knobs.
    int prefill_mode = 0; // 1: engine allows >MAX_VERIFY_ROWS proposals
    int wide_jump = 1;    // 1: ramp wide_step1 -> wide_max once match >= jump_min
    int jump_min = 32;    // minimum suffix match for the prefill jump
    int wide_step1 = 1024; // first wide-shot cap before stepping up to wide_max

    static int env_int(const char* name, int dflt) {
        const char* v = std::getenv(name);
        return (v && *v) ? std::atoi(v) : dflt;
    }
    static CopyKnobsW11 from_env() {
        CopyKnobsW11 k;
        k.n0 = std::max(1, env_int("DSV41_COPY_N0", k.n0));
        // Keep the live 127-row direct-copy span by default (dec_t0_edit46/120
        // >= 550 tok/s); DSV41_COPY_ROWS=64 selects the Bonelli Wave4 cap.
        k.rows = std::max(2, env_int("DSV41_COPY_ROWS", 127));
        k.match = std::max(1, env_int("DSV41_COPY_MATCH", k.match));
        k.enter = std::max(1, env_int("DSV41_COPY_ENTER", k.enter));
        k.exit = std::max(1, env_int("DSV41_COPY_EXIT", k.exit));
        k.backoff = env_int("DSV41_COPY_BACKOFF", k.backoff) != 0 ? 1 : 0;
        k.reset = env_int("DSV41_COPY_RESET", k.reset) != 0 ? 1 : 0;
        k.consensus_short = env_int("DSV41_COPY_CONSENSUS", k.consensus_short) != 0 ? 1 : 0;
        k.mintok = std::max(0, env_int("DSV41_COPY_MINTOK", k.mintok));
        k.anchors = env_int("DSV41_COPY_ANCHORS", k.anchors) >= 3 ? 3 : 1;
        k.sw = env_int("DSV41_COPY_SW", k.sw) != 0 ? 1 : 0;
        k.self_copy = env_int("DSV41_COPY_SELF", k.self_copy) != 0 ? 1 : 0;
        k.self_slack = std::max(0, env_int("DSV41_COPY_SELF_SLACK", k.self_slack));
        k.fast_after = std::max(0, env_int("DSV41_COPY_FAST_AFTER", k.fast_after));
        k.anchor_wide = env_int("DSV41_COPY_ANCHOR_WIDE", k.anchor_wide) != 0 ? 1 : 0;
        k.anchor_min = std::max(1, env_int("DSV41_COPY_ANCHOR_MIN", k.anchor_min));
        k.anchor_mul = std::max(1, env_int("DSV41_COPY_ANCHOR_MUL", k.anchor_mul));
        k.cap_by_match = env_int("DSV41_COPY_CAP_MATCH", k.cap_by_match) != 0 ? 1 : 0;
        k.cap_mul = std::max(1, env_int("DSV41_COPY_CAP_MUL", k.cap_mul));
        k.match_wide = env_int("DSV41_COPY_MATCH_WIDE", k.match_wide) != 0 ? 1 : 0;
        k.match_min = std::max(1, env_int("DSV41_COPY_MATCH_MIN", k.match_min));
        k.match_mul = std::max(1, env_int("DSV41_COPY_MATCH_MUL", k.match_mul));
        k.wide_max = std::max(1, env_int("DSV41_COPY_WIDE_MAX", k.wide_max));
        k.wide_prompt_only = env_int("DSV41_COPY_WIDE_PROMPT_ONLY", k.wide_prompt_only) != 0 ? 1 : 0;
        k.self_match = std::max(0, env_int("DSV41_COPY_SELF_MATCH", k.self_match));
        k.self_enter = std::max(0, env_int("DSV41_COPY_SELF_ENTER", k.self_enter));
        k.self_unique = env_int("DSV41_COPY_SELF_UNIQUE", k.self_unique) != 0 ? 1 : 0;
        k.wide_jump = env_int("DSV41_COPY_WIDE_JUMP", k.wide_jump) != 0 ? 1 : 0;
        k.jump_min = std::max(1, env_int("DSV41_COPY_JUMP_MIN", k.jump_min));
        k.wide_step1 = std::max(1, env_int("DSV41_COPY_WIDE_STEP1", k.wide_step1));
        return k;
    }
};

class CopyIndexW11 {
public:
    static constexpr int kGram = 4;
    static constexpr int kChain = 256;
    static constexpr int kBack = 64;

    void clear() {
        head_.clear();
        prev_.clear();
        n_ = 0;
    }
    int size() const { return n_; }

    // Extend the index from old n_ up to n.  Deterministic; capacity is a
    // power of two >= 3*n.
    void extend(const int32_t* c, int n) {
        if (n <= n_) return;
        if ((size_t)n * 2 > head_.size()) {
            size_t cap = 1024;
            while (cap < (size_t)n * 3) cap *= 2;
            head_.assign(cap, -1);
            prev_.assign((size_t)n, -1);
            n_ = 0;
        } else if ((size_t)prev_.size() < (size_t)n) {
            prev_.resize((size_t)n, -1);
        }
        const uint32_t mask = (uint32_t)head_.size() - 1;
        for (int e = std::max(n_, kGram - 1); e < n; ++e) {
            int32_t g[4] = {c[e - 3], c[e - 2], c[e - 1], c[e]};
            if ((g[0] | g[1] | g[2] | g[3]) < 0) {
                prev_[(size_t)e] = -1;
                continue;
            }
            const uint32_t h = hash(g) & mask;
            prev_[(size_t)e] = head_[h];
            head_[h] = e;
        }
        n_ = n;
    }

    // Longest suffix of tail[0..tn) matching an occurrence in c[0..n_) whose
    // match ends before `below`; returns next index after that occurrence
    // (candidate continuation start), or -1.  *len receives matched tokens.
    int find(const int32_t* c, const int32_t* tail, int tn, int below, int* len,
             int near = -1) const {
        *len = 0;
        if (tn < kGram || head_.empty()) return -1;
        const int32_t* g = tail + tn - kGram;
        if ((g[0] | g[1] | g[2] | g[3]) < 0) return -1;
        int best = -1;
        int e = head_[hash4(g[0], g[1], g[2], g[3]) & ((uint32_t)head_.size() - 1)];
        for (int walk = 0; e >= 0 && walk < kChain; e = prev_[(size_t)e], ++walk) {
            if (e + 1 >= n_ || e >= below) continue;
            if (std::memcmp(c + e - kGram + 1, g, kGram * sizeof(int32_t)) != 0) continue;
            int l = kGram;
            while (l < tn && l < kBack && e - l >= 0 && c[e - l] == tail[tn - 1 - l] && c[e - l] >= 0)
                ++l;
            if (l > *len || (l == *len && near >= 0 && e + 1 >= near)) {
                *len = l;
                best = e + 1;
            }
        }
        return best;
    }

    // Wave 4 3-anchor suffix lookup.  Tries the immediate suffix first (legacy
    // exact behavior).  When it finds no occurrence (for example a repeated
    // span whose last token was just edited), it retries with the 4-gram one
    // and two tokens further back and aligns the skipped tail tokens against
    // the source with a tiny substitution/insertion/deletion walk.  The
    // returned pointer is the source continuation for the next output token.
    int find_anchored(const int32_t* c, const int32_t* tail, int tn, int below, int* len,
                      int near, int anchors, int* anchor_used = nullptr) const {
        if (anchor_used) *anchor_used = 0;
        int best = find(c, tail, tn, below, len, near);
        if (best >= 0 || anchors <= 1) return best;
        *len = 0;
        const uint32_t mask = head_.empty() ? 0u : (uint32_t)head_.size() - 1;
        for (int a = 1; a < anchors && a < 3; ++a) {
            const int end = tn - 1 - a;
            if (end < kGram - 1) break;
            const int32_t* g = tail + end - kGram + 1;
            if ((g[0] | g[1] | g[2] | g[3]) < 0) continue;
            int e = head_[hash4(g[0], g[1], g[2], g[3]) & mask];
            for (int walk = 0; e >= 0 && walk < kChain; e = prev_[(size_t)e], ++walk) {
                if (e >= below || e + 1 >= n_) continue;
                if (std::memcmp(c + e - kGram + 1, g, kGram * sizeof(int32_t)) != 0) continue;
                int l = kGram;
                while (l <= end && l < kBack && e - l >= 0 && c[e - l] == tail[end - l] &&
                       c[e - l] >= 0)
                    ++l;
                int p = e + 1;
                bool ok = true;
                for (int j = end + 1; j < tn; ++j) {
                    const int32_t t = tail[j];
                    if (p < n_ && c[p] == t) { ++p; continue; }
                    if (p + 1 < n_ && c[p + 1] == t) { p += 2; continue; }
                    if (p + 2 < n_ && c[p + 2] == t) { p += 3; continue; }
                    if (p < n_) { ++p; continue; }
                    ok = false;
                    break;
                }
                if (!ok || p >= n_ || c[p] < 0) continue;
                bool better = false;
                if (l > *len) {
                    better = true;
                } else if (l == *len) {
                    if (near >= 0 && p >= near) {
                        better = (best < 0 || best < near || p < best);
                    } else if (best < 0) {
                        better = true;
                    }
                }
                if (better) {
                    *len = l;
                    best = p;
                    if (anchor_used) *anchor_used = a;
                }
            }
        }
        return best;
    }

    // Peer continuation consensus for short matches (matches DualSamDrafter's
    // conservative template rule): cap copy_n so all checked peers agree on
    // at least copy_n-1 tokens.
    int consensus_cap(const int32_t* c, const int32_t* tail, int tn, int best_pos,
                      int best_ml, int copy_n) const {
        return consensus_cap_n(c, n_, tail, tn, best_pos, best_ml, copy_n);
    }
    int consensus_cap_n(const int32_t* c, int corpus_n, const int32_t* tail, int tn,
                        int best_pos, int best_ml, int copy_n) const {
        if (best_ml > 7 || copy_n <= 3 || head_.empty()) return copy_n;
        const int32_t* g = tail + tn - kGram;
        if ((g[0] | g[1] | g[2] | g[3]) < 0) return copy_n;
        int checked = 0;
        int cap = copy_n;
        int e = head_[hash4(g[0], g[1], g[2], g[3]) & ((uint32_t)head_.size() - 1)];
        for (int walk = 0; e >= 0 && walk < 128 && checked < 3; e = prev_[(size_t)e], ++walk) {
            if (e + 1 >= corpus_n || e + 1 == best_pos || e >= tn) continue;
            if (std::memcmp(c + e - kGram + 1, g, kGram * sizeof(int32_t)) != 0) continue;
            int ml2 = kGram;
            while (ml2 < tn && ml2 < kBack && e - ml2 >= 0 && c[e - ml2] == tail[tn - 1 - ml2])
                ++ml2;
            if (ml2 < best_ml) continue;
            const int av2 = corpus_n - 1 - (e + 1);
            if (av2 < 1) continue;
            ++checked;
            const int lim = std::min(cap, av2);
            int agree = 0;
            while (agree < lim && best_pos + agree < corpus_n &&
                   c[best_pos + agree] == c[e + 1 + agree])
                ++agree;
            cap = std::min(cap, std::max(3, agree + 1));
        }
        return cap;
    }

    // Count occurrences of the 4-gram ending at tail[tn) in c[0..below).
    int occurrences(const int32_t* c, int n, const int32_t* tail, int tn, int below) const {
        if (tn < kGram || head_.empty()) return 0;
        const int32_t* g = tail + tn - kGram;
        if ((g[0] | g[1] | g[2] | g[3]) < 0) return 0;
        int cnt = 0;
        int e = head_[hash4(g[0], g[1], g[2], g[3]) & ((uint32_t)head_.size() - 1)];
        for (int walk = 0; e >= 0 && walk < kChain; e = prev_[(size_t)e], ++walk) {
            if (e + 1 >= n || e >= below) continue;
            if (std::memcmp(c + e - kGram + 1, g, kGram * sizeof(int32_t)) == 0) ++cnt;
        }
        return cnt;
    }
    static uint32_t hash(const int32_t* g) { return hash4(g[0], g[1], g[2], g[3]); }
    static uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint32_t h = 2166136261u;
        for (int32_t x : {a, b, c, d}) {
            h = (h ^ (uint32_t)x) * 16777619u;
            h ^= h >> 15;
        }
        return h;
    }

private:
    std::vector<int32_t> head_;
    std::vector<int32_t> prev_;
    int n_ = 0;
};

struct CopyStatsW11 {
    long long steps = 0, copy_steps = 0;
    long long drafts = 0, accepted = 0, whole = 0;
    long long enter_events = 0, rejected_nonwhole = 0;
    long long tokens_skipped_draft = 0;
    long long visits_productive = 0, visits_unproductive = 0;
    long long anchor_hits = 0, self_hits = 0, pred_hits = 0;
};

class CopySamW11 {
public:
    explicit CopySamW11(CopyKnobsW11 k = CopyKnobsW11{}) : k_(k) {}

    const CopyKnobsW11& knobs() const { return k_; }
    const CopyStatsW11& stats() const { return st_; }
    int width() const { return width_; }
    int fails() const { return fails_; }
    int visit_fails() const { return visit_fails_; }
    bool in_copy() const { return in_copy_; }
    bool has_pending() const { return sp_ >= 0 && mlen_ >= required_match(); }
    int pending_match() const { return mlen_; }
    int committed_len() const { return (int)c_.size(); }
    int source() const { return src_; }

    void reset() {
        c_.clear();
        ix_.clear();
        prompt_ix_.clear();
        self_ix_.clear();
        pred_ix_.clear();
        self_c_.clear();
        pred_c_.clear();
        src_len_ = 0;
        prompt_len_ = -1;
        sp_ = -1;
        mlen_ = 0;
        src_ = -1;
        near_[0] = near_[1] = near_[2] = -1;
        width_ = k_.n0;
        wide_level_ = 0;
        fails_ = 0;
        visit_fails_ = 0;
        total_acc_ = 0;
        visit_acc0_ = 0;
        visit_productive_ = false;
        idle_ = 0;
        in_copy_ = false;
        generated_ = 0;
        whole_run_ = 0;
        st_ = CopyStatsW11{};
    }

    // Optional external prediction corpus (Bonelli src=1).
    void set_prediction(const int32_t* pred, int n) {
        pred_c_.clear();
        pred_ix_.clear();
        if (pred && n > 0) {
            pred_c_.assign(pred, pred + n);
            pred_ix_.extend(pred_c_.data(), n);
        }
    }

    // Extend committed corpus incrementally from the engine's host_seq.
    // The first sync after reset() establishes the prompt corpus; later growth
    // feeds the generated-history corpus (COPY_SELF=1).
    void sync_history(const int32_t* history, int len) {
        if (!history || len <= 0) return;
        if (len < src_len_) reset();
        if (len > (int)c_.size()) {
            const int old = (int)c_.size();
            c_.insert(c_.end(), history + old, history + len);
            if (prompt_len_ < 0) {
                prompt_len_ = len;
            } else {
                const int gen_start = std::max(old, prompt_len_);
                if (len > gen_start)
                    self_c_.insert(self_c_.end(), history + gen_start, history + len);
            }
        }
        ix_.extend(c_.data(), (int)c_.size());
        if (k_.self_copy) {
            const int plen = prompt_len_ < 0 ? (int)c_.size()
                                             : std::min(prompt_len_, (int)c_.size());
            prompt_ix_.extend(c_.data(), plen);
            if (!self_c_.empty()) self_ix_.extend(self_c_.data(), (int)self_c_.size());
        }
        src_len_ = len;
        generated_ = len;
    }

    int fails_shift() const {
        if (k_.sw) return std::min(visit_fails_, 3);
        return k_.backoff ? std::min(fails_, 3) : 0;
    }
    int required_match() const {
        return std::min(k_.match << fails_shift(), CopyIndexW11::kBack);
    }
    int enter_required() const {
        return std::min(k_.enter << fails_shift(), CopyIndexW11::kBack);
    }

    // Query with history[0..total_len) (committed history + current anchor).
    // Returns copy proposal count (0 none), fills out tokens and *match_len.
    int propose(const int32_t* history_plus_anchor, int total_len,
                int32_t* out, int max_draft, int* match_len) {
        if (match_len) *match_len = 0;
        if (!history_plus_anchor || !out || max_draft <= 0 || total_len < 4) return 0;
        if (generated_ < k_.mintok) return 0;
        const int committed = (int)c_.size();
        if (committed < 5) return 0;

        int best_sp = -1, best_ml = 0, best_src = -1, best_anchor = 0;
        const int plen = prompt_len_ >= 0 ? std::min(prompt_len_, committed) : committed;

        auto consider = [&](int sp, int ml, int src, int anch) {
            if (sp < 0 || ml < CopyIndexW11::kGram) return;
            best_sp = sp;
            best_ml = ml;
            best_src = src;
            best_anchor = anch;
        };

        if (!k_.self_copy) {
            int ml = 0, anch = 0;
            const int next = ix_.find_anchored(c_.data(), history_plus_anchor, total_len,
                                               committed, &ml, near_[0], k_.anchors, &anch);
            consider(next, ml, 0, anch);
        } else {
            // Prompt corpus: fixed prefix of the combined history.
            int ml0 = 0, anch0 = 0;
            const int p0 = plen >= CopyIndexW11::kGram
                ? prompt_ix_.find_anchored(c_.data(), history_plus_anchor, total_len,
                                           plen, &ml0, near_[0], k_.anchors, &anch0)
                : -1;
            consider(p0, ml0, 0, anch0);

            // Self-generated corpus (recent tokens; skip the overlap slack).
            int ml2 = 0, anch2 = 0;
            int p2 = -1;
            const int self_n = (int)self_c_.size();
            const int self_below = self_n - k_.self_slack;
            if (self_n >= CopyIndexW11::kGram + 1 && self_below >= CopyIndexW11::kGram) {
                p2 = self_ix_.find_anchored(self_c_.data(), history_plus_anchor, total_len,
                                            self_below, &ml2, near_[2], k_.anchors, &anch2);
            }
            if (p2 >= 0 && ml2 >= CopyIndexW11::kGram) {
                bool self_ok = true;
                if (k_.self_unique) {
                    const int tn = total_len;
                    const int occ = self_ix_.occurrences(self_c_.data(), self_n, history_plus_anchor,
                                                         tn, self_below);
                    if (occ != 1) self_ok = false;
                }
                const int self_min = k_.self_match > 0 ? k_.self_match : k_.match;
                if (!self_ok) ml2 = 0;
                if (p2 >= 0 && ml2 >= std::max(CopyIndexW11::kGram, self_min)) {
                    const bool prompt_local = (best_src == 0 && near_[0] >= 0 &&
                                               best_sp >= near_[0] && best_sp - near_[0] <= 256);
                    if (ml2 > best_ml ||
                        (ml2 == best_ml && ml2 >= k_.match && best_src == 0 && !prompt_local)) {
                        best_sp = p2;
                        best_ml = ml2;
                        best_src = 2;
                        best_anchor = anch2;
                    }
                }
            }
        }

        // Prediction corpus (optional; equal matches win over prompt/self).
        if (!pred_c_.empty()) {
            int ml1 = 0, anch1 = 0;
            const int pn = (int)pred_c_.size();
            const int p1 = pred_ix_.find_anchored(pred_c_.data(), history_plus_anchor, total_len,
                                                  pn, &ml1, near_[1], k_.anchors, &anch1);
            if (p1 >= 0 && ml1 >= CopyIndexW11::kGram &&
                (best_src < 0 || ml1 > best_ml ||
                 (ml1 == best_ml && ml1 >= k_.match))) {
                best_sp = p1;
                best_ml = ml1;
                best_src = 1;
                best_anchor = anch1;
            }
        }

        if (best_sp < 0 || best_ml < CopyIndexW11::kGram) {
            sp_ = -1;
            mlen_ = 0;
            return 0;
        }

        const int32_t* src_c = (best_src == 0) ? c_.data()
                              : (best_src == 1) ? pred_c_.data()
                                                : self_c_.data();
        const int src_n = (best_src == 0) ? (k_.self_copy ? plen : committed)
                        : (best_src == 1) ? (int)pred_c_.size()
                                          : (int)self_c_.size();
        const int avail = src_n - best_sp;
        if (avail < 1) {
            sp_ = -1;
            mlen_ = 0;
            return 0;
        }
        sp_ = best_sp;
        mlen_ = best_ml;
        src_ = best_src;
        near_[best_src < 0 ? 0 : best_src] = best_sp;
        if (best_anchor > 0) ++st_.anchor_hits;
        if (best_src == 1) ++st_.pred_hits;
        if (best_src == 2) ++st_.self_hits;
        if (match_len) *match_len = best_ml;
        // Hysteresis: leave copy mode on long drought; enter only on a long
        // enough match (prevents short prose coincidences from consuming
        // speculative rows).
        int need = required_match();
        int ent = enter_required();
        if (best_src == 2) {
            const int shift = fails_shift();
            if (k_.self_match > 0) need = std::min(k_.self_match << shift, CopyIndexW11::kBack);
            if (k_.self_enter > 0) ent = std::min(k_.self_enter << shift, CopyIndexW11::kBack);
        }
        if (!in_copy_) {
            if (best_ml < std::max(need, ent)) return 0;
            in_copy_ = true;
            idle_ = 0;
            visit_acc0_ = total_acc_;
            visit_productive_ = false;
            ++st_.enter_events;
        } else {
            idle_ = 0;
        }
        if (best_ml < need) return 0;
        int eff_w = width_;
        const bool allow_wide = !k_.wide_prompt_only || best_src == 0;
        if (k_.anchor_wide && allow_wide && best_anchor > 0 && best_ml >= k_.anchor_min) {
            const int floor_w = std::min({std::max(1, k_.rows), k_.wide_max, best_ml * k_.anchor_mul});
            if (floor_w > eff_w) {
                eff_w = floor_w;
                width_ = floor_w;
            }
        }
        if (k_.match_wide && allow_wide && best_ml >= k_.match_min) {
            const int floor_w = std::min({std::max(1, k_.rows), k_.wide_max, best_ml * k_.match_mul});
            if (floor_w > eff_w) {
                eff_w = floor_w;
                width_ = floor_w;
            }
        }
        int prefill_target = 0;
        if (k_.prefill_mode && k_.wide_jump && allow_wide && best_ml >= k_.jump_min) {
            const int step1 = std::max(1, std::min(k_.wide_max, k_.wide_step1));
            prefill_target = (wide_level_ > 0) ? std::max(1, k_.wide_max) : step1;
            const int floor_w = std::min(std::max(1, k_.rows), prefill_target);
            if (floor_w > eff_w) {
                eff_w = floor_w;
                width_ = floor_w;
            }
        }
        int cap = std::min({max_draft, avail, std::max(1, k_.rows), eff_w});
        if (prefill_target > 0 && cap > prefill_target) cap = prefill_target;
        if (k_.cap_by_match && best_ml < CopyIndexW11::kBack) {
            const int mcap = best_ml * k_.cap_mul;
            if (mcap < cap) cap = mcap;
        }
        if (k_.consensus_short && best_ml <= 7) {
            const CopyIndexW11& cix = (best_src == 0)
                ? (k_.self_copy ? prompt_ix_ : ix_)
                : (best_src == 1 ? pred_ix_ : self_ix_);
            cap = std::min(cap, cix.consensus_cap_n(src_c, src_n, history_plus_anchor,
                                                    total_len, best_sp, best_ml, cap));
        }
        if (cap < 1) return 0;
        for (int i = 0; i < cap; ++i) out[i] = src_c[(size_t)best_sp + i];
        return cap;
    }

    // After a step: copy_used says whether a direct copy proposal was drafted;
    // drafts = copy rows proposed; accepted = how many of them the target
    // verifier accepted (counted beyond the anchor row, contiguous prefix).
    void report_step(bool copy_used, int drafts, int accepted) {
        ++st_.steps;
        if (copy_used) {
            ++st_.copy_steps;
            st_.drafts += drafts;
            st_.accepted += accepted;
            total_acc_ += accepted;
            idle_ = 0;
            if (!in_copy_) {
                in_copy_ = true;
                visit_acc0_ = total_acc_ - accepted;
                visit_productive_ = false;
            }
            if (!visit_productive_ && total_acc_ - visit_acc0_ >= k_.enter)
                visit_productive_ = true;
            if (accepted >= drafts && drafts > 0) {
                ++st_.whole;
                fails_ = 0;
                ++whole_run_;
                if (k_.fast_after > 0 && whole_run_ >= k_.fast_after)
                    width_ = std::max(k_.n0, k_.rows);
                else
                    width_ = std::min(2 * width_ + 1, std::max(k_.n0, k_.rows));
            } else {
                ++st_.rejected_nonwhole;
                ++fails_;
                whole_run_ = 0;
                width_ = k_.reset ? std::max(k_.n0, width_ / 2) : k_.n0;
            }
            width_ = std::max(1, std::min(width_, std::max(k_.n0, k_.rows)));
            if (k_.prefill_mode && k_.wide_jump && k_.wide_max > k_.wide_step1 &&
                drafts >= k_.wide_step1) {
                const int step1 = std::max(1, std::min(k_.wide_max, k_.wide_step1));
                const int promote_min = std::max(1, (step1 * 3) / 4);
                const int drop_below = std::max(1, step1 / 2);
                if (accepted >= drafts || accepted >= promote_min)
                    wide_level_ = 1;
                else if (accepted < drop_below)
                    wide_level_ = 0;
            }
        } else {
            ++idle_;
            whole_run_ = 0;
            if (in_copy_) {
                if (k_.sw) {
                    if (!visit_productive_) {
                        // COPY_SW (b): an unproductive visit ends at its first
                        // step without a copy; (c) doubles next visit's match.
                        visit_fails_ = std::min(visit_fails_ + 1, 3);
                        ++st_.visits_unproductive;
                        in_copy_ = false;
                    } else if (idle_ >= k_.exit) {
                        // Productive visit: relaxed exit; reset match penalty.
                        visit_fails_ = 0;
                        ++st_.visits_productive;
                        in_copy_ = false;
                    }
                } else if (idle_ >= k_.exit) {
                    in_copy_ = false;
                }
            }
        }
    }

    // Optional: after report_step, if a copy step proposed k tokens and the
    // target accepted a contiguous prefix a < k, the remaining k-a copies are
    // stale because the bonus often differs; reset source position (the next
    // step re-searches from the updated tail).
    bool copy_active() const { return in_copy_; }

    // Compatibility view of the first source's near pointer.
    int near_pos() const { return near_[0]; }

private:
    CopyKnobsW11 k_;
    CopyIndexW11 ix_;
    CopyIndexW11 prompt_ix_;
    CopyIndexW11 self_ix_;
    CopyIndexW11 pred_ix_;
    std::vector<int32_t> c_;
    std::vector<int32_t> self_c_;
    std::vector<int32_t> pred_c_;
    int src_len_ = 0;
    int prompt_len_ = -1;
    int sp_ = -1, mlen_ = 0, src_ = -1;
    int near_[3] = {-1, -1, -1};
    int width_ = 15, fails_ = 0, visit_fails_ = 0, idle_ = 0, whole_run_ = 0;
    int wide_level_ = 0;
    int total_acc_ = 0, visit_acc0_ = 0;
    bool in_copy_ = false, visit_productive_ = false;
    int generated_ = 0;
    CopyStatsW11 st_{};
};

} // namespace w11_copy
} // namespace aldrise_dsv41
