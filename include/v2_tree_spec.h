// SPDX-License-Identifier: Apache-2.0
// Wave 43C — Lossless cost-aware speculative verification tree builder + Slot-SAM merger
// for ALDRISE Engine DSV41 (GB10 sm_121a, B=1 solo decode).
//
// Inputs:
//   * DSpark order-2/3 MTP proposal: per-slot top-1, top-2, fork continuation
//     chains (next1..next3) and calibrated confidence / logit gap
//     (the existing DraftOut fields returned by dspark_drafter.cu).
//   * Optional Slot-SAM path (v2_slot_sam.h) of literal target-vocab tokens.
//   * A measured GB10 verify cost model verify_ms[M] with a sibling-fork
//     discount for nodes sharing a sequence position (MoE expert reuse).
//
// Output:
//   * A topologically ordered tree (parent[i] < i) in the exact layout of
//     DeviceStepState: tokens, parent[], depth/position, 64-bit anc_mask /
//     anc_mask_hi, plus expected accepted tokens and projected tok/ms.
//
// The builder is host-only, deterministic, and proposal-only: the target
// verifier always remains the sole authority over accepted tokens, so every
// tree it constructs is 100% lossless greedy-exact (0 divergence vs M=1).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace aldrise_dsv41 {
namespace tree_spec {

constexpr int kMaxTreeNodes = 32; // <= MAX_VERIFY_ROWS (DSV41; anc_mask is 64-bit)
constexpr int kMaxMtpSlots = 32;  // up to 2x DSPARK_MAX_BLOCK (CHAIN2)
constexpr int kMaxForkChain = 3;  // DSpark FORK_DEPTH

enum NodeKind : uint8_t {
    kKindRoot = 0,
    kKindPrimary = 1,
    kKindFork = 2,     // top-2 sibling at same depth as a primary node
    kKindForkExt = 3,  // continuation of a top-2 fork (Markov next1..next3)
    kKindSam = 4,      // Slot-SAM path token
};

struct MtpSlotInfo {
    int32_t tok1 = -1; // primary draft token at position anchor+depth
    int32_t tok2 = -1; // runner-up token at same position
    int32_t alt_next[kMaxForkChain] = {-1, -1, -1}; // continuation of top-2 path
    float conf = 0.0f; // sigmoid confidence (top1 probability proxy)
    float gap = 0.0f;  // raw top1 - top2 logit gap
    float alt_gap[kMaxForkChain] = {0.0f, 0.0f, 0.0f}; // gap on fork continuation
};

struct MtpProposal {
    int n = 0; // valid slots (<= min(kMaxMtpSlots, 15))
    MtpSlotInfo slot[kMaxMtpSlots];
};

struct SamProposal {
    const int32_t* tokens = nullptr;
    int n = 0;          // available literal tokens (<= kMaxTreeNodes)
    int match_len = 0;  // context match length (events/tokens)
    bool unique = false;
    bool intra = false; // intra-generation vs external corpus
};

struct CostModel {
    // verify_ms[m] = measured Spark 4 GB10 verify wall time with m tree
    // nodes (root included). Index 0 unused; <=0 entries fall back to linear.
    float verify_ms[kMaxTreeNodes + 1] = {
        0.0f, 19.50f, 22.50f, 25.00f, 27.30f, 29.50f, 31.70f, 33.90f,
        36.10f, 38.30f, 40.30f, 42.30f, 44.30f, 46.20f, 48.10f, 50.00f, 51.80f,
        53.30f, 54.80f, 56.30f, 57.80f, 59.30f, 60.80f, 62.30f, 63.80f,
        65.30f, 66.80f, 68.30f, 69.80f, 71.30f, 72.80f, 74.30f, 75.80f
    };
    float fallback_base_ms = 20.7f;
    float fallback_row_ms = 3.25f;
    // Cost of a sibling row sharing a sequence position with an existing row
    // (MoE expert overlap) as a fraction of a new-depth row. Spark 4 route
    // benchmark: 5/6 sibling expert overlap -> ~1 new expert vs 4 (0.25);
    // 0.30 includes fork-chain tile overhead (measured 0.25-0.50).
    float fork_cost_fraction = 0.30f;
    float draft_ms = 2.9f;
    float sam_ms = 0.0f;

    float verify_cost(int m) const {
        if (m <= 0) return 0.0f;
        if (m <= kMaxTreeNodes && verify_ms[m] > 0.0f) return verify_ms[m];
        return fallback_base_ms + float(std::max(0, m - 1)) * fallback_row_ms;
    }
    float add_cost(int m_before, bool shares_position) const {
        const float delta = verify_cost(m_before + 1) - verify_cost(m_before);
        const float d = delta > 0.0f ? delta : fallback_row_ms;
        return shares_position ? d * fork_cost_fraction : d;
    }
};

struct Config {
    int max_nodes = kMaxTreeNodes;
    int max_depth = kMaxTreeNodes - 1;
    bool enable_mtp = true;
    bool enable_fork = true;
    bool enable_fork_chain = true;
    bool enable_sam = true;
    int sam_min_match = 3;
    int sam_max_take = 14;
    float min_node_prob = 0.012f;   // minimum expected accepted mass of a new node
    float rate_eps = 1e-5f;
    float sam_first_prob_scale = 1.0f;
    float sam_intra_scale = 1.0f;
    int32_t vocab = 129280;
    int32_t eos_token = -1;
    bool allow_eos = false;
    int32_t anchor_token = 0; // filled into plan.tokens[0]
};

// ---------------------------------------------------------------------------
// Calibrated probability model (matches include/draft_width.h logistic fits,
// clamped to avoid degenerate probabilities).
// ---------------------------------------------------------------------------
inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float calibrate_top1(float conf, float gap) {
    const double c = clampf(conf, 0.000001f, 0.999999f);
    const double g = clampf(gap, 0.0f, 10.0f);
    const double l = std::log(c / (1.0 - c));
    const double q = 1.0 / (1.0 + std::exp(1.175 - 0.4846 * l - 0.5894 * g));
    return clampf(float(q), 0.0005f, 0.9999f);
}

inline float calibrate_top2_given_miss(float conf, float gap) {
    const double c = clampf(conf, 0.000001f, 0.999999f);
    const double g = clampf(gap, 0.0f, 10.0f);
    const double l = std::log(c / (1.0 - c));
    const double r = 1.0 / (1.0 + std::exp(0.3907 - 0.6926 * l + 0.1561 * g));
    return clampf(float(r), 0.001f, 0.999f);
}

inline float calibrate_alt_gap(float gap) {
    const double g = clampf(gap, 0.0f, 10.0f);
    const float q = float(1.0 / (1.0 + std::exp(0.9 - 0.59 * g)));
    return clampf(q, 0.02f, 0.985f);
}

inline float sam_first_prob(int match_len, bool unique) {
    float p;
    if (match_len >= 9) p = 0.92f;
    else if (match_len == 8) p = 0.86f;
    else if (match_len == 7) p = 0.80f;
    else if (match_len == 6) p = 0.72f;
    else if (match_len == 5) p = 0.62f;
    else if (match_len == 4) p = 0.50f;
    else if (match_len == 3) p = 0.35f;
    else p = 0.15f;
    if (!unique) p *= 0.82f;
    return p;
}

inline float sam_step_prob(int match_len, int idx) {
    if (idx == 0) return 1.0f; // replaced by sam_first_prob by caller
    if (match_len >= 8) return 0.90f;
    if (match_len >= 6) return 0.82f;
    if (match_len >= 4) return 0.72f;
    return 0.60f;
}

struct Node {
    int32_t token = 0;
    int16_t parent = -1;
    int16_t depth = 0;
    uint8_t kind = kKindRoot;
    float cond_prob = 1.0f; // P(target chooses this node | parent reached)
    float reach_prob = 1.0f; // product along path = P(node accepted)
    int16_t slot_idx = -1;   // MTP slot (or SAM index) provenance
};

struct Plan {
    Node nodes[kMaxTreeNodes];
    int n = 0;
    // Ready-to-copy arrays matching DeviceStepState / add_tree_child().
    int32_t tokens[kMaxTreeNodes] = {};
    int16_t parent[kMaxTreeNodes] = {};
    int16_t positions_rel[kMaxTreeNodes] = {};
    uint64_t anc_mask[kMaxTreeNodes] = {};
    uint64_t anc_mask_hi[kMaxTreeNodes] = {};

    float expected_tokens = 1.0f; // 1 + sum reach_prob(non-root)
    float verify_ms = 0.0f;
    float draft_ms = 0.0f;
    float expected_tok_per_ms = 0.0f;

    int primary_len = 0;
    int num_forks = 0;
    int num_fork_ext = 0;
    int sam_len = 0;
    bool sam_used = false;
    int sam_matched = 0;
    int max_depth = 0;
    // Baseline (linear primary width at same M) expected rate for A/B.
    float linear_baseline_rate = 0.0f;
    int linear_baseline_primary = 0;
};

struct Candidate {
    int parent = -1;
    int32_t token = -1;
    NodeKind kind = kKindPrimary;
    float cond_prob = 0.0f;
    int depth = 0;
    bool shares_position = false;
    float delta_e = 0.0f;
    float delta_cost = 0.0f;
    float score = 0.0f;
    int src = 0; // 0 main, 1 fork root, 2 fork ext, 3 sam
    int slot = -1;
    int ext = 0;
};

inline bool token_valid(int32_t tok, const Config& cfg) {
    if (tok < 0 || tok >= cfg.vocab) return false;
    if (!cfg.allow_eos && cfg.eos_token >= 0 && tok == cfg.eos_token) return false;
    return true;
}

inline int find_child(const Node* nodes, int n, int parent, int32_t token) {
    for (int i = parent + 1; i < n; ++i) {
        if (nodes[i].parent == parent && nodes[i].token == token) return i;
    }
    return -1;
}

inline float children_prob_sum(const Node* nodes, int n, int parent) {
    float s = 0.0f;
    for (int i = parent + 1; i < n; ++i) {
        if (nodes[i].parent == parent) s += nodes[i].cond_prob;
    }
    return s;
}

// Build the expected-tok/ms optimal tree greedily (exact rate-improvement rule).
inline Plan build_plan(const MtpProposal& mtp, const SamProposal* sam,
                       const CostModel& cost, const Config& cfg) {
    Plan plan;
    Node* nodes = plan.nodes;
    int M = 1;
    nodes[0] = Node{};
    nodes[0].token = cfg.anchor_token;
    nodes[0].parent = -1;
    nodes[0].depth = 0;
    nodes[0].kind = kKindRoot;
    nodes[0].cond_prob = 1.0f;
    nodes[0].reach_prob = 1.0f;

    const int max_nodes = std::max(1, std::min(cfg.max_nodes, kMaxTreeNodes));
    const int mtp_n = cfg.enable_mtp ? std::max(0, std::min(mtp.n, kMaxMtpSlots)) : 0;

    // Provenance tracking.
    int prim_node[kMaxMtpSlots];
    for (int i = 0; i < kMaxMtpSlots; ++i) prim_node[i] = -1;
    int fork_node[kMaxMtpSlots], fork_tail[kMaxMtpSlots], fork_ext_n[kMaxMtpSlots];
    for (int i = 0; i < kMaxMtpSlots; ++i) {
        fork_node[i] = -1;
        fork_tail[i] = -1;
        fork_ext_n[i] = 0;
    }
    int p_len = 0; // number of primary nodes adopted (depth 1..p_len)
    float total_cost = cost.verify_cost(1);
    float expected = 1.0f;

    const int sam_cap = (sam && cfg.enable_sam)
                            ? std::max(0, std::min({sam->n, cfg.sam_max_take, max_nodes - 1}))
                            : 0;
    const bool sam_ok = sam && cfg.enable_sam && sam->tokens && sam_cap > 0 &&
                        sam->match_len >= cfg.sam_min_match;

    auto node_at_depth_exists = [&](int depth) {
        for (int i = 1; i < M; ++i)
            if (nodes[i].depth == depth) return true;
        return false;
    };

    // Free normalization: adopt existing children along primary / fork chains.
    auto normalize = [&]() {
        bool changed = true;
        while (changed) {
            changed = false;
            // Primary chain merge.
            while (p_len < mtp_n) {
                const int parent = (p_len == 0) ? 0 : prim_node[p_len - 1];
                if (parent < 0) break;
                const int32_t tok = mtp.slot[p_len].tok1;
                if (!token_valid(tok, cfg)) break;
                const int c = find_child(nodes, M, parent, tok);
                if (c < 0) break;
                prim_node[p_len] = c;
                nodes[c].slot_idx = int16_t(p_len);
                ++p_len;
                changed = true;
            }
            for (int i = 0; i < p_len; ++i) {
                const int parent = (i == 0) ? 0 : prim_node[i - 1];
                if (fork_node[i] < 0) {
                    const int32_t tok2 = mtp.slot[i].tok2;
                    if (tok2 < 0 || tok2 == mtp.slot[i].tok1 || !token_valid(tok2, cfg))
                        continue;
                    const int c = find_child(nodes, M, parent, tok2);
                    if (c >= 0) {
                        fork_node[i] = c;
                        fork_tail[i] = c;
                        fork_ext_n[i] = 0;
                        changed = true;
                    }
                }
                if (fork_tail[i] >= 0 && cfg.enable_fork_chain) {
                    while (fork_ext_n[i] < kMaxForkChain) {
                        const int32_t tok = mtp.slot[i].alt_next[fork_ext_n[i]];
                        if (!token_valid(tok, cfg)) break;
                        const int c = find_child(nodes, M, fork_tail[i], tok);
                        if (c < 0) break;
                        fork_tail[i] = c;
                        ++fork_ext_n[i];
                        changed = true;
                    }
                }
            }
        }
    };

    auto collect = [&](std::array<Candidate, 48>& cands, int& nc) {
        nc = 0;
        const float rate = expected / std::max(total_cost, 1e-6f);
        auto push_cand = [&](int parent, int32_t tok, NodeKind kind, float cond,
                             int src, int slot, int ext) {
            if (nc >= (int)cands.size()) return;
            if (parent < 0 || parent >= M) return;
            if (!token_valid(tok, cfg)) return;
            if (find_child(nodes, M, parent, tok) >= 0) return; // would merge
            const int depth = int(nodes[parent].depth) + 1;
            if (depth > cfg.max_depth) return;
            float used = children_prob_sum(nodes, M, parent);
            float remaining = std::max(0.001f, 1.0f - used);
            cond = clampf(cond, 0.0f, remaining);
            if (cond <= 0.0005f) return;
            const bool shares = node_at_depth_exists(depth);
            const float de = nodes[parent].reach_prob * cond;
            if (de < cfg.min_node_prob) return;
            const float dc = cost.add_cost(M, shares);
            if (dc <= 0.0f) return;
            if (de <= (rate + cfg.rate_eps) * dc) return;
            Candidate c;
            c.parent = parent;
            c.token = tok;
            c.kind = kind;
            c.cond_prob = cond;
            c.depth = depth;
            c.shares_position = shares;
            c.delta_e = de;
            c.delta_cost = dc;
            c.score = de / dc;
            c.src = src;
            c.slot = slot;
            c.ext = ext;
            cands[(size_t)nc++] = c;
        };

        // 1. MTP primary next token.
        if (p_len < mtp_n) {
            const int parent = (p_len == 0) ? 0 : prim_node[p_len - 1];
            const MtpSlotInfo& slot = mtp.slot[p_len];
            const float conf = slot.conf > 0.0f ? slot.conf : 0.5f;
            const float q = calibrate_top1(conf, slot.gap);
            push_cand(parent, slot.tok1, kKindPrimary, q, 0, p_len, 0);
        }

        // 2. Top-2 sibling at every adopted primary slot.
        if (cfg.enable_fork) {
            for (int i = 0; i < p_len; ++i) {
                if (fork_node[i] >= 0) continue;
                const MtpSlotInfo& slot = mtp.slot[i];
                if (slot.tok2 < 0 || slot.tok2 == slot.tok1) continue;
                const int parent = (i == 0) ? 0 : prim_node[i - 1];
                const float conf = slot.conf > 0.0f ? slot.conf : 0.5f;
                const float q = calibrate_top1(conf, slot.gap);
                const float r = calibrate_top2_given_miss(conf, slot.gap);
                const float cond = (1.0f - q) * r;
                push_cand(parent, slot.tok2, kKindFork, cond, 1, i, 0);
            }
        }

        // 3. Fork continuation tokens (Markov next1..next3).
        if (cfg.enable_fork && cfg.enable_fork_chain) {
            for (int i = 0; i < p_len; ++i) {
                if (fork_tail[i] < 0 || fork_node[i] < 0) continue;
                const int ext = fork_ext_n[i];
                if (ext >= kMaxForkChain) continue;
                const MtpSlotInfo& slot = mtp.slot[i];
                const int32_t tok = slot.alt_next[ext];
                if (!token_valid(tok, cfg)) continue;
                const float cond = calibrate_alt_gap(slot.alt_gap[ext]);
                push_cand(fork_tail[i], tok, kKindForkExt, cond, 2, i, ext);
            }
        }

        // 4. Slot-SAM path: attach at deepest tree prefix already present.
        if (sam_ok) {
            int cur = 0;
            int matched = 0;
            const int limit = sam_cap;
            while (matched < limit) {
                const int32_t tok = sam->tokens[matched];
                const int c = find_child(nodes, M, cur, tok);
                if (c < 0) break;
                cur = c;
                ++matched;
            }
            if (matched < limit) {
                const int32_t tok = sam->tokens[matched];
                float cond = (matched == 0)
                                 ? sam_first_prob(sam->match_len, sam->unique) *
                                       cfg.sam_first_prob_scale *
                                       (sam->intra ? cfg.sam_intra_scale : 1.0f)
                                 : sam_step_prob(sam->match_len, matched);
                push_cand(cur, tok, kKindSam, cond, 3, matched, 0);
            }
        }
    };

    std::array<Candidate, 48> cands;
    while (M < max_nodes) {
        normalize();
        int nc = 0;
        collect(cands, nc);
        if (nc <= 0) break;
        int best = 0;
        for (int i = 1; i < nc; ++i) {
            if (cands[(size_t)i].score > cands[(size_t)best].score) best = i;
        }
        const Candidate& c = cands[(size_t)best];
        if (M >= max_nodes) break;
        const int idx = M++;
        Node& nd = nodes[idx];
        nd.token = c.token;
        nd.parent = int16_t(c.parent);
        nd.depth = int16_t(c.depth);
        nd.kind = uint8_t(c.kind);
        nd.cond_prob = c.cond_prob;
        nd.reach_prob = c.delta_e;
        nd.slot_idx = int16_t(c.slot);
        expected += c.delta_e;
        total_cost += c.delta_cost;
        if (c.src == 0) {
            prim_node[c.slot] = idx;
            if (c.slot == p_len) ++p_len;
        } else if (c.src == 1) {
            fork_node[c.slot] = idx;
            fork_tail[c.slot] = idx;
            fork_ext_n[c.slot] = 0;
        } else if (c.src == 2) {
            fork_tail[c.slot] = idx;
            ++fork_ext_n[c.slot];
        }
    }
    // One final normalize pass so primary adoption reflects merged SAM nodes.
    normalize();
    while (p_len < mtp_n) {
        // Primary tokens were not all added (rate-pruned): stop chain count.
        break;
    }

    // Populate Plan.
    plan.n = M;
    for (int i = 0; i < M; ++i) {
        plan.tokens[i] = nodes[i].token;
        plan.parent[i] = nodes[i].parent;
        plan.positions_rel[i] = nodes[i].depth;
        if (i == 0) {
            plan.anc_mask[i] = 1ull;
            plan.anc_mask_hi[i] = 0ull;
        } else {
            const int p = nodes[i].parent;
            plan.anc_mask[i] = plan.anc_mask[p] | (i < 64 ? (1ull << i) : 0ull);
            plan.anc_mask_hi[i] =
                plan.anc_mask_hi[p] | (i >= 64 ? (1ull << (i - 64)) : 0ull);
        }
    }
    plan.expected_tokens = expected;
    plan.verify_ms = total_cost;
    plan.primary_len = p_len;
    plan.max_depth = 0;
    plan.num_forks = 0;
    plan.num_fork_ext = 0;
    plan.sam_len = 0;
    plan.sam_used = false;
    plan.sam_matched = 0;
    bool sam_first = true;
    for (int i = 1; i < M; ++i) {
        if (nodes[i].kind == kKindFork) ++plan.num_forks;
        if (nodes[i].kind == kKindForkExt) ++plan.num_fork_ext;
        if (nodes[i].kind == kKindSam) {
            ++plan.sam_len;
            plan.sam_used = true;
            if (sam_first) {
                plan.sam_matched = int(nodes[i].slot_idx);
                sam_first = false;
            }
        }
        plan.max_depth = std::max(plan.max_depth, int(nodes[i].depth));
    }
    plan.draft_ms = cost.draft_ms + (plan.sam_used ? cost.sam_ms : 0.0f);
    plan.expected_tok_per_ms =
        plan.expected_tokens / std::max(plan.draft_ms + plan.verify_ms, 1e-6f);

    // Linear-primary baseline at the same primary width (no forks/SAM).
    {
        const int lp = std::min(mtp_n, std::max(0, max_nodes - 1));
        double eb = 1.0, reach = 1.0;
        int used = 0;
        for (int i = 0; i < lp; ++i) {
            if (!token_valid(mtp.slot[i].tok1, cfg)) break;
            const float conf = mtp.slot[i].conf > 0.0f ? mtp.slot[i].conf : 0.5f;
            const float q = calibrate_top1(conf, mtp.slot[i].gap);
            reach *= q;
            eb += reach;
            used = i + 1;
        }
        const int mb = 1 + used;
        plan.linear_baseline_primary = used;
        plan.linear_baseline_rate =
            float(eb) / std::max(cost.draft_ms + cost.verify_cost(mb), 1e-6f);
    }
    return plan;
}

// Convenience overload with an empty SAM proposal.
inline Plan build_plan(const MtpProposal& mtp, const CostModel& cost, const Config& cfg) {
    return build_plan(mtp, nullptr, cost, cfg);
}

// ---------------------------------------------------------------------------
// Validation: exact tree topology + DeviceStepState ancestry closure.
// ---------------------------------------------------------------------------
inline bool validate_plan(const Plan& plan, const Config& cfg, int anchor_pos,
                          int32_t anchor_token, const char** why = nullptr) {
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    if (plan.n < 1 || plan.n > kMaxTreeNodes) return fail("bad node count");
    if (plan.tokens[0] != anchor_token) return fail("root token mismatch");
    if (plan.parent[0] != -1) return fail("root parent != -1");
    if (plan.positions_rel[0] != 0) return fail("root depth != 0");
    if (plan.anc_mask[0] != 1ull || plan.anc_mask_hi[0] != 0ull)
        return fail("root anc mask");
    for (int i = 1; i < plan.n; ++i) {
        const int p = plan.parent[i];
        if (p < 0 || p >= i) return fail("parent must satisfy 0 <= parent < i");
        if (plan.positions_rel[i] != plan.positions_rel[p] + 1)
            return fail("depth != parent depth + 1");
        if (anchor_pos >= 0 && plan.positions_rel[i] > cfg.max_depth)
            return fail("depth exceeds max_depth");
        if (plan.tokens[i] < 0 || plan.tokens[i] >= cfg.vocab)
            return fail("token out of vocab");
        if (!cfg.allow_eos && cfg.eos_token >= 0 && plan.tokens[i] == cfg.eos_token)
            return fail("eos token in tree");
        // Duplicate sibling tokens are forbidden.
        for (int j = p + 1; j < i; ++j) {
            if (plan.parent[j] == p && plan.tokens[j] == plan.tokens[i])
                return fail("duplicate sibling token");
        }
        const uint64_t lo = plan.anc_mask[p] | (i < 64 ? (1ull << i) : 0ull);
        const uint64_t hi = plan.anc_mask_hi[p] | (i >= 64 ? (1ull << (i - 64)) : 0ull);
        if (plan.anc_mask[i] != lo || plan.anc_mask_hi[i] != hi)
            return fail("anc_mask closure mismatch");
        // Every ancestor bit must be an ancestor in the parent chain.
        uint64_t expect_lo = 0, expect_hi = 0;
        for (int a = i; a >= 0; a = plan.parent[a]) {
            if (a < 64) expect_lo |= 1ull << a;
            else expect_hi |= 1ull << (a - 64);
        }
        if (plan.anc_mask[i] != expect_lo || plan.anc_mask_hi[i] != expect_hi)
            return fail("anc_mask transitive closure mismatch");
    }
    return true;
}

// ---------------------------------------------------------------------------
// Exact greedy acceptance walk (mirrors engine_tp3 decode_loop step 4).
// target_top1(row) returns the target's exact greedy token at tree row `row`.
// Returns accepted row IDs (starting root) and accepts count.
// ---------------------------------------------------------------------------
template <class TargetFn>
inline int greedy_walk_const(const Plan& plan, int32_t anchor_token, TargetFn&& target_top1,
                             int32_t* out_tokens, int* out_row_ids, int cap) {
    int accepted = 0;
    int cur = 0;
    out_row_ids[accepted] = 0;
    out_tokens[accepted] = anchor_token;
    ++accepted;
    while (accepted < cap) {
        const int32_t tgt = target_top1(cur);
        int next = -1;
        for (int c = cur + 1; c < plan.n; ++c) {
            if (plan.parent[c] == cur && plan.tokens[c] == tgt) {
                next = c;
                break;
            }
        }
        if (next < 0) {
            // Bonus target token at the terminal row becomes the next anchor.
            out_tokens[accepted] = tgt;
            break;
        }
        cur = next;
        out_row_ids[accepted] = cur;
        out_tokens[accepted] = plan.tokens[cur];
        ++accepted;
    }
    return accepted;
}

} // namespace tree_spec
} // namespace aldrise_dsv41
