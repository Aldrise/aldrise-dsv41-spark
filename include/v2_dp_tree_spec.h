#pragma once
// Wave 72-r12 (Block C3): Exact Bottom-Up Tree-Knapsack DP Speculative Tree Builder
// for ALDRISE Engine DSV41 (B=1 solo decode, 100% lossless proposal-only).
//
// Builds a unified candidate trie (|V| <= 48) from:
//   - Primary MTP chain (using true per-step p_step[j], NOT double-decayed surv[j])
//   - Top-2 forks + up to 3-hop PCTREE continuations
//   - Dual-SAM and Slot-SAM suffix / root-rebound chains
// Deduplicates shared (parent, token) edges via noisy-OR, normalizes per-parent
// sibling probability sums <= 0.999, and solves exact bottom-up tree-knapsack DP
// over m = 1..min(16, limit+1) with 2-iteration Dinkelbach sibling-reuse pricing.
// Output is validated by tree_spec::validate_plan() for guaranteed topological &
// ancestor-mask correctness.

#include "v2_tree_spec.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace aldrise_dsv41 {
namespace dp_tree {

constexpr int kMaxTrie = 160;
constexpr int kMaxChildren = 12;
constexpr int kMaxM = tree_spec::kMaxTreeNodes; // 32

struct SamChain {
    int anchor_depth = 0; // 0 = root (merges shared prefixes automatically), >0 = primary node depth
    const int32_t* tokens = nullptr;
    int n = 0;
    int match_len = 0;
    bool unique = false;
    bool intra = false;
};

struct DpInput {
    int32_t anchor_token = 0;
    int max_nodes = kMaxM;    // min(16, limit + 1)
    int max_depth = kMaxM - 1;
    int32_t vocab = 129280;
    int32_t eos_token = -1;
    bool allow_eos = false;

    int n_mtp = 0;
    int32_t dsp[kMaxM] = {};
    float p_step[kMaxM] = {}; // per-step P(dsp[j] | prefix j-1 accepted)
    int32_t top2_tok[kMaxM] = {};
    float top2_gap[kMaxM] = {};
    int32_t fork_next[kMaxM][tree_spec::kMaxForkChain] = {};
    float fork_gap[kMaxM][tree_spec::kMaxForkChain] = {};
    // Wave 73-r15: optional runner-up continuation (o2 from query_pctree_markov,
    // zero extra RDMA) enabling deeper u10 branching on top-2 fork hops.
    int32_t fork_alt2[kMaxM][tree_spec::kMaxForkChain] = {};
    float fork_alt2_gap[kMaxM][tree_spec::kMaxForkChain] = {};
    // Wave 73-K322: full [3,2,2] Markov candidate trie inputs (all optional; -1 = unused).
    // - top3_tok[j] / top3_gap[j]: 3rd-best token at slot j (l1 - l3 gap).
    // - top3_next[j][0..1]: top-2 children of top3_tok[j] at slot j+1 (gap = l1 - l2).
    // - fork_alt2_next[j][0..1]: top-2 grandchildren of fork_alt2[j][0] at slot j+2.
    // - top3_grand[c][0..1]: top-2 depth-2 grandchildren of top3_next[0][c] (c=0,1).
    int32_t top3_tok[kMaxM] = {};
    float top3_gap[kMaxM] = {};
    int32_t top3_next[kMaxM][2] = {};
    float top3_next_gap[kMaxM] = {};
    int32_t fork_alt2_next[kMaxM][2] = {};
    float fork_alt2_next_gap[kMaxM] = {};
    int32_t top3_grand[2][2] = {};
    float top3_grand_gap[2] = {};
    float fork_gain_scale = 1.0f;
    bool enable_forks = true;
    bool enable_fork_chain = true;

    SamChain sam_chains[6] = {};
    int n_sam_chains = 0;

    float verify_ms[kMaxM + 1] = {}; // verify_ms[m] for m=1..32 (root included)
    float draft_ms = 2.9f;
    float alpha_sib = 1.0f; // MoE expert reuse discount (ms) per sibling sharing depth
    float top2_scale = 0.60f; // u11 empirical top2|miss calibration vs Wave-43 fit (1.0=legacy)
};

struct TrieNode {
    int32_t token = 0;
    int16_t parent = -1;
    int16_t depth = 0;
    uint8_t kind = tree_spec::kKindRoot;
    int16_t slot_idx = -1;
    float cond_prob = 1.0f;
    float reach_prob = 1.0f;
    uint8_t sib_flag = 0;
    int8_t n_child = 0;
    int16_t child[kMaxChildren] = {};
};

inline bool valid_tok(int32_t tok, const DpInput& inp) {
    if (tok < 0 || tok >= inp.vocab) return false;
    if (!inp.allow_eos && inp.eos_token >= 0 && tok == inp.eos_token) return false;
    return true;
}

inline tree_spec::Plan build_optimal_dp_tree(const DpInput& inp) {
    tree_spec::Plan plan{};
    const int K_max = std::clamp(inp.max_nodes, 1, kMaxM);

    TrieNode trie[kMaxTrie];
    int n_trie = 0;
    {
        TrieNode root{};
        root.token = inp.anchor_token;
        root.parent = -1;
        root.depth = 0;
        root.kind = tree_spec::kKindRoot;
        root.cond_prob = 1.0f;
        root.reach_prob = 1.0f;
        trie[n_trie++] = root;
    }

    auto add_or_merge = [&](int par, int32_t tok, float cond_p,
                            tree_spec::NodeKind kind, int16_t slot_idx) -> int {
        if (par < 0 || par >= n_trie) return -1;
        if (trie[par].depth >= inp.max_depth) return -1;
        if (!valid_tok(tok, inp)) return -1;
        const float cp = tree_spec::clampf(cond_p, 0.0f, 0.999f);
        if (cp <= 1e-4f) return -1;
        TrieNode& pn = trie[par];
        for (int i = 0; i < pn.n_child; ++i) {
            const int cid = pn.child[i];
            if (trie[cid].token == tok) {
                // Noisy-OR probability merge across agreeing proposal sources.
                const float old_p = trie[cid].cond_prob;
                trie[cid].cond_prob = 1.0f - (1.0f - old_p) * (1.0f - cp);
                return cid;
            }
        }
        if (n_trie >= kMaxTrie || pn.n_child >= kMaxChildren) return -1;
        const int id = n_trie++;
        TrieNode nd{};
        nd.token = tok;
        nd.parent = int16_t(par);
        nd.depth = int16_t(pn.depth + 1);
        nd.kind = uint8_t(kind);
        nd.slot_idx = slot_idx;
        nd.cond_prob = cp;
        trie[id] = nd;
        pn.child[pn.n_child++] = int16_t(id);
        return id;
    };

    // 1. Primary MTP chain.
    int pri_id[kMaxM];
    for (int i = 0; i < kMaxM; ++i) pri_id[i] = -1;
    const int n_mtp = std::clamp(inp.n_mtp, 0, kMaxM - 1);
    {
        int par = 0;
        for (int j = 0; j < n_mtp; ++j) {
            const int cid = add_or_merge(par, inp.dsp[j], inp.p_step[j],
                                         tree_spec::kKindPrimary, int16_t(j));
            if (cid < 0) break;
            pri_id[j] = cid;
            par = cid;
        }
    }

    // 2. Dual-SAM and Slot-SAM chains.
    for (int sc = 0; sc < inp.n_sam_chains && sc < 6; ++sc) {
        const SamChain& ch = inp.sam_chains[sc];
        if (!ch.tokens || ch.n <= 0 || ch.match_len < 3) continue;
        int cur = 0;
        if (ch.anchor_depth > 0) {
            const int idx = ch.anchor_depth - 1;
            if (idx >= n_mtp || pri_id[idx] < 0) continue;
            cur = pri_id[idx];
        }
        const float p0 = tree_spec::sam_first_prob(ch.match_len, ch.unique);
        for (int k = 0; k < ch.n; ++k) {
            const float pk = (k == 0) ? p0 : tree_spec::sam_step_prob(ch.match_len, k);
            cur = add_or_merge(cur, ch.tokens[k], pk, tree_spec::kKindSam, int16_t(k));
            if (cur < 0) break;
        }
    }

    // 3. Top-2 forks + up to 3-hop PCTREE continuations.
    if (inp.enable_forks) {
        for (int j = 0; j < n_mtp; ++j) {
            const int par = (j == 0) ? 0 : pri_id[j - 1];
            if (par < 0) break;
            const int32_t t2 = inp.top2_tok[j];
            if (!valid_tok(t2, inp) || t2 == inp.dsp[j]) continue;
            const float p1 = tree_spec::clampf(inp.p_step[j], 0.001f, 0.999f);
            const float r_cal = tree_spec::calibrate_top2_given_miss(p1, inp.top2_gap[j]) * inp.top2_scale;
            const float p_fork = (1.0f - p1) * r_cal * inp.fork_gain_scale;
            const int f0 = add_or_merge(par, t2, p_fork, tree_spec::kKindFork, int16_t(j));
            if (f0 >= 0 && inp.enable_fork_chain) {
                int cur = f0;
                for (int h = 0; h < tree_spec::kMaxForkChain; ++h) {
                    const int32_t nxt = inp.fork_next[j][h];
                    if (!valid_tok(nxt, inp)) break;
                    const float ph = tree_spec::calibrate_alt_gap(inp.fork_gap[j][h]);
                    const int nxt_id = add_or_merge(cur, nxt, ph, tree_spec::kKindForkExt, int16_t(j));
                    const int32_t alt2 = inp.fork_alt2[j][h];
                    if (nxt_id >= 0 && valid_tok(alt2, inp) && alt2 != nxt) {
                        const float r2 = tree_spec::calibrate_top2_given_miss(ph, inp.fork_alt2_gap[j][h]) * inp.top2_scale;
                        const float p_alt2 = (1.0f - ph) * r2 * inp.fork_gain_scale;
                        const int alt2_id = add_or_merge(cur, alt2, p_alt2, tree_spec::kKindForkExt, int16_t(j));
                        // Depth-2 [k=2] grandchildren under hop-0 runner-up (completes [*,2,2] on top-2 branch).
                        if (h == 0 && alt2_id >= 0) {
                            const int32_t g0 = inp.fork_alt2_next[j][0];
                            if (valid_tok(g0, inp)) {
                                const float pg0 = tree_spec::calibrate_alt_gap(inp.fork_alt2_next_gap[j]);
                                const int g0_id = add_or_merge(alt2_id, g0, pg0, tree_spec::kKindForkExt, int16_t(j));
                                const int32_t g1 = inp.fork_alt2_next[j][1];
                                if (g0_id >= 0 && valid_tok(g1, inp) && g1 != g0) {
                                    const float rg1 = tree_spec::calibrate_top2_given_miss(pg0, inp.fork_alt2_next_gap[j]) * inp.top2_scale;
                                    const float pg1 = (1.0f - pg0) * rg1 * inp.fork_gain_scale;
                                    add_or_merge(alt2_id, g1, pg1, tree_spec::kKindForkExt, int16_t(j));
                                }
                            }
                        }
                    }
                    cur = nxt_id;
                    if (cur < 0) break;
                }
            }
            // Wave 73-K322: Top-3 sibling + its [2,2] Markov continuations.
            const int32_t t3 = inp.top3_tok[j];
            if (valid_tok(t3, inp) && t3 != inp.dsp[j] && t3 != t2) {
                const float rem2 = std::max(0.0f, 1.0f - p1 - p_fork);
                const float r3 = tree_spec::clampf(
                    tree_spec::calibrate_top2_given_miss(p1, inp.top3_gap[j]) * inp.top2_scale * 0.75f,
                    0.01f, 0.65f);
                const float p3 = rem2 * r3 * inp.fork_gain_scale;
                const int f3 = add_or_merge(par, t3, p3, tree_spec::kKindFork, int16_t(j));
                if (f3 >= 0 && inp.enable_fork_chain) {
                    const int32_t c0 = inp.top3_next[j][0];
                    int c_id[2] = {-1, -1};
                    if (valid_tok(c0, inp)) {
                        const float pc0 = tree_spec::calibrate_alt_gap(inp.top3_next_gap[j]);
                        c_id[0] = add_or_merge(f3, c0, pc0, tree_spec::kKindForkExt, int16_t(j));
                        const int32_t c1 = inp.top3_next[j][1];
                        if (c_id[0] >= 0 && valid_tok(c1, inp) && c1 != c0) {
                            const float rc1 = tree_spec::calibrate_top2_given_miss(pc0, inp.top3_next_gap[j]) * inp.top2_scale;
                            const float pc1 = (1.0f - pc0) * rc1 * inp.fork_gain_scale;
                            c_id[1] = add_or_merge(f3, c1, pc1, tree_spec::kKindForkExt, int16_t(j));
                        }
                    }
                    if (j == 0) {
                        for (int ci = 0; ci < 2; ++ci) {
                            if (c_id[ci] < 0) continue;
                            const int32_t g0 = inp.top3_grand[ci][0];
                            if (!valid_tok(g0, inp)) continue;
                            const float pg0 = tree_spec::calibrate_alt_gap(inp.top3_grand_gap[ci]);
                            const int g0_id = add_or_merge(c_id[ci], g0, pg0, tree_spec::kKindForkExt, int16_t(0));
                            const int32_t g1 = inp.top3_grand[ci][1];
                            if (g0_id >= 0 && valid_tok(g1, inp) && g1 != g0) {
                                const float rg1 = tree_spec::calibrate_top2_given_miss(pg0, inp.top3_grand_gap[ci]) * inp.top2_scale;
                                const float pg1 = (1.0f - pg0) * rg1 * inp.fork_gain_scale;
                                add_or_merge(c_id[ci], g1, pg1, tree_spec::kKindForkExt, int16_t(0));
                            }
                        }
                    }
                }
            }
        }
    }

    // Normalize per-parent sibling probabilities <= 0.999, mark sibling flags, compute reach_prob.
    // Wave 73-r15 fix: preserve the highest-confidence (primary) child's calibrated cond_prob
    // untouched and scale ONLY competing siblings to fit inside residual mass (0.999 - best_p).
    // Previously scaling all children equally crushed calibrated MTP primary survival whenever a
    // heuristic SAM/fork branch disagreed at the same parent!
    for (int u = 0; u < n_trie; ++u) {
        TrieNode& nd = trie[u];
        if (nd.n_child <= 0) continue;
        int pri_c = -1, sam_c = -1, best_c = -1;
        float best_p = -1.0f;
        for (int i = 0; i < nd.n_child; ++i) {
            const int c = nd.child[i];
            if (trie[c].cond_prob > best_p) {
                best_p = trie[c].cond_prob;
                best_c = c;
            }
            if (trie[c].kind == tree_spec::kKindPrimary && pri_c < 0) pri_c = c;
            if (trie[c].kind == tree_spec::kKindSam &&
                (sam_c < 0 || trie[c].cond_prob > trie[sam_c].cond_prob)) sam_c = c;
        }
        // Wave 73-v2 fix: when an independent strong SAM chain (cond_prob >= 0.60,
        // match_len >= 5 or unique >= 4) competes with primary under the same parent
        // and their sum exceeds 0.999, share 0.95 proportionally instead of crushing
        // the runner-up down to ~0.13 (which truncated 8-12 tok SAM tails on Code/Struct).
        if (pri_c >= 0 && sam_c >= 0 && pri_c != sam_c &&
            trie[sam_c].cond_prob >= 0.60f &&
            (trie[pri_c].cond_prob + trie[sam_c].cond_prob) > 0.999f) {
            const float p_pri = tree_spec::clampf(trie[pri_c].cond_prob, 0.001f, 0.999f);
            const float p_sam = tree_spec::clampf(trie[sam_c].cond_prob, 0.001f, 0.999f);
            const float s2 = p_pri + p_sam;
            trie[pri_c].cond_prob = 0.95f * (p_pri / s2);
            trie[sam_c].cond_prob = 0.95f * (p_sam / s2);
            float sum_rest = 0.0f;
            for (int i = 0; i < nd.n_child; ++i) {
                const int c = nd.child[i];
                if (c != pri_c && c != sam_c) sum_rest += trie[c].cond_prob;
            }
            const float rem_rest = 0.049f;
            if (sum_rest > rem_rest && sum_rest > 1e-6f) {
                const float inv = rem_rest / sum_rest;
                for (int i = 0; i < nd.n_child; ++i) {
                    const int c = nd.child[i];
                    if (c != pri_c && c != sam_c) trie[c].cond_prob *= inv;
                }
            }
        } else {
            best_p = tree_spec::clampf(best_p, 0.0f, 0.999f);
            if (best_c >= 0) trie[best_c].cond_prob = best_p;
            float sum_other = 0.0f;
            for (int i = 0; i < nd.n_child; ++i) {
                const int c = nd.child[i];
                if (c != best_c) sum_other += trie[c].cond_prob;
            }
            const float rem_mass = std::max(0.0f, 0.999f - best_p);
            if (sum_other > rem_mass && sum_other > 1e-6f) {
                const float inv = rem_mass / sum_other;
                for (int i = 0; i < nd.n_child; ++i) {
                    const int c = nd.child[i];
                    if (c != best_c) trie[c].cond_prob *= inv;
                }
            }
        }
        for (int i = 0; i < nd.n_child; ++i) {
            const int c = nd.child[i];
            trie[c].reach_prob = nd.reach_prob * trie[c].cond_prob;
        }
    }
    // Wave 73-K322 fix: align sib_flag with eff_ms's depth-sharing reuse (n_sib = cnt_sel - depth_cnt).
    // Previously sib_flag was per-parent, so fork_next/top3_next (best child of a fork) got sib_flag=0
    // (0 discount) even though they share a depth with the primary spine! Mark only the highest-reach
    // node at each depth as sib_flag=0 and all depth-sharing nodes as sib_flag=1.
    {
        int best_at_depth[kMaxM + 1];
        float best_r_depth[kMaxM + 1];
        for (int d = 0; d <= kMaxM; ++d) { best_at_depth[d] = -1; best_r_depth[d] = -1.0f; }
        for (int u = 0; u < n_trie; ++u) {
            const int d = std::clamp(int(trie[u].depth), 0, kMaxM);
            if (trie[u].reach_prob > best_r_depth[d]) {
                best_r_depth[d] = trie[u].reach_prob;
                best_at_depth[d] = u;
            }
        }
        for (int u = 0; u < n_trie; ++u) {
            const int d = std::clamp(int(trie[u].depth), 0, kMaxM);
            trie[u].sib_flag = (u == 0 || u == best_at_depth[d]) ? 0 : 1;
        }
    }

    auto cost_m = [&](int m) -> float {
        if (m >= 1 && m <= kMaxM && inp.verify_ms[m] > 0.5f) return inp.verify_ms[m];
        return 20.7f + 3.25f * float(std::max(0, m - 1));
    };

    // Bottom-up exact tree-knapsack DP with 2-iteration Dinkelbach sibling-reuse pricing.
    static constexpr float kNegInf = -1e30f;
    float dp[kMaxTrie][kMaxM + 1];
    int sz[kMaxTrie];
    int8_t choice[kMaxTrie][kMaxChildren][kMaxM + 1];

    float lambda = 1.0f / std::max(1.0f, inp.draft_ms + cost_m(1));
    bool best_sel[kMaxTrie] = {};
    best_sel[0] = true;
    float best_E = 1.0f;
    float best_rate = lambda;

    for (int iter = 0; iter < 2; ++iter) {
        const float sib_bonus = lambda * std::max(0.0f, inp.alpha_sib);
        for (int u = n_trie - 1; u >= 0; --u) {
            float cur[kMaxM + 1];
            for (int k = 0; k <= K_max; ++k) cur[k] = kNegInf;
            cur[0] = 0.0f;
            cur[1] = trie[u].reach_prob + (trie[u].sib_flag ? sib_bonus : 0.0f);
            int cur_sz = 1;
            const int nc = trie[u].n_child;
            for (int ci = 0; ci < nc; ++ci) {
                const int c = trie[u].child[ci];
                const int c_sz = sz[c];
                const int next_sz = std::min(K_max, cur_sz + c_sz);
                float nxt[kMaxM + 1];
                for (int k = 0; k <= K_max; ++k) {
                    nxt[k] = kNegInf;
                    choice[u][ci][k] = 0;
                }
                nxt[0] = 0.0f;
                for (int k = 1; k <= next_sz; ++k) {
                    float bv = kNegInf;
                    int8_t bkc = 0;
                    const int kc_max = std::min(c_sz, k - 1);
                    const int kc_min = std::max(0, k - cur_sz);
                    for (int kc = kc_min; kc <= kc_max; ++kc) {
                        const float cand = cur[k - kc] + ((kc == 0) ? 0.0f : dp[c][kc]);
                        if (cand > bv) {
                            bv = cand;
                            bkc = int8_t(kc);
                        }
                    }
                    nxt[k] = bv;
                    choice[u][ci][k] = bkc;
                }
                for (int k = 0; k <= next_sz; ++k) cur[k] = nxt[k];
                cur_sz = next_sz;
            }
            sz[u] = cur_sz;
            for (int k = 0; k <= K_max; ++k) dp[u][k] = cur[k];
        }

        const int m_hi = std::min(K_max, sz[0]);
        float iter_best_rate = -1.0f;
        for (int m = 1; m <= m_hi; ++m) {
            if (dp[0][m] <= kNegInf * 0.5f) continue;
            bool sel[kMaxTrie] = {};
            int stk_u[kMaxTrie], stk_k[kMaxTrie];
            int sp = 0;
            stk_u[sp] = 0; stk_k[sp] = m; ++sp;
            while (sp > 0) {
                --sp;
                const int u = stk_u[sp];
                int rem = stk_k[sp];
                sel[u] = true;
                for (int ci = trie[u].n_child - 1; ci >= 0; --ci) {
                    const int kc = int(choice[u][ci][rem]);
                    if (kc > 0) {
                        stk_u[sp] = trie[u].child[ci];
                        stk_k[sp] = kc;
                        ++sp;
                        rem -= kc;
                    }
                }
            }
            float E = 0.0f;
            uint32_t depth_mask = 0u;
            int cnt_sel = 0;
            for (int u = 0; u < n_trie; ++u) {
                if (!sel[u]) continue;
                E += trie[u].reach_prob;
                depth_mask |= (1u << std::min(31, int(trie[u].depth)));
                ++cnt_sel;
            }
            const int depth_cnt = std::max(1, __builtin_popcount(depth_mask));
            const int n_sib = std::max(0, cnt_sel - depth_cnt);
            const float raw_eff = inp.draft_ms + cost_m(cnt_sel) -
                                  std::max(0.0f, inp.alpha_sib) * float(n_sib);
            const float floor_ms = inp.draft_ms + cost_m(depth_cnt);
            const float eff_ms = std::max(1.0f, std::max(floor_ms, raw_eff));
            const float rate = E / eff_ms;
            if (rate > iter_best_rate) iter_best_rate = rate;
            if (rate > best_rate) {
                best_rate = rate;
                best_E = E;
                std::memcpy(best_sel, sel, sizeof(best_sel));
            }
        }
        if (iter_best_rate > lambda) lambda = iter_best_rate;
    }

    // Materialize winning subtree in exact topological order (trie IDs satisfy parent < child).
    int old_to_new[kMaxTrie];
    for (int i = 0; i < kMaxTrie; ++i) old_to_new[i] = -1;
    plan.n = 0;
    for (int u = 0; u < n_trie && plan.n < K_max; ++u) {
        if (!best_sel[u]) continue;
        const int ni = plan.n++;
        old_to_new[u] = ni;
        const int np = (trie[u].parent < 0) ? -1 : old_to_new[trie[u].parent];
        tree_spec::Node& dst = plan.nodes[ni];
        dst.token = trie[u].token;
        dst.parent = int16_t(np);
        dst.depth = trie[u].depth;
        dst.kind = trie[u].kind;
        dst.cond_prob = trie[u].cond_prob;
        dst.reach_prob = trie[u].reach_prob;
        dst.slot_idx = trie[u].slot_idx;

        plan.tokens[ni] = dst.token;
        plan.parent[ni] = int16_t(np);
        plan.positions_rel[ni] = dst.depth;
        if (ni == 0) {
            plan.anc_mask[0] = 1ull;
            plan.anc_mask_hi[0] = 0ull;
        } else {
            plan.anc_mask[ni] = plan.anc_mask[np] | (ni < 64 ? (1ull << ni) : 0ull);
            plan.anc_mask_hi[ni] = plan.anc_mask_hi[np] | (ni >= 64 ? (1ull << (ni - 64)) : 0ull);
        }
        if (dst.depth > plan.max_depth) plan.max_depth = dst.depth;
        if (dst.kind == tree_spec::kKindPrimary) plan.primary_len++;
        else if (dst.kind == tree_spec::kKindFork) plan.num_forks++;
        else if (dst.kind == tree_spec::kKindForkExt) plan.num_fork_ext++;
        else if (dst.kind == tree_spec::kKindSam) { plan.sam_len++; plan.sam_used = true; }
    }
    plan.expected_tokens = best_E;
    plan.verify_ms = cost_m(plan.n);
    plan.draft_ms = inp.draft_ms;
    plan.expected_tok_per_ms = best_rate;

    tree_spec::Config vcfg{};
    vcfg.max_nodes = K_max;
    vcfg.max_depth = inp.max_depth;
    vcfg.vocab = inp.vocab;
    vcfg.eos_token = inp.eos_token;
    vcfg.allow_eos = inp.allow_eos;
    vcfg.anchor_token = inp.anchor_token;
    if (!tree_spec::validate_plan(plan, vcfg, 0, inp.anchor_token)) {
        // Safe fallback: root-only plan (never corrupts target verification).
        plan = tree_spec::Plan{};
        plan.n = 1;
        plan.tokens[0] = inp.anchor_token;
        plan.parent[0] = -1;
        plan.positions_rel[0] = 0;
        plan.anc_mask[0] = 1ull;
        plan.anc_mask_hi[0] = 0ull;
        plan.nodes[0].token = inp.anchor_token;
        plan.nodes[0].parent = -1;
        plan.nodes[0].depth = 0;
        plan.expected_tokens = 1.0f;
        plan.verify_ms = cost_m(1);
        plan.draft_ms = inp.draft_ms;
        plan.expected_tok_per_ms = 1.0f / std::max(1.0f, inp.draft_ms + plan.verify_ms);
    }
    return plan;
}

} // namespace dp_tree
} // namespace aldrise_dsv41
