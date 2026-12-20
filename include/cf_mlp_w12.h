#pragma once
// Wave 12-B: Bonelli-style CF-MLP confidence calibration + ratio spec gate.
//
// Loads cfmlp_1214_w1g.bin (env DSV41_CF_MLP=<path>, fallback DSGB10_CF_MLP)
// when present. The file is 5,536 bytes = 1,384 fp32 words:
//   mu[15], sd[15], w1[64*15], b1[64], w2[5*64], b2[5], a[5]
// matching dspark::kCfWords / cf_mlp_kernel in
// wave11_decode_gap/bonelli_ref/base/dspark.cu + waves 1..4 patches.
//
// Per depth j = 0..4 the raw feature vector is
//   raw[j]      = shipped confidence logit c[j]
//                 (= pre-sigmoid [hx_j, emb_j] . confidence_proj, NOT sigmoid(c))
//   raw[5 + j]  = top1 margin M - S2 over the full vocabulary biased logits
//   raw[10 + j] = log p_top1 = -log(sum_v exp(dl[j][v] - M))
// normalized as x = (raw - mu) / sd, one 64-wide ReLU hidden layer, then a
// residual logit  lg[j] = a[j] * c[j] + out[j].
// Depths past the MLP (j = 5..nd-1, i.e. the 7-row pass) use the shipped
// logit scaled affine: lg[j] = tail_a * c[j] + tail_b (DSGB10_CF_TAIL).
// Coupled Gumbel sessions apply lg = couple_a * lg + couple_b
// (DSGB10_GCOUPLE_CF); greedy / uncoupled sessions keep the logit bit-for-bit.
// Survival is cumulative: survival[j] = prod_{k <= j} sigmoid(lg[k]).
//
// Ratio spec gate (k_spec_next, --spec-gate ratio):
//   pick n in [0, maxk] maximizing (1 + sum_{j < n} survival[j]) / step_ms[n]
//   where the step verifies 1 + n rows and step_ms has 1 + maxk entries
//   (Bonelli Wave4 default table is exposed as default_step_ms()).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace aldrise_dsv41::decode_w12 {

struct CfMlpW12 {
    static constexpr int kD = 5;       // depths covered by the MLP (kCfD)
    static constexpr int kIn = 15;     // 3 * kD
    static constexpr int kHid = 64;
    static constexpr int kWords =
        2 * kIn + kHid * kIn + kHid + kD * kHid + kD + kD;  // 1384
    static constexpr int kDraft = 15;  // active max draft slots (stock 7, B15 overlay 15)
    static constexpr int kMaxRows = 16; // step_ms[0..15] -> n <= 15 (M = 1..16)

    bool loaded = false;
    float w[kWords] = {};
    // Wave4 calibrated CF_TAIL (start-1214.sh.example: DSGB10_CF_TAIL=0.4822,0.3362)
    // and GCOUPLE_CF affine (only used when `coupled == true`).
    float tail_a = 0.4822f;
    float tail_b = 0.3362f;
    float couple_a = 1.0f;
    float couple_b = 0.0f;
    uint32_t hash = 0; // FNV-1a of the 5,536 file bytes (Bonelli spec.cu style)

    // ---- env parsing helpers -------------------------------------------------
    static bool parse_ab(const char* s, float* a, float* b) {
        if (!s || !*s) return false;
        float x = 0.f, y = 0.f;
        if (std::sscanf(s, "%f,%f", &x, &y) != 2) return false;
        if (a) *a = x;
        if (b) *b = y;
        return true;
    }

    static uint32_t fnv1a(const uint8_t* p, size_t n) {
        uint32_t h = 2166136261u;
        for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 16777619u;
        return h;
    }

    bool load_file(const char* path) {
        loaded = false;
        if (!path || !*path) return false;
        std::string p = path;
        if (p.rfind("~/", 0) == 0 && std::getenv("HOME"))
            p = std::string(std::getenv("HOME")) + p.substr(1);
        FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) return false;
        float tmp[kWords];
        const size_t n = std::fread(tmp, sizeof(float), kWords, f);
        std::fclose(f);
        if (n != static_cast<size_t>(kWords)) return false;
        std::memcpy(w, tmp, sizeof(tmp));
        hash = fnv1a(reinterpret_cast<const uint8_t*>(w), sizeof(w));
        loaded = true;
        // Optional env overrides (same names as Bonelli / DSV41 aliases).
        float a = 1.f, b = 0.f;
        if (parse_ab(std::getenv("DSV41_CF_TAIL"), &a, &b) ||
            parse_ab(std::getenv("DSGB10_CF_TAIL"), &a, &b)) {
            tail_a = a;
            tail_b = b;
        }
        if (parse_ab(std::getenv("DSV41_GCOUPLE_CF"), &a, &b) ||
            parse_ab(std::getenv("DSGB10_GCOUPLE_CF"), &a, &b)) {
            couple_a = a;
            couple_b = b;
        }
        return true;
    }

    // Loads from DSV41_CF_MLP (fallback DSGB10_CF_MLP). Returns loaded flag.
    // Numeric "1" resolves $HOME/cfmlp_1214_w1g.bin for numeric-only env filters.
    bool load_env() {
        const char* hot = std::getenv("DSV41_CF_MLP_HOT");
        if (hot && *hot) return load_file(hot);
        const char* path = std::getenv("DSV41_CF_MLP");
        if (!path || !*path) path = std::getenv("DSGB10_CF_MLP");
        if (!path || !*path) return false;
        if (path[0] == '0' && path[1] == '\0') return false;
        if (path[0] == '1' && path[1] == '\0') {
            const char* home = std::getenv("HOME");
            if (home && *home) {
                char buf[512];
                std::snprintf(buf, sizeof(buf), "%s/cfmlp_1214_w1g.bin", home);
                if (load_file(buf)) return true;
            }
            return load_file("/home/btgs_spark/cfmlp_1214_w1g.bin");
        }
        return load_file(path);
    }

    // Constructor convenience: auto-load when DSV41_CF_MLP / DSGB10_CF_MLP is set.
    CfMlpW12() {}
    explicit CfMlpW12(const char* path) { if (path && *path) load_file(path); }
    static CfMlpW12 from_env() {
        CfMlpW12 m;
        m.load_env();
        return m;
    }

    static const float* default_step_ms() {
        // Bonelli Wave4 start-1214.sh.example --spec-row-ms (R = 1..8 verify rows),
        // extended linearly ~+2.3 ms/row through M = 16 for B15 overlay plans.
        static const float t[kMaxRows] = {18.30f, 21.16f, 24.08f, 26.85f,
                                          29.50f, 32.05f, 34.40f, 36.31f,
                                          38.61f, 40.91f, 43.21f, 45.51f,
                                          47.81f, 50.11f, 52.41f, 54.71f};
        return t;
    }

    static bool parse_step_ms(const char* s, float* out, int maxn = 8) {
        if (!s || !*s || maxn < 1) return false;
        int i = 0;
        const char* p = s;
        while (i < maxn && *p) {
            char* end = nullptr;
            const float v = std::strtof(p, &end);
            if (end == p) return false;
            out[i++] = v;
            p = *end == ',' ? end + 1 : end;
            if (*end && *end != ',') return false;
        }
        return i == maxn;
    }

    // ---- exact Bonelli math --------------------------------------------------
    static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

    // Aggregates per-rank records grec[rank][nd][4] where rec = {rank max,
    // rank second max, sum exp(v - rank max), pad}. Mirrors cf_mlp_kernel.
    // Produces margin[j] = M - S2 and logp[j] = -log(max(sum, 1)) for j < kD.
    static void combine_rank_records(const float* grec, int n_ranks, int nd,
                                     float* margin, float* logp) {
        for (int j = 0; j < kD; ++j) {
            auto rec = [&](int r) { return grec + (static_cast<size_t>(r) * nd + j) * 4; };
            float M = -INFINITY;
            for (int r = 0; r < n_ranks; ++r) M = std::max(M, rec(r)[0]);
            float S2 = -INFINITY;
            float s = 0.f;
            bool skipped = false;
            for (int r = 0; r < n_ranks; ++r) {
                const float a = rec(r)[0];
                if (a == M && !skipped) skipped = true;
                else S2 = std::max(S2, a);
                S2 = std::max(S2, rec(r)[1]);
                s = std::fmaf(rec(r)[2], std::exp(a - M), s);
            }
            if (margin) margin[j] = M - S2;
            if (logp) logp[j] = -std::log(std::max(s, 1.0f));
        }
    }

    // raw[0..14] = [c[0..4], margin[0..4], -log p_top1[0..4]] in Bonelli order.
    static void build_raw(const float* shipped_logit, const float* margin,
                          const float* log_p_top1, float raw[kIn]) {
        for (int j = 0; j < kD; ++j) {
            raw[j] = shipped_logit[j];
            raw[kD + j] = margin[j];
            raw[2 * kD + j] = log_p_top1[j];
        }
    }

    // MLP forward for depths 0..4 (ignores tail / coupling).
    void mlp_logits(const float raw[kIn], const float* shipped_logit,
                    float logits[kD], float* raw_out = nullptr) const {
        const float* mu = w;
        const float* sd = mu + kIn;
        const float* w1 = sd + kIn;
        const float* b1 = w1 + kHid * kIn;
        const float* w2 = b1 + kHid;
        const float* b2 = w2 + kD * kHid;
        const float* a = b2 + kD;
        if (raw_out)
            for (int i = 0; i < kIn; ++i) raw_out[i] = raw[i];
        float x[kIn];
        for (int i = 0; i < kIn; ++i) x[i] = (raw[i] - mu[i]) / sd[i];
        float out[kD];
        for (int j = 0; j < kD; ++j) out[j] = b2[j];
        for (int k = 0; k < kHid; ++k) {
            float h = b1[k];
            const float* wk = w1 + k * kIn;
            for (int i = 0; i < kIn; ++i) h = std::fmaf(wk[i], x[i], h);
            h = std::max(h, 0.0f);
            for (int j = 0; j < kD; ++j) out[j] = std::fmaf(w2[j * kHid + k], h, out[j]);
        }
        for (int j = 0; j < kD; ++j) logits[j] = std::fmaf(a[j], shipped_logit[j], out[j]);
    }

    // Full Bonelli cf_mlp_kernel semantics from explicit features.
    // shipped_logit[0..nd-1] are the raw confidence logits for all nd rows.
    // nd = 5..7. Sets logits[0..nd-1] and survival[0..nd-1], zeros beyond nd.
    bool evaluate_features(const float* shipped_logit, const float* margin,
                           const float* log_p_top1, int nd, float logits[kDraft],
                           float survival[kDraft], bool coupled = false,
                           float* raw_out = nullptr) const {
        if (!loaded || !shipped_logit || !margin || !log_p_top1 || nd < 1 || nd > kDraft)
            return false;
        float raw[kIn];
        // Bonelli copies shipped raw logits for all depths first; only 0..4
        // enter the MLP features.
        for (int j = kD; j < nd; ++j) logits[j] = shipped_logit[j];
        if (raw_out)
            for (int i = 0; i < kIn; ++i) raw_out[i] = 0.f;
        build_raw(shipped_logit, margin, log_p_top1, raw);
        float mlp[kD];
        mlp_logits(raw, shipped_logit, mlp, raw_out);
        for (int j = 0; j < kD; ++j) logits[j] = mlp[j];
        float p = 1.0f;
        const int n_mlp = std::min(nd, kD);
        for (int j = 0; j < n_mlp; ++j) {
            float lg = logits[j];
            if (coupled) lg = std::fmaf(couple_a, lg, couple_b);
            logits[j] = lg;
            p *= 1.0f / (1.0f + std::exp(-lg));
            survival[j] = p;
        }
        for (int j = kD; j < nd; ++j) {
            float lg = std::fmaf(tail_a, shipped_logit[j], tail_b);
            if (coupled) lg = std::fmaf(couple_a, lg, couple_b);
            logits[j] = lg;
            p *= 1.0f / (1.0f + std::exp(-lg));
            survival[j] = p;
        }
        for (int j = nd; j < kDraft; ++j) survival[j] = 0.0f;
        return true;
    }

    // Same as evaluate_features, starting from per-rank records
    // grec[n_ranks][nd][4] as cf_mlp_kernel consumes them. This is the exact
    // Bonelli kernel path (including -log(max(sum, 1)) and fma order).
    bool evaluate_records(const float* grec, int n_ranks, int nd,
                          const float* shipped_logit, float logits[kDraft],
                          float survival[kDraft], bool coupled = false,
                          float* raw_out = nullptr) const {
        if (!loaded || !grec || n_ranks < 1 || nd < 1 || nd > kDraft) return false;
        float raw[kIn];
        float c[kDraft];
        for (int j = 0; j < nd; ++j) c[j] = shipped_logit[j];
        for (int j = kD; j < nd; ++j) logits[j] = c[j];
        if (raw_out)
            for (int i = 0; i < kIn; ++i) raw_out[i] = 0.f;
        for (int j = 0; j < kD && j < nd; ++j) {
            auto rec = [&](int r) { return grec + (static_cast<size_t>(r) * nd + j) * 4; };
            float M = -INFINITY;
            for (int r = 0; r < n_ranks; ++r) M = std::max(M, rec(r)[0]);
            float S2 = -INFINITY;
            float s = 0.f;
            bool skipped = false;
            for (int r = 0; r < n_ranks; ++r) {
                const float a = rec(r)[0];
                if (a == M && !skipped) skipped = true;
                else S2 = std::max(S2, a);
                S2 = std::max(S2, rec(r)[1]);
                s = std::fmaf(rec(r)[2], std::exp(a - M), s);
            }
            raw[j] = c[j];
            raw[kD + j] = M - S2;
            raw[2 * kD + j] = -std::log(std::max(s, 1.0f));
        }
        // If nd < kD, remaining MLP feature slots are unused by the MLP but the
        // shipped logits default to 0; Bonelli always runs nd >= kCfD=5.
        for (int j = nd; j < kD; ++j) {
            raw[j] = 0.f;
            raw[kD + j] = 0.f;
            raw[2 * kD + j] = 0.f;
        }
        float mlp[kD];
        mlp_logits(raw, c, mlp, raw_out);
        for (int j = 0; j < kD; ++j) logits[j] = mlp[j];
        float p = 1.0f;
        for (int j = 0; j < kD && j < nd; ++j) {
            float lg = logits[j];
            if (coupled) lg = std::fmaf(couple_a, lg, couple_b);
            logits[j] = lg;
            p *= 1.0f / (1.0f + std::exp(-lg));
            survival[j] = p;
        }
        for (int j = kD; j < nd; ++j) {
            float lg = std::fmaf(tail_a, c[j], tail_b);
            if (coupled) lg = std::fmaf(couple_a, lg, couple_b);
            logits[j] = lg;
            p *= 1.0f / (1.0f + std::exp(-lg));
            survival[j] = p;
        }
        for (int j = nd; j < kDraft; ++j) survival[j] = 0.0f;
        return true;
    }

    // ---- ratio spec gate (Bonelli k_spec_next, gate=ratio) ------------------
    // survival[0..maxk-1]; step_ms[0..maxk]. Returns best rate and sets *k_out
    // to the chosen number of drafts (verifies 1 + k rows). Ties keep the
    // smaller k (strict >, like k_spec_next). Pure float order matches kernel.
    static float ratio_gate_rate(const float* survival, int nd, int maxk,
                                   const float* step_ms, int* k_out = nullptr) {
        const int nlimit = std::min({maxk, nd, kDraft});
        float e = 1.0f;
        float best = 1.0f / step_ms[0];
        int k = 0;
        for (int n = 1; n <= nlimit; ++n) {
            e += survival[n - 1];
            const float r = e / step_ms[n];
            if (r > best) {
                best = r;
                k = n;
            }
        }
        if (k_out) *k_out = k;
        return best;
    }

    static int ratio_gate_n(const float* survival, int nd, int maxk,
                            const float* step_ms = nullptr) {
        if (!step_ms) step_ms = default_step_ms();
        int k = 0;
        ratio_gate_rate(survival, nd, maxk, step_ms, &k);
        return k;
    }

    // Convenience: evaluate features + ratio gate in one call.
    bool evaluate_and_gate(const float* shipped_logit, const float* margin,
                           const float* log_p_top1, int nd, int maxk,
                           const float* step_ms, int* k_out, float* rate_out,
                           float survival_out[kDraft] = nullptr,
                           bool coupled = false) const {
        float logits[kDraft], surv[kDraft];
        if (!evaluate_features(shipped_logit, margin, log_p_top1, nd, logits, surv, coupled))
            return false;
        const float* table = step_ms ? step_ms : default_step_ms();
        int k = 0;
        const float r = ratio_gate_rate(surv, nd, maxk, table, &k);
        if (k_out) *k_out = k;
        if (rate_out) *rate_out = r;
        if (survival_out)
            for (int j = 0; j < kDraft; ++j) survival_out[j] = surv[j];
        return true;
    }
};

// Convenience: step_ms from DSV41_SPEC_ROW_MS (8 comma-separated ms) with the
// Bonelli Wave4 table as default. Returns false if env is set but malformed.
inline bool cf_spec_step_ms_from_env(float out[8]) {
    const char* e = std::getenv("DSV41_SPEC_ROW_MS");
    if (!e || !*e) e = std::getenv("DSGB10_SPEC_ROW_MS");
    if (e && *e) return CfMlpW12::parse_step_ms(e, out, 8);
    const float* d = CfMlpW12::default_step_ms();
    for (int i = 0; i < 8; ++i) out[i] = d[i];
    return true;
}

} // namespace aldrise_dsv41::decode_w12
