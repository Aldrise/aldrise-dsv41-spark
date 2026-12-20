#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace aldrise_dsv41::draft_width {

constexpr int slots = 7;      // stock 1214 default active block size
constexpr int max_slots = 30; // up to two chained B=15 blocks (or B=7 chains); arrays sized for max
// W11-A: re-calibrated for the r22/r23 cluster projected cost after
// W10-B DEC_FP4=1 (-4.1 ms/step dense weight stream) and W10-A surgical
// CX-7 RDMA.  Convex marginal row costs are the W9-A real Spark 4
// measurements (3.2 -> 4.3 ms/row as routed active-expert expansion grows).
// Only ratios to base_ms affect the proposal argmax; absolute scale does
// not.  DSV41_VERIFY_BASE_MS=<ms> overrides the M=1 intercept for live A/B.
inline const double base_ms = []() {
    const char* v = std::getenv("DSV41_VERIFY_BASE_MS");
    return v && *v ? std::atof(v) : 19.95;
}();
constexpr double extra_ms[] = {
    0.0, 3.2, 6.7, 10.4, 14.3, 18.3, 22.4, 26.6,
    30.8, 35.1, 39.4, 43.7, 48.0, 52.3, 56.6, 60.9
};

inline int direct(int length, int match, int limit) {
    return match < 14 ? 0 : std::min(length, limit);
}

// A topological suffix can use confidence through node cut-1 only
// if every removed row descends from it, including any later forks.
inline bool shared_ancestor(const int32_t* parent, int rows, int cut) {
    if (cut <= 0 || cut >= rows) return false;
    for (int i = cut; i < rows; ++i)
        if (parent[i] < cut - 1 || parent[i] >= i) return false;
    return true;
}

// General lossless layer-20 causal prefix: kept rows are [0, cut) in
// topological order; removed rows are never ancestors of kept rows.
// Target logits of every kept row are identical to the full-width graph.
inline bool causal_prefix(const int32_t* parent, int rows, int cut) {
    if (cut <= 0 || cut >= rows) return false;
    for (int i = 1; i < rows; ++i)
        if (parent[i] < 0 || parent[i] >= i) return false;
    return true;
}

struct Shape {
    int primary = 0;
    int branch = -1;
    double reach = 1.;
    double rate = 0.;
    double primary_prob[max_slots]{};
    double branch_value[max_slots]{};
};

// Host-only proposal decisions. All proposed tokens still use the target verifier.
// Calibrated on reached positions in synthetic draft traces. Estimate primary probability and, conditional
// on a primary miss, probability that the runner-up will be the target winner.
// Shrink the alternate value by 25% because a leaf cannot continue the chain.
inline Shape choose_n(const float* confidence, const int32_t* first,
                      const int32_t* second, const float* gap, int vocab,
                      int minimum, int limit, int n_slots) {
    Shape result;
    const int ns = std::clamp(n_slots, 0, max_slots);
    const int cap = std::clamp(limit, 0, ns);
    minimum = std::clamp(minimum, 0, cap);
    double expected = 1., reach = 1., gain = 0.;
    int branch = -1;
    for (int i = 0; i <= cap; ++i) {
        if (i >= minimum) {
            const double rate = expected / (base_ms + extra_ms[i]);
            if (rate > result.rate) {
                result.primary = i;
                result.branch = -1;
                result.rate = rate;
                result.reach = reach;
            }
            if (branch >= 0 && i < limit) {
                const double other = (expected + gain) / (base_ms + extra_ms[i + 1]);
                if (other > result.rate) {
                    result.primary = i;
                    result.branch = branch;
                    result.rate = other;
                    result.reach = reach;
                }
            }
        }
        if (i == cap) break;
        const double c = std::clamp(double(confidence[i]), .01, .99);
        const double g = std::clamp(double(gap[i]), 0., 10.);
        const double l = std::log(c / (1. - c));
        const double q = 1. / (1. + std::exp(1.175 - .4846 * l - .5894 * g));
        result.primary_prob[i] = q;
        if (second[i] >= 0 && second[i] < vocab && second[i] != first[i]) {
            const double conditional = 1. / (1. + std::exp(.3907 - .6926 * l + .1561 * g));
            const double value = .75 * (1. - q) * conditional;
            result.branch_value[i] = value;
            if (reach * value > gain) {
                gain = reach * value;
                branch = i;
            }
        }
        reach *= q;
        expected += reach;
    }
    return result;
}

inline Shape choose(const float* confidence, const int32_t* first,
                    const int32_t* second, const float* gap, int vocab,
                    int minimum, int limit) {
    return choose_n(confidence, first, second, gap, vocab, minimum, limit, slots);
}

// Price each suffix token only after multiplying by the chance of reaching
// the full primary chain. Inside DSpark's window, agreement raises confidence,
// while a conflicting third choice sharply limits the expected gain.
inline int extension_n(int length, int match, int room, const Shape& shape,
                       const int32_t* suffix, const int32_t* first, const int32_t* second,
                       int n_slots, const float* step_ms = nullptr) {
    const int used = shape.primary + int(shape.branch >= 0);
    const int n = std::min({length, room, 15 - used});
    double reach = shape.reach;
    int j = 0;
    for (; j < n; ++j) {
        const int i = shape.primary + j;
        double q = match >= 9 ? .93 : match >= 7 ? .80 : match >= 5 ? .70 : .58;
        if (i < n_slots) {
            if (suffix[j] == first[i]) q = 1. - (1. - q) * (1. - shape.primary_prob[i]);
            else if (suffix[j] == second[i]) q = std::min(q, .30 + shape.branch_value[i]);
            else q = std::min(q, .22);
        }
        reach *= q;
        const double delta_ms = step_ms
            ? double(step_ms[used + j + 1]) - double(step_ms[used + j])
            : (extra_ms[used + j + 1] - extra_ms[used + j]);
        if (reach < delta_ms * shape.rate) break;
    }
    return j;
}

inline int extension(int length, int match, int room, const Shape& shape,
                     const int32_t* suffix, const int32_t* first, const int32_t* second) {
    return extension_n(length, match, room, shape, suffix, first, second, slots);
}

// A matching suffix covers the entire neural prefix and some earlier
// history. Widen only a linear draft with a plausible chance of reaching
// that suffix. The caller rechecks the length against the longer lookup.
inline int copy_room(const Shape& shape, int match, int take, int budget) {
    if (shape.branch >= 0 || match < 9 || match < shape.primary ||
        take < 2 || shape.reach < .30) return 0;
    const int room = budget - shape.primary;
    return room > take ? room : 0;
}

} // namespace aldrise_dsv41::draft_width
