// ALDRISE Engine DSV41 — Module 7a: Dual-SAM 4-gram Reverse-Chain Suffix Drafter
// Implements DualSamDrafter (include/dsv41_aldrise.cuh Section 11).
// Zero-dependency CPU suffix continuation drafter: incrementally indexes committed history
// in an intrusive 4-gram hash reverse chain and proposes up to max_draft continuation tokens.

#if !defined(__CUDACC__)
#include <cstdint>
#include <cstring>
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }
static inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t sel = (s >> (4 * i)) & 7u;
        uint32_t byte = (sel < 4) ? ((a >> (8 * sel)) & 0xffu) : ((b >> (8 * (sel - 4))) & 0xffu);
        r |= byte << (8 * i);
    }
    return r;
}
#endif

#include "dsv41_aldrise.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace aldrise_dsv41 {

namespace {

static inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint32_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint32_t>(a));
    mix(static_cast<uint32_t>(b));
    mix(static_cast<uint32_t>(c));
    mix(static_cast<uint32_t>(d));
    return h;
}

static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint32_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint32_t>(a));
    mix(static_cast<uint32_t>(b));
    mix(static_cast<uint32_t>(c));
    return h;
}

struct SlotSam {
    std::vector<int32_t> toks;
    // Intrusive reverse chains: head4[hash4], head3[hash3] -> newest end index i.
    std::vector<int32_t> prev_same;
    std::vector<int32_t> prev_same3;
    std::unordered_map<uint64_t, int32_t> head4;
    std::unordered_map<uint64_t, int32_t> head3;

    void clear() {
        toks.clear();
        prev_same.clear();
        prev_same3.clear();
        head4.clear();
        head3.clear();
    }

    void sync_history(const int32_t* h, int32_t len) {
        if (len < 0 || (len > 0 && h == nullptr)) return;
        const int32_t cur = static_cast<int32_t>(toks.size());
        bool is_prefix = (cur <= len);
        if (is_prefix && cur > 0) {
            const int32_t tail = (cur < 64) ? cur : 64;
            if (std::memcmp(toks.data(), h, static_cast<size_t>(tail) * sizeof(int32_t)) != 0 ||
                std::memcmp(toks.data() + (cur - tail), h + (cur - tail),
                            static_cast<size_t>(tail) * sizeof(int32_t)) != 0) {
                is_prefix = false;
            }
        }
        if (!is_prefix) clear();
        const int32_t start = static_cast<int32_t>(toks.size());
        if (len > start) {
            toks.resize(len);
            prev_same.resize(len, -1);
            prev_same3.resize(len, -1);
            std::memcpy(toks.data() + start, h + start,
                        static_cast<size_t>(len - start) * sizeof(int32_t));
            if (head4.bucket_count() < static_cast<size_t>(len)) {
                head4.reserve(static_cast<size_t>(len));
                head3.reserve(static_cast<size_t>(len));
            }
            const int32_t i3_0 = std::max<int32_t>(2, start);
            for (int32_t i = i3_0; i < len; ++i) {
                const uint64_t k3 = hash3(toks[i - 2], toks[i - 1], toks[i]);
                auto it3 = head3.find(k3);
                if (it3 == head3.end()) {
                    prev_same3[i] = -1;
                    head3.emplace(k3, i);
                } else {
                    prev_same3[i] = it3->second;
                    it3->second = i;
                }
            }
            const int32_t i0 = std::max<int32_t>(3, start);
            for (int32_t i = i0; i < len; ++i) {
                const uint64_t k = hash4(toks[i - 3], toks[i - 2], toks[i - 1], toks[i]);
                auto it = head4.find(k);
                if (it == head4.end()) {
                    prev_same[i] = -1;
                    head4.emplace(k, i);
                } else {
                    prev_same[i] = it->second;
                    it->second = i;
                }
            }
        }
    }
};

} // namespace

struct DualSamDrafter::Impl {
    SlotSam sam;
};

DualSamDrafter::DualSamDrafter() : impl_(new Impl()) {}

DualSamDrafter::~DualSamDrafter() {
    delete impl_;
    impl_ = nullptr;
}

void DualSamDrafter::reset() {
    if (impl_) impl_->sam.clear();
}

void DualSamDrafter::sync_history(const int32_t* history, int len) {
    if (!impl_) return;
    if (len <= 0 || history == nullptr) {
        impl_->sam.clear();
        return;
    }
    impl_->sam.sync_history(history, len);
}

int DualSamDrafter::propose(const int32_t* history_plus_anchor, int total_len,
                            int32_t* out_draft_tokens, int max_draft, int* match_len) {
    if (match_len) *match_len = 0;
    if (!impl_ || !history_plus_anchor || !out_draft_tokens || total_len < 4 || max_draft <= 0)
        return 0;
    SlotSam& s = impl_->sam;
    // Only populate s if caller has not synced committed history yet; never pollute s with unverified draft tails.
    if (s.toks.empty() && total_len > 4) {
        s.sync_history(history_plus_anchor, total_len - 1);
    }
    const int32_t committed_len = static_cast<int32_t>(s.toks.size());
    if (committed_len < 5) return 0;

    const int32_t end_i = total_len - 1;
    const uint64_t qk = hash4(history_plus_anchor[end_i - 3], history_plus_anchor[end_i - 2],
                              history_plus_anchor[end_i - 1], history_plus_anchor[end_i]);
    auto it = s.head4.find(qk);

    int32_t best_ml = 0;
    int32_t best_pos = -1;
    int32_t best_avail = 0;

    // Walk reverse chain over committed history from newest occurrence backward (cap scan at 512 hits).
    if (it != s.head4.end()) {
        int32_t scanned = 0;
        for (int32_t p = it->second; p >= 3 && scanned < 512; p = s.prev_same[static_cast<size_t>(p)]) {
            if (p + 1 < best_ml) break;
            if (p >= committed_len - 1 || p >= end_i) continue;
            ++scanned;
            if (s.toks[p] != history_plus_anchor[end_i] ||
                s.toks[p - 1] != history_plus_anchor[end_i - 1] ||
                s.toks[p - 2] != history_plus_anchor[end_i - 2] ||
                s.toks[p - 3] != history_plus_anchor[end_i - 3]) {
                continue;
            }
            int32_t ml = 4;
            while ((p - ml) >= 0 && (end_i - ml) >= 0 &&
                   s.toks[p - ml] == history_plus_anchor[end_i - ml]) {
                ++ml;
            }
            const int32_t avail = committed_len - 1 - p;
            if (avail < 1) continue;
            if (ml > best_ml ||
                (ml == best_ml &&
                 ((avail >= max_draft && best_avail < max_draft) ||
                  (avail >= max_draft && p > best_pos)))) {
                best_ml = ml;
                best_pos = p;
                best_avail = avail;
            }
        }
    }

    if (best_ml >= 4 && best_pos >= 0 && it != s.head4.end()) {
        // Keep full max_draft for >=5-gram exact matches so UE5/C++ refactors get full 12-15 token bursts;
        // only intersect peer occurrences when best_ml <= 7 and multiple repeated template instances exist!
        int32_t ml_cap = (best_ml == 4) ? std::min<int32_t>(max_draft, 10) : max_draft;
        int32_t copy_n = std::min<int32_t>(ml_cap, best_avail);

        if (best_ml <= 7 && copy_n > 3) {
            int32_t peer_checked = 0;
            int32_t sc2 = 0;
            for (int32_t p = it->second; p >= 3 && sc2 < 128 && peer_checked < 3;
                 p = s.prev_same[static_cast<size_t>(p)]) {
                if (p >= committed_len - 1 || p >= end_i || p == best_pos) continue;
                ++sc2;
                if (s.toks[p] != history_plus_anchor[end_i] ||
                    s.toks[p - 1] != history_plus_anchor[end_i - 1] ||
                    s.toks[p - 2] != history_plus_anchor[end_i - 2] ||
                    s.toks[p - 3] != history_plus_anchor[end_i - 3]) {
                    continue;
                }
                int32_t ml2 = 4;
                while ((p - ml2) >= 0 && (end_i - ml2) >= 0 &&
                       s.toks[p - ml2] == history_plus_anchor[end_i - ml2]) {
                    ++ml2;
                }
                if (ml2 < best_ml) continue;
                const int32_t av2 = committed_len - 1 - p;
                if (av2 < 1) continue;
                ++peer_checked;
                const int32_t lim = std::min<int32_t>(copy_n, av2);
                int32_t agree = 0;
                while (agree < lim && s.toks[best_pos + 1 + agree] == s.toks[p + 1 + agree]) {
                    ++agree;
                }
                copy_n = std::min<int32_t>(copy_n, std::max<int32_t>(3, agree + 1));
            }
        }
        for (int32_t i = 0; i < copy_n; ++i) {
            out_draft_tokens[i] = s.toks[best_pos + 1 + i];
        }
        if (match_len) *match_len = best_ml;
        return copy_n;
    }

    // Recent-context 3-gram consensus fallback:
    // intersects common continuation across occurrences so repeated C++/UE5/JSON/prose prefixes
    // draft their exact shared continuation. Wave 73-r33: widens window to 32768 tokens when
    // DSV41_W73_BATCH_PROMPT_SAM=1 (or explicit DSV41_W73_SAM_3GRAM_WIN) so 15K+ prompts are covered.
    static const bool sam_3gram_on = []() {
        const char* e = std::getenv("DSV41_SAM_3GRAM");
        return !e || !*e || std::atoi(e) != 0;
    }();
    if (!sam_3gram_on) return 0;
    static const int32_t sam_3gram_win = []() {
        const char* w = std::getenv("DSV41_W73_SAM_3GRAM_WIN");
        if (w && *w) return std::max<int32_t>(512, std::atoi(w));
        const char* ps = std::getenv("DSV41_W73_BATCH_PROMPT_SAM");
        return (ps && *ps && std::atoi(ps) != 0) ? 32768 : 4096;
    }();
    const uint64_t qk3 = hash3(history_plus_anchor[end_i - 2],
                               history_plus_anchor[end_i - 1],
                               history_plus_anchor[end_i]);
    auto it3 = s.head3.find(qk3);
    if (it3 == s.head3.end()) return 0;
    const int32_t min_p3 = std::max<int32_t>(2, committed_len - sam_3gram_win);
    const int32_t cap3 = std::min<int32_t>(max_draft, 8);
    int32_t cand_pos = -1;
    int32_t common_len = 0;
    int32_t hits3 = 0;
    int32_t sc3 = 0;
    for (int32_t p = it3->second; p >= min_p3 && hits3 < 5 && sc3 < 64;
         p = s.prev_same3[static_cast<size_t>(p)]) {
        if (p >= committed_len - 1 || p >= end_i) continue;
        ++sc3;
        if (s.toks[p] != history_plus_anchor[end_i] ||
            s.toks[p - 1] != history_plus_anchor[end_i - 1] ||
            s.toks[p - 2] != history_plus_anchor[end_i - 2]) {
            continue;
        }
        const int32_t avail = committed_len - 1 - p;
        if (avail < 2) continue;
        ++hits3;
        if (cand_pos < 0) {
            cand_pos = p;
            common_len = std::min<int32_t>(cap3, avail);
        } else {
            const int32_t lim = std::min<int32_t>(common_len, avail);
            int32_t agree = 0;
            while (agree < lim && s.toks[cand_pos + 1 + agree] == s.toks[p + 1 + agree]) {
                ++agree;
            }
            common_len = agree;
            if (common_len < 2) break;
        }
    }
    if (cand_pos >= 0 && common_len >= 2) {
        for (int32_t i = 0; i < common_len; ++i) {
            out_draft_tokens[i] = s.toks[cand_pos + 1 + i];
        }
        if (match_len) *match_len = 3;
        return common_len;
    }
    return 0;
}

} // namespace aldrise_dsv41
