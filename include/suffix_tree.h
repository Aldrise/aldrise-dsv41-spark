#pragma once
// ALDRISE DSV41 — Deterministic bounded cross-request suffix index (host only).
// Fixed-size ring/LRU tables cap total host memory below 16 MiB with zero GPU
// allocation. Every rank observes the same committed token stream, so inserts
// and queries are bit-deterministic across TP ranks.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace aldrise_dsv41 {
namespace suffix_detail {

constexpr uint32_t kSentinel = 0xFFFFFFFFu;

inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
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

inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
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

inline uint32_t bucket_of(uint64_t key, uint32_t buckets) {
    uint64_t x = key;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return static_cast<uint32_t>(x) & (buckets - 1u);
}

// Bounded hash-chain suffix index with a fixed token ring and 4-way LRU
// buckets. Lookup returns the newest matching occurrence; oldest tokens are
// evicted as the ring wraps.
class SuffixTree {
public:
    static constexpr int kMaxTokens = 655360; // 640K token ring
    static constexpr int kBuckets = 65536;    // power of two
    static constexpr int kWays = 4;
    static constexpr int kEntries = kBuckets * kWays;
    // bytes: tokens 4*T + prev4 4*T + prev3 4*T + keys 8*E*2 + heads 4*E*2 + cursor 4*B
    static constexpr size_t kBytes =
        size_t(kMaxTokens) * 12u + size_t(kEntries) * 24u + size_t(kBuckets) * 4u;

    SuffixTree() {
        tokens_.assign(kMaxTokens, 0u);
        prev4_.assign(kMaxTokens, -1);
        prev3_.assign(kMaxTokens, -1);
        key4_.assign(kEntries, 0ull);
        head4_.assign(kEntries, -1);
        key3_.assign(kEntries, 0ull);
        head3_.assign(kEntries, -1);
        cursor_.assign(kBuckets, 0u);
    }

    static size_t max_bytes() { return kBytes; }
    size_t bytes() const { return kBytes; }
    int size() const { return tail_ - base_; }
    int total_inserted() const { return tail_; }
    void clear() {
        std::fill(tokens_.begin(), tokens_.end(), 0u);
        std::fill(prev4_.begin(), prev4_.end(), -1);
        std::fill(prev3_.begin(), prev3_.end(), -1);
        std::fill(key4_.begin(), key4_.end(), 0ull);
        std::fill(head4_.begin(), head4_.end(), -1);
        std::fill(key3_.begin(), key3_.end(), 0ull);
        std::fill(head3_.begin(), head3_.end(), -1);
        std::fill(cursor_.begin(), cursor_.end(), 0u);
        tail_ = 0;
        base_ = 0;
    }

    // Insert a complete committed token stream as a separate segment.
    // A sentinel is placed before the segment so matches never cross requests.
    void append_segment(const int32_t* toks, int len) {
        if (!toks || len <= 0) return;
        push_raw(static_cast<int32_t>(kSentinel));
        for (int i = 0; i < len; ++i) push_raw(toks[i]);
    }

    // Find the longest suffix of query[0..qlen) with an occurrence in the tree.
    // Copies up to max_draft continuation tokens and reports match length.
    int query(const int32_t* query, int qlen, int32_t* out, int max_draft,
              int* match_len) const {
        if (match_len) *match_len = 0;
        if (!query || !out || qlen < 4 || max_draft <= 0 || tail_ - base_ < 4) return 0;
        const int end_i = qlen - 1;
        const uint64_t k4 = hash4(query[end_i - 3], query[end_i - 2],
                                  query[end_i - 1], query[end_i]);
        int best_ml = 0;
        int best_pos = -1;
        int best_avail = 0;
        scan_table(k4, true, [&](int p) {
            if (p < base_ || p >= tail_ || p < 3) return true;
            if (static_cast<int32_t>(tokens_[phys(p)]) != query[end_i] ||
                static_cast<int32_t>(tokens_[phys(p - 1)]) != query[end_i - 1] ||
                static_cast<int32_t>(tokens_[phys(p - 2)]) != query[end_i - 2] ||
                static_cast<int32_t>(tokens_[phys(p - 3)]) != query[end_i - 3]) {
                return true;
            }
            int ml = 4;
            while (p - ml >= base_ && end_i - ml >= 0 &&
                   tokens_[phys(p - ml)] == static_cast<uint32_t>(query[end_i - ml]) &&
                   tokens_[phys(p - ml)] != kSentinel) {
                ++ml;
            }
            const int avail = continuation_len(p);
            if (avail < 1) return true;
            if (ml > best_ml ||
                (ml == best_ml &&
                 ((avail >= max_draft && best_avail < max_draft) ||
                  (avail >= max_draft && p > best_pos)))) {
                best_ml = ml;
                best_pos = p;
                best_avail = avail;
            }
            return true;
        }, 512);
        if (best_ml >= 4 && best_pos >= 0) {
            int copy_n = std::min(max_draft, best_avail);
            // Match the local sampler's conservative consensus rule for
            // short repeated templates.
            if (best_ml <= 7 && copy_n > 3) {
                int peer_checked = 0;
                scan_table(k4, true, [&](int p) {
                    if (p == best_pos || p < base_ || p >= tail_ || p < 3) return true;
                    if (static_cast<int32_t>(tokens_[phys(p)]) != query[end_i] ||
                        static_cast<int32_t>(tokens_[phys(p - 1)]) != query[end_i - 1] ||
                        static_cast<int32_t>(tokens_[phys(p - 2)]) != query[end_i - 2] ||
                        static_cast<int32_t>(tokens_[phys(p - 3)]) != query[end_i - 3])
                        return true;
                    int ml2 = 4;
                    while (p - ml2 >= base_ && end_i - ml2 >= 0 &&
                           tokens_[phys(p - ml2)] == static_cast<uint32_t>(query[end_i - ml2]))
                        ++ml2;
                    if (ml2 < best_ml) return true;
                    const int av2 = continuation_len(p);
                    if (av2 < 1) return true;
                    ++peer_checked;
                    const int lim = std::min(copy_n, av2);
                    int agree = 0;
                    while (agree < lim &&
                           tokens_[phys(best_pos + 1 + agree)] == tokens_[phys(p + 1 + agree)] &&
                           tokens_[phys(best_pos + 1 + agree)] != kSentinel)
                        ++agree;
                    copy_n = std::min(copy_n, std::max(3, agree + 1));
                    return peer_checked < 3;
                }, 128);
            }
            for (int i = 0; i < copy_n; ++i)
                out[i] = static_cast<int32_t>(tokens_[phys(best_pos + 1 + i)]);
            if (match_len) *match_len = best_ml;
            return copy_n;
        }
        // 3-gram fallback: newest repeated consensus within the whole tree.
        const uint64_t k3 = hash3(query[end_i - 2], query[end_i - 1], query[end_i]);
        int cand = -1, common = 0, hits = 0;
        scan_table(k3, false, [&](int p) {
            if (p < base_ || p >= tail_ || p < 2) return true;
            if (static_cast<int32_t>(tokens_[phys(p)]) != query[end_i] ||
                static_cast<int32_t>(tokens_[phys(p - 1)]) != query[end_i - 1] ||
                static_cast<int32_t>(tokens_[phys(p - 2)]) != query[end_i - 2])
                return true;
            const int av = continuation_len(p);
            if (av < 2) return true;
            ++hits;
            if (cand < 0) {
                cand = p;
                common = std::min(max_draft, av);
            } else {
                const int lim = std::min(common, av);
                int agree = 0;
                while (agree < lim &&
                       tokens_[phys(cand + 1 + agree)] == tokens_[phys(p + 1 + agree)] &&
                       tokens_[phys(cand + 1 + agree)] != kSentinel)
                    ++agree;
                common = agree;
                if (common < 2) return false;
            }
            return hits < 5;
        }, 64);
        if (cand >= 0 && common >= 2) {
            for (int i = 0; i < common; ++i)
                out[i] = static_cast<int32_t>(tokens_[phys(cand + 1 + i)]);
            if (match_len) *match_len = 3;
            return common;
        }
        return 0;
    }

private:
    std::vector<uint32_t> tokens_;
    std::vector<int32_t> prev4_, prev3_;
    std::vector<uint64_t> key4_, key3_;
    std::vector<int32_t> head4_, head3_;
    std::vector<uint32_t> cursor_;
    int tail_ = 0;
    int base_ = 0;

    int phys(int pos) const {
        const int m = pos % kMaxTokens;
        return m < 0 ? m + kMaxTokens : m;
    }
    int continuation_len(int pos) const {
        int n = 0;
        while (pos + 1 + n < tail_ && n < 128) {
            if (tokens_[phys(pos + 1 + n)] == kSentinel) break;
            ++n;
        }
        return n;
    }

    template <class F>
    void scan_table(uint64_t key, bool four, F&& fn, int cap) const {
        const uint32_t b = bucket_of(key, kBuckets);
        const int base = static_cast<int>(b) * kWays;
        const auto& keys = four ? key4_ : key3_;
        const auto& heads = four ? head4_ : head3_;
        int scanned = 0;
        for (int w = 0; w < kWays; ++w) {
            if (keys[base + w] != key || heads[base + w] < 0) continue;
            int p = heads[base + w];
            while (p >= base_ && p >= 0 && scanned < cap) {
                if (!fn(p)) return;
                ++scanned;
                const int pv = four ? prev4_[phys(p)] : prev3_[phys(p)];
                if (pv < 0 || pv >= p) break;
                p = pv;
            }
        }
    }

    void push_raw(int32_t tok) {
        const int p = tail_;
        const int ph = phys(p);
        tokens_[ph] = static_cast<uint32_t>(tok);
        prev4_[ph] = -1;
        prev3_[ph] = -1;
        ++tail_;
        if (tail_ - base_ > kMaxTokens) base_ = tail_ - kMaxTokens;
        if (p >= 3) {
            const uint64_t k = hash4(tokens_[phys(p - 3)], tokens_[phys(p - 2)],
                                     tokens_[phys(p - 1)], tokens_[phys(p)]);
            insert_into(k, true, p);
        }
        if (p >= 2) {
            const uint64_t k = hash3(tokens_[phys(p - 2)], tokens_[phys(p - 1)],
                                     tokens_[phys(p)]);
            insert_into(k, false, p);
        }
    }

    void insert_into(uint64_t key, bool four, int p) {
        const uint32_t b = bucket_of(key, kBuckets);
        const int base = static_cast<int>(b) * kWays;
        auto& keys = four ? key4_ : key3_;
        auto& heads = four ? head4_ : head3_;
        auto& prev = four ? prev4_ : prev3_;
        int slot = -1;
        for (int w = 0; w < kWays; ++w) {
            if (heads[base + w] >= 0) {
                if (keys[base + w] == key) {
                    slot = base + w;
                    prev[phys(p)] = heads[slot];
                    heads[slot] = p;
                    return;
                }
            } else if (slot < 0) {
                slot = base + w;
            }
        }
        if (slot < 0) {
            // Deterministic round-robin LRU slot in the 4-way bucket.
            const uint32_t r = cursor_[b]++ & (kWays - 1u);
            slot = base + static_cast<int>(r);
        }
        keys[slot] = key;
        heads[slot] = p;
        prev[phys(p)] = -1;
    }
};

} // namespace suffix_detail
} // namespace aldrise_dsv41
