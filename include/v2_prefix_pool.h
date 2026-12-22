#pragma once
// ============================================================================
// ALDRISE Engine DSV41 V2 — Multi-Slot LRU Prefix Cache Pool
// Wave 28: header-only, CPU-testable conversation slot directory.
//
// Each SlotMeta describes one independent LRU conversation:
//   * tokens / segments  (identical semantics to prefix::segments/match)
//   * earlier_snapshot / prompt_snapshot lengths
//   * optional live snapshot (saved when a conversation is switched away)
//   * optional cache_salt tag (exact string isolation for RigMark cold/warm)
//
// GPU/VRAM buffers and full append-only state (NSA compressed KV, index K,
// NVFP4 shadow, Engram compressed history) live in the engine's SlotRuntime;
// this header owns the deterministic Rank-0 selection policy that all TP ranks
// later mirror through StepControlCmd.tokens[4] (slot id).
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace aldrise_dsv41 {
namespace prefix_pool {

static constexpr int kMinimum = 256;
static constexpr int kMaxSlots = 16;

// StepControlCmd BEGIN flags (prefix::Source).
enum Source : int {
    Cold = 0,
    Earlier = 1,
    Prompt = 2,
    Live = 3,
    SavedLive = 4,
};

// Stable control-plane constants shared by engine + unit tests.
static constexpr int kEosTokenId = 1;
static constexpr int kAssistantMarker = 128804;
static constexpr int kThinkClose = 128821;
static constexpr int kThinkOpen = 128822;
static constexpr int kUserMarker = 128803;

inline bool assistant_boundary(const std::vector<int32_t>& ids, int end) {
    return end >= 2 && ids[size_t(end - 2)] == kAssistantMarker &&
           (ids[size_t(end - 1)] == kThinkClose || ids[size_t(end - 1)] == kThinkOpen);
}

inline std::vector<int> segments(const std::vector<int32_t>& ids, bool enabled) {
    const int n = int(ids.size());
    std::vector<int> ends;
    if (enabled && n >= kMinimum) {
        bool assistant = false;
        for (int i = kMinimum; i <= n; ++i) {
            if (assistant_boundary(ids, i)) {
                // Wave 70-S: Always emit a pre-<think>/</think> checkpoint,
                // including when i % kMinimum == 0 (e.g. P == 65536 -> pre = 65535)
                // or after a leading system-prompt cut, so Thinking OFF->ON
                // toggles match 65,535/65,536 (99.998%) instead of missing to 0.
                const int pre = (i % kMinimum) ? (i / kMinimum * kMinimum) : (i - 1);
                if (ends.empty()) {
                    if (pre >= kMinimum) ends.push_back(pre);
                } else if (i == n && pre >= kMinimum && ends.back() < pre) {
                    ends.push_back(pre);
                }
                ends.push_back(i);
                assistant = true;
            } else if (i < n && assistant && ids[size_t(i)] == kEosTokenId) {
                ends.push_back(i);
                assistant = false;
            } else if (i < n && ends.empty() && ids[size_t(i)] == kUserMarker) {
                ends.push_back(i);
            }
        }
        if (ends.empty()) ends.push_back(n / kMinimum * kMinimum);
    }
    if (ends.empty() || ends.back() != n) ends.push_back(n);
    return ends;
}

inline int lcp_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return int(i);
}

struct SlotMeta {
    std::string salt;
    std::vector<int32_t> tokens;   // committed conversation tokens (prompt + canonical reply)
    std::vector<int> segments;     // previous prefix::segments() schedule
    int earlier_len = 0;
    int prompt_len = 0;
    int live_len = 0;              // saved live snapshot length (when has_live_snapshot)
    bool has_live_snapshot = false;
    bool valid = false;
    uint64_t last_use = 0;
};

struct MatchResult {
    int slot = -1;
    int keep = 0;
    int source = Cold;
    bool hit = false;
    bool evicted = false;
    int evicted_slot = -1;
};

// Match one slot with the exact inherited boundary sweep. For a non-active
// slot the live boundary is eligible only when a live snapshot exists.
inline MatchResult match_slot(const SlotMeta& m, const std::vector<int32_t>& ids,
                              const std::vector<int>& current_ends,
                              bool is_active, int active_live_len) {
    MatchResult best;
    best.slot = -1;
    if (!m.valid || m.tokens.empty()) return best;
    const int lcp = lcp_len(m.tokens, ids);
    const int live_len = is_active ? active_live_len
                                   : (m.has_live_snapshot ? m.live_len : 0);
    const int live_source = is_active ? Live : SavedLive;
    const size_t n = std::min(m.segments.size(), current_ends.size());
    for (size_t i = 0; i < n; ++i) {
        const int pos = current_ends[i];
        if (m.segments[i] != pos || pos > lcp) break;
        if (live_len > 0 && pos == live_len) {
            best.keep = pos;
            best.source = live_source;
        } else if (pos == m.prompt_len && m.prompt_len > 0) {
            best.keep = pos;
            best.source = Prompt;
        } else if (pos == m.earlier_len && m.earlier_len > 0) {
            best.keep = pos;
            best.source = Earlier;
        }
    }
    // Wave 70-S: Exact <think> <-> </think> toggle fallback when an earlier
    // snapshot before the final assistant boundary exists (even if caller's
    // current_ends omitted the P % 256 == 0 pre-think cut).
    const int cur_len = int(ids.size());
    if (m.earlier_len >= kMinimum && m.earlier_len <= lcp && m.earlier_len > best.keep &&
        cur_len >= kMinimum && lcp == cur_len - 1 &&
        int(m.tokens.size()) >= cur_len &&
        assistant_boundary(ids, cur_len) &&
        assistant_boundary(m.tokens, cur_len)) {
        best.keep = m.earlier_len;
        best.source = Earlier;
    }
    best.hit = best.keep > 0;
    return best;
}

class Pool {
public:
    Pool() = default;

    // enabled=false disables persistent slots (index-0 placeholder only).
    void configure(int slots, size_t slot_bytes = 0, size_t cap_bytes = 0,
                   bool enabled = true) {
        if (!enabled) {
            meta_.assign(1, SlotMeta{});
            persistent_ = 0;
            return;
        }
        int n = std::max(1, std::min(kMaxSlots, slots));
        if (cap_bytes > 0 && slot_bytes > 0) {
            const size_t fit = cap_bytes / slot_bytes;
            const int cap_slots = int(std::max<size_t>(1, std::min<size_t>(size_t(kMaxSlots), fit)));
            n = std::min(n, cap_slots);
        }
        meta_.assign(size_t(n), SlotMeta{});
        persistent_ = n;
    }

    int num_slots() const { return int(meta_.size()); }
    int persistent_slots() const { return persistent_; }
    int ephemeral_slot() const { return persistent_; }

    const SlotMeta& slot(int i) const { return meta_[size_t(i)]; }
    SlotMeta& mutable_slot(int i) { return meta_[size_t(i)]; }

    // Rank-0 selection: longest valid prefix match among salt-compatible slots,
    // otherwise the first invalid slot, otherwise the least-recently-used slot.
    MatchResult find(const std::vector<int32_t>& ids, const std::vector<int>& ends,
                     const std::string& salt, int active_slot, int active_live_len) const {
        MatchResult out;
        const int n = int(meta_.size());
        uint64_t best_use = 0;
        bool have_hit = false;
        for (int i = 0; i < n; ++i) {
            const SlotMeta& m = meta_[size_t(i)];
            if (!m.valid || m.salt != salt) continue;
            const bool active = (i == active_slot);
            MatchResult r = match_slot(m, ids, ends, active, active_live_len);
            if (!r.hit) continue;
            if (!have_hit || r.keep > out.keep ||
                (r.keep == out.keep && m.last_use > best_use) ||
                (r.keep == out.keep && m.last_use == best_use && i < out.slot)) {
                out = r;
                out.slot = i;
                out.hit = true;
                have_hit = true;
                best_use = m.last_use;
            }
        }
        if (have_hit) return out;

        // Miss: allocate the first free slot, else evict the LRU conversation.
        int victim = -1;
        for (int i = 0; i < n; ++i) {
            if (!meta_[size_t(i)].valid) { victim = i; break; }
        }
        if (victim < 0) {
            uint64_t oldest = std::numeric_limits<uint64_t>::max();
            for (int i = 0; i < n; ++i) {
                const auto& m = meta_[size_t(i)];
                if (m.last_use < oldest ||
                    (m.last_use == oldest && victim >= 0 && i < victim)) {
                    oldest = m.last_use;
                    victim = i;
                }
            }
            out.evicted = victim >= 0;
            out.evicted_slot = victim;
        }
        out.slot = victim;
        out.keep = 0;
        out.source = Cold;
        out.hit = false;
        return out;
    }

    // Successful request: publish canonical metadata for the chosen slot.
    void commit(int slot, const std::vector<int32_t>& tokens,
                const std::vector<int>& segs, const std::string& salt,
                int earlier_len, int prompt_len, int live_len, uint64_t clock) {
        if (slot < 0 || slot >= int(meta_.size())) return;
        SlotMeta& m = meta_[size_t(slot)];
        m.tokens = tokens;
        m.segments = segs;
        m.salt = salt;
        m.earlier_len = earlier_len;
        m.prompt_len = prompt_len;
        m.live_len = live_len;
        m.has_live_snapshot = false;
        m.valid = true;
        m.last_use = clock;
    }

    // The slot was active and is about to be clobbered by a different slot:
    // its live state is now backed by the live snapshot at live_len.
    void mark_switched_away(int slot, int live_len) {
        if (slot < 0 || slot >= int(meta_.size())) return;
        SlotMeta& m = meta_[size_t(slot)];
        if (!m.valid || live_len <= 0) return;
        m.live_len = live_len;
        m.has_live_snapshot = true;
    }

    // Mirrors begin_request invalidation: snapshots longer than keep are dropped.
    void truncate_above(int slot, int keep) {
        if (slot < 0 || slot >= int(meta_.size())) return;
        SlotMeta& m = meta_[size_t(slot)];
        if (m.earlier_len > keep) m.earlier_len = 0;
        if (m.prompt_len > keep) m.prompt_len = 0;
        if (m.live_len > keep) {
            m.live_len = 0;
            m.has_live_snapshot = false;
        }
    }

    void sync_lengths(int slot, int earlier_len, int prompt_len, int* live_len) {
        if (slot < 0 || slot >= int(meta_.size())) return;
        SlotMeta& m = meta_[size_t(slot)];
        m.earlier_len = earlier_len;
        m.prompt_len = prompt_len;
        if (live_len) m.live_len = *live_len;
    }

    void touch(int slot, uint64_t clock) {
        if (slot < 0 || slot >= int(meta_.size())) return;
        meta_[size_t(slot)].last_use = clock;
    }

    void invalidate(int slot) {
        if (slot < 0 || slot >= int(meta_.size())) return;
        meta_[size_t(slot)] = SlotMeta{};
    }

    void clear() { meta_.assign(size_t(std::max(1, persistent_)), SlotMeta{}); }

private:
    std::vector<SlotMeta> meta_;
    int persistent_ = 0;
};

// Exact per-slot storage accounting (3 PrefixSnapshot buffers + full
// append-only snapshot with ratio-compressed banks + Engram history).
struct SlotStorageLayout {
    size_t snapshot_bytes = 0;      // one PrefixSnapshot
    size_t snapshots_total = 0;     // earlier + prompt + live
    size_t comp_kv_bytes = 0;
    size_t comp_kv_fp4_bytes = 0;
    size_t index_k_bytes = 0;
    size_t append_bytes = 0;
    size_t device_bytes = 0;
    size_t host_bytes = 0;          // comp_hist + h_comp_pinned (int32 per token)
};

inline SlotStorageLayout compute_slot_storage(
    int max_seq_len, bool save_fp4, int total_layers = 43, int window = 128,
    int head_dim = 512, int hidden = 5120, int index_head_dim = 128,
    int fp4_row_bytes = 288, int num_snapshots = 3) {
    SlotStorageLayout l;
    const size_t rings = size_t(total_layers) * size_t(window) * size_t(head_dim) * 2u;
    const size_t tail = size_t(3) * 2u * size_t(head_dim) * sizeof(float);
    const size_t norm = size_t(hidden) * 2u;
    l.snapshot_bytes = rings + 2u * tail + norm;
    l.snapshots_total = l.snapshot_bytes * size_t(num_snapshots);
    const size_t n = size_t(std::max(0, max_seq_len));
    const size_t rows_r2 = (n + 1) / 2; // banks 0..2 ratio 2
    const size_t rows_r1 = n;           // bank 3 ratio 1
    const size_t total_rows = 3u * rows_r2 + rows_r1;
    l.comp_kv_bytes = total_rows * size_t(head_dim) * 2u;
    l.comp_kv_fp4_bytes = save_fp4 ? total_rows * size_t(fp4_row_bytes) : 0u;
    l.index_k_bytes = total_rows * size_t(index_head_dim) * 2u;
    l.append_bytes = l.comp_kv_bytes + l.comp_kv_fp4_bytes + l.index_k_bytes;
    l.device_bytes = l.snapshots_total + l.append_bytes;
    // Engram host comp_hist + pinned mirror: 2 int32 histories; d_comp_hist
    // restore source is copied from host comp_hist (device copy included in host).
    l.host_bytes = 2u * n * sizeof(int32_t);
    return l;
}

} // namespace prefix_pool
} // namespace aldrise_dsv41
