#pragma once

#include <algorithm>
#include <cstdint>

namespace aldrise_dsv41::prefill_plan {

constexpr int standard = 4096;
constexpr int tp4_max = 32768;
constexpr int min_tail = 128;
constexpr uint64_t row_bytes = 6144u * 2u;

// Keep the original clamp on TP3. A positive TP4 request above the tested
// ceiling fails at startup instead of silently changing the schedule.
constexpr int capacity(int tp, int requested) {
    const int rows = requested > 0 ? requested : standard;
    if (tp == 3) return std::min(rows, standard);
    return tp == 4 && rows <= tp4_max ? rows : 0;
}

// Preserve every legacy final 1..127-row launch, including its exact origin.
// Keep all remaining starts aligned to the original GEMM chunk boundaries.
// P1: for cold (prefix_cache == false) requests, never split a final tail
// off a chunk that fits in cap.  This removes the extra 40-layer tail launch
// (e.g. 16,357 -> 16,128 + 229) while prefix-cache schedules keep their
// original 256-aligned segment boundaries bit-exact.
constexpr int next(int cap, int total, int at, bool prefix_cache = true) {
    const int remaining = total - at;
    if (cap <= standard || remaining < min_tail) return std::min(cap, remaining);
    if (!prefix_cache && remaining <= cap) return remaining;
    // Wave 72 (P9a): avoid starved 40-layer tail chunks on cold prompts (e.g.
    // 36,765 -> 16,384 + 10,240 + 10,141 instead of 16,384 + 16,384 + 3,997).
    if (!prefix_cache && remaining > cap && remaining <= 2 * cap && (remaining - cap) < 8192) {
        const int half = ((remaining / 2 + 255) & ~255);
        if (half >= min_tail && half <= cap && remaining - half >= min_tail) return half;
    }
    const int tail = total % standard;
    const int bulk = remaining - (tail < min_tail ? tail : 0);
    if (bulk <= cap) return bulk;
    return cap / standard * standard;
}

// One BF16 Engram collective is larger than any hidden-state transfer.
// Round up the user override, enforce the payload floor, and check the
// 32-bit slot and maximum TP4 ring peer strides before narrowing.
constexpr uint32_t tp4_slot(int cap, uint64_t requested) {
    if (cap < 1 || cap > tp4_max || requested > 0xfffff000ull) return 0;
    const uint64_t bytes = (std::max(requested, row_bytes * cap) + 4095u) & ~4095ull;
    const uint64_t mib = 1ull << 20;
    const uint64_t phase = (((bytes + 3) / 4 + mib - 1) / mib) * mib;
    return phase * 6 <= UINT32_MAX ? uint32_t(bytes) : 0;
}

// Bits 0..15 are capability flags. Bits 16..31 advertise the per-rank chunk
// capacity. Zero is the legacy 4096-row schedule. Keep the wire size fixed.
constexpr uint32_t catalog(int cap, uint32_t flags) {
    return (uint32_t(cap == standard ? 0 : cap) << 16) | (flags & 0xffffu);
}
constexpr bool agrees(uint32_t a, uint32_t b) {
    return (a >> 16) == (b >> 16);
}

} // namespace aldrise_dsv41::prefill_plan
