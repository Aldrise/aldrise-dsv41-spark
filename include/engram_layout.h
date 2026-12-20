#pragma once

#include <cstdint>
#include <string>
#include <unistd.h>

namespace aldrise_dsv41::engram_layout {

// Two availability bits per layer. Intersect the masks across the cluster
// before choosing a partition. Mixing layouts within one layer loses rows.
constexpr uint32_t bit(int slot, int parts) {
    return 1u << (slot * 2 + (parts - 3));
}

// TP4 may use three complete shards on ranks 0..2. Reserve separate
// capability bits so an older peer cannot silently halve shard zero.
constexpr uint32_t capability(int slot, int parts, int tp) {
    return tp == 4 && parts == 3 ? 1u << (4+slot) : bit(slot, parts);
}

constexpr int select(uint32_t common, int slot, int tp) {
    if (tp == 4 && (common & bit(slot, 4))) return 4;
    return (common & capability(slot, 3, tp)) ? 3 : 0;
}

constexpr bool owns(int rank, int parts) {
    return rank >= 0 && rank < parts;
}

inline std::string path(const std::string& dir, int slot, int rank, int parts) {
    if (!owns(rank, parts)) return {};
    return dir + "/engram-l" + (slot == 0 ? "1" : "14") + "-r"
        + std::to_string(rank) + "of" + std::to_string(parts) + ".bin";
}

inline uint32_t available(const std::string& dir, int rank, int tp) {
    uint32_t flags = 0;
    for (int slot = 0; slot < 2; ++slot) {
        for (int parts = 3; parts <= tp; ++parts) {
            if (!owns(rank, parts) || ::access(path(dir, slot, rank, parts).c_str(), R_OK) == 0)
                flags |= capability(slot, parts, tp);
        }
    }
    return flags;
}

} // namespace aldrise_dsv41::engram_layout
