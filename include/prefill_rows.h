#pragma once

#include <algorithm>

namespace aldrise_dsv41::prefill_rows {

// Only fresh prompts on the 40-layer 1214 topology can use this schedule.
// L20 is the last producer of shared compressed KV and candidate rows.
inline constexpr int layers = 40;
inline constexpr int last_source = 20;
inline constexpr int window = 128;
inline constexpr int alignment = 256;
inline constexpr int sp_min_rows = 512;

// The small-request path and verification reuse the same buffers. Larger
// SP requests retain only the rows cyclically owned by this GPU.
inline constexpr int residual_capacity(int capacity, bool sp4) {
    if (!sp4 || capacity < sp_min_rows) return capacity;
    return std::max(sp_min_rows - 1, (capacity + 3) / 4);
}

inline constexpr int omit(int remaining) {
    return std::min(layers - last_source - 1, remaining / window);
}

// prompt == 0 selects ordinary full-row execution. Retain at least one
// window of this chunk for taps and ring writes. Each later layer can
// reach back another window. Round down to the indexer's tile boundary.
inline constexpr int skip(int layer, int prompt, int start, int rows) {
    if (layer <= last_source || layer >= layers || prompt <= 0 || rows <= window)
        return 0;
    const int unreachable = prompt - start - (layers - layer) * window;
    const int limit = std::min(rows - window, unreachable);
    return std::max(0, limit) / alignment * alignment;
}

// Wave 73: Explicit alignment variant (e.g. 128 on non-indexer tail layers
// L21..L39 where only SWA W=128 + TP=4 alignment is required).
inline constexpr int skip_aligned(int layer, int prompt, int start, int rows, int align) {
    if (layer <= last_source || layer >= layers || prompt <= 0 || rows <= window)
        return 0;
    const int unreachable = prompt - start - (layers - layer) * window;
    const int limit = std::min(rows - window, unreachable);
    const int a = (align >= 4) ? align : alignment;
    return std::max(0, limit) / a * a;
}

} // namespace aldrise_dsv41::prefill_rows
