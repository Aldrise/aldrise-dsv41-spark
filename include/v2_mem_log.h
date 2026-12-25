#pragma once
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace aldrise_dsv41 {

// GB10 shares one memory pool between CPU and GPU, so MemAvailable covers both.
inline long mem_available_mib() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[128];
    long kib = -1;
    while (std::fgets(line, sizeof(line), f))
        if (std::sscanf(line, "MemAvailable: %ld kB", &kib) == 1) break;
    std::fclose(f);
    return kib < 0 ? -1 : kib / 1024;
}

// One line per captured graph. Captures are rare and already synchronize the
// stream, so this does not touch the replay path.
inline void log_graph_memory(const char* kind, int slots, int rows, std::size_t held, long before_mib,
                             double build_ms = 0.0) {
    const long now = mem_available_mib();
    std::fprintf(stderr, "[dsv41-mem] graph %s slots=%d rows=%d held=%zu available=%ld MiB (%+ld) build=%.1f ms\n",
                 kind, slots, rows, held, now, now - before_mib, build_ms);
}

// Free memory below which new graphs replace the least recently used ones
// instead of adding to them. 0 keeps every graph.
inline long graph_free_floor_mib() {
    static const long floor = [] {
        const char* v = std::getenv("DSV41_GRAPH_FREE_FLOOR_MIB");
        return (v && *v) ? std::atol(v) : 3072L;
    }();
    return floor;
}

} // namespace aldrise_dsv41
