#pragma once
#include <cstddef>
#include <cstdio>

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
inline void log_graph_memory(const char* kind, int slots, int rows, std::size_t held, long before_mib) {
    const long now = mem_available_mib();
    std::fprintf(stderr, "[dsv41-mem] graph %s slots=%d rows=%d held=%zu available=%ld MiB (%+ld)\n",
                 kind, slots, rows, held, now, now - before_mib);
}

} // namespace aldrise_dsv41
