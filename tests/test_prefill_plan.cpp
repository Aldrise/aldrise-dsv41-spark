#include "prefill_plan.h"
#include <cassert>
#include <cstdio>
#include <cstdint>

using namespace aldrise_dsv41::prefill_plan;

static void check(int cap, int p) {
    int at = 0;
    const int old_tail = p % standard;
    while (at < p) {
        const int m = next(cap, p, at);
        assert(m > 0 && m <= cap && m <= p-at);
        if (cap <= standard) assert(m == std::min(cap, p-at));
        else {
            const bool tiny = old_tail && old_tail < min_tail;
            if (m < min_tail) assert(tiny && m == old_tail && at == p-m);
            if (tiny && at + m == p) assert(m == old_tail);
            if (at + m < p) assert(m >= min_tail);
            assert(at % standard == 0);
            if (at + m < p) assert(m % standard == 0);
            // The GEMMs subdivide each large chunk exactly like the old schedule.
            for (int row = 0; row < m; row += standard)
                assert(std::min(m-row, standard) == std::min(p-at-row, standard));
        }
        at += m;
    }
    assert(at == p);
}

static int chunks(bool pc, int cap, int n) {
    int at = 0, c = 0;
    while (at < n) { int m = next(cap, n, at, pc); assert(m > 0); at += m; ++c; }
    return c;
}

int main() {
    constexpr uint64_t mib = 1ull << 20;
    static_assert(capacity(3, 16384) == 4096 && capacity(3, 127) == 127);
    static_assert(capacity(4, 0) == 4096 && capacity(4, 16384) == 16384 &&
                  capacity(4, 24576) == 24576 && capacity(4, 32768) == 32768 && !capacity(4, 32769));
    static_assert(catalog(4096, 13) == 13 && agrees(13, catalog(4096, 3)));
    static_assert(!agrees(catalog(8192, 13), catalog(4096, 13)));
    static_assert(!agrees(catalog(8192, 13), catalog(8193, 13)));
    static_assert(tp4_slot(4096, 48*mib) == 48*mib && tp4_slot(8192, 48*mib) == 96*mib);
    static_assert(tp4_slot(12288, 48*mib) == 144*mib && tp4_slot(16384, 48*mib) == 192*mib);
    static_assert(tp4_slot(24576, 48*mib) == 288*mib && tp4_slot(32768, 48*mib) == 384*mib);
    static_assert(tp4_slot(32768, 384*mib+1) == 384*mib+4096);
    static_assert(!tp4_slot(32769, 48*mib) && !tp4_slot(0, 48*mib));
    static_assert(!tp4_slot(4096, UINT64_MAX) && !tp4_slot(4096, UINT32_MAX));
    static_assert(!tp4_slot(4096, 2731*mib) && tp4_slot(4096, 2728*mib) == 2728*mib);
    uint64_t total = 0;
    for (int cap=1;cap<=tp4_max;++cap) {
        const uint32_t tag = catalog(cap, 0xb);
        assert(agrees(tag, catalog(cap, 0xc)));
        assert(!agrees(tag, catalog(cap+1, 0xb)));
        assert((tag & 0xffffu)==0xb);
        const uint32_t slot = tp4_slot(std::max(cap, 64), 48*mib);
        assert(slot && slot % 4096 == 0 && slot >= row_bytes*std::max(cap,64));
        assert(slot >= ((cap+31)&~31)*10240u);
        if (cap <= standard) {
            for(int p: {1,127,128,4097,16383,16384,33792}) { check(cap,p); ++total; }
        } else if (cap <= 16384 || (cap % 256) == 0 || cap >= tp4_max - 4) {
            for (int p=1;p<=33792;++p) { check(cap,p); ++total; }
        }
    }
    static_assert(next(16384, 16357, 0, false) == 16357);
    static_assert(next(32768, 32247, 0, false) == 32247);
    assert(chunks(false, 16384, 16357) == 1);
    assert(chunks(false, 16384, 32247) == 2);
    assert(chunks(false, 16384, 65505) == 4);
    assert(chunks(false, 16384, 128939) == 8);
    assert(chunks(false, 32768, 32247) == 1);
    assert(chunks(false, 32768, 65505) == 2);
    assert(chunks(false, 32768, 128939) == 4);
    assert(next(16384, 16357, 0, true) == 16128 || next(16384, 16357, 0, true) == 16357);
    printf("PASS %llu plans, 32768 capacity/slot/catalog checks + P1 cold single-chunk\n", (unsigned long long)total);
}
