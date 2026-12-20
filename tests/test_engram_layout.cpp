#include "engram_layout.h"
#include <cassert>
#include <cstdio>

int main() {
    namespace layout = aldrise_dsv41::engram_layout;
    assert(layout::path("e", 0, 3, 3).empty());
    assert(layout::path("e", 1, 3, 4) == "e/engram-l14-r3of4.bin");
    assert(layout::path("e", 0, 0, 3) == "e/engram-l1-r0of3.bin");
    const unsigned idle = layout::available("/dev/null/not-a-directory", 3, 4);
    for (int slot : {0, 1}) {
        assert(layout::select(idle, slot, 4) == 3);
        assert(layout::select(idle & 15u, slot, 4) == 0);
        assert(layout::select(15u & ~layout::bit(slot,4), slot, 4) == 0);
    }
    for (int tp : {3, 4}) {
        const unsigned cases = 1u << (4 * tp);
        for (unsigned scenario = 0; scenario < cases; ++scenario) {
            unsigned common = 0xffffu;
            for (int r = 0; r < tp; ++r) {
                unsigned mask = 0;
                const unsigned choices = (scenario >> (4*r)) & 15;
                for (int slot : {0,1}) for (int parts=3; parts<=tp; ++parts)
                    if (!layout::owns(r,parts) || (choices & layout::bit(slot,parts)))
                        mask |= layout::capability(slot,parts,tp);
                common &= mask;
            }
            for (int slot : {0, 1}) {
                int n3 = 0, n4 = 0;
                for (int rank = 0; rank < tp; ++rank) {
                    const int choices = (scenario >> (4 * rank + 2 * slot)) & 3;
                    n3 += rank<3 && (choices & 1);
                    n4 += (choices & 2) != 0;
                }
                const int want = (tp == 4 && n4 == 4) ? 4 : (n3 == 3 ? 3 : 0);
                assert(layout::select(common, slot, tp) == want);
            }
        }
        std::printf("PASS TP%d %u shard combinations\n", tp, cases);
    }
}
