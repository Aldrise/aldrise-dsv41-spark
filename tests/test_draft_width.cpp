// CPU-only check for legal widths and terminal branches at every output budget.
#include "draft_width.h"
#include <cassert>
#include <cstdio>
#include <random>
using namespace aldrise_dsv41::draft_width;

int main() {
    int32_t tree[] = {-1, 0, 1, 2, 3, 2, 5};
    assert(shared_ancestor(tree, 7, 3));
    assert(!shared_ancestor(tree, 7, 4));
    tree[5] = 0;
    assert(!shared_ancestor(tree, 7, 3));
    tree[5] = 1;
    assert(!shared_ancestor(tree, 7, 3));
    assert(!shared_ancestor(tree, 7, 0));
    assert(!shared_ancestor(tree, 7, 7));
    Shape linear{};
    linear.primary = 7;
    linear.reach = .30;
    assert(copy_room(linear, 8, 2, 63) == 0);
    assert(copy_room(linear, 9, 1, 63) == 0);
    assert(copy_room(linear, 9, 2, 9) == 0);
    assert(copy_room(linear, 9, 2, 10) == 3);
    assert(copy_room(linear, 9, 2, 63) == 56);
    linear.reach = .29;
    assert(copy_room(linear, 9, 2, 63) == 0);
    linear.reach = 1.;
    linear.branch = 0;
    assert(copy_room(linear, 9, 2, 63) == 0);
    std::mt19937 rng(42);
    int32_t first[slots], second[slots];
    float confidence[slots], gap[slots];
    constexpr int vocab = 1024;
    for (int round = 0; round < 128; ++round) {
        for (int i = 0; i < slots; ++i) {
            first[i] = i;
            second[i] = round % 2 ? int(rng() % 13) - 1 : vocab;
            confidence[i] = round < 2 ? float(round) : float(rng() % 101) * 0.01f;
            gap[i] = float(rng() % 300) * 0.01f;
        }
        for (int limit = 0; limit <= 15; ++limit) {
            for (int minimum = 0; minimum <= 15; ++minimum) {
                auto p = choose(confidence, first, second, gap, vocab, minimum, limit);
                assert(p.primary >= std::min({minimum, limit, slots}));
                assert(p.primary <= slots && p.primary <= limit);
                assert(p.branch == -1 || (p.branch >= 0 && p.branch < p.primary &&
                       second[p.branch] >= 0 && second[p.branch] < vocab &&
                       second[p.branch] != first[p.branch]));
                const int room = limit - p.primary - int(p.branch >= 0);
                assert(room >= 0);
                for (int match : {0, 4, 5, 8, 9, 15, 512}) {
                    int a = direct(15, match, limit);
                    int32_t suffix[15]{};
                    for (int j = 0; j < slots - p.primary; ++j)
                        suffix[j] = (round & 1) ? first[p.primary + j] : second[p.primary + j];
                    int b = extension(15, match, room, p, suffix, first, second);
                    for (int cap = limit; cap <= 63; ++cap) {
                        int c = copy_room(p, match, b, cap);
                        assert(!c || (c > b && p.primary + c == cap && p.branch == -1));
                    }
                    assert(a >= 0 && a <= limit && b >= 0 && b <= room);
                }
            }
        }
    }
    puts("PASS draft tree bounds for 32768 cases");
}
