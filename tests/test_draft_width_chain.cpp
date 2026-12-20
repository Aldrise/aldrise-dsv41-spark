// CPU-only bounds check for chained 2-block draft_width (n_slots <= 14).
#include "draft_width.h"
#include <cassert>
#include <cstdio>
#include <random>
using namespace aldrise_dsv41::draft_width;

int main() {
    std::mt19937 rng(123);
    int32_t first[max_slots], second[max_slots];
    float confidence[max_slots], gap[max_slots];
    constexpr int vocab = 1024;
    for (int round = 0; round < 128; ++round) {
        for (int i = 0; i < max_slots; ++i) {
            first[i] = round * 31 + i;
            second[i] = (round & 1) ? int(rng() % 17) - 1 : vocab;
            confidence[i] = float(rng() % 101) * 0.01f;
            gap[i] = float(rng() % 300) * 0.01f;
        }
        for (int ns : {7, 10, 14}) {
            for (int limit = 0; limit <= 15; ++limit) {
                for (int minimum = 0; minimum <= 15; ++minimum) {
                    auto p = choose_n(confidence, first, second, gap, vocab, minimum, limit, ns);
                    assert(p.primary >= std::min({minimum, limit, ns}));
                    assert(p.primary <= ns && p.primary <= limit);
                    assert(p.branch == -1 || (p.branch >= 0 && p.branch < p.primary &&
                           second[p.branch] >= 0 && second[p.branch] < vocab &&
                           second[p.branch] != first[p.branch]));
                    const int room = limit - p.primary - int(p.branch >= 0);
                    assert(room >= 0);
                    int32_t suffix[15]{};
                    for (int j = 0; j < ns - p.primary; ++j)
                        suffix[j] = (round & 1) ? first[p.primary + j] : second[p.primary + j];
                    for (int match : {0, 4, 5, 8, 9, 15, 512}) {
                        int b = extension_n(15, match, room, p, suffix, first, second, ns);
                        assert(b >= 0 && b <= room);
                    }
                    const int copied = copy_room(p, 9, 2, 63);
                    assert(copied == 0 || (copied > 2 && p.primary + copied == 63 && p.branch == -1));
                }
            }
        }
    }
    // Layer-20 causal prefix verify_cut: any topological prefix [0,cut) is lossless.
    int32_t parent[14];
    for (int M = 6; M <= 14; ++M) {
        for (int i = 0; i < M; ++i) parent[i] = i - 1;
        for (int cut = 0; cut <= M; ++cut)
            assert(causal_prefix(parent, M, cut) == (cut > 0 && cut < M));
        // A fork attached before the cut stays valid; forked rows can be pruned.
        parent[M - 1] = 2;
        for (int cut = 1; cut < M; ++cut) assert(causal_prefix(parent, M, cut));
        // Invalid ordering is rejected.
        parent[M - 1] = M - 1;
        assert(!causal_prefix(parent, M, M / 2));
    }
    // Reproduce decode_loop verify_cut selection at M=6..14 with falling confidence:
    // causal prefix reaches <0.10 at j=3 and prunes a nonempty doomed tail.
    {
        int32_t dsp[14] = {0};
        float cf[14], gaps[14];
        int32_t top2[14];
        for (int i = 0; i < 14; ++i) {
            dsp[i] = 100 + i; top2[i] = 200 + i; cf[i] = 0.35f; gaps[i] = 0.f;
        }
        const int slots_n = 14;
        const auto causal = choose_n(cf, dsp, top2, gaps, 1024, 0, slots_n, slots_n);
        for (int M = 6; M <= 14; ++M) {
            int cut = 0;
            double prefix = 1.0;
            for (int j = 1; j < M && j <= slots_n; ++j) {
                if (j >= 3 && prefix < 0.10) { cut = j; break; }
                prefix *= causal.primary_prob[j - 1];
            }
            assert(cut >= 3 && cut < M);
            for (int i = 0; i < M; ++i) parent[i] = i - 1;
            assert(causal_prefix(parent, M, cut));
            assert(M - cut > 0); // pruned_rows > 0
        }
    }
    puts("PASS chained draft_width bounds (7/10/14 slots) + verify_cut causal_prefix M=6..14");
    return 0;
}
