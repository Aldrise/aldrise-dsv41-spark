// CPU only. Validate dependencies independently of tensor arithmetic.
#include "prefill_rows.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

namespace rows = aldrise_dsv41::prefill_rows;

static_assert(rows::skip(20, 16384, 0, 16384) == 0);
static_assert(rows::skip(39, 383, 0, 383) == 0);
static_assert(rows::skip(39, 384, 0, 384) == 256);
static_assert(rows::skip(39, 4096, 0, 4096) == 3840);
static_assert(rows::skip(39, 4097, 4096, 1) == 0);
static_assert(rows::skip(39, 0, 0, 16384) == 0);
static_assert(rows::omit(127) == 0 && rows::omit(128) == 1 && rows::omit(2432) == 19);

// A valid layer input produces a valid KV row immediately. Its output is
// valid only when every input in the preceding 128-position causal window
// is also valid. L0..20 populate all compressed history and candidate masks.
static long long simulate(int prompt, int chunk, bool trim) {
    struct State { int last = -1, consecutive = 0; };
    std::array<State, rows::layers> state{};
    std::vector<unsigned char> valid(chunk);
    long long work = 0;
    int tap_rows = 0;
    for (int start = 0; start < prompt; start += chunk) {
        const int count = std::min(chunk, prompt - start);
        const int omit = rows::omit(prompt - start - count);
        std::fill(valid.begin(), valid.begin() + count, 1);
        int previous = 0;
        for (int layer = 0; layer < rows::layers - omit; ++layer) {
            const int first = rows::skip(layer, trim ? prompt : 0, start, count);
            assert(first >= previous && first % 256 == 0);
            assert(count - first >= std::min(count, 128));
            if (layer <= 20 || !trim) assert(first == 0);
            previous = first;
            work += count - first;
            auto& st = state[layer];
            if (st.last + 1 != start + first) st.consecutive = 0;
            for (int i = first; i < count; ++i) {
                const int pos = start + i;
                if (layer >= 37 && pos >= prompt - 128) {
                    assert(!omit && valid[i]);
                    ++tap_rows;
                }
                st.last = pos;
                st.consecutive = valid[i] ? st.consecutive + 1 : 0;
                valid[i] = st.consecutive >= std::min(128, pos + 1);
                if (layer <= 20) assert(valid[i]);
            }
        }
        if (start + count == prompt) assert(!omit && valid[count - 1]);
    }
    assert(tap_rows == 3 * std::min(prompt, 128));
    for (auto st : state) {
        assert(st.last == prompt - 1);
        assert(st.consecutive >= std::min(128, prompt));
    }
    return work;
}

int main() {
    for (int cap=64;cap<=16384;++cap) {
        using namespace aldrise_dsv41::prefill_rows;
        if (residual_capacity(cap,false)!=cap) return 2;
        int local=residual_capacity(cap,true);
        if (local < std::min(sp_min_rows-1,cap) || local < (cap+3)/4 || local>cap) return 3;
        if (cap>=2048 && local!=(cap+3)/4) return 4;
    }

    int cases = 0;
    for (int chunk : {1, 127, 128, 129, 255, 256, 257, 383, 384, 385, 512, 768,
                      1024, 2048, 4095, 4096, 8192, 12288, 16384}) {
        for (int prompt : {1, 127, 128, 129, 383, 384, 385, 2431, 2432, 2433,
                           std::max(1, chunk - 1), chunk, chunk + 1, chunk + 127,
                           chunk + 128, chunk + 129, chunk + 2431, chunk + 2432,
                           chunk + 2433, 2 * chunk + 1, 3 * chunk - 1, 4 * chunk}) {
            const auto bounded = simulate(prompt, chunk, false);
            const auto trimmed = simulate(prompt, chunk, true);
            assert(trimmed <= bounded && bounded <= 40LL * prompt);
            ++cases;
        }
    }
    for (int chunk : {4096, 8192, 12288, 16384}) {
        for (int prompt : {4096, 16384, 32769, 131072}) {
            const auto bounded = simulate(prompt, chunk, false);
            const auto trimmed = simulate(prompt, chunk, true);
            printf("prompt=%d chunk=%d full=%d bounded=%lld bounded_rows=%lld\n",
                   prompt, chunk, 40 * prompt, bounded, trimmed);
            ++cases;
        }
    }
    printf("PASS %d schedules, final row, all layer rings and all MTP taps\n", cases);
}
