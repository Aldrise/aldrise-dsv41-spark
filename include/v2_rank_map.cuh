#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

namespace aldrise_dsv41 {

struct V2RankMap {
    static constexpr int PERIOD = 128;
    static constexpr int MAXW = 64;
    uint8_t owner[PERIOD];
    uint8_t lslot[PERIOD];
    uint8_t inv[4][MAXW];
    uint8_t w[4];
    uint8_t max_w;
    uint8_t balanced;
    uint16_t pad;

    __host__ __device__ int global_to_owner(int g) const {
        if (balanced) return g & 3;
        return int(owner[g & 127]);
    }
    __host__ __device__ int global_to_local(int g) const {
        if (balanced) return g >> 2;
        const int p = g & 127, r = int(owner[p]);
        return (g >> 7) * int(w[r]) + int(lslot[p]);
    }
    __host__ __device__ int local_to_global(int r, int l) const {
        if (balanced) return (l << 2) + r;
        const int wr = int(w[r]);
        if (wr <= 0 || l < 0) return 0;
        const int b = l / wr, s = l - b * wr;
        return (b << 7) + int(inv[r][s]);
    }
    __host__ __device__ int local_rows(int r, int rows) const {
        if (rows <= 0) return 0;
        if (balanced) return (rows + 3 - r) / 4;
        const int full = rows >> 7, rem = rows & 127;
        int cnt = full * int(w[r]);
        for (int i = 0; i < rem; ++i) cnt += (owner[i] == r);
        return cnt;
    }
    __host__ __device__ int max_local_rows(int rows) const {
        int m = 0;
        for (int r = 0; r < 4; ++r) {
            int v = local_rows(r, rows);
            if (v > m) m = v;
        }
        return m;
    }

    static V2RankMap balanced_map() {
        V2RankMap m{};
        m.balanced = 1;
        m.max_w = 32;
        for (int r = 0; r < 4; ++r) {
            m.w[r] = 32;
            for (int s = 0; s < MAXW; ++s) m.inv[r][s] = 0;
        }
        for (int p = 0; p < PERIOD; ++p) {
            int r = p & 3;
            m.owner[p] = uint8_t(r);
            m.lslot[p] = uint8_t(p >> 2);
            m.inv[r][p >> 2] = uint8_t(p);
        }
        return m;
    }

    static bool parse_weights(const char* text, V2RankMap& out, char* err, size_t errn) {
        int vals[4] = {0, 0, 0, 0};
        if (!text || !*text) return false;
        // Accept compact 8-digit form "17171713" -> {17,17,17,13} (passes numeric env filters)
        // in addition to comma-separated "17,17,17,13".
        size_t len = std::strlen(text);
        if (len == 8) {
            bool all_dig = true;
            for (size_t i = 0; i < 8; ++i)
                if (text[i] < '0' || text[i] > '9') { all_dig = false; break; }
            if (all_dig) {
                char buf[16];
                snprintf(buf, sizeof(buf), "%c%c,%c%c,%c%c,%c%c",
                         text[0], text[1], text[2], text[3], text[4], text[5], text[6], text[7]);
                return parse_weights(buf, out, err, errn);
            }
        }
        const char* p = text;
        int sum = 0, maxv = 0;
        for (int r = 0; r < 4; ++r) {
            while (*p == ' ' || *p == '\t') ++p;
            if (*p < '0' || *p > '9') {
                if (err && errn) snprintf(err, errn, "expected 4 comma-separated weights");
                return false;
            }
            int v = 0;
            while (*p >= '0' && *p <= '9') {
                if (v > 1000) break;
                v = v * 10 + (*p - '0');
                ++p;
            }
            vals[r] = v;
            sum += v;
            maxv = std::max(maxv, v);
            if (r < 3) {
                while (*p == ' ' || *p == '\t') ++p;
                if (*p != ',') {
                    if (err && errn) snprintf(err, errn, "expected ',' after weight %d", r);
                    return false;
                }
                ++p;
            }
        }
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
        if (*p) {
            if (err && errn) snprintf(err, errn, "trailing text in rank weights");
            return false;
        }
        if (sum == 64) {
            // Backward compatibility: sum-64 weights define a period-64 map.
            // Doubling into period-128 reproduces the identical schedule.
            for (int r = 0; r < 4; ++r) vals[r] *= 2;
            sum = 128;
            maxv *= 2;
        }
        if (sum != 128) {
            if (err && errn) snprintf(err, errn, "rank weights sum to %d, expected 64 or 128", sum);
            return false;
        }
        if (maxv > V2RankMap::MAXW) {
            if (err && errn) snprintf(err, errn, "rank weight %d exceeds supported max %d", maxv, V2RankMap::MAXW);
            return false;
        }
        bool bal = vals[0] == 32 && vals[1] == 32 && vals[2] == 32 && vals[3] == 32;
        if (bal) { out = balanced_map(); return true; }
        V2RankMap m{};
        m.balanced = 0;
        int cnt[4] = {0, 0, 0, 0};
        for (int i = 0; i < PERIOD; ++i) {
            int best = -1;
            double best_val = -1e300;
            for (int r = 0; r < 4; ++r) {
                if (cnt[r] >= vals[r]) continue;
                double v = double(vals[r]) * double(i + 1) - double(PERIOD) * double(cnt[r]);
                if (v > best_val + 1e-12) { best_val = v; best = r; }
            }
            if (best < 0) {
                if (err && errn) snprintf(err, errn, "failed to allocate periodic owners");
                return false;
            }
            m.owner[i] = uint8_t(best);
            m.lslot[i] = uint8_t(cnt[best]);
            m.inv[best][cnt[best]] = uint8_t(i);
            ++cnt[best];
        }
        for (int r = 0; r < 4; ++r) {
            if (cnt[r] != vals[r]) {
                if (err && errn) snprintf(err, errn, "owner count mismatch for rank %d", r);
                return false;
            }
            m.w[r] = uint8_t(vals[r]);
            for (int s = vals[r]; s < MAXW; ++s) m.inv[r][s] = 0;
        }
        m.max_w = uint8_t(maxv);
        out = m;
        return true;
    }
};

inline V2RankMap v2_rank_map_default() {
    return V2RankMap::balanced_map();
}

inline V2RankMap v2_rank_map_from_env(bool* ok_out = nullptr) {
    const char* s = std::getenv("DSV41_V2_RANK_WEIGHTS");
    if (!s || !*s) {
        if (ok_out) *ok_out = true;
        return v2_rank_map_default();
    }
    V2RankMap m{};
    char err[160] = {};
    if (!V2RankMap::parse_weights(s, m, err, sizeof(err))) {
        fprintf(stderr, "[dsv41-v2] invalid DSV41_V2_RANK_WEIGHTS='%s': %s (using 16,16,16,16)\n",
                s, err[0] ? err : "parse error");
        if (ok_out) *ok_out = false;
        return v2_rank_map_default();
    }
    if (ok_out) *ok_out = true;
    return m;
}

// Prefill FP8 cuBLASLt GEMM row count: align local rows to 16 while
// avoiding 128-row tile counts divisible by 3 (observed 3-4x cuBLASLt
// heuristic slow path on GB10 at ceil(M/128) % 3 == 0). Row-wise results
// are independent of M; the caller must allocate v2_prefill_buf_rows rows.
inline __host__ __device__ int v2_prefill_gemm_pad(int rows) {
    if (rows <= 1408) return rows;
    int blocks = (rows + 127) / 128;
    if ((blocks % 3) == 0) return blocks * 128 + 16;
    return (rows + 15) & ~15;
}
inline __host__ __device__ int v2_prefill_buf_rows(int rows) {
    if (rows <= 0) return 0;
    if (rows <= 1408) return (rows + 15) & ~15;
    const int gm = v2_prefill_gemm_pad(rows);
    return gm > rows ? gm + 16 : rows;
}

inline int v2_rank_map_loc_pad(const V2RankMap& m, int rows_padded) {
    int mx = m.balanced ? rows_padded / 4 : 0;
    if (!m.balanced)
        for (int r = 0; r < 4; ++r) mx = std::max(mx, m.local_rows(r, rows_padded));
    return (mx + 15) & ~15;
}

inline int v2_rank_map_max_local_rows(const V2RankMap& m, int rows) {
    int mx = 0;
    for (int r = 0; r < 4; ++r) mx = std::max(mx, m.local_rows(r, rows));
    return mx;
}

struct V2RowPos {
    V2RankMap map;
    int base_pos;
    int first_pos;
    int step;
    int rank;
    int active;

    static __host__ __device__ V2RowPos linear(int start, int row_step = 1, int row_rank = 0) {
        V2RowPos p{};
        p.base_pos = 0;
        p.first_pos = start;
        p.step = row_step;
        p.rank = row_rank;
        p.active = 0;
        return p;
    }
    __host__ __device__ int pos(int r) const {
        if (active) return base_pos + map.local_to_global(rank, r);
        return first_pos + r * step;
    }
    __host__ __device__ int group_pos(int r) const {
        if (active) return base_pos + map.local_to_global(rank, r & ~3);
        return first_pos + (r & ~3) * step;
    }
    // Candidate masks hold only the rows this rank owns, in local order. A rank
    // never reads another rank's mask rows, so global rows would leave 3/4 unused.
    __host__ __device__ int mask_row(int r) const { return r; }
};

inline V2RowPos v2_row_pos_for(const V2RankMap& m, int base_pos, int rank, int old_first, int old_step) {
    if (m.balanced) return V2RowPos::linear(old_first, old_step, rank);
    V2RowPos p{};
    p.map = m;
    p.base_pos = base_pos;
    p.first_pos = old_first;
    p.step = old_step;
    p.rank = rank;
    p.active = 1;
    return p;
}

} // namespace aldrise_dsv41
