#pragma once
// Wave 22-B: decode index-score + top-k decode kernel ILP/occupancy wins.
// Exact arithmetic order preserved relative to live r34 kernels:
//   * k_index_scores_w22: ILP parallel shuffles across ILP heads per key
//     (identical per-head dot/FMA/shuffle tree and identical head-order sum).
//   * k_topk_row_w22: same radix-top-k histogram/threshold/tie order, launched
//     with NWARPS > 4 (8/16/32) to cut per-row selection latency.
#include "dsv41_aldrise.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace aldrise_dsv41 {

// Wave 42: per-slot descriptor for multi-slot batched decode indexer
// scoring/top-k. Pointer fields are already offset to each slot's first row.
struct MsIdxSlot {
    const __nv_bfloat16* iq = nullptr;
    const float* iw = nullptr;
    const __nv_bfloat16* index_k = nullptr;
    const __nv_bfloat16* prov_index_k = nullptr;
    float* scores = nullptr;
    const uint8_t* cmask = nullptr;
    int32_t* topk = nullptr;
    const DeviceStepState* step = nullptr;
    int rows = 0;
    int row_begin = 0;
};
struct MsIdxTable { MsIdxSlot s[8]; int nslots = 0; };

namespace w22idx {

constexpr int W22_CANDIDATE_LIMIT = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE;

__device__ __forceinline__ uint32_t f2ord_w22(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct W22Rows {
    int step = 1, mask_pitch = 0;
    V2RowPos rp{};
    __host__ __device__ int pitch(int max_seq) const {
        return mask_pitch ? mask_pitch : (max_seq + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    }
    __device__ __forceinline__ int pos(int start_arg, int r) const {
        if (rp.active) return rp.pos(r);
        return start_arg + r * step;
    }
    __device__ __forceinline__ int group_pos(int start_arg, int r) const {
        if (rp.active) return rp.group_pos(r);
        return start_arg + (r & ~3) * step;
    }
    __device__ __forceinline__ size_t mask_offset(int r, int max_seq) const {
        if (rp.active) return size_t(rp.mask_row(r)) * size_t(mask_pitch);
        return size_t(r) * size_t(pitch(max_seq));
    }
};

__device__ __forceinline__ bool w22_step_visible(const DeviceStepState* step, int row, int i) {
    if (!step || i < 0) return false;
    const uint64_t bit = (i < 64) ? (step->anc_mask[row] >> i)
                                  : (step->anc_mask_hi[row] >> (i - 64));
    return (bit & 1ull) != 0;
}

struct W22ScoreKey {
    const float *sc; const uint8_t *cm; bool use_mask; int first = 0;
    __device__ uint32_t operator()(int g) const {
        g += first;
        if (use_mask && !cm[g / CANDIDATE_BLOCK_SIZE]) return 0u;
        return f2ord_w22(sc[g]);
    }
};

template <bool PRUNE, int ILP = 4, bool MS = false>
__global__ void k_index_scores_w22(const __nv_bfloat16 *iq, const float *iw,
                                   const __nv_bfloat16 *index_k,
                                   const __nv_bfloat16 *prov_index_k,
                                   float *scores, int tile_rows, int r0, int max_seq,
                                   int start_pos, int ratio, const DeviceStepState *step,
                                   const uint8_t *cmask, W22Rows rows = {},
                                   MsIdxTable ms = {}) {
    static_assert(ILP == 4 || ILP == 8);
    (void)cmask;
    int lr = blockIdx.x;
    if constexpr (MS) {
        int sl = 0;
        const int gr = blockIdx.x;
        while (sl + 1 < ms.nslots && gr >= ms.s[sl + 1].row_begin) ++sl;
        lr = gr - ms.s[sl].row_begin;
        if (lr < 0 || lr >= ms.s[sl].rows) return;
        iq = ms.s[sl].iq; iw = ms.s[sl].iw;
        index_k = ms.s[sl].index_k; prov_index_k = ms.s[sl].prov_index_k;
        scores = ms.s[sl].scores; step = ms.s[sl].step;
        if constexpr (PRUNE) cmask = ms.s[sl].cmask;
        r0 = 0;
        (void)tile_rows;
    } else {
        if (lr >= tile_rows) return;
    }
    int r = r0 + lr;
    int sp = step ? step->start_pos : start_pos;
    int pos = step ? step->positions[r] : rows.pos(start_pos, r);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK || (int)blockIdx.y * 4 >= vis) return;
    int committed_g = step ? (sp / ratio) : vis;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float s_iq[INDEX_HEADS][INDEX_HEAD_DIM];
    __shared__ float s_iw[INDEX_HEADS];
    __shared__ int   s_g2row[MAX_VERIFY_ROWS];
    for (int idx = tid; idx < INDEX_HEADS * INDEX_HEAD_DIM; idx += blockDim.x) {
        int h = idx >> 7;
        int d = idx & 127;
        s_iq[h][d] = __bfloat162float(iq[((size_t)r * INDEX_HEADS + h) * INDEX_HEAD_DIM + d]);
    }
    if (tid < INDEX_HEADS) s_iw[tid] = iw[(size_t)r * INDEX_HEADS + tid];
    if (step && tid < MAX_VERIFY_ROWS) s_g2row[tid] = -1;
    __syncthreads();
    if (step && tid < MAX_VERIFY_ROWS) {
        int M_step = step->rows;
        if (tid < M_step && w22_step_visible(step, r, tid)) {
            int pc = step->positions[tid];
            if (ratio == 1 || (pc & 1) == 1) {
                int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = tid;
            }
        }
    }
    __syncthreads();

    for (int g = (int)blockIdx.y * 4 + warp; g < vis; g += (int)gridDim.y * 4) {
        if constexpr (PRUNE) {
            if (vis > W22_CANDIDATE_LIMIT && !cmask[rows.mask_offset(r, max_seq) + g / CANDIDATE_BLOCK_SIZE]) continue;
        }
        const __nv_bfloat16 *kr = nullptr;
        if (!step || g < committed_g) {
            kr = index_k + (size_t)g * INDEX_HEAD_DIM;
        } else {
            int dg = g - committed_g;
            int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
            if (prow < 0 || !prov_index_k) {
                if (lane == 0) scores[(size_t)lr * max_seq + g] = -1e30f;
                continue;
            }
            kr = prov_index_k + (size_t)prow * INDEX_HEAD_DIM;
        }
        float kf0 = __bfloat162float(kr[lane + 0]);
        float kf1 = __bfloat162float(kr[lane + 32]);
        float kf2 = __bfloat162float(kr[lane + 64]);
        float kf3 = __bfloat162float(kr[lane + 96]);
        float score = 0.f;
#pragma unroll
        for (int h0 = 0; h0 < INDEX_HEADS; h0 += ILP) {
            float d[ILP];
#pragma unroll
            for (int j = 0; j < ILP; ++j) {
                const int h = h0 + j;
                d[j] = s_iq[h][lane + 0]  * kf0 +
                       s_iq[h][lane + 32] * kf1 +
                       s_iq[h][lane + 64] * kf2 +
                       s_iq[h][lane + 96] * kf3;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int j = 0; j < ILP; ++j) {
                    d[j] += __shfl_down_sync(0xffffffffu, d[j], off);
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < ILP; ++j) {
                    score += s_iw[h0 + j] * fmaxf(d[j], 0.f);
                }
            }
        }
        if (lane == 0) scores[(size_t)lr * max_seq + g] = score;
    }
}

template <int NWARPS>
__device__ uint32_t radix_topk_thr_w22(int n, int k, int tid, int nth, int *sh,
                                       const W22ScoreKey& get) {
    constexpr int NH = NWARPS * 256;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int *wh = sh + warp * 256;
    uint32_t prefix = 0u, mask = 0u;
    int need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < NH; i += nth) sh[i] = 0;
        __syncthreads();
        for (int base = warp * 32; base < n; base += nth) {
            const int i = base + lane;
            int b = -1;
            if (i < n) {
                const uint32_t key = get(i);
                if ((key & mask) == prefix) b = (int)((key >> shift) & 255u);
            }
            const uint32_t valid_mask = __ballot_sync(0xffffffffu, b >= 0);
            if (b >= 0) {
                const uint32_t peers = __match_any_sync(valid_mask, b);
                if (lane == (__ffs(peers) - 1)) wh[b] += __popc(peers);
            }
            __syncwarp();
        }
        __syncthreads();
        for (int b = tid; b < 256; b += nth) {
            int sum = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) sum += sh[w * 256 + b];
            sh[b] = sum;
        }
        __syncthreads();
        if (warp == 0) {
            int cum = 0, chosen = 0;
#pragma unroll
            for (int blk = 7; blk >= 0; --blk) {
                const int b = blk * 32 + (31 - lane);
                const int c = sh[b];
                int pref = c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int u = __shfl_up_sync(0xffffffffu, pref, off);
                    if (lane >= off) pref += u;
                }
                const uint32_t hit = __ballot_sync(0xffffffffu, cum + pref >= need);
                if (hit) {
                    const int win = __ffs(hit) - 1;
                    const int before = __shfl_sync(0xffffffffu, pref - c, win);
                    chosen = blk * 32 + (31 - win);
                    need -= (cum + before);
                    break;
                }
                cum += __shfl_sync(0xffffffffu, pref, 31);
            }
            if (lane == 0) { sh[0] = chosen; sh[1] = need; }
        }
        __syncthreads();
        const int chosen = sh[0]; need = sh[1];
        prefix |= (uint32_t)chosen << shift;
        mask |= 0xFFu << shift;
        __syncthreads();
    }
    return prefix;
}

template <int NWARPS>
__device__ __forceinline__ int ordered_slot_w22(bool flag, int *warp_counts, int& count) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned mask = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) warp_counts[warp] = __popc(mask);
    __syncthreads();
    int slot = count + __popc(mask & ((1u << lane) - 1u));
#pragma unroll
    for (int i = 0; i < NWARPS; ++i) {
        const int n = warp_counts[i];
        if (i < warp) slot += n;
        count += n;
    }
    return slot;
}

template <int NWARPS = 16, bool MS = false>
__global__ void k_topk_row_w22(const float *scores, const uint8_t *cmask, int32_t *topk,
                               int tile_rows, int r0, int max_seq, int start_pos, int ratio,
                               const DeviceStepState *step, int use_mask, W22Rows rows = {},
                               MsIdxTable ms = {}) {
    static_assert(NWARPS == 8 || NWARPS == 16 || NWARPS == 32);
    constexpr int NTH = NWARPS * 32;
    int lr = blockIdx.x;
    if constexpr (MS) {
        int sl = 0;
        const int gr = blockIdx.x;
        while (sl + 1 < ms.nslots && gr >= ms.s[sl + 1].row_begin) ++sl;
        lr = gr - ms.s[sl].row_begin;
        if (lr < 0 || lr >= ms.s[sl].rows) return;
        scores = ms.s[sl].scores; cmask = ms.s[sl].cmask; topk = ms.s[sl].topk;
        step = ms.s[sl].step;
        r0 = 0;
        (void)tile_rows;
    } else {
        if (lr >= tile_rows) return;
    }
    int tid = threadIdx.x;
    int r = r0 + lr;
    int pos = step ? step->positions[r] : rows.pos(start_pos, r);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t *out = topk + (size_t)r * INDEX_TOPK;
    if (vis <= INDEX_TOPK) {
        for (int i = tid; i < INDEX_TOPK; i += NTH) {
            out[i] = (i < vis) ? i : -1;
        }
        return;
    }
    const bool eff_mask = (use_mask != 0) && (vis > W22_CANDIDATE_LIMIT);
    const float *sc = scores + (size_t)lr * max_seq;
    const uint8_t *cm = cmask + rows.mask_offset(r, max_seq);
    __shared__ int hist[NWARPS * 256];
    W22ScoreKey key{sc, cm, eff_mask};
    if (tid == 0) hist[255] = 0;
    __syncthreads();
    int local = 0;
    for (int g = tid; g < vis; g += NTH) if (key(g) != 0u) ++local;
    if (local) atomicAdd(&hist[255], local);
    __syncthreads();
    int valid = hist[255];
    __syncthreads();
    int k = valid < INDEX_TOPK ? valid : INDEX_TOPK;
    if (k <= 0) {
        for (int i = tid; i < INDEX_TOPK; i += NTH) out[i] = -1;
        return;
    }
    uint32_t thr = radix_topk_thr_w22<NWARPS>(vis, k, tid, NTH, hist, key);
    int filled = 0;
    for (int pass = 0; pass < 2 && filled < k; ++pass) {
        for (int base = 0; base < vis && filled < k; base += NTH) {
            const int g = base + tid;
            const uint32_t score = g < vis ? key(g) : 0u;
            const bool selected = g < vis && (pass == 0 ? score > thr : score == thr);
            const int slot = ordered_slot_w22<NWARPS>(selected, hist, filled);
            if (selected && slot < k) out[slot] = g;
        }
    }
    filled = min(filled, k);
    for (int i = filled + tid; i < INDEX_TOPK; i += NTH) out[i] = -1;
}

} // namespace w22idx
} // namespace aldrise_dsv41
