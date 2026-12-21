#pragma once
// ALDRISE DSV41 V2 — Wave 65 Port #1 (from Qwen4 V8.2 q4_qsa_radix64):
// Deterministic Multi-CTA Parallel Long-Context Top-512 Radix Selector.
//
// Motivation:
//   Baseline `k_topk` launches `rows` CTAs (1..15 CTAs on B=1 decode), leaving
//   70-98% of SMs idle on GB10 (48 SMs) and RTX PRO 6000 (188 SMs) at 32K-1M ctx.
//   This header spreads each row across `G` CTAs (default G=32 on GB10, G=64 on
//   RTX PRO 6000) in a 100% CUDA-Graph-capture-safe multi-kernel sequence with
//   zero cudaMalloc / cudaStreamSynchronize / inter-CTA spin-wait hazards.
//
// Exact Bit-Identity Contract vs `k_topk` (src/kernels_nsa_mhc.cu:624-711):
//   - Identical W22ScoreKey (candidate-mask pruning when later && vis > 16384).
//   - Identical thr == 0 (<512 nonzero keys) fallback to min nonzero key.
//   - Identical output element order:
//       [0 .. total_gt - 1]: all g with key(g) > thr in strictly ascending g order
//       [total_gt .. total_gt + min(total_eq, 512 - total_gt) - 1]:
//                            first ties with key(g) != 0 && key(g) == thr in
//                            strictly ascending g order
//       [remaining .. 511]:  -1
//   - Supports all 3 DSV41 decode addressing modes: single-slot, static Fp4IdxTable,
//     and dynamic water-filled (slot/local/steps).
//
// Includes both 3-pass (11+11+10 bit, 2048-bin) and 4-pass (8-bit, 256-bin)
// implementations so standalone micro-benchmarks can select the fastest variant.

#include "dsv41_aldrise.cuh"
#include "w22_decode_opt.cuh"
#include "v2_fp4_kv_decode.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace aldrise_dsv41 {
namespace w65_topk {

struct ParRadixRowInfo {
    const float* scores;
    const uint8_t* mask;
    int32_t* out;
    int vis;
    bool prune;
};

__device__ __forceinline__ ParRadixRowInfo resolve_row(
    int row,
    const float* scores,
    const uint8_t* mask,
    int32_t* topk,
    const DeviceStepState* steps,
    const int32_t* slot,
    const int32_t* local,
    int pitch,
    int ratio,
    bool later,
    int mask_pitch,
    const w43kv::Fp4IdxTable& table
) {
    int lr = row;
    if (slot) {
        steps += slot[row];
        lr = local[row];
    } else if (table.nslots) {
        int sl = 0;
        while (sl + 1 < table.nslots && row >= table.s[sl + 1].row_begin) ++sl;
        const auto& q = table.s[sl];
        row -= q.row_begin;
        lr = row;
        steps = q.step;
        scores = q.scores;
        mask = q.cmask;
        topk = q.topk;
    }
    const int vis = min(pitch, (steps->positions[lr] + 1) / ratio);
    const bool prune = later && vis > w22idx::W22_CANDIDATE_LIMIT;
    ParRadixRowInfo info;
    info.scores = scores + static_cast<size_t>(row) * pitch;
    info.mask = prune ? (mask + static_cast<size_t>(row) * mask_pitch) : nullptr;
    info.out = topk + static_cast<size_t>(row) * INDEX_TOPK;
    info.vis = vis;
    info.prune = prune;
    return info;
}

// ----------------------------------------------------------------------------
// Layout per row in scratch buffer (uint32_t):
//   [0 .. G * BINS - 1]          : per-CTA partial histograms
//   [OFF_PREF]                   : resolved prefix / final threshold
//   [OFF_NEED]                   : remaining count needed (and rem_eq after offset)
//   [OFF_TOT_GT]                 : total strict > thr count across all G CTAs
//   [OFF_TOT_EQ]                 : total == thr (nonzero) count across all G CTAs
//   [OFF_MIN_NZ .. +G-1]         : per-CTA min nonzero key (computed in pass 0)
//   [OFF_CNT    .. +2*G-1]       : per-CTA (gt_cnt, eq_cnt)
//   [OFF_OFFS   .. +2*G-1]       : per-CTA exclusive prefix (gt_before, eq_before)
// ----------------------------------------------------------------------------
template <int G, int BINS>
struct ParRadixLayout {
    static constexpr int kHist   = 0;
    static constexpr int kPref   = G * BINS;
    static constexpr int kNeed   = kPref + 1;
    static constexpr int kTotGt  = kPref + 2;
    static constexpr int kTotEq  = kPref + 3;
    static constexpr int kMinNz  = kPref + 4;
    static constexpr int kCnt    = kMinNz + G;
    static constexpr int kOffs   = kCnt + 2 * G;
    static constexpr int kWords  = kOffs + 2 * G;
    static constexpr size_t u32s(int max_rows) {
        return (max_rows > 0) ? (static_cast<size_t>(max_rows) * kWords) : 0;
    }
};

// ============================================================================
// Variant A: 3-Pass (11 + 11 + 10 bit, 2048-bin) Multi-CTA Parallel Top-512
//   - 25% fewer DRAM score reads vs 4-pass 8-bit
//   - 8x fewer SMEM histogram atomic conflicts
//   - O(1) parallel 512-thread descending prefix scan (no serial 256/2048 loop!)
// ============================================================================
template <int G>
__global__ __launch_bounds__(256)
void k_par_radix3_hist(
    const float* __restrict__ scores,
    const uint8_t* __restrict__ mask,
    int32_t* __restrict__ topk,
    uint32_t* __restrict__ scratch,
    const DeviceStepState* __restrict__ steps,
    const int32_t* __restrict__ slot,
    const int32_t* __restrict__ local,
    int pitch, int ratio, bool later, int mask_pitch,
    const __grid_constant__ w43kv::Fp4IdxTable table,
    int pass
) {
    using L = ParRadixLayout<G, 2048>;
    const int r = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const ParRadixRowInfo info = resolve_row(
        r, scores, mask, topk, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    if (info.vis <= INDEX_TOPK) return;

    uint32_t* base = scratch + static_cast<size_t>(r) * L::kWords;
    uint32_t* hist = base + L::kHist + cta * 2048;

    const int nbins = (pass == 2) ? 1024 : 2048;
    const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
    const uint32_t bin_mask = (pass == 2) ? 0x3FFu : 0x7FFu;
    const uint32_t mask_hi = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);

    __shared__ uint32_t sh[2048];
    __shared__ uint32_t s_pref;
    if (tid == 0) s_pref = (pass == 0) ? 0u : base[L::kPref];
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        if (i < nbins) sh[i] = 0u;
    }
    __syncthreads();

    const uint32_t pref = s_pref;
    const int lo = static_cast<int>((static_cast<int64_t>(info.vis) * cta) / G);
    const int hi = static_cast<int>((static_cast<int64_t>(info.vis) * (cta + 1)) / G);
    w22idx::W22ScoreKey key{info.scores, info.mask, info.prune};

    uint32_t min_nz = ~0u;
    for (int g = lo + tid; g < hi; g += 256) {
        const uint32_t k = key(g);
        if (pass == 0 && k != 0u && k < min_nz) min_nz = k;
        if ((k & mask_hi) == pref) {
            atomicAdd(&sh[(k >> shift) & bin_mask], 1u);
        }
    }
    __syncthreads();
    for (int i = tid; i < nbins; i += 256) hist[i] = sh[i];

    if (pass == 0) {
        min_nz = __reduce_min_sync(0xFFFFFFFFu, min_nz);
        const int wid = tid >> 5;
        const int lane = tid & 31;
        __shared__ uint32_t s_min[8];
        if (lane == 0) s_min[wid] = min_nz;
        __syncthreads();
        if (wid == 0) {
            uint32_t v = (lane < 8) ? s_min[lane] : ~0u;
            v = __reduce_min_sync(0xFFFFFFFFu, v);
            if (lane == 0) base[L::kMinNz + cta] = v;
        }
    }
}

template <int G>
__global__ __launch_bounds__(512)
void k_par_radix3_prefix(
    const float* __restrict__ scores,
    const uint8_t* __restrict__ mask,
    int32_t* __restrict__ topk,
    uint32_t* __restrict__ scratch,
    const DeviceStepState* __restrict__ steps,
    const int32_t* __restrict__ slot,
    const int32_t* __restrict__ local,
    int pitch, int ratio, bool later, int mask_pitch,
    const __grid_constant__ w43kv::Fp4IdxTable table,
    int pass
) {
    using L = ParRadixLayout<G, 2048>;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const ParRadixRowInfo info = resolve_row(
        r, scores, mask, topk, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    if (info.vis <= INDEX_TOPK) return;

    uint32_t* base = scratch + static_cast<size_t>(r) * L::kWords;
    const int nbins = (pass == 2) ? 1024 : 2048;
    const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);

    __shared__ uint32_t sh[2048];
    for (int b = tid; b < nbins; b += 512) {
        uint32_t sum = 0u;
        #pragma unroll 8
        for (int a = 0; a < G; ++a) sum += base[L::kHist + a * 2048 + b];
        sh[b] = sum;
    }
    __syncthreads();

    // Parallel descending 4-bin block scan (512 threads = 2048 bins).
    const int active_threads = nbins >> 2; // 512 or 256
    const int b_hi = (tid < active_threads) ? (nbins - 1 - 4 * tid) : -1;
    const uint32_t v0 = (b_hi >= 0) ? sh[b_hi] : 0u;
    const uint32_t v1 = (b_hi >= 1) ? sh[b_hi - 1] : 0u;
    const uint32_t v2 = (b_hi >= 2) ? sh[b_hi - 2] : 0u;
    const uint32_t v3 = (b_hi >= 3) ? sh[b_hi - 3] : 0u;
    const uint32_t gsum = v0 + v1 + v2 + v3;

    uint32_t w_inc = gsum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= off) w_inc += prev;
    }
    __shared__ uint32_t s_wtot[16];
    __shared__ uint32_t s_wpre[16];
    if (lane == 31) s_wtot[wid] = w_inc;
    __syncthreads();
    if (wid == 0) {
        uint32_t x = (lane < 16) ? s_wtot[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, x, off);
            if (lane >= off) x += prev;
        }
        if (lane < 16) s_wpre[lane] = x;
    }
    __syncthreads();

    const uint32_t rem = (pass == 0) ? static_cast<uint32_t>(INDEX_TOPK) : base[L::kNeed];
    const uint32_t before = (wid ? s_wpre[wid - 1] : 0u) + (w_inc - gsum);
    const uint32_t after = before + gsum;
    if (b_hi >= 0 && before < rem && after >= rem) {
        uint32_t need = rem - before;
        uint32_t chosen = 0u;
        if (need <= v0) {
            chosen = static_cast<uint32_t>(b_hi);
        } else {
            need -= v0;
            if (need <= v1) {
                chosen = static_cast<uint32_t>(b_hi - 1);
            } else {
                need -= v1;
                if (need <= v2) {
                    chosen = static_cast<uint32_t>(b_hi - 2);
                } else {
                    need -= v2;
                    chosen = static_cast<uint32_t>(b_hi - 3);
                }
            }
        }
        uint32_t new_pref = ((pass == 0) ? 0u : base[L::kPref]) | (chosen << shift);
        if (pass == 2 && new_pref == 0u) {
            uint32_t lo = ~0u;
            for (int a = 0; a < G; ++a) {
                const uint32_t mv = base[L::kMinNz + a];
                if (mv < lo) lo = mv;
            }
            new_pref = lo;
        }
        base[L::kPref] = new_pref;
        base[L::kNeed] = need;
    }
}

// ============================================================================
// Variant B: 4-Pass (8-bit, 256-bin) Multi-CTA Parallel Top-512 (Qwen4 direct)
//   - Tiny scratch (32 KiB/row @ G=32, 65 KiB/row @ G=64)
//   - 256-bin SMEM fits in 1 KiB
// ============================================================================
template <int G>
__global__ __launch_bounds__(256)
void k_par_radix4_hist(
    const float* __restrict__ scores,
    const uint8_t* __restrict__ mask,
    int32_t* __restrict__ topk,
    uint32_t* __restrict__ scratch,
    const DeviceStepState* __restrict__ steps,
    const int32_t* __restrict__ slot,
    const int32_t* __restrict__ local,
    int pitch, int ratio, bool later, int mask_pitch,
    const __grid_constant__ w43kv::Fp4IdxTable table,
    int pass
) {
    using L = ParRadixLayout<G, 256>;
    const int r = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const ParRadixRowInfo info = resolve_row(
        r, scores, mask, topk, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    if (info.vis <= INDEX_TOPK) return;

    uint32_t* base = scratch + static_cast<size_t>(r) * L::kWords;
    uint32_t* hist = base + L::kHist + cta * 256;

    __shared__ uint32_t sh[256];
    __shared__ uint32_t s_pref;
    if (tid == 0) s_pref = (pass == 0) ? 0u : base[L::kPref];
    sh[tid] = 0u;
    __syncthreads();

    const uint32_t pref = s_pref;
    const int shift = 24 - pass * 8;
    const uint32_t mask_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
    const int lo = static_cast<int>((static_cast<int64_t>(info.vis) * cta) / G);
    const int hi = static_cast<int>((static_cast<int64_t>(info.vis) * (cta + 1)) / G);
    w22idx::W22ScoreKey key{info.scores, info.mask, info.prune};

    uint32_t min_nz = ~0u;
    for (int g = lo + tid; g < hi; g += 256) {
        const uint32_t k = key(g);
        if (pass == 0 && k != 0u && k < min_nz) min_nz = k;
        if ((k & mask_hi) == pref) {
            atomicAdd(&sh[(k >> shift) & 0xFFu], 1u);
        }
    }
    __syncthreads();
    hist[tid] = sh[tid];

    if (pass == 0) {
        min_nz = __reduce_min_sync(0xFFFFFFFFu, min_nz);
        const int wid = tid >> 5;
        const int lane = tid & 31;
        __shared__ uint32_t s_min[8];
        if (lane == 0) s_min[wid] = min_nz;
        __syncthreads();
        if (wid == 0) {
            uint32_t v = (lane < 8) ? s_min[lane] : ~0u;
            v = __reduce_min_sync(0xFFFFFFFFu, v);
            if (lane == 0) base[L::kMinNz + cta] = v;
        }
    }
}

template <int G>
__global__ __launch_bounds__(256)
void k_par_radix4_prefix(
    const float* __restrict__ scores,
    const uint8_t* __restrict__ mask,
    int32_t* __restrict__ topk,
    uint32_t* __restrict__ scratch,
    const DeviceStepState* __restrict__ steps,
    const int32_t* __restrict__ slot,
    const int32_t* __restrict__ local,
    int pitch, int ratio, bool later, int mask_pitch,
    const __grid_constant__ w43kv::Fp4IdxTable table,
    int pass
) {
    using L = ParRadixLayout<G, 256>;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const ParRadixRowInfo info = resolve_row(
        r, scores, mask, topk, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    if (info.vis <= INDEX_TOPK) return;

    uint32_t* base = scratch + static_cast<size_t>(r) * L::kWords;
    __shared__ uint32_t sh[256];
    uint32_t sum = 0u;
    #pragma unroll 8
    for (int a = 0; a < G; ++a) sum += base[L::kHist + a * 256 + tid];
    sh[tid] = sum;
    __syncthreads();

    // Parallel descending 256-bin scan across 8 warps.
    const int b = 255 - tid;
    const uint32_t c = sh[b];
    uint32_t w_inc = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= off) w_inc += prev;
    }
    __shared__ uint32_t s_wtot[8];
    __shared__ uint32_t s_wpre[8];
    if (lane == 31) s_wtot[wid] = w_inc;
    __syncthreads();
    if (wid == 0) {
        uint32_t x = (lane < 8) ? s_wtot[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, x, off);
            if (lane >= off) x += prev;
        }
        if (lane < 8) s_wpre[lane] = x;
    }
    __syncthreads();

    const uint32_t rem = (pass == 0) ? static_cast<uint32_t>(INDEX_TOPK) : base[L::kNeed];
    const uint32_t before = (wid ? s_wpre[wid - 1] : 0u) + (w_inc - c);
    const uint32_t after = before + c;
    if (before < rem && after >= rem) {
        uint32_t new_pref = ((pass == 0) ? 0u : base[L::kPref]) | (static_cast<uint32_t>(b) << (24 - pass * 8));
        if (pass == 3 && new_pref == 0u) {
            uint32_t lo = ~0u;
            for (int a = 0; a < G; ++a) {
                const uint32_t mv = base[L::kMinNz + a];
                if (mv < lo) lo = mv;
            }
            new_pref = lo;
        }
        base[L::kPref] = new_pref;
        base[L::kNeed] = rem - before;
    }
}

// ============================================================================
// Shared Exact Count / Offset / Emit kernels (parameterized on G, BINS)
//   Emits strictly identical out[0..511] to k_topk:
//     all gt (key > thr) in ascending g order,
//     then ties (key != 0 && key == thr) in ascending g order up to 512,
//     then -1.
// ============================================================================
template <int G, int BINS>
__global__ __launch_bounds__(256)
void k_par_radix_count(
    const float* __restrict__ scores,
    const uint8_t* __restrict__ mask,
    int32_t* __restrict__ topk,
    uint32_t* __restrict__ scratch,
    const DeviceStepState* __restrict__ steps,
    const int32_t* __restrict__ slot,
    const int32_t* __restrict__ local,
    int pitch, int ratio, bool later, int mask_pitch,
    const __grid_constant__ w43kv::Fp4IdxTable table
) {
    using L = ParRadixLayout<G, BINS>;
    const int r = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const ParRadixRowInfo info = resolve_row(
        r, scores, mask, topk, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    if (info.vis <= INDEX_TOPK) return;

    uint32_t* base = scratch + static_cast<size_t>(r) * L::kWords;
    const uint32_t thr = base[L::kPref];
    const int lo = static_cast<int>((static_cast<int64_t>(info.vis) * cta) / G);
    const int hi = static_cast<int>((static_cast<int64_t>(info.vis) * (cta + 1)) / G);
    w22idx::W22ScoreKey key{info.scores, info.mask, info.prune};

    uint32_t gt = 0u, eq = 0u;
    for (int g = lo + tid; g < hi; g += 256) {
        const uint32_t k = key(g);
        if (k > thr) gt++;
        else if (k != 0u && k == thr) eq++;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gt += __shfl_down_sync(0xFFFFFFFFu, gt, off);
        eq += __shfl_down_sync(0xFFFFFFFFu, eq, off);
    }
    __shared__ uint32_t s_gt[8], s_eq[8];
    if (lane == 0) { s_gt[wid] = gt; s_eq[wid] = eq; }
    __syncthreads();
    if (tid == 0) {
        uint32_t tg = 0u, te = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tg += s_gt[w]; te += s_eq[w]; }
        base[L::kCnt + cta * 2 + 0] = tg;
        base[L::kCnt + cta * 2 + 1] = te;
    }
}

template <int G, int BINS>
__global__ __launch_bounds__(32)
void k_par_radix_offset(
    const float* __restrict__ scores,
    const uint8_t* __restrict__ mask,
    int32_t* __restrict__ topk,
    uint32_t* __restrict__ scratch,
    const DeviceStepState* __restrict__ steps,
    const int32_t* __restrict__ slot,
    const int32_t* __restrict__ local,
    int pitch, int ratio, bool later, int mask_pitch,
    const __grid_constant__ w43kv::Fp4IdxTable table
) {
    using L = ParRadixLayout<G, BINS>;
    const int r = blockIdx.x;
    if (threadIdx.x != 0) return;
    const ParRadixRowInfo info = resolve_row(
        r, scores, mask, topk, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    if (info.vis <= INDEX_TOPK) return;

    uint32_t* base = scratch + static_cast<size_t>(r) * L::kWords;
    uint32_t gt_run = 0u, eq_run = 0u;
    #pragma unroll 8
    for (int cta = 0; cta < G; ++cta) {
        base[L::kOffs + cta * 2 + 0] = gt_run;
        base[L::kOffs + cta * 2 + 1] = eq_run;
        gt_run += base[L::kCnt + cta * 2 + 0];
        eq_run += base[L::kCnt + cta * 2 + 1];
    }
    base[L::kTotGt] = gt_run;
    base[L::kTotEq] = eq_run;
    base[L::kNeed] = (gt_run < static_cast<uint32_t>(INDEX_TOPK))
        ? (static_cast<uint32_t>(INDEX_TOPK) - gt_run) : 0u;
}

template <int G, int BINS>
__global__ __launch_bounds__(256)
void k_par_radix_emit(
    const float* __restrict__ scores,
    const uint8_t* __restrict__ mask,
    int32_t* __restrict__ topk,
    uint32_t* __restrict__ scratch,
    const DeviceStepState* __restrict__ steps,
    const int32_t* __restrict__ slot,
    const int32_t* __restrict__ local,
    int pitch, int ratio, bool later, int mask_pitch,
    const __grid_constant__ w43kv::Fp4IdxTable table
) {
    using L = ParRadixLayout<G, BINS>;
    const int r = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const ParRadixRowInfo info = resolve_row(
        r, scores, mask, topk, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    int32_t* dst = info.out;

    if (info.vis <= INDEX_TOPK) {
        if (cta == 0) {
            dst[tid]       = (tid < info.vis) ? tid : -1;
            dst[tid + 256] = (tid + 256 < info.vis) ? (tid + 256) : -1;
        }
        return;
    }

    uint32_t* base = scratch + static_cast<size_t>(r) * L::kWords;
    const uint32_t thr       = base[L::kPref];
    const uint32_t rem       = base[L::kNeed];
    const uint32_t total_gt  = base[L::kTotGt];
    const uint32_t total_eq  = base[L::kTotEq];
    const uint32_t gt_before = base[L::kOffs + cta * 2 + 0];
    const uint32_t eq_before = base[L::kOffs + cta * 2 + 1];

    // Fast skip if this CTA contributes zero gt and zero needed eq!
    const uint32_t my_cnt_gt = base[L::kCnt + cta * 2 + 0];
    const uint32_t my_cnt_eq = base[L::kCnt + cta * 2 + 1];
    const bool need_scan = (my_cnt_gt > 0u) || (my_cnt_eq > 0u && eq_before < rem);

    if (need_scan) {
        const int lo = static_cast<int>((static_cast<int64_t>(info.vis) * cta) / G);
        const int hi = static_cast<int>((static_cast<int64_t>(info.vis) * (cta + 1)) / G);
        w22idx::W22ScoreKey key{info.scores, info.mask, info.prune};

        __shared__ uint32_t s_wgt[8], s_weq[8];
        __shared__ uint32_t s_gt_run, s_eq_run;
        if (tid == 0) { s_gt_run = 0u; s_eq_run = 0u; }
        __syncthreads();

        const uint32_t lane_mask = (1u << lane) - 1u;
        for (int g0 = lo; g0 < hi; g0 += 256) {
            const int g = g0 + tid;
            bool is_gt = false, is_eq = false;
            if (g < hi) {
                const uint32_t k = key(g);
                is_gt = (k > thr);
                is_eq = (k != 0u && k == thr);
            }
            const uint32_t mgt = __ballot_sync(0xFFFFFFFFu, is_gt);
            const uint32_t meq = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (lane == 0) {
                s_wgt[wid] = static_cast<uint32_t>(__popc(mgt));
                s_weq[wid] = static_cast<uint32_t>(__popc(meq));
            }
            __syncthreads();

            const uint32_t lgt = s_gt_run;
            const uint32_t leq = s_eq_run;
            uint32_t pre_gt = 0u, pre_eq = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < wid) { pre_gt += s_wgt[w]; pre_eq += s_weq[w]; }
            }
            if (is_gt) {
                const uint32_t wp = gt_before + lgt + pre_gt + static_cast<uint32_t>(__popc(mgt & lane_mask));
                if (wp < static_cast<uint32_t>(INDEX_TOPK)) dst[wp] = g;
            } else if (is_eq) {
                const uint32_t eq_idx = eq_before + leq + pre_eq + static_cast<uint32_t>(__popc(meq & lane_mask));
                if (eq_idx < rem) {
                    const uint32_t wp = total_gt + eq_idx;
                    if (wp < static_cast<uint32_t>(INDEX_TOPK)) dst[wp] = g;
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t tg = 0u, te = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) { tg += s_wgt[w]; te += s_weq[w]; }
                s_gt_run = lgt + tg;
                s_eq_run = leq + te;
            }
            __syncthreads();
        }
    }

    // Pad any unused tail [<512 nonzero keys] with -1 (exact match to k_topk).
    if (cta == 0) {
        const uint32_t written = min(static_cast<uint32_t>(INDEX_TOPK),
                                     total_gt + min(total_eq, rem));
        if (written < static_cast<uint32_t>(INDEX_TOPK)) {
            if (static_cast<uint32_t>(tid) >= written) dst[tid] = -1;
            if (static_cast<uint32_t>(tid + 256) >= written) dst[tid + 256] = -1;
        }
    }
}

// Public Launchers (CUDA-Graph capture safe)
template <int G>
inline cudaError_t launch_par_radix3(
    const float* scores, const uint8_t* mask, int32_t* topk, uint32_t* scratch,
    const DeviceStepState* steps, const int32_t* slot, const int32_t* local,
    int rows, int pitch, int ratio, bool later, int mask_pitch,
    const w43kv::Fp4IdxTable& table, cudaStream_t s
) {
    if (rows <= 0) return cudaSuccess;
    const dim3 grid(G, rows);
    for (int pass = 0; pass < 3; ++pass) {
        k_par_radix3_hist<G><<<grid, 256, 0, s>>>(
            scores, mask, topk, scratch, steps, slot, local, pitch, ratio, later, mask_pitch, table, pass);
        k_par_radix3_prefix<G><<<dim3(1, rows), 512, 0, s>>>(
            scores, mask, topk, scratch, steps, slot, local, pitch, ratio, later, mask_pitch, table, pass);
    }
    k_par_radix_count<G, 2048><<<grid, 256, 0, s>>>(
        scores, mask, topk, scratch, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    k_par_radix_offset<G, 2048><<<rows, 32, 0, s>>>(
        scores, mask, topk, scratch, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    k_par_radix_emit<G, 2048><<<grid, 256, 0, s>>>(
        scores, mask, topk, scratch, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    return cudaGetLastError();
}

template <int G>
inline cudaError_t launch_par_radix4(
    const float* scores, const uint8_t* mask, int32_t* topk, uint32_t* scratch,
    const DeviceStepState* steps, const int32_t* slot, const int32_t* local,
    int rows, int pitch, int ratio, bool later, int mask_pitch,
    const w43kv::Fp4IdxTable& table, cudaStream_t s
) {
    if (rows <= 0) return cudaSuccess;
    const dim3 grid(G, rows);
    for (int pass = 0; pass < 4; ++pass) {
        k_par_radix4_hist<G><<<grid, 256, 0, s>>>(
            scores, mask, topk, scratch, steps, slot, local, pitch, ratio, later, mask_pitch, table, pass);
        k_par_radix4_prefix<G><<<dim3(1, rows), 256, 0, s>>>(
            scores, mask, topk, scratch, steps, slot, local, pitch, ratio, later, mask_pitch, table, pass);
    }
    k_par_radix_count<G, 256><<<grid, 256, 0, s>>>(
        scores, mask, topk, scratch, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    k_par_radix_offset<G, 256><<<rows, 32, 0, s>>>(
        scores, mask, topk, scratch, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    k_par_radix_emit<G, 256><<<grid, 256, 0, s>>>(
        scores, mask, topk, scratch, steps, slot, local, pitch, ratio, later, mask_pitch, table);
    return cudaGetLastError();
}

} // namespace w65_topk
} // namespace aldrise_dsv41
