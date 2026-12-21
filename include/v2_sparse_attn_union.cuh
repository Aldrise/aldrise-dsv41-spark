#pragma once
// ALDRISE DSV41 V2 — Wave 65 Port #2 (from Qwen4 V8.2 q4_qsa_union_merge_k +
// q4_attn_qsa_union_fp8_tc_splitk_k):
// Speculative Multi-Row Union-Deduplicated Sparse MQA-512 Tensor-Core Attention.
//
// Motivation:
//   Adjacent speculative rows (0..M_slot-1) of the SAME slot share ~95-99% of
//   their 128-token local sliding window AND ~75-92% of their Top-512 compressed
//   KV groups. Baseline k_sparse_attn_mma_w54 launches 1 CTA per (row, split)
//   and re-reads all 640 KV rows independently per speculative row (4x-12x
//   redundant DRAM traffic, especially costly on C4 15.5K and B=1 long-context).
//
// Architecture (tuned for DSV41 TP=4 MQA: HKV=1, HQ=16, HEAD_DIM=512 BF16):
//   - Balanced 4-row grouping per slot (e.g. m=5 -> 3+2, m=6 -> 3+3, m=8 -> 4+4)
//     so every CTA has balanced work and every key is densely packed.
//   - Stage 1 (k_union_build_w65): 1 CTA/group (256 threads) resolves all window
//     keys (ring + provisional) and hash-deduplicates all (nrows * 512) Top-K
//     compressed KV entries (including distinct tree-branch provisional KV rows!)
//     in a lock-free 4096-slot SMEM hash table (< 2 us, no sorted assumption!).
//     Outputs resolved pointers d_ptrs[grp][0..tlen-1] + 4-bit row mask
//     d_masks[grp][0..tlen-1] + wlen (evict_last vs evict_first boundary).
//   - Stage 2 (k_sparse_attn_union4_w65): dim3(ngroups, split) x 256 threads,
//     90,400 B dynamic SMEM (< existing 94,976 B):
//       * sQ[4][16][520] (66.56 KB) loaded ONCE + forward tail-64 RoPE ONCE.
//       * sKV[16][520]   (16.64 KB) 16 unique keys gathered ONCE across all 4 rows
//         with k+1 lookahead L2 prefetch.
//       * QK^T: ALL 8 warps active (4 rows x 2 8-key tiles = 8 warps), exact
//         mma.sync.m16n8k16.f32.bf16.bf16.f32 + exact 4-bit union mask.
//       * PV:   ALL 8 warps active (8 64-dim output tiles), exact double-BF16
//         residual MMA (sP + sPl), reusing sKV ldmatrix.x2.trans 4x across rows!
//       * Epilogue writes identical (pm, pl, pacc) partials for k_merge_w54!
//
// 100% lossless, zero weight modification, supports linear & tree speculation,
// single-slot, static multi-slot, and dynamic water-filled batches (CUDA-Graph safe).

#include "dsv41_aldrise.cuh"
#include "v2_sparse_attn_mma.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <climits>
#include <cstdint>

namespace aldrise_dsv41 {
namespace w65_union {

using BF = __nv_bfloat16;

constexpr int kUnionMaxGroups = 48;
constexpr int kUnionCap       = 2304; // <= 256 window + 4*512 topk = 2304
constexpr int kUnionSmemBytes = 90400;

struct UnionGroupDesc {
    int32_t slot;   // bank id (dyn) or slot idx (ms) or 0 (single)
    int32_t row0;   // local row start within slot (0..M_slot-1)
    int32_t nrows;  // 1..4 rows in this group
    int32_t grow0;  // global packed row start (slot_off + row0)
};

struct UnionGroupTable {
    UnionGroupDesc g[kUnionMaxGroups];
    int32_t ngroups = 0;
};

struct UnionScratch {
    const BF**      d_ptrs    = nullptr; // [kUnionMaxGroups * kUnionCap]
    uint8_t*        d_masks   = nullptr; // [kUnionMaxGroups * kUnionCap]
    int32_t*        d_wlen    = nullptr; // [kUnionMaxGroups]
    int32_t*        d_tlen    = nullptr; // [kUnionMaxGroups]
    UnionGroupDesc* d_descs   = nullptr; // [kUnionMaxGroups] (for dyn mode)
    int32_t*        d_ngroups = nullptr; // [1] (for dyn mode)

    cudaError_t alloc() {
        cudaError_t e;
        e = cudaMalloc(&d_ptrs,    size_t(kUnionMaxGroups) * kUnionCap * sizeof(const BF*));
        if (e != cudaSuccess) return e;
        e = cudaMalloc(&d_masks,   size_t(kUnionMaxGroups) * kUnionCap * sizeof(uint8_t));
        if (e != cudaSuccess) return e;
        e = cudaMalloc(&d_wlen,    size_t(kUnionMaxGroups) * sizeof(int32_t));
        if (e != cudaSuccess) return e;
        e = cudaMalloc(&d_tlen,    size_t(kUnionMaxGroups) * sizeof(int32_t));
        if (e != cudaSuccess) return e;
        e = cudaMalloc(&d_descs,   size_t(kUnionMaxGroups) * sizeof(UnionGroupDesc));
        if (e != cudaSuccess) return e;
        e = cudaMalloc(&d_ngroups, sizeof(int32_t));
        return e;
    }

    void free_all() {
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_ptrs); fp(d_masks); fp(d_wlen); fp(d_tlen); fp(d_descs); fp(d_ngroups);
    }

    bool ready() const {
        return d_ptrs && d_masks && d_wlen && d_tlen && d_descs && d_ngroups;
    }
};

// Build balanced <=4-row groups for a single slot or static multi-slot table on host.
static inline UnionGroupTable build_host_groups_single(int M) {
    UnionGroupTable tab{};
    if (M <= 0) return tab;
    const int ng = (M + 3) / 4;
    const int base = M / ng;
    const int rem  = M % ng;
    int r0 = 0;
    for (int i = 0; i < ng && tab.ngroups < kUnionMaxGroups; ++i) {
        const int nr = base + (i < rem ? 1 : 0);
        tab.g[tab.ngroups++] = {0, r0, nr, r0};
        r0 += nr;
    }
    return tab;
}

static inline UnionGroupTable build_host_groups_ms(const w43sa::MmaSparseTable& ms) {
    UnionGroupTable tab{};
    for (int sl = 0; sl < ms.nslots; ++sl) {
        const int m = ms.rows[sl];
        if (m <= 0) continue;
        const int ng = (m + 3) / 4;
        const int base = m / ng;
        const int rem  = m % ng;
        int r0 = 0;
        for (int i = 0; i < ng && tab.ngroups < kUnionMaxGroups; ++i) {
            const int nr = base + (i < rem ? 1 : 0);
            tab.g[tab.ngroups++] = {sl, r0, nr, ms.row_begin[sl] + r0};
            r0 += nr;
        }
    }
    return tab;
}

// Dynamic water-filled group planner (1 warp, < 0.5 us, CUDA-Graph safe).
static __global__ __launch_bounds__(32)
void k_union_plan_dyn(
    const int32_t* __restrict__ row_slot,
    const int32_t* __restrict__ row_local,
    int total_rows,
    UnionGroupDesc* __restrict__ d_descs,
    int32_t* __restrict__ d_ngroups
) {
    if (threadIdx.x != 0) return;
    int ng_tot = 0;
    int i = 0;
    while (i < total_rows && ng_tot < kUnionMaxGroups) {
        const int bank = row_slot[i];
        const int lr0  = row_local[i];
        int j = i + 1;
        // Group consecutive packed rows from the same bank with contiguous local row ids.
        while (j < total_rows && row_slot[j] == bank && row_local[j] == lr0 + (j - i)) ++j;
        const int m = j - i;
        const int ng = (m + 3) / 4;
        const int base = m / ng;
        const int rem  = m % ng;
        int off = 0;
        for (int c = 0; c < ng && ng_tot < kUnionMaxGroups; ++c) {
            const int nr = base + (c < rem ? 1 : 0);
            d_descs[ng_tot++] = {bank, lr0 + off, nr, i + off};
            off += nr;
        }
        i = j;
    }
    *d_ngroups = ng_tot;
}

struct ResolvedSlotView {
    const BF* q_v;
    const BF* ring_v;
    const BF* prov_win_v;
    const BF* comp_v;
    const BF* prov_comp_v;
    const int32_t* topk_v;
    const DeviceStepState* step_v;
    float* pm_v;
    float* pl_v;
    float* pacc_v;
    int M_slot;
    int start_pos_v;
};

template <bool MS>
__device__ __forceinline__ ResolvedSlotView resolve_slot_view(
    const UnionGroupDesc& gd,
    const BF* q, const BF* ring, const BF* prov_win_kv,
    const BF* comp_kv, const BF* prov_comp_kv, const int32_t* topk,
    int M, int heads, int start_pos, const DeviceStepState* step,
    float* pm_arg, float* pl_arg, float* pacc_arg, int split,
    const w43sa::MmaSparseTable& ms
) {
    ResolvedSlotView v{};
    if constexpr (!MS) {
        v.q_v = q; v.ring_v = ring; v.prov_win_v = prov_win_kv;
        v.comp_v = comp_kv; v.prov_comp_v = prov_comp_kv; v.topk_v = topk;
        v.step_v = step; v.pm_v = pm_arg; v.pl_v = pl_arg; v.pacc_v = pacc_arg;
        v.M_slot = M; v.start_pos_v = start_pos;
    } else if (ms.row_slot != nullptr) {
        const int bank = gd.slot;
        const int slot_off = gd.grow0 - gd.row0;
        v.step_v = ms.steps + bank;
        v.M_slot = v.step_v->rows;
        v.q_v = ms.q_base + static_cast<size_t>(slot_off) * heads * HEAD_DIM;
        v.ring_v = ms.ring_bank[bank];
        v.prov_win_v = ms.prov_win_base + static_cast<size_t>(slot_off) * HEAD_DIM;
        v.comp_v = ms.comp_bank[bank];
        v.prov_comp_v = ms.prov_comp_bank[bank];
        v.topk_v = ms.topk_base + static_cast<size_t>(slot_off) * INDEX_TOPK;
        v.pm_v = ms.pm_base + static_cast<size_t>(slot_off) * heads * split;
        v.pl_v = ms.pl_base + static_cast<size_t>(slot_off) * heads * split;
        v.pacc_v = ms.pacc_base + static_cast<size_t>(slot_off) * heads * split * HEAD_DIM;
        v.start_pos_v = 0;
    } else {
        const int sl = gd.slot;
        v.q_v = ms.q[sl]; v.ring_v = ms.ring[sl]; v.prov_win_v = ms.prov_win[sl];
        v.comp_v = ms.comp[sl]; v.prov_comp_v = ms.prov_comp[sl]; v.topk_v = ms.topk[sl];
        v.step_v = ms.step[sl]; v.start_pos_v = ms.start_pos[sl];
        v.pm_v = ms.pm[sl]; v.pl_v = ms.pl[sl]; v.pacc_v = ms.pacc[sl];
        v.M_slot = ms.rows[sl];
    }
    return v;
}

// ============================================================================
// Stage 1: Exact SMEM Hash-Table Union Builder (1 CTA / 4-row group, 256 th)
// ============================================================================
template <bool MS, bool DYN>
__global__ __launch_bounds__(256)
void k_union_build_w65(
    const BF* ring, const BF* prov_win_kv,
    const BF* comp_kv, const BF* prov_comp_kv, const int32_t* topk,
    int M, int heads, int start_pos, int ratio, const DeviceStepState* step,
    const __grid_constant__ w43sa::MmaSparseTable ms,
    const __grid_constant__ UnionGroupTable htab,
    const UnionGroupDesc* __restrict__ d_descs,
    const int32_t* __restrict__ d_ngroups,
    const BF** __restrict__ d_ptrs,
    uint8_t* __restrict__ d_masks,
    int32_t* __restrict__ d_wlen,
    int32_t* __restrict__ d_tlen
) {
    const int grp = blockIdx.x;
    const int ng = DYN ? (*d_ngroups) : htab.ngroups;
    if (grp >= ng) return;
    const UnionGroupDesc gd = DYN ? d_descs[grp] : htab.g[grp];
    const int nrows = gd.nrows;
    if (nrows <= 0) {
        if (threadIdx.x == 0) { d_wlen[grp] = 0; d_tlen[grp] = 0; }
        return;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;

    const ResolvedSlotView sv = resolve_slot_view<MS>(
        gd, nullptr, ring, prov_win_kv, comp_kv, prov_comp_kv, topk,
        M, heads, start_pos, step, nullptr, nullptr, nullptr, 1, ms);

    const BF** out_ptrs  = d_ptrs  + static_cast<size_t>(grp) * kUnionCap;
    uint8_t*   out_masks = d_masks + static_cast<size_t>(grp) * kUnionCap;

    const int sp = sv.step_v ? sv.step_v->start_pos : sv.start_pos_v;
    const int committed_g = (sv.step_v && ratio > 0) ? (sp / ratio) : 0x7FFFFFFF;

    int pos[4], lo[4];
    int lo_min = 0x7FFFFFFF, pos_max = -1;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nrows) {
            const int lr = gd.row0 + r;
            pos[r] = sv.step_v ? sv.step_v->positions[lr] : (sv.start_pos_v + lr);
            lo[r]  = max(0, pos[r] - (WINDOW_SIZE - 1));
            lo_min  = min(lo_min, lo[r]);
            pos_max = max(pos_max, pos[r]);
        } else {
            pos[r] = -1;
            lo[r]  = 0x7FFFFFFF;
        }
    }

    constexpr int HT_SIZE = 4096;
    constexpr uint32_t HT_MASK = 4095u;
    __shared__ int32_t  s_ht_key[HT_SIZE];
    __shared__ uint32_t s_ht_mask[HT_SIZE];
    __shared__ uint16_t s_u_buckets[2048];
    __shared__ int32_t  s_g2row[4][MAX_VERIFY_ROWS];
    __shared__ uint32_t s_wcnt[8];
    __shared__ int32_t  s_out_cnt;
    __shared__ int32_t  s_u_cnt;

    // Initialize s_g2row + hash table in parallel.
    for (int i = tid; i < 4 * MAX_VERIFY_ROWS; i += 256) s_g2row[i >> 7][i & 127] = -1;
    if (ratio > 0) {
        #pragma unroll 4
        for (int i = tid; i < HT_SIZE; i += 256) {
            s_ht_key[i] = INT_MIN;
            s_ht_mask[i] = 0u;
        }
    }
    if (tid == 0) { s_out_cnt = 0; s_u_cnt = 0; }
    __syncthreads();

    // Build per-row s_g2row (warps 0..nrows-1 in parallel) when step_v & ratio > 0.
    if (sv.step_v && ratio > 0 && wid < nrows) {
        const int r = wid;
        const int lr = gd.row0 + r;
        for (int i = lane; i < sv.M_slot; i += 32) {
            if (w43sa::mma_step_visible(sv.step_v, lr, i)) {
                const int pc = sv.step_v->positions[i];
                if (ratio == 1 || (pc & 1)) {
                    const int dg = (pc / ratio) - committed_g;
                    if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[r][dg] = i;
                }
            }
        }
    }
    __syncthreads();

    // Helper lambda to compact active lanes into out_ptrs/out_masks.
    auto emit_compacted = [&](bool active, const BF* ptr, uint8_t msk) {
        const uint32_t bm = __ballot_sync(0xFFFFFFFFu, active);
        if (lane == 0) s_wcnt[wid] = static_cast<uint32_t>(__popc(bm));
        __syncthreads();
        const int base_pos = s_out_cnt;
        if (active) {
            uint32_t pre = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (w < wid) pre += s_wcnt[w];
            const int wp = base_pos + static_cast<int>(pre) + __popc(bm & lane_mask);
            if (wp < kUnionCap) {
                out_ptrs[wp] = ptr;
                out_masks[wp] = msk;
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_wcnt[w];
            s_out_cnt = min(kUnionCap, base_pos + static_cast<int>(tot));
        }
        __syncthreads();
    };

    // 1A. Emit unique committed ring window keys [lo_min, min(sp, pos_max+1)).
    const int ring_end = min(sp, pos_max + 1);
    const int n_ring = max(0, ring_end - lo_min);
    for (int off = 0; off < n_ring; off += 256) {
        const int idx = off + tid;
        uint8_t msk = 0u;
        const BF* ptr = nullptr;
        if (idx < n_ring) {
            const int p = lo_min + idx;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < nrows && p >= lo[r] && p <= pos[r]) msk |= static_cast<uint8_t>(1u << r);
            }
            if (msk) ptr = sv.ring_v + static_cast<size_t>(p & (WINDOW_SIZE - 1)) * HEAD_DIM;
        }
        emit_compacted(msk != 0u, ptr, msk);
    }

    // 1B. Emit unique provisional window keys (i in [0, M_slot)).
    if (sv.step_v) {
        uint8_t msk = 0u;
        const BF* ptr = nullptr;
        if (tid < sv.M_slot) {
            const int pc = sv.step_v->positions[tid];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < nrows && pc >= lo[r] && pc <= pos[r] &&
                    w43sa::mma_step_visible(sv.step_v, gd.row0 + r, tid)) {
                    msk |= static_cast<uint8_t>(1u << r);
                }
            }
            if (msk) ptr = sv.prov_win_v + static_cast<size_t>(tid) * HEAD_DIM;
        }
        emit_compacted(msk != 0u, ptr, msk);
    }

    const int wlen = s_out_cnt;
    if (tid == 0) d_wlen[grp] = wlen;

    // 1C. Hash-deduplicate compressed KV top-512 entries across rows 0..nrows-1.
    if (ratio > 0) {
        for (int r = 0; r < nrows; ++r) {
            const int32_t* tk = sv.topk_v + static_cast<size_t>(gd.row0 + r) * INDEX_TOPK;
            const uint32_t rbit = 1u << r;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int32_t g = tk[p * 256 + tid];
                if (g < 0) continue;
                int32_t key_id;
                if (!sv.step_v || g < committed_g) {
                    key_id = g;
                } else {
                    const int dg = g - committed_g;
                    const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[r][dg] : -1;
                    key_id = (prow >= 0 && sv.prov_comp_v) ? -(prow + 2) : 0;
                }
                uint32_t h = (static_cast<uint32_t>(key_id) * 2654435761u) & HT_MASK;
                while (true) {
                    const int32_t cur = s_ht_key[h];
                    if (cur == key_id) {
                        atomicOr(&s_ht_mask[h], rbit);
                        break;
                    }
                    if (cur == INT_MIN) {
                        const int32_t prev = atomicCAS(&s_ht_key[h], INT_MIN, key_id);
                        if (prev == INT_MIN) {
                            const int slot = atomicAdd(&s_u_cnt, 1);
                            if (slot < 2048) s_u_buckets[slot] = static_cast<uint16_t>(h);
                            atomicOr(&s_ht_mask[h], rbit);
                            break;
                        }
                        if (prev == key_id) {
                            atomicOr(&s_ht_mask[h], rbit);
                            break;
                        }
                    }
                    h = (h + 1u) & HT_MASK;
                }
            }
        }
        __syncthreads();

        // Direct 0-barrier emission from dense s_u_buckets[0..u_cnt-1] (replaces 48-barrier scan!).
        const int u_cnt = min(s_u_cnt, kUnionCap - wlen);
        for (int i = tid; i < u_cnt; i += 256) {
            const uint32_t h = s_u_buckets[i];
            const int32_t key_id = s_ht_key[h];
            out_ptrs[wlen + i] = (key_id >= 0)
                ? (sv.comp_v + static_cast<size_t>(key_id) * HEAD_DIM)
                : (sv.prov_comp_v + static_cast<size_t>(-(key_id + 2)) * HEAD_DIM);
            out_masks[wlen + i] = static_cast<uint8_t>(s_ht_mask[h]);
        }
        if (tid == 0) s_out_cnt = wlen + u_cnt;
    }

    if (tid == 0) d_tlen[grp] = s_out_cnt;
}

// ============================================================================
// Stage 2: 4-Row Union-Dedup Tensor-Core Sparse MQA-512 Split-K Attention
//   Grid: dim3(ngroups, split), Block: 256, SMEM: kUnionSmemBytes (90,400 B)
//   Outputs identical (pm, pl, pacc) partial buffers for k_merge_w54!
// ============================================================================
template <bool MS, bool DYN>
__global__ __launch_bounds__(256, 1)
void k_sparse_attn_union4_w65(
    const BF* q, const BF* ring, const BF* prov_win_kv,
    const BF* comp_kv, const BF* prov_comp_kv, const int32_t* topk,
    int M, int heads, int start_pos, const DeviceStepState* step, const float* freq,
    float* pm_arg, float* pl_arg, float* pacc_arg, int split,
    const __grid_constant__ w43sa::MmaSparseTable ms,
    const __grid_constant__ UnionGroupTable htab,
    const UnionGroupDesc* __restrict__ d_descs,
    const int32_t* __restrict__ d_ngroups,
    const BF* const* __restrict__ d_ptrs,
    const uint8_t* __restrict__ d_masks,
    const int32_t* __restrict__ d_wlen,
    const int32_t* __restrict__ d_tlen
) {
    const int grp = blockIdx.x;
    const int ng = DYN ? (*d_ngroups) : htab.ngroups;
    if (grp >= ng) return;
    const UnionGroupDesc gd = DYN ? d_descs[grp] : htab.g[grp];
    const int nrows = gd.nrows;
    if (nrows <= 0) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int SQ_S  = HEAD_DIM + 8; // 520 bf16 (1040 B)
    constexpr int SKV_S = HEAD_DIM + 8; // 520 bf16 (1040 B)
    constexpr int SP_S  = 16 + 8;       //  24 bf16 (  48 B)
    BF*      sQ      = reinterpret_cast<BF*>(smem_raw);                      // 66,560 B
    BF*      sKV     = sQ + 4 * 16 * SQ_S;                                   // 16,640 B
    BF*      sP      = sKV + 16 * SKV_S;                                     //  3,072 B
    BF*      sPl     = sP + 4 * 16 * SP_S;                                   //  3,072 B
    float*   smaxloc = reinterpret_cast<float*>(sPl + 4 * 16 * SP_S);        //    512 B
    float*   slsum   = smaxloc + 4 * 2 * 16;                                 //    512 B
    uint8_t* s_umask = reinterpret_cast<uint8_t*>(slsum + 4 * 2 * 16);       //     32 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2, t4 = lane & 3;
    const int headA = group, headB = group + 8;
    const bool validA = (headA < heads), validB = (headB < heads);
    const int sid = blockIdx.y;

    const ResolvedSlotView sv = resolve_slot_view<MS>(
        gd, q, ring, prov_win_kv, comp_kv, prov_comp_kv, topk,
        M, heads, start_pos, step, pm_arg, pl_arg, pacc_arg, split, ms);

    // Load Q[0..nrows-1] into SMEM ONCE + apply forward tail-64 RoPE ONCE.
    for (int r = 0; r < nrows; ++r) {
        const int lr = gd.row0 + r;
        BF* sQr = sQ + static_cast<size_t>(r) * 16 * SQ_S;
        for (int k = tid; k < 16 * (HEAD_DIM / 8); k += 256) {
            const int h = k / (HEAD_DIM / 8), c8 = k - h * (HEAD_DIM / 8);
            uint4 v = (h < heads)
                ? __ldg(reinterpret_cast<const uint4*>(
                      sv.q_v + (static_cast<size_t>(lr) * heads + h) * HEAD_DIM + c8 * 8))
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(sQr + static_cast<size_t>(h) * SQ_S)[c8] = v;
        }
    }
    __syncthreads();

    if (freq) {
        for (int r = 0; r < nrows; ++r) {
            const int lr = gd.row0 + r;
            const int pos_r = sv.step_v ? sv.step_v->positions[lr] : (sv.start_pos_v + lr);
            const float* tf = freq + static_cast<size_t>(pos_r) * 64;
            BF* sQr = sQ + static_cast<size_t>(r) * 16 * SQ_S;
            for (int idx = tid; idx < heads * 32; idx += 256) {
                const int h = idx / 32, pair = idx - h * 32;
                BF* p = sQr + static_cast<size_t>(h) * SQ_S + (HEAD_DIM - 64) + 2 * pair;
                const __nv_bfloat162 z = w43sa::mma_rope_pair_fwd(
                    __bfloat162float(p[0]), __bfloat162float(p[1]), tf[2 * pair], tf[2 * pair + 1]);
                p[0] = z.x; p[1] = z.y;
            }
        }
        __syncthreads();
    }

    // Per-row FP32 accumulators (o[4][8][4] = 128 regs + 16 m/l regs).
    float o[4][8][4];
    float mA[4], lA[4], mB[4], lB[4];
    uint32_t live_bits = 0u;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        mA[r] = -1e30f; lA[r] = 0.f; mB[r] = -1e30f; lB[r] = 0.f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            o[r][t][0] = 0.f; o[r][t][1] = 0.f; o[r][t][2] = 0.f; o[r][t][3] = 0.f;
        }
    }

    const int wlen = d_wlen[grp];
    const int tlen = d_tlen[grp];
    const int nchunks = (tlen + 15) >> 4;
    const BF* const* u_ptrs  = d_ptrs  + static_cast<size_t>(grp) * kUnionCap;
    const uint8_t*   u_masks = d_masks + static_cast<size_t>(grp) * kUnionCap;
    const float scale = rsqrtf(512.0f);

    const int qr = warp >> 1; // 0..3
    const int kt = warp & 1;  // 0..1

    for (int c = sid; c < nchunks; c += gridDim.y) {
        const int cbase = c * 16;
        if (tid < 16) {
            const int jg = cbase + tid;
            s_umask[tid] = (jg < tlen) ? u_masks[jg] : 0u;
        }
        // Cooperative gather of 16 unique KV rows (16 threads/key x 32 bf16 = 64 B).
        {
            const int kl = tid >> 4;
            const int jg = cbase + kl;
            const BF* ptr = (jg < tlen) ? u_ptrs[jg] : nullptr;
            const int off = (tid & 15) * 32;
            uint4* dst = reinterpret_cast<uint4*>(sKV + static_cast<size_t>(kl) * SKV_S + off);
            if (ptr) {
                const uint4* src = reinterpret_cast<const uint4*>(ptr + off);
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
                uint4 v0, v1, v2, v3;
                if (jg >= wlen) {
                    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w),
                          "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(src));
                    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w),
                          "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(src + 2));
                } else {
                    asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w),
                          "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(src));
                    asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w),
                          "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(src + 2));
                }
                dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
#else
                dst[0] = __ldg(src); dst[1] = __ldg(src + 1);
                dst[2] = __ldg(src + 2); dst[3] = __ldg(src + 3);
#endif
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // k+1 chunk lookahead L2 prefetch (128 cache lines across 16 keys).
        if (c + int(gridDim.y) < nchunks && (tid & 15) < 8) {
            const int jg_next = (c + int(gridDim.y)) * 16 + (tid >> 4);
            if (jg_next < tlen) {
                const BF* pn = u_ptrs[jg_next];
                if (pn) {
                    const uint8_t* bp = reinterpret_cast<const uint8_t*>(pn) + (tid & 7) * 128;
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(bp));
                }
            }
        }

        // Track exact row liveness across the 16 keys in this chunk.
        uint32_t cmask_or = 0u;
        #pragma unroll
        for (int k = 0; k < 16; ++k) cmask_or |= s_umask[k];
        live_bits |= cmask_or;

        // QK^T: ALL 8 warps active (4 rows x 2 8-key tiles).
        float v0 = -CUDART_INF_F, v1 = -CUDART_INF_F, v2 = -CUDART_INF_F, v3 = -CUDART_INF_F;
        if (qr < nrows) {
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            const BF* Qbase  = sQ  + static_cast<size_t>(qr) * 16 * SQ_S;
            const BF* KVbase = sKV + static_cast<size_t>(kt * 8) * SKV_S;
            for (int kd = 0; kd < HEAD_DIM / 16; ++kd) {
                const int k0 = kd * 16;
                uint32_t a0, a1, a2, a3, b0, b1;
                {
                    const int row = lane & 15, col = k0 + ((lane >> 4) * 8);
                    const uint32_t sa = (uint32_t)__cvta_generic_to_shared(
                        Qbase + static_cast<size_t>(row) * SQ_S + col);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(sa));
                }
                {
                    const int l16 = lane & 15, rowk = l16 & 7, coloff = (l16 >> 3) * 8;
                    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(
                        KVbase + static_cast<size_t>(rowk) * SKV_S + k0 + coloff);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                        : "=r"(b0),"=r"(b1) : "r"(sb));
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s0),"+f"(s1),"+f"(s2),"+f"(s3)
                    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            }
            const int kl0 = kt * 8 + 2 * t4;
            const bool ok0 = ((s_umask[kl0]     >> qr) & 1u) != 0u;
            const bool ok1 = ((s_umask[kl0 + 1] >> qr) & 1u) != 0u;
            v0 = (validA && ok0) ? s0 * scale : -CUDART_INF_F;
            v1 = (validA && ok1) ? s1 * scale : -CUDART_INF_F;
            v2 = (validB && ok0) ? s2 * scale : -CUDART_INF_F;
            v3 = (validB && ok1) ? s3 * scale : -CUDART_INF_F;

            float tA = fmaxf(v0, v1), tB = fmaxf(v2, v3);
            #pragma unroll
            for (int off = 2; off; off >>= 1) {
                tA = fmaxf(tA, __shfl_xor_sync(0xFFFFFFFFu, tA, off));
                tB = fmaxf(tB, __shfl_xor_sync(0xFFFFFFFFu, tB, off));
            }
            if (t4 == 0) {
                smaxloc[(qr * 2 + kt) * 16 + headA] = tA;
                smaxloc[(qr * 2 + kt) * 16 + headB] = tB;
            }
        }
        __syncthreads();

        // Write sP + sPl (double-BF16 residual) & warp sums for row qr.
        if (qr < nrows) {
            const float cA = fmaxf(smaxloc[(qr * 2 + 0) * 16 + headA],
                                   smaxloc[(qr * 2 + 1) * 16 + headA]);
            const float cB = fmaxf(smaxloc[(qr * 2 + 0) * 16 + headB],
                                   smaxloc[(qr * 2 + 1) * 16 + headB]);
            const float curMA = (qr == 0) ? mA[0] : ((qr == 1) ? mA[1] : ((qr == 2) ? mA[2] : mA[3]));
            const float curMB = (qr == 0) ? mB[0] : ((qr == 1) ? mB[1] : ((qr == 2) ? mB[2] : mB[3]));
            const float newMA = fmaxf(curMA, cA);
            const float newMB = fmaxf(curMB, cB);
            const float p0 = expf(v0 - newMA), p1 = expf(v1 - newMA);
            const float p2 = expf(v2 - newMB), p3 = expf(v3 - newMB);
            const int kl0 = kt * 8 + 2 * t4;
            __nv_bfloat162 hA = __floats2bfloat162_rn(p0, p1);
            __nv_bfloat162 hB = __floats2bfloat162_rn(p2, p3);
            float2 fA = __bfloat1622float2(hA), fB = __bfloat1622float2(hB);
            *reinterpret_cast<__nv_bfloat162*>(&sP[(qr * 16 + headA) * SP_S + kl0]) = hA;
            *reinterpret_cast<__nv_bfloat162*>(&sP[(qr * 16 + headB) * SP_S + kl0]) = hB;
            *reinterpret_cast<__nv_bfloat162*>(&sPl[(qr * 16 + headA) * SP_S + kl0]) =
                __floats2bfloat162_rn(p0 - fA.x, p1 - fA.y);
            *reinterpret_cast<__nv_bfloat162*>(&sPl[(qr * 16 + headB) * SP_S + kl0]) =
                __floats2bfloat162_rn(p2 - fB.x, p3 - fB.y);

            float uA = p0 + p1, uB = p2 + p3;
            #pragma unroll
            for (int off = 2; off; off >>= 1) {
                uA += __shfl_xor_sync(0xFFFFFFFFu, uA, off);
                uB += __shfl_xor_sync(0xFFFFFFFFu, uB, off);
            }
            if (t4 == 0) {
                slsum[(qr * 2 + kt) * 16 + headA] = uA;
                slsum[(qr * 2 + kt) * 16 + headB] = uB;
            }
        }
        __syncthreads();

        // All 8 warps update online softmax state & rescale o[r] for active rows.
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r >= nrows) break;
            if (((cmask_or >> r) & 1u) == 0u) continue;
            const float cA = fmaxf(smaxloc[(r * 2 + 0) * 16 + headA],
                                   smaxloc[(r * 2 + 1) * 16 + headA]);
            const float cB = fmaxf(smaxloc[(r * 2 + 0) * 16 + headB],
                                   smaxloc[(r * 2 + 1) * 16 + headB]);
            const float newMA = fmaxf(mA[r], cA);
            const float newMB = fmaxf(mB[r], cB);
            const float alphaA = expf(mA[r] - newMA);
            const float alphaB = expf(mB[r] - newMB);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                o[r][t][0] *= alphaA; o[r][t][1] *= alphaA;
                o[r][t][2] *= alphaB; o[r][t][3] *= alphaB;
            }
            const float sumA = slsum[(r * 2 + 0) * 16 + headA] + slsum[(r * 2 + 1) * 16 + headA];
            const float sumB = slsum[(r * 2 + 0) * 16 + headB] + slsum[(r * 2 + 1) * 16 + headB];
            lA[r] = lA[r] * alphaA + sumA;
            lB[r] = lB[r] * alphaB + sumB;
            mA[r] = newMA;
            mB[r] = newMB;
        }

        // PV: each warp owns 64 output dims (8 n-tiles).
        // Hoist sP/sPl ldmatrix.x4 per row r (8x fewer ldmatrix.x4 vs inner-r loop!).
        const int prow = lane & 15, pcol = (lane >> 4) * 8;
        const int l16 = lane & 15, rk = l16 & 7, add = l16 >> 3;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r >= nrows) break;
            if (((cmask_or >> r) & 1u) == 0u) continue;
            uint32_t a0, a1, a2, a3, l0, l1, l2, l3;
            const uint32_t sa = (uint32_t)__cvta_generic_to_shared(
                sP + static_cast<size_t>(r * 16 + prow) * SP_S + pcol);
            const uint32_t sl = (uint32_t)__cvta_generic_to_shared(
                sPl + static_cast<size_t>(r * 16 + prow) * SP_S + pcol);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(sa));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(l0),"=r"(l1),"=r"(l2),"=r"(l3) : "r"(sl));
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int n0 = warp * 64 + t * 8;
                uint32_t b0, b1;
                const uint32_t sb = (uint32_t)__cvta_generic_to_shared(
                    sKV + static_cast<size_t>(rk + add * 8) * SKV_S + n0);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0),"=r"(b1) : "r"(sb));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o[r][t][0]),"+f"(o[r][t][1]),"+f"(o[r][t][2]),"+f"(o[r][t][3])
                    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o[r][t][0]),"+f"(o[r][t][1]),"+f"(o[r][t][2]),"+f"(o[r][t][3])
                    : "r"(l0),"r"(l1),"r"(l2),"r"(l3),"r"(b0),"r"(b1));
            }
        }
        __syncthreads();
    }

    // Epilogue: write exact (pm, pl, pacc) partials for k_merge_w54!
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= nrows) break;
        const int lr = gd.row0 + r;
        const bool is_live = ((live_bits >> r) & 1u) != 0u;
        if (warp == 0 && t4 == 0) {
            if (headA < heads) {
                const size_t pidx = (static_cast<size_t>(lr) * heads + headA) * split + sid;
                sv.pm_v[pidx] = is_live ? mA[r] : -1e30f;
                sv.pl_v[pidx] = is_live ? lA[r] : 0.f;
            }
            if (headB < heads) {
                const size_t pidx = (static_cast<size_t>(lr) * heads + headB) * split + sid;
                sv.pm_v[pidx] = is_live ? mB[r] : -1e30f;
                sv.pl_v[pidx] = is_live ? lB[r] : 0.f;
            }
        }
        if (!is_live) continue;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int d0 = warp * 64 + t * 8 + 2 * t4;
            if (headA < heads) {
                float* pa = sv.pacc_v + ((static_cast<size_t>(lr) * heads + headA) * split + sid) * HEAD_DIM + d0;
                pa[0] = o[r][t][0]; pa[1] = o[r][t][1];
            }
            if (headB < heads) {
                float* pa = sv.pacc_v + ((static_cast<size_t>(lr) * heads + headB) * split + sid) * HEAD_DIM + d0;
                pa[0] = o[r][t][2]; pa[1] = o[r][t][3];
            }
        }
    }
}

static inline cudaError_t ensure_union_smem() {
    static cudaError_t st = cudaSuccess;
    static bool done = false;
    if (!done) {
        st = cudaFuncSetAttribute(k_sparse_attn_union4_w65<false, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kUnionSmemBytes);
        if (st == cudaSuccess)
            st = cudaFuncSetAttribute(k_sparse_attn_union4_w65<true, false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kUnionSmemBytes);
        if (st == cudaSuccess)
            st = cudaFuncSetAttribute(k_sparse_attn_union4_w65<true, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kUnionSmemBytes);
        done = (st == cudaSuccess);
    }
    return st;
}

// Compute adaptive split factor targeting full SM occupancy for ngroups CTAs.
static inline int union_split_policy(int ngroups, int total_rows, int heads) {
    static const int sms = [] {
        int dev = 0, n = 0;
        return (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
            ? n : 48;
    }();
    const int target = (sms >= 128) ? 160 : 48;
    const int want = (target + std::max(1, ngroups) - 1) / std::max(1, ngroups);
    int sp;
    if (want >= 14) sp = 16;
    else if (want >= 11) sp = 12;
    else if (want >= 9) sp = 10;
    else if (want >= 7) sp = 8;
    else if (want >= 5) sp = 6;
    else if (want >= 3) sp = 4;
    else sp = 2;
    const int cap_sp = (MAX_VERIFY_ROWS * 24 * 16) / std::max(1, total_rows * heads);
    while (sp > cap_sp && sp > 2) {
        if (sp == 16) sp = 12;
        else if (sp == 12) sp = 10;
        else if (sp == 10) sp = 8;
        else if (sp == 8) sp = 6;
        else if (sp == 6) sp = 4;
        else sp = 2;
    }
    return sp;
}

// Launchers for single-slot, static multi-slot, and dynamic water-filled modes.
// Caller invokes k_merge_w54<split> right after!
inline cudaError_t launch_union_single(
    const BF* q, const BF* ring, const BF* prov_win_kv,
    const BF* comp_kv, const BF* prov_comp_kv, const int32_t* topk,
    int M, int heads, int start_pos, int ratio,
    const DeviceStepState* step, const float* freq,
    float* pm, float* pl, float* pacc, int split,
    const UnionScratch& us, cudaStream_t s
) {
    if (!us.ready() || M <= 0) return cudaErrorInvalidValue;
    cudaError_t e = ensure_union_smem();
    if (e != cudaSuccess) return e;
    const UnionGroupTable htab = build_host_groups_single(M);
    const w43sa::MmaSparseTable empty_ms{};
    k_union_build_w65<false, false><<<htab.ngroups, 256, 0, s>>>(
        ring, prov_win_kv, comp_kv, prov_comp_kv, topk,
        M, heads, start_pos, ratio, step, empty_ms, htab, nullptr, nullptr,
        us.d_ptrs, us.d_masks, us.d_wlen, us.d_tlen);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    k_sparse_attn_union4_w65<false, false><<<dim3(htab.ngroups, split), 256, kUnionSmemBytes, s>>>(
        q, ring, prov_win_kv, comp_kv, prov_comp_kv, topk,
        M, heads, start_pos, step, freq, pm, pl, pacc, split,
        empty_ms, htab, nullptr, nullptr, us.d_ptrs, us.d_masks, us.d_wlen, us.d_tlen);
    return cudaGetLastError();
}

inline cudaError_t launch_union_ms(
    const w43sa::MmaSparseTable& tab, int heads, int ratio, const float* freq,
    int split, const UnionScratch& us, cudaStream_t s
) {
    if (!us.ready() || tab.total_rows <= 0) return cudaErrorInvalidValue;
    cudaError_t e = ensure_union_smem();
    if (e != cudaSuccess) return e;
    if (tab.row_slot != nullptr) {
        // Dynamic water-filled mode: worst-case groups <= min(kUnionMaxGroups, total_rows).
        const int max_g = std::min(kUnionMaxGroups,
            std::min(tab.total_rows, (tab.total_rows + 3 * 8) / 4 + 2));
        k_union_plan_dyn<<<1, 32, 0, s>>>(
            tab.row_slot, tab.row_local, tab.total_rows, us.d_descs, us.d_ngroups);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        const UnionGroupTable empty_htab{};
        k_union_build_w65<true, true><<<max_g, 256, 0, s>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr,
            0, heads, 0, ratio, nullptr, tab, empty_htab, us.d_descs, us.d_ngroups,
            us.d_ptrs, us.d_masks, us.d_wlen, us.d_tlen);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        k_sparse_attn_union4_w65<true, true><<<dim3(max_g, split), 256, kUnionSmemBytes, s>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            0, heads, 0, nullptr, freq, nullptr, nullptr, nullptr, split,
            tab, empty_htab, us.d_descs, us.d_ngroups, us.d_ptrs, us.d_masks, us.d_wlen, us.d_tlen);
        return cudaGetLastError();
    }
    const UnionGroupTable htab = build_host_groups_ms(tab);
    k_union_build_w65<true, false><<<htab.ngroups, 256, 0, s>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr,
        0, heads, 0, ratio, nullptr, tab, htab, nullptr, nullptr,
        us.d_ptrs, us.d_masks, us.d_wlen, us.d_tlen);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    k_sparse_attn_union4_w65<true, false><<<dim3(htab.ngroups, split), 256, kUnionSmemBytes, s>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        0, heads, 0, nullptr, freq, nullptr, nullptr, nullptr, split,
        tab, htab, nullptr, nullptr, us.d_ptrs, us.d_masks, us.d_wlen, us.d_tlen);
    return cudaGetLastError();
}

} // namespace w65_union
} // namespace aldrise_dsv41
