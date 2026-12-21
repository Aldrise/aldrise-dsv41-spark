#pragma once
// ALDRISE DSV41 V2 — Wave 43A Part 2 (W43A2-SPARSETC)
// sm_121a BF16 Tensor-Core MQA sparse attention for decode (16 local heads).
//
// Baseline k_sparse_attn_split assigns one warp per (row, head, SP slice):
// each of the 16 heads re-reads the SAME 512-dim KV row and does scalar FMAs,
// and it writes M*heads*SP*512 FP32 partials (25-50 MB/layer at C8) that the
// merge kernel reads back. This kernel instead:
//   * one CTA per row; all 16 heads share each gathered KV row read ONCE,
//   * QK^T = Q(16 heads x 512) * KV^T(512 x 64) on mma.sync.m16n8k16 (8 warps,
//     each warp owns 8 keys of the 64-key chunk),
//   * online softmax over chunks, P stored BF16 in shared,
//   * PV = P(16 x 64) * V(64 x 512) on mma.sync.m16n8k16 (each warp owns
//     64 output dims = 8 n-tiles), accumulating in FP32 registers,
//   * final epilogue writes BF16 output OR the exact fused path: forward
//     tail-64 rope on Q + BF16 round + inverse rope + per-block-32 UE8M0 E4M3
//     quantization (bit-compatible with k_sparse_attn_merge_fp8).
// No global partial buffer is written: all softmax + sink normalization is
// done inside the CTA with FP32 accumulators.
//
// Supports single-slot decode (DeviceStepState) and multi-slot MsSparseTable-style
// batches (up to 8 slots, heads <= 16, WINDOW_SIZE=128, INDEX_TOPK=512).

#include "dsv41_aldrise.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <cstdint>
#include <cstdlib>

namespace aldrise_dsv41 {
namespace w43sa {

using BF = __nv_bfloat16;

struct MmaSparseTable {
    const __nv_bfloat16 *q[8] = {}, *ring[8] = {}, *prov_win[8] = {};
    const __nv_bfloat16 *comp[8] = {}, *prov_comp[8] = {};
    const int32_t *topk[8] = {};
    const DeviceStepState *step[8] = {};
    float *pm[8] = {}, *pl[8] = {}, *pacc[8] = {};
    __nv_bfloat16 *out_bf16[8] = {};
    uint8_t *fp8[8] = {}, *scale[8] = {};
    int row_begin[8] = {}, rows[8] = {}, start_pos[8] = {};
    int nslots = 0, total_rows = 0, M_total = 0;
    // Wave 46: dynamic-row (water-filled) addressing. When row_slot != nullptr
    // each packed row resolves its bank/local row from device maps.
    const int32_t *row_slot = nullptr, *row_local = nullptr;
    const DeviceStepState *steps = nullptr;
    const BF *q_base = nullptr, *prov_win_base = nullptr;
    const int32_t *topk_base = nullptr;
    BF *out_base = nullptr;
    uint8_t *fp8_base = nullptr, *scale_base = nullptr;
    float *pm_base = nullptr, *pl_base = nullptr, *pacc_base = nullptr;
    const BF *ring_bank[8] = {};
    const BF *comp_bank[8] = {};
    const BF *prov_comp_bank[8] = {};
};

__device__ __forceinline__ bool mma_step_visible(const DeviceStepState* step, int row, int i) {
    if (!step || i < 0) return false;
    const uint64_t bit = (i < 64) ? (step->anc_mask[row] >> i)
                                  : (step->anc_mask_hi[row] >> (i - 64));
    return (bit & 1ull) != 0;
}

__device__ __forceinline__ __nv_bfloat162 mma_rope_pair_fwd(float re, float im, float c, float sn) {
    const float real = __fmaf_rn(re, c, -__fmul_rn(im, sn));
    const float imag = __fmaf_rn(re, sn, __fmul_rn(im, c));
    return __floats2bfloat162_rn(real, imag);
}

// Shared memory bytes (all dynamic).
constexpr int MMA_SMEM_BYTES = 94976;
constexpr int SQ_STRIDE = HEAD_DIM + 8;  // 520 bf16 = 1040B: +16B bank stagger
constexpr int SKV_STRIDE = HEAD_DIM + 8;
constexpr int SP_STRIDE = 64 + 8;        // 72 bf16 = 144B: +16B bank stagger

template <bool MS, bool FUSE, bool SPLIT_MODE, bool SkipEmpty = false>
__global__ __launch_bounds__(256)
void k_sparse_attn_mma(const BF* q, const BF* ring, const BF* cat,
                       const BF* prov_win_kv, const BF* comp_kv, const BF* prov_comp_kv,
                       const int32_t* topk, const float* sink,
                       BF* out, int M, int heads, int start_pos, int ratio,
                       const DeviceStepState* step, const float* freq,
                       uint8_t* out_fp8, uint8_t* out_scale,
                       float* pm_arg, float* pl_arg, float* pacc_arg,
                       int split, bool rope_in,
                       const MmaSparseTable ms) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    BF* sQ = reinterpret_cast<BF*>(smem_raw);                       // 16 x SQ_STRIDE
    BF* sKV = sQ + 16 * SQ_STRIDE;                                  // 64 x SKV_STRIDE
    BF* sP = sKV + 64 * SKV_STRIDE;                                 // 16 x SP_STRIDE hi
    BF* sPl = sP + 16 * SP_STRIDE;                                  // 16 x SP_STRIDE lo
    float* smaxloc = reinterpret_cast<float*>(sPl + 16 * SP_STRIDE);  // 8 x 16
    float* slsum = smaxloc + 8 * 16;                                // 8 x 16
    const BF** s_kptr = reinterpret_cast<const BF**>(slsum + 8 * 16); // 640
    int* s_g2row = reinterpret_cast<int*>(s_kptr + 640);            // 128
    int* s_prov = s_g2row + MAX_VERIFY_ROWS;                        // 128
    __shared__ int s_vis_rows;

    int lr = blockIdx.x;
    const BF *q_v = q, *ring_v = ring, *prov_win_v = prov_win_kv;
    const BF *comp_v = comp_kv, *prov_comp_v = prov_comp_kv;
    const int32_t* topk_v = topk;
    const DeviceStepState* step_v = step;
    BF* out_v = out;
    uint8_t *fp8_v = out_fp8, *scale_v = out_scale;
    float *pm_v = pm_arg, *pl_v = pl_arg, *pacc_v = pacc_arg;
    int start_pos_v = start_pos;
    if constexpr (MS) {
        if (ms.row_slot != nullptr) {
            const int grow = (int)blockIdx.x;
            const int bank = ms.row_slot[grow];
            lr = ms.row_local[grow];
            const int slot_off = grow - lr;
            step_v = ms.steps + bank;
            M = step_v->rows;
            q_v = ms.q_base + (size_t)slot_off * heads * HEAD_DIM;
            ring_v = ms.ring_bank[bank];
            prov_win_v = ms.prov_win_base + (size_t)slot_off * HEAD_DIM;
            comp_v = ms.comp_bank[bank];
            prov_comp_v = ms.prov_comp_bank[bank];
            topk_v = ms.topk_base + (size_t)slot_off * INDEX_TOPK;
            out_v = ms.out_base + (size_t)slot_off * heads * HEAD_DIM;
            fp8_v = ms.fp8_base ? ms.fp8_base + (size_t)slot_off * heads * HEAD_DIM : nullptr;
            scale_v = ms.scale_base
                ? ms.scale_base + (size_t)slot_off * (heads * HEAD_DIM / 32) : nullptr;
            pm_v = ms.pm_base + (size_t)slot_off * heads * split;
            pl_v = ms.pl_base + (size_t)slot_off * heads * split;
            pacc_v = ms.pacc_base + (size_t)slot_off * heads * split * HEAD_DIM;
        } else {
            int sl = 0;
            while (sl + 1 < ms.nslots && (int)blockIdx.x >= ms.row_begin[sl + 1]) ++sl;
            lr = (int)blockIdx.x - ms.row_begin[sl];
            q_v = ms.q[sl]; ring_v = ms.ring[sl]; prov_win_v = ms.prov_win[sl];
            comp_v = ms.comp[sl]; prov_comp_v = ms.prov_comp[sl]; topk_v = ms.topk[sl];
            step_v = ms.step[sl]; start_pos_v = ms.start_pos[sl];
            out_v = ms.out_bf16[sl]; fp8_v = ms.fp8[sl]; scale_v = ms.scale[sl];
            pm_v = ms.pm[sl]; pl_v = ms.pl[sl]; pacc_v = ms.pacc[sl];
            M = ms.rows[sl];
        }
    } else {
        if (lr >= M) return;
    }

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, t4 = lane & 3;
    const int headA = group, headB = group + 8;

    const int sp = step_v ? step_v->start_pos : start_pos_v;
    const int pos = step_v ? step_v->positions[lr] : start_pos_v + lr;
    const int committed_g = (step_v && ratio > 0) ? (sp / ratio) : 0x7fffffff;
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;
    const int ring_n = max(0, min(sp - lo, WINDOW_SIZE));
    int wcount = max(0, min(WINDOW_SIZE, pos - lo + 1));

    if (tid < MAX_VERIFY_ROWS) s_g2row[tid] = -1;
    for (int j = tid; j < 640; j += 256) s_kptr[j] = nullptr;
    if (tid == 0) s_vis_rows = 0;
    __syncthreads();
    if (step_v) {
        if (warp == 0) {
            int vis_total = 0;
            for (int base = 0; base < M; base += 32) {
                const int i = base + lane;
                const bool active = i < M && mma_step_visible(step_v, lr, i);
                const int pc = active ? step_v->positions[i] : -1;
                const bool visible = active && pc >= lo && pc <= pos;
                const unsigned mask = __ballot_sync(0xffffffffu, visible);
                if (visible) s_prov[vis_total + __popc(mask & ((1u << lane) - 1u))] = i;
                vis_total += __popc(mask);
                if (active && (ratio == 1 || (pc & 1))) {
                    int dg = (pc / ratio) - committed_g;
                    if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = i;
                }
            }
            if (lane == 0) s_vis_rows = vis_total;
        }
        __syncthreads();
        wcount = min(WINDOW_SIZE, ring_n + s_vis_rows);
    }

    const int total_keys = wcount + (ratio > 0 ? INDEX_TOPK : 0); // <= 640
    for (int j = tid; j < 640; j += 256) s_kptr[j] = nullptr;
    __syncthreads();
    for (int j = tid; j < total_keys; j += 256) {
        const BF* ptr = nullptr;
        if (j < wcount) {
            const int p = lo + j;
            if (!step_v) {
                ptr = cat + (size_t)(p < sp ? (p & (WINDOW_SIZE - 1))
                                            : (WINDOW_SIZE + (p - sp))) * HEAD_DIM;
            } else {
                ptr = (j < ring_n)
                    ? ring_v + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM
                    : prov_win_v + (size_t)s_prov[j - ring_n] * HEAD_DIM;
            }
        } else {
            const int32_t g = topk_v[(size_t)lr * INDEX_TOPK + (j - wcount)];
            if (g >= 0) {
                if (!step_v || g < committed_g) {
                    ptr = comp_v + (size_t)g * HEAD_DIM;
                } else {
                    const int dg = g - committed_g;
                    const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
                    ptr = (prow >= 0 && prov_comp_v)
                        ? (prov_comp_v + (size_t)prow * HEAD_DIM)
                        : comp_v;
                }
            }
        }
        s_kptr[j] = ptr;
    }

    // Load Q into shared (zero rows >= heads).
    for (int k = tid; k < 16 * (HEAD_DIM / 8); k += 256) {
        const int r = k / (HEAD_DIM / 8);
        const int c8 = k - r * (HEAD_DIM / 8);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r < heads)
            v = *reinterpret_cast<const uint4*>(
                q_v + ((size_t)lr * heads + r) * HEAD_DIM + c8 * 8);
        reinterpret_cast<uint4*>(sQ + (size_t)r * SQ_STRIDE)[c8] = v;
    }
    __syncthreads();
    const bool rope = rope_in && (freq != nullptr);
    if (rope) {
        const float* t = freq + (size_t)pos * 64;
        for (int idx = tid; idx < heads * 32; idx += 256) {
            const int r = idx / 32, pair = idx - r * 32;
            BF* p = sQ + (size_t)r * SQ_STRIDE + (HEAD_DIM - 64) + 2 * pair;
            const float re = __bfloat162float(p[0]);
            const float im = __bfloat162float(p[1]);
            const __nv_bfloat162 z = mma_rope_pair_fwd(re, im, t[2 * pair], t[2 * pair + 1]);
            p[0] = z.x; p[1] = z.y;
        }
        __syncthreads();
    }

    float o[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[t][e] = 0.f;
    float mA = -1e30f, lA = 0.f, mB = -1e30f, lB = 0.f;
    const float scale = rsqrtf(512.0f);
    const int nchunks = (total_keys + 63) / 64;
    const bool validA = (headA < heads);
    const bool validB = (headB < heads);

    const int sid = blockIdx.y;
    bool zero_state = true;
    for (int c = sid; c < nchunks; c += gridDim.y) {
        const int cbase = c * 64;
        if constexpr (SkipEmpty) {
            // Actual per-row pointers decide visibility, even for trees and
            // non-contiguous selections. Never change a chunk's split ID.
            if (step_v && ratio > 0 && (pos + 1) / ratio < INDEX_TOPK) {
                const bool live = __syncthreads_or(tid < 64 && s_kptr[cbase + tid] != nullptr);
                // Preserve one zero-product update after any live work.
                // Empty splits still emit the original neutral partials.
                if (!live && zero_state) continue;
                zero_state = !live;
            }
        }
        // Cooperative gather of 64 KV rows (16 threads per key, 32 bf16 each).
        for (int rd = 0; rd < 4; ++rd) {
            const int kl = rd * 16 + (tid >> 4);
            const int jg = cbase + kl;
            const BF* ptr = (jg < 640) ? s_kptr[jg] : nullptr;
            const int off = (tid & 15) * 32;
            uint4* dst = reinterpret_cast<uint4*>(sKV + (size_t)kl * SKV_STRIDE + off);
            if (ptr) {
                const uint4* src = reinterpret_cast<const uint4*>(ptr + off);
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
                uint4 v0, v1, v2, v3;
                if (jg >= wcount) {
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
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
#endif
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Wave 65-B: k+1 chunk lookahead L2 prefetch during QK^T + Softmax + Double-PV MMA.
        if (c + int(gridDim.y) < nchunks) {
            const int jg_next = (c + int(gridDim.y)) * 64 + (tid >> 2);
            if (jg_next < 640) {
                const BF* pn = s_kptr[jg_next];
                if (pn) {
                    const uint8_t* bp = reinterpret_cast<const uint8_t*>(pn) + (tid & 3) * 256;
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(bp));
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(bp + 128));
                }
            }
        }

        // QK^T: warp owns keys [cbase + warp*8, +8) (8 keys = one n-tile).
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        const BF* KVbase = sKV + (size_t)(warp * 8) * SKV_STRIDE;
        for (int kd = 0; kd < HEAD_DIM / 16; ++kd) {
            const int k0 = kd * 16;
            uint32_t a0, a1, a2, a3;
            {
                const int row = lane & 15;
                const int col = k0 + ((lane >> 4) * 8);
                const uint32_t sa = (uint32_t)__cvta_generic_to_shared(
                    sQ + (size_t)row * SQ_STRIDE + col);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa));
            }
            uint32_t b0, b1;
            {
                const int l16 = lane & 15;
                const int rowk = l16 & 7;
                const int coloff = (l16 >> 3) * 8;
                const uint32_t sb = (uint32_t)__cvta_generic_to_shared(
                    KVbase + (size_t)rowk * SKV_STRIDE + k0 + coloff);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(sb));
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        const int kj0 = cbase + warp * 8 + 2 * t4;
        const int kj1 = kj0 + 1;
        const bool ok0 = (kj0 < 640) && (s_kptr[kj0] != nullptr);
        const bool ok1 = (kj1 < 640) && (s_kptr[kj1] != nullptr);
        float v0 = (validA && ok0) ? s0 * scale : -CUDART_INF_F;
        float v1 = (validA && ok1) ? s1 * scale : -CUDART_INF_F;
        float v2 = (validB && ok0) ? s2 * scale : -CUDART_INF_F;
        float v3 = (validB && ok1) ? s3 * scale : -CUDART_INF_F;

        // Local max per head within this warp's 8 keys, then chunk max across warps.
        float tA = fmaxf(v0, v1), tB = fmaxf(v2, v3);
#pragma unroll
        for (int off = 2; off; off >>= 1) {
            tA = fmaxf(tA, __shfl_xor_sync(0xffffffffu, tA, off));
            tB = fmaxf(tB, __shfl_xor_sync(0xffffffffu, tB, off));
        }
        if (t4 == 0) {
            smaxloc[warp * 16 + headA] = tA;
            smaxloc[warp * 16 + headB] = tB;
        }
        __syncthreads();
        float cA = -CUDART_INF_F, cB = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            cA = fmaxf(cA, smaxloc[w * 16 + headA]);
            cB = fmaxf(cB, smaxloc[w * 16 + headB]);
        }
        const float newMA = fmaxf(mA, cA), newMB = fmaxf(mB, cB);
        const float alphaA = expf(mA - newMA), alphaB = expf(mB - newMB);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            o[t][0] *= alphaA; o[t][1] *= alphaA;
            o[t][2] *= alphaB; o[t][3] *= alphaB;
        }
        const float p0 = expf(v0 - newMA), p1 = expf(v1 - newMA);
        const float p2 = expf(v2 - newMB), p3 = expf(v3 - newMB);
        const int kl0 = warp * 8 + 2 * t4;
        {
            __nv_bfloat162 hA = __floats2bfloat162_rn(p0, p1);
            __nv_bfloat162 hB = __floats2bfloat162_rn(p2, p3);
            float2 fA = __bfloat1622float2(hA), fB = __bfloat1622float2(hB);
            *reinterpret_cast<__nv_bfloat162*>(&sP[headA * SP_STRIDE + kl0]) = hA;
            *reinterpret_cast<__nv_bfloat162*>(&sP[headB * SP_STRIDE + kl0]) = hB;
            const float rA0 = p0 - fA.x, rA1 = p1 - fA.y;
            const float rB0 = p2 - fB.x, rB1 = p3 - fB.y;
            *reinterpret_cast<__nv_bfloat162*>(&sPl[headA * SP_STRIDE + kl0]) =
                __floats2bfloat162_rn(rA0, rA1);
            *reinterpret_cast<__nv_bfloat162*>(&sPl[headB * SP_STRIDE + kl0]) =
                __floats2bfloat162_rn(rB0, rB1);
        }
        float uA = p0 + p1, uB = p2 + p3;
#pragma unroll
        for (int off = 2; off; off >>= 1) {
            uA += __shfl_xor_sync(0xffffffffu, uA, off);
            uB += __shfl_xor_sync(0xffffffffu, uB, off);
        }
        if (t4 == 0) {
            slsum[warp * 16 + headA] = uA;
            slsum[warp * 16 + headB] = uB;
        }
        __syncthreads();
        float sumA = 0.f, sumB = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            sumA += slsum[w * 16 + headA];
            sumB += slsum[w * 16 + headB];
        }
        lA = lA * alphaA + sumA;
        lB = lB * alphaB + sumB;
        mA = newMA; mB = newMB;

        // PV: P(16 x 64) * V(64 x 512); each warp owns 64 output dims (8 n-tiles).
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16;
            uint32_t a0, a1, a2, a3;
            uint32_t l0, l1, l2, l3;
            {
                const int row = lane & 15;
                const int col = k0 + ((lane >> 4) * 8);
                const uint32_t sa = (uint32_t)__cvta_generic_to_shared(
                    sP + (size_t)row * SP_STRIDE + col);
                const uint32_t sl = (uint32_t)__cvta_generic_to_shared(
                    sPl + (size_t)row * SP_STRIDE + col);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(l0), "=r"(l1), "=r"(l2), "=r"(l3) : "r"(sl));
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int n0 = warp * 64 + t * 8;
                uint32_t b0, b1;
                {
                    const int l16 = lane & 15;
                    const int rk = l16 & 7;
                    const int add = l16 >> 3;
                    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(
                        sKV + (size_t)(k0 + rk + add * 8) * SKV_STRIDE + n0);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b0), "=r"(b1) : "r"(sb));
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[t][0]), "+f"(o[t][1]), "+f"(o[t][2]), "+f"(o[t][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[t][0]), "+f"(o[t][1]), "+f"(o[t][2]), "+f"(o[t][3])
                             : "r"(l0), "r"(l1), "r"(l2), "r"(l3), "r"(b0), "r"(b1));

            }
        }
        __syncthreads();
    }

    if constexpr (SPLIT_MODE) {
        // Write per-split FP32 partials in baseline merge layout:
        // pm/pl/pacc[((lr*heads + head) * split + sid)].
        if (warp == 0 && t4 == 0) {
            if (headA < heads) {
                size_t pidx = ((size_t)lr * heads + headA) * split + sid;
                pm_v[pidx] = mA; pl_v[pidx] = lA;
            }
            if (headB < heads) {
                size_t pidx = ((size_t)lr * heads + headB) * split + sid;
                pm_v[pidx] = mB; pl_v[pidx] = lB;
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int d0 = warp * 64 + t * 8 + 2 * t4;
            if (headA < heads) {
                size_t pidx = ((size_t)lr * heads + headA) * split + sid;
                float* pa = pacc_v + pidx * HEAD_DIM + d0;
                pa[0] = o[t][0]; pa[1] = o[t][1];
            }
            if (headB < heads) {
                size_t pidx = ((size_t)lr * heads + headB) * split + sid;
                float* pa = pacc_v + pidx * HEAD_DIM + d0;
                pa[0] = o[t][2]; pa[1] = o[t][3];
            }
        }
        return;
    }
    // Sink + normalization (safe even when sink > mA/mB, matching k_sparse_attn_mma_merge).
    if (headA < heads) {
        const float sk = sink[headA];
        const float mm = fmaxf(mA, sk);
        const float sc = expf(mA - mm);
        lA = lA * sc + expf(sk - mm);
        if (sc != 1.f) {
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[t][0] *= sc; o[t][1] *= sc; }
        }
    }
    if (headB < heads) {
        const float sk = sink[headB];
        const float mm = fmaxf(mB, sk);
        const float sc = expf(mB - mm);
        lB = lB * sc + expf(sk - mm);
        if (sc != 1.f) {
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[t][2] *= sc; o[t][3] *= sc; }
        }
    }
    const float invA = (headA < heads) ? (1.f / lA) : 0.f;
    const float invB = (headB < heads) ? (1.f / lB) : 0.f;

    if constexpr (!FUSE) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int d0 = warp * 64 + t * 8 + 2 * t4;
            if (headA < heads) {
                __nv_bfloat162 v = __floats2bfloat162_rn(o[t][0] * invA, o[t][1] * invA);
                *reinterpret_cast<__nv_bfloat162*>(
                    out_v + ((size_t)lr * heads + headA) * HEAD_DIM + d0) = v;
            }
            if (headB < heads) {
                __nv_bfloat162 v = __floats2bfloat162_rn(o[t][2] * invB, o[t][3] * invB);
                *reinterpret_cast<__nv_bfloat162*>(
                    out_v + ((size_t)lr * heads + headB) * HEAD_DIM + d0) = v;
            }
        }
    } else {
        const float* t_freq = rope ? (freq + (size_t)pos * 64) : nullptr;
        auto quant_head = [&](int h, bool isB, float inv, int t0) {
            if (h >= heads) return;
            float y[4][2];
#pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
                const int t = t0 + tt;
                float a = (isB ? o[t][2] : o[t][0]) * inv;
                float b = (isB ? o[t][3] : o[t][1]) * inv;
                __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
                float2 f = __bfloat1622float2(v);
                float ya = f.x, yb = f.y;
                const int dim = warp * 64 + t * 8 + 2 * t4;
                if (t_freq && dim >= HEAD_DIM - 64) {
                    const int pair_i = (dim - (HEAD_DIM - 64)) >> 1;
                    const float c = t_freq[2 * pair_i];
                    const float sn = -t_freq[2 * pair_i + 1];
                    const float re = __fmaf_rn(ya, c, -__fmul_rn(yb, sn));
                    const float im = __fmaf_rn(ya, sn, __fmul_rn(yb, c));
                    __nv_bfloat162 z = __floats2bfloat162_rn(re, im);
                    float2 zf = __bfloat1622float2(z);
                    ya = zf.x; yb = zf.y;
                }
                y[tt][0] = ya; y[tt][1] = yb;
            }
            float amax = 0.f;
#pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
                amax = fmaxf(amax, fmaxf(fabsf(y[tt][0]), fabsf(y[tt][1])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
            const float inv_s = 1.0f / ue8m0_to_float(ue);
            const size_t rh = (size_t)lr * heads + h;
#pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
                const int t = t0 + tt;
                const int dim = warp * 64 + t * 8 + 2 * t4;
                const float q0 = fminf(fmaxf(y[tt][0] * inv_s, -448.f), 448.f);
                const float q1 = fminf(fmaxf(y[tt][1] * inv_s, -448.f), 448.f);
                const uint16_t packed =
                    (uint16_t)(uint8_t)__nv_cvt_float_to_fp8(q0, __NV_SATFINITE, __NV_E4M3) |
                    ((uint16_t)(uint8_t)__nv_cvt_float_to_fp8(q1, __NV_SATFINITE, __NV_E4M3) << 8);
                *reinterpret_cast<uint16_t*>(fp8_v + rh * HEAD_DIM + dim) = packed;
            }
            if (t4 == 0) scale_v[rh * (HEAD_DIM / 32) + (warp * 2 + t0 / 4)] = ue;
        };
        quant_head(headA, false, invA, 0);
        quant_head(headA, false, invA, 4);
        quant_head(headB, true, invB, 0);
        quant_head(headB, true, invB, 4);
    }
}

// ---------------------------------------------------------------------------
// Merge kernel for split-K path (matches baseline merge/merge_fp8 arithmetic).
// ---------------------------------------------------------------------------
template <bool MS, bool FUSE>
__global__ __launch_bounds__(128)
void k_sparse_attn_mma_merge(const float* pm, const float* pl, const float* pacc,
                             const float* sink, BF* out, uint8_t* out_fp8,
                             uint8_t* out_scale, const float* freq, int M, int heads,
                             int start_pos, const DeviceStepState* step, int split,
                             const __grid_constant__ MmaSparseTable mst) {
    const int row_g = blockIdx.x / heads;
    const int head = blockIdx.x - row_g * heads;
    int row = row_g;
    const float *pm_v = pm, *pl_v = pl, *pacc_v = pacc;
    BF* out_v = out;
    uint8_t *fp8_v = out_fp8, *scale_v = out_scale;
    const DeviceStepState* step_v = step;
    int start_pos_v = start_pos;
    if constexpr (MS) {
        if (row_g >= mst.total_rows) return;
        if (mst.row_slot != nullptr) {
            const int grow = row_g;
            const int bank = mst.row_slot[grow];
            row = mst.row_local[grow];
            const int slot_off = grow - row;
            pm_v = mst.pm_base + (size_t)slot_off * heads * split;
            pl_v = mst.pl_base + (size_t)slot_off * heads * split;
            pacc_v = mst.pacc_base + (size_t)slot_off * heads * split * HEAD_DIM;
            out_v = mst.out_base + (size_t)slot_off * heads * HEAD_DIM;
            fp8_v = mst.fp8_base ? mst.fp8_base + (size_t)slot_off * heads * HEAD_DIM : nullptr;
            scale_v = mst.scale_base
                ? mst.scale_base + (size_t)slot_off * (heads * HEAD_DIM / 32) : nullptr;
            step_v = mst.steps + bank;
        } else {
            int sl = 0;
            while (sl + 1 < mst.nslots && row_g >= mst.row_begin[sl + 1]) ++sl;
            row = row_g - mst.row_begin[sl];
            pm_v = mst.pm[sl]; pl_v = mst.pl[sl]; pacc_v = mst.pacc[sl];
            out_v = mst.out_bf16[sl]; fp8_v = mst.fp8[sl]; scale_v = mst.scale[sl];
            step_v = mst.step[sl]; start_pos_v = mst.start_pos[sl];
        }
    } else {
        if (row_g >= M) return;
    }
    const int tid = threadIdx.x;
    const int d0 = tid * 4;
    const size_t base = ((size_t)row * heads + head) * split;
    // Hoist per-(row, head) split metadata into SMEM: eliminates 128B local stack
    // and 127x redundant global loads + expf calls (bit-exact summation order).
    __shared__ float s_ms[16], s_ls[16], s_w[16], s_inv;
    if (tid < split) {
        s_ms[tid] = pm_v[base + tid];
        s_ls[tid] = pl_v[base + tid];
    }
    __syncthreads();
    if (tid == 0) {
        float mmax = -1e30f;
        for (int s = 0; s < split; ++s) mmax = fmaxf(mmax, s_ms[s]);
        const float sk = sink[head];
        mmax = fmaxf(mmax, sk);
        float lsum = expf(sk - mmax);
        for (int s = 0; s < split; ++s) {
            const float w = expf(s_ms[s] - mmax);
            s_w[s] = w;
            lsum += s_ls[s] * w;
        }
        s_inv = 1.f / lsum;
    }
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < split; ++s) {
        const float w = s_w[s];
        const float4 p4 = *reinterpret_cast<const float4*>(pacc_v + (base + s) * HEAD_DIM + d0);
        acc[0] += p4.x * w;
        acc[1] += p4.y * w;
        acc[2] += p4.z * w;
        acc[3] += p4.w * w;
    }
    const float inv = s_inv;
    if constexpr (!FUSE) {
        const size_t rh = (size_t)row * heads + head;
        __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[0] * inv, acc[1] * inv);
        __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[2] * inv, acc[3] * inv);
        *reinterpret_cast<__nv_bfloat162*>(out_v + rh * HEAD_DIM + d0) = v0;
        *reinterpret_cast<__nv_bfloat162*>(out_v + rh * HEAD_DIM + d0 + 2) = v1;
    } else {
        float y[4];
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
            __nv_bfloat162 v = __floats2bfloat162_rn(acc[e] * inv, acc[e + 1] * inv);
            const float2 f = __bfloat1622float2(v);
            y[e] = f.x; y[e + 1] = f.y;
        }
        const long long rh = (long long)row * heads + head;
        const int row_pos = step_v ? step_v->positions[row] : (start_pos_v + row);
        if (freq != nullptr && d0 >= HEAD_DIM - 64) {
            const float* t = freq + (size_t)row_pos * 64;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col_e = d0 + 2 * p;
                const int pair_i = (col_e - (HEAD_DIM - 64)) >> 1;
                const float c = t[2 * pair_i];
                const float sn = -t[2 * pair_i + 1];
                const float ve = y[2 * p], vo = y[2 * p + 1];
                const float rot_e = __fmaf_rn(ve, c, -__fmul_rn(vo, sn));
                const float rot_o = __fmaf_rn(ve, sn, __fmul_rn(vo, c));
                y[2 * p] = __bfloat162float(__float2bfloat16(rot_e));
                y[2 * p + 1] = __bfloat162float(__float2bfloat16(rot_o));
            }
        }
        float amax = fabsf(y[0]);
#pragma unroll
        for (int e = 1; e < 4; ++e) amax = fmaxf(amax, fabsf(y[e]));
#pragma unroll
        for (int o = 1; o <= 4; o <<= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
        const float inv_s = 1.0f / ue8m0_to_float(ue);
        uint32_t packed = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float qv = fminf(fmaxf(y[e] * inv_s, -448.f), 448.f);
            packed |= (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3) << (8 * e);
        }
        *reinterpret_cast<uint32_t*>(fp8_v + rh * HEAD_DIM + d0) = packed;
        if ((tid & 7) == 0) scale_v[rh * (HEAD_DIM / 32) + (tid >> 3)] = ue;
    }
}

template <bool MS, bool FUSE, bool SPLIT_MODE>
static inline cudaError_t launch_mma_kernel(const BF* q, const BF* ring, const BF* cat,
                                            const BF* prov_win_kv, const BF* comp_kv,
                                            const BF* prov_comp_kv, const int32_t* topk,
                                            const float* sink, BF* out, int M, int heads,
                                            int start_pos, int ratio,
                                            const DeviceStepState* step, const float* freq,
                                            uint8_t* out_fp8, uint8_t* out_scale,
                                            float* pm, float* pl, float* pacc,
                                            int split, bool rope, const MmaSparseTable& ms,
                                            cudaStream_t s) {
    if (heads <= 0 || heads > 16) return cudaErrorInvalidValue;
    static const bool trim = [] {
        const char* v = std::getenv("DSV41_W48_SPARSE_EMPTY");
        return v && v[0] == '1' && !v[1];
    }();
    const int rows = MS ? ms.total_rows : M;
    if (rows <= 0) return cudaSuccess;
    const int gy = SPLIT_MODE ? split : 1;
    if constexpr (SPLIT_MODE && FUSE) {
        if (trim) {
            static const cudaError_t attr = cudaFuncSetAttribute(
                k_sparse_attn_mma<MS, FUSE, SPLIT_MODE, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, MMA_SMEM_BYTES);
            if (attr != cudaSuccess) return attr;
            k_sparse_attn_mma<MS, FUSE, SPLIT_MODE, true>
                <<<dim3(rows, gy), 256, MMA_SMEM_BYTES, s>>>(
                    q, ring, cat, prov_win_kv, comp_kv, prov_comp_kv, topk, sink, out,
                    M, heads, start_pos, ratio, step, freq, out_fp8, out_scale,
                    pm, pl, pacc, split, rope, ms);
            return cudaGetLastError();
        }
    }
    static const cudaError_t attr_err = cudaFuncSetAttribute(
        k_sparse_attn_mma<MS, FUSE, SPLIT_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        MMA_SMEM_BYTES);
    if (attr_err != cudaSuccess) return attr_err;
    k_sparse_attn_mma<MS, FUSE, SPLIT_MODE><<<dim3(rows, gy), 256, MMA_SMEM_BYTES, s>>>(
        q, ring, cat, prov_win_kv, comp_kv, prov_comp_kv, topk, sink, out, M, heads,
        start_pos, ratio, step, freq, out_fp8, out_scale, pm, pl, pacc, split, rope, ms);
    return cudaGetLastError();
}

template <bool MS, bool FUSE>
static inline cudaError_t launch_mma_merge_kernel(const float* pm, const float* pl,
                                                  const float* pacc, const float* sink,
                                                  BF* out, uint8_t* out_fp8,
                                                  uint8_t* out_scale, const float* freq,
                                                  int M, int heads, int start_pos,
                                                  const DeviceStepState* step, int split,
                                                  const MmaSparseTable& ms, cudaStream_t s) {
    const int rows = MS ? ms.total_rows : M;
    if (rows <= 0) return cudaSuccess;
    k_sparse_attn_mma_merge<MS, FUSE><<<rows * heads, 128, 0, s>>>(
        pm, pl, pacc, sink, out, out_fp8, out_scale, freq, M, heads, start_pos, step, split, ms);
    return cudaGetLastError();
}

template <bool MS>
static inline cudaError_t launch_mma_internal(const BF* q, const BF* ring, const BF* cat,
                                              const BF* prov_win_kv, const BF* comp_kv,
                                              const BF* prov_comp_kv, const int32_t* topk,
                                              const float* sink, BF* out, int M, int heads,
                                              int start_pos, int ratio,
                                              const DeviceStepState* step, const float* freq,
                                              uint8_t* out_fp8, uint8_t* out_scale,
                                              float* pm, float* pl, float* pacc,
                                              bool fuse_fp8, int split, const MmaSparseTable& ms,
                                              cudaStream_t s) {
    if (split < 1) split = 1;
    if (split > 16) split = 16;
    const bool rope = fuse_fp8 && (freq != nullptr);
    cudaError_t e;
    if (split == 1) {
        if (fuse_fp8)
            e = launch_mma_kernel<MS, true, false>(q, ring, cat, prov_win_kv, comp_kv,
                                                   prov_comp_kv, topk, sink, out, M, heads,
                                                   start_pos, ratio, step, freq, out_fp8,
                                                   out_scale, pm, pl, pacc, 1, rope, ms, s);
        else
            e = launch_mma_kernel<MS, false, false>(q, ring, cat, prov_win_kv, comp_kv,
                                                    prov_comp_kv, topk, sink, out, M, heads,
                                                    start_pos, ratio, step, freq, out_fp8,
                                                    out_scale, pm, pl, pacc, 1, false, ms, s);
        return e;
    }
    if (!MS && (!pm || !pl || !pacc)) return cudaErrorInvalidValue;
    if (fuse_fp8) {
        e = launch_mma_kernel<MS, true, true>(q, ring, cat, prov_win_kv, comp_kv,
                                              prov_comp_kv, topk, sink, out, M, heads,
                                              start_pos, ratio, step, freq, out_fp8,
                                              out_scale, pm, pl, pacc, split, rope, ms, s);
        if (e != cudaSuccess) return e;
        return launch_mma_merge_kernel<MS, true>(pm, pl, pacc, sink, out, out_fp8, out_scale,
                                                 freq, M, heads, start_pos, step, split, ms, s);
    } else {
        e = launch_mma_kernel<MS, false, true>(q, ring, cat, prov_win_kv, comp_kv,
                                               prov_comp_kv, topk, sink, out, M, heads,
                                               start_pos, ratio, step, freq, out_fp8,
                                               out_scale, pm, pl, pacc, split, false, ms, s);
        if (e != cudaSuccess) return e;
        return launch_mma_merge_kernel<MS, false>(pm, pl, pacc, sink, out, out_fp8, out_scale,
                                                  freq, M, heads, start_pos, step, split, ms, s);
    }
}

// Single-slot decode. `split` = 1 uses the direct in-CTA epilogue (no partial
// traffic); split > 1 splits the 10 key chunks across CTAs and merges with
// `pm/pl/pacc` (workspace sized for split splits per (row, head)).
inline cudaError_t launch_sparse_attn_mma_decode(
    const __nv_bfloat16* q, const __nv_bfloat16* ring, const __nv_bfloat16* cat,
    const __nv_bfloat16* prov_win_kv, const __nv_bfloat16* comp_kv,
    const __nv_bfloat16* prov_comp_kv, const int32_t* topk, const float* sink,
    __nv_bfloat16* out, int M, int heads, int start_pos, int ratio,
    const DeviceStepState* step, const float* freq,
    uint8_t* fp8_out, uint8_t* out_scale, bool fuse_fp8,
    float* pm, float* pl, float* pacc, int split, cudaStream_t s) {
    MmaSparseTable ms{};
    return launch_mma_internal<false>(q, ring, cat, prov_win_kv, comp_kv, prov_comp_kv,
                                      topk, sink, out, M, heads, start_pos, ratio, step,
                                      freq, fp8_out, out_scale, pm, pl, pacc, fuse_fp8,
                                      split, ms, s);
}

// Multi-slot batched decode.
inline cudaError_t launch_sparse_attn_mma_decode_ms(const MmaSparseTable& ms, const float* sink,
                                                    int heads, int ratio, const float* freq,
                                                    bool fuse_fp8, int split, cudaStream_t s) {
    return launch_mma_internal<true>(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, sink, nullptr, 0, heads, 0, ratio, nullptr,
                                     freq, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     fuse_fp8, split, ms, s);
}

} // namespace w43sa
} // namespace aldrise_dsv41
