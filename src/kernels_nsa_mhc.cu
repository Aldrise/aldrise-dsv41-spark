#include "dsv41_aldrise.cuh"
#include "mhc_kernels_impl.cuh"
#include "nsa_rope_quant_impl.cuh"
#include <cmath>
#include <cstddef>
#include <algorithm>

namespace aldrise_dsv41 {

struct NsaMhcState::Impl {
    int tp_rank = 0, tp_size = 3, max_seq_len = 0, max_rows = 0;
    float *d_freqs_[2] = {};
    __nv_bfloat16 *d_window_rings_ = nullptr;
    __nv_bfloat16 *d_comp_kv_[4] = {};
    __nv_bfloat16 *d_index_k_[4] = {};
    __nv_bfloat16 *d_prov_comp_kv_[4] = {};
    __nv_bfloat16 *d_prov_index_k_[4] = {};
    float *d_prov_cval_[3] = {}, *d_prov_cgate_[3] = {};
    int32_t *d_commit_rows_ = nullptr;
    float *d_comp_kv_tail_ = nullptr, *d_comp_score_tail_ = nullptr;
    __nv_bfloat16 *d_saved_rings_ = nullptr;
    float *d_saved_kv_tails_ = nullptr, *d_saved_sc_tails_ = nullptr;
    __nv_bfloat16 *d_qkv_a_ = nullptr;
    __nv_bfloat16 *d_qr_ = nullptr, *d_q_ = nullptr, *d_kv_ = nullptr, *d_window_cat_ = nullptr;
    __nv_bfloat16 *d_latent_ = nullptr, *d_ik_ = nullptr, *d_iq_ = nullptr;
    __nv_bfloat16 *d_attn_out_ = nullptr, *d_og_ = nullptr;
    float *d_cval_ = nullptr, *d_cgate_ = nullptr, *d_iw_ = nullptr, *d_scores_ = nullptr;
    float *d_mhc_rms_ = nullptr, *d_mhc_mix_ = nullptr;
    float *d_attn_partial_m_ = nullptr, *d_attn_partial_l_ = nullptr, *d_attn_partial_acc_ = nullptr;
    uint8_t *d_cand_mask_ = nullptr;
    int32_t *d_topk_idxs_ = nullptr;
};

static constexpr int SPLIT_KV = 8;

__global__ void k_fill_f32(float *p, size_t n, float v) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = v;
}
__global__ void k_fill_i32(int32_t *p, size_t n, int32_t v) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = v;
}
__global__ void k_copy_ring(__nv_bfloat16 *dst, const __nv_bfloat16 *src) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < WINDOW_SIZE * HEAD_DIM) dst[i] = src[i];
}
__global__ void k_ring_prepare(__nv_bfloat16 *ring, __nv_bfloat16 *cat, const __nv_bfloat16 *kv,
                               __nv_bfloat16 *saved, int M, int start_pos, const DeviceStepState *step, int layer_id) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * HEAD_DIM) return;
    int r = idx / HEAD_DIM, d = idx - r * HEAD_DIM;
    int sp = step ? step->start_pos : start_pos;
    int slot = (sp + r) & (WINDOW_SIZE - 1);
    cat[(WINDOW_SIZE + r) * HEAD_DIM + d] = kv[idx];
    if (step && layer_id < NUM_LAYERS)
        saved[((size_t)layer_id * MAX_VERIFY_ROWS + r) * HEAD_DIM + d] = ring[slot * HEAD_DIM + d];
    if (r >= M - WINDOW_SIZE)
        ring[slot * HEAD_DIM + d] = kv[idx];
}
__global__ void k_group_positions(int32_t *pos_out, int M, int ratio, int start_pos, const DeviceStepState *step) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    int pos = step ? step->positions[r] : (start_pos + r);
    pos_out[r] = ratio == 1 ? pos : (pos / ratio) * ratio;
}
__global__ void k_pool_comp_tree(const float * __restrict__ cval, const float * __restrict__ cgate,
                                 __nv_bfloat16 * __restrict__ latent,
                                 const float * __restrict__ kv_tail, const float * __restrict__ sc_tail,
                                 float * __restrict__ prov_cval, float * __restrict__ prov_cgate,
                                 int M, int ratio, int bank, const DeviceStepState * __restrict__ step) {
    int r = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= M || d >= HEAD_DIM) return;
    if (ratio == 2) {
        const int b = bank < 3 ? bank : 0;
        const float *kt = kv_tail + (size_t)b * 2 * HEAD_DIM;
        const float *st = sc_tail + (size_t)b * 2 * HEAD_DIM;
        const float v = cval[(size_t)r * HEAD_DIM + d];
        const float g = cgate ? cgate[(size_t)r * HEAD_DIM + d] : 0.f;
        if (prov_cval)  prov_cval[(size_t)r * HEAD_DIM + d] = v;
        if (prov_cgate) prov_cgate[(size_t)r * HEAD_DIM + d] = g;
        const int pos = step->positions[r];
        if ((pos & 1) == 0) {
            latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16(0.f);
        } else {
            const int p = step->parent[r];
            const float v0 = (p >= 0) ? cval[(size_t)p * HEAD_DIM + d] : kt[d];
            const float s0 = (p >= 0) ? (cgate ? cgate[(size_t)p * HEAD_DIM + d] : 0.f) : st[d];
            const float v1 = v, s1 = g;
            float mx = fmaxf(s0, s1);
            float w0 = s0 <= -1e29f ? 0.f : expf(s0 - mx);
            float w1 = s1 <= -1e29f ? 0.f : expf(s1 - mx);
            float den = w0 + w1;
            if (den <= 0.f) { w0 = 1.f; w1 = 0.f; den = 1.f; }
            latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16((w0 * v0 + w1 * v1) / den);
        }
    } else {
        latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16(cval[(size_t)r * HEAD_DIM + d]);
    }
}
__global__ void k_pool_comp_prefill_rows(const float * __restrict__ cval,
                                         const float * __restrict__ cgate,
                                         __nv_bfloat16 * __restrict__ latent,
                                         const float * __restrict__ kv_tail,
                                         const float * __restrict__ sc_tail,
                                         int start_pos, int M, int ratio, int bank) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= M || d >= HEAD_DIM) return;
    if (ratio == 2) {
        const int pos = start_pos + r;
        if ((pos & 1) == 0) {
            latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16(0.f);
        } else {
            const int b = bank < 3 ? bank : 0;
            const float v0 = (r > 0) ? cval[(size_t)(r - 1) * HEAD_DIM + d]
                                     : kv_tail[(size_t)b * 2 * HEAD_DIM + d];
            const float s0 = (r > 0) ? (cgate ? cgate[(size_t)(r - 1) * HEAD_DIM + d] : 0.f)
                                     : sc_tail[(size_t)b * 2 * HEAD_DIM + d];
            const float v1 = cval[(size_t)r * HEAD_DIM + d];
            const float s1 = cgate ? cgate[(size_t)r * HEAD_DIM + d] : 0.f;
            const float mx = fmaxf(s0, s1);
            float w0 = s0 <= -1e29f ? 0.f : expf(s0 - mx);
            float w1 = s1 <= -1e29f ? 0.f : expf(s1 - mx);
            float den = w0 + w1;
            if (den <= 0.f) { w0 = 1.f; w1 = 0.f; den = 1.f; }
            latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16((w0 * v0 + w1 * v1) / den);
        }
    } else {
        latent[(size_t)r * HEAD_DIM + d] = __float2bfloat16(cval[(size_t)r * HEAD_DIM + d]);
    }
}

__global__ void k_pool_comp_update_tail(const float * __restrict__ cval,
                                        const float * __restrict__ cgate,
                                        float * __restrict__ kv_tail,
                                        float * __restrict__ sc_tail,
                                        int start_pos, int M, int bank) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HEAD_DIM || M <= 0 || bank >= 3) return;
    float *kt = kv_tail + (size_t)bank * 2 * HEAD_DIM;
    float *st = sc_tail + (size_t)bank * 2 * HEAD_DIM;
    const int last_pos = start_pos + M - 1;
    if ((last_pos & 1) == 0) {
        kt[d] = cval[(size_t)(M - 1) * HEAD_DIM + d];
        st[d] = cgate ? cgate[(size_t)(M - 1) * HEAD_DIM + d] : 0.f;
        if (M >= 2) {
            kt[HEAD_DIM + d] = 0.f;
            st[HEAD_DIM + d] = -1e30f;
        }
    } else {
        kt[d] = 0.f;
        kt[HEAD_DIM + d] = 0.f;
        st[d] = -1e30f;
        st[HEAD_DIM + d] = -1e30f;
    }
}
__global__ void k_store_comp(const __nv_bfloat16 *src, __nv_bfloat16 *dst, int M, int ratio, int dim,
                             int start_pos, const DeviceStepState *step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * dim) return;
    int r = idx / dim, d = idx - r * dim;
    int sp = step ? step->start_pos : start_pos;
    int pos = sp + r;
    if (ratio != 1 && ((pos + 1) % ratio) != 0) return;
    int g = ratio == 1 ? pos : pos / ratio;
    dst[(size_t)g * dim + d] = src[idx];
}
__device__ __forceinline__ uint32_t f2ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
template <class GetKey>
__device__ uint32_t radix_topk_thr(int n, int k, int tid, int nth, GetKey get, int *sh) {
    // 4 warp-private 256-bin histograms (`sh` must hold `4 * 256` ints when `nth == 128`),
    // using warp-level `__match_any_sync` aggregation (zero atomic contention!) + warp-0 parallel prefix scan.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int *wh = sh + warp * 256;
    uint32_t prefix = 0u, mask = 0u;
    int need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 4 * 256; i += nth) sh[i] = 0;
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
                if (lane == (__ffs(peers) - 1)) {
                    wh[b] += __popc(peers);
                }
            }
        }
        __syncthreads();
        for (int b = tid; b < 256; b += nth) {
            sh[b] = sh[b] + sh[256 + b] + sh[512 + b] + sh[768 + b];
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
struct ScoreKey {
    const float *sc; const uint8_t *cm; bool use_mask;
    __device__ uint32_t operator()(int g) const {
        if (use_mask && !cm[g]) return 0u;
        return f2ord(sc[g]);
    }
};
struct BlockKey {
    const float *sc; int vis, nb;
    __device__ uint32_t operator()(int b) const {
        if (b == nb - 1) return 0xffffffffu;
        float mx = -3.402823466e+38f;
        int e = min(vis, (b + 1) * CANDIDATE_BLOCK_SIZE);
        for (int g = b * CANDIDATE_BLOCK_SIZE; g < e; ++g) mx = fmaxf(mx, sc[g]);
        return f2ord(mx);
    }
};
__global__ void k_index_scores(const __nv_bfloat16 *iq, const float *iw, const __nv_bfloat16 *index_k,
                               const __nv_bfloat16 *prov_index_k,
                               float *scores, int tile_rows, int r0, int max_seq, int start_pos,
                               int ratio, const DeviceStepState *step) {
    int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    int r = r0 + lr;
    int sp = step ? step->start_pos : start_pos;
    int pos = step ? step->positions[r] : start_pos + r;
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
        uint32_t amask = step->anc_mask[r];
        int M_step = step->rows;
        if (tid < M_step && ((amask >> tid) & 1u)) {
            int pc = step->positions[tid];
            if (ratio == 1 || (pc & 1) == 1) {
                int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = tid;
            }
        }
    }
    __syncthreads();

    for (int g = (int)blockIdx.y * 4 + warp; g < vis; g += (int)gridDim.y * 4) {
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
        #pragma unroll 4
        for (int h = 0; h < INDEX_HEADS; ++h) {
            float dot = s_iq[h][lane + 0]  * kf0 +
                        s_iq[h][lane + 32] * kf1 +
                        s_iq[h][lane + 64] * kf2 +
                        s_iq[h][lane + 96] * kf3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (lane == 0) score += s_iw[h] * fmaxf(dot, 0.f);
        }
        if (lane == 0) scores[(size_t)lr * max_seq + g] = score;
    }
}

// Fast 4-query-row batched BF16 Tensor-Core MMA prefill indexer scorer:
// 2 warps per query row (qhalf=0: heads 0..15, qhalf=1: heads 16..31) hold iq[16, 128] permanently in registers,
// while all 256 threads cooperatively stream shared [32, 128] index_k tiles (9.2 KB smem -> 4x fewer index_k reads, 3-4 CTAs/SM!).
__global__ __launch_bounds__(256)
void k_index_scores_tc4_prefill(const __nv_bfloat16 * __restrict__ iq,
                                const float * __restrict__ iw,
                                const __nv_bfloat16 * __restrict__ index_k,
                                float * __restrict__ scores,
                                int tile_rows, int r0, int max_seq,
                                int start_pos, int ratio) {
    const int lr0 = blockIdx.x * 4;
    if (lr0 >= tile_rows) return;
    const int lr_last = (lr0 + 3 < tile_rows) ? (lr0 + 3) : (tile_rows - 1);
    int max_vis = ((start_pos + r0 + lr_last) + 1) / ratio;
    if (max_vis > max_seq) max_vis = max_seq;
    if (max_vis <= INDEX_TOPK || (int)blockIdx.y * 32 >= max_vis) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int qm    = warp >> 1;  // 0..3 (which of the 4 query rows in this CTA)
    const int qhalf = warp & 1;   // 0: heads 0..15, 1: heads 16..31
    const int group = lane >> 2;  // 0..7
    const int t4    = lane & 3;   // 0..3

    const int lr = lr0 + qm;
    const bool row_valid = (lr < tile_rows);
    const int r = r0 + lr;
    int my_vis = row_valid ? (((start_pos + r) + 1) / ratio) : 0;
    if (my_vis > max_seq) my_vis = max_seq;
    const bool row_active = row_valid && (my_vis > INDEX_TOPK);

    uint32_t a_reg[8][4];
    float w0 = 0.f, w1 = 0.f;
    const int h0 = qhalf * 16 + group;
    const int h1 = h0 + 8;
    if (row_active) {
        const __nv_bfloat16 *iq_r = iq + (size_t)r * INDEX_HEADS * INDEX_HEAD_DIM;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int koff = ki * 16 + t4 * 2;
            a_reg[ki][0] = __ldg(reinterpret_cast<const uint32_t *>(iq_r + h0 * INDEX_HEAD_DIM + koff));
            a_reg[ki][1] = __ldg(reinterpret_cast<const uint32_t *>(iq_r + h1 * INDEX_HEAD_DIM + koff));
            a_reg[ki][2] = __ldg(reinterpret_cast<const uint32_t *>(iq_r + h0 * INDEX_HEAD_DIM + koff + 8));
            a_reg[ki][3] = __ldg(reinterpret_cast<const uint32_t *>(iq_r + h1 * INDEX_HEAD_DIM + koff + 8));
        }
        w0 = iw[(size_t)r * INDEX_HEADS + h0];
        w1 = iw[(size_t)r * INDEX_HEADS + h1];
    }

    constexpr int S_STRIDE = 136; // 128 + 8 pad avoids shared bank conflicts
    __shared__ __align__(16) __nv_bfloat16 s_ik[32 * S_STRIDE];
    __shared__ float s_partial[4][32];

    const int step_g = (int)gridDim.y * 32;
    for (int g0 = (int)blockIdx.y * 32; g0 < max_vis; g0 += step_g) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u * 256 + tid; // 0..511
            const int gr  = idx >> 4;      // 0..31
            const int c   = idx & 15;      // 0..15
            const uint4 v = (g0 + gr < max_vis)
                ? __ldg(reinterpret_cast<const uint4 *>(index_k + (size_t)(g0 + gr) * INDEX_HEAD_DIM + c * 8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(s_ik + gr * S_STRIDE + c * 8) = v;
        }
        __syncthreads();

        float sc0[4], sc1[4];
        if (row_active && g0 < my_vis) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                const int kb_row = nt * 8 + group;
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int koff = ki * 16 + t4 * 2;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_ik + kb_row * S_STRIDE + koff);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_ik + kb_row * S_STRIDE + koff + 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a_reg[ki][0]), "r"(a_reg[ki][1]), "r"(a_reg[ki][2]), "r"(a_reg[ki][3]),
                          "r"(b0), "r"(b1));
#endif
                }
                float c0 = w0 * fmaxf(d0, 0.f) + w1 * fmaxf(d2, 0.f);
                float c1 = w0 * fmaxf(d1, 0.f) + w1 * fmaxf(d3, 0.f);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    c0 += __shfl_xor_sync(0xffffffffu, c0, off);
                    c1 += __shfl_xor_sync(0xffffffffu, c1, off);
                }
                sc0[nt] = c0;
                sc1[nt] = c1;
                if (qhalf == 1 && group == 0) {
                    s_partial[qm][nt * 8 + t4 * 2]     = c0;
                    s_partial[qm][nt * 8 + t4 * 2 + 1] = c1;
                }
            }
        }
        __syncthreads();

        if (qhalf == 0 && row_active && g0 < my_vis && group == 0) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c = nt * 8 + t4 * 2;
                if (g0 + c < my_vis)
                    scores[(size_t)lr * max_seq + g0 + c] = sc0[nt] + s_partial[qm][c];
                if (g0 + c + 1 < my_vis)
                    scores[(size_t)lr * max_seq + g0 + c + 1] = sc1[nt] + s_partial[qm][c + 1];
            }
        }
        __syncthreads();
    }
}
__global__ void k_candidate_mask(const float *scores, uint8_t *cmask, int tile_rows, int r0, int max_seq,
                                 int start_pos, int ratio, const DeviceStepState *step) {
    int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    int r = r0 + lr;
    int pos = step ? step->positions[r] : start_pos + r;
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    if (vis <= 0 || nb <= CANDIDATE_TOPK_BLOCKS) return;
    const float *sc = scores + (size_t)lr * max_seq;
    uint8_t *cm = cmask + (size_t)r * max_seq;
    int tid = threadIdx.x;
    __shared__ int sh[4 * 256];
    BlockKey bk{sc, vis, nb};
    uint32_t thr = radix_topk_thr(nb, CANDIDATE_TOPK_BLOCKS, tid, blockDim.x, bk, sh);
    __shared__ int cnt;
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int b = tid; b < nb; b += blockDim.x) if (bk(b) > thr) atomicAdd(&cnt, 1);
    __syncthreads();
    int ng = cnt;
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int b = tid; b < nb; b += blockDim.x) {
        uint32_t key = bk(b);
        bool sel = key > thr;
        if (key == thr) { int slot = atomicAdd(&cnt, 1); sel = (ng + slot < CANDIDATE_TOPK_BLOCKS); }
        int g0 = b * CANDIDATE_BLOCK_SIZE, ge = min(vis, g0 + CANDIDATE_BLOCK_SIZE);
        for (int g = g0; g < ge; ++g) cm[g] = sel ? 1 : 0;
    }
}
__global__ void k_topk_row(const float *scores, const uint8_t *cmask, int32_t *topk,
                           int tile_rows, int r0, int max_seq, int start_pos, int ratio,
                           const DeviceStepState *step, int use_mask) {
    int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    int tid = threadIdx.x;
    int r = r0 + lr;
    int pos = step ? step->positions[r] : start_pos + r;
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t *out = topk + (size_t)r * INDEX_TOPK;
    if (vis <= INDEX_TOPK) {
        for (int i = tid; i < INDEX_TOPK; i += blockDim.x) {
            out[i] = (i < vis) ? i : -1;
        }
        return;
    }
    const bool eff_mask = (use_mask != 0) && (vis > CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE);
    const float *sc = scores + (size_t)lr * max_seq;
    const uint8_t *cm = cmask + (size_t)r * max_seq;
    __shared__ int hist[4 * 256];
    ScoreKey key{sc, cm, eff_mask};
    if (tid == 0) hist[255] = 0;
    __syncthreads();
    int local = 0;
    for (int g = tid; g < vis; g += blockDim.x) if (key(g) != 0u) ++local;
    if (local) atomicAdd(&hist[255], local);
    __syncthreads();
    int valid = hist[255];
    int k = valid < INDEX_TOPK ? valid : INDEX_TOPK;
    if (k <= 0) {
        for (int i = tid; i < INDEX_TOPK; i += blockDim.x) out[i] = -1;
        return;
    }
    uint32_t thr = radix_topk_thr(vis, k, tid, blockDim.x, key, hist);
    __shared__ int cnt;
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int g = tid; g < vis; g += blockDim.x) {
        if (key(g) > thr) { int p = atomicAdd(&cnt, 1); if (p < INDEX_TOPK) out[p] = g; }
    }
    __syncthreads();
    for (int g = tid; g < vis; g += blockDim.x) {
        if (key(g) == thr) { int p = atomicAdd(&cnt, 1); if (p < INDEX_TOPK) out[p] = g; }
    }
    __syncthreads();
    int filled = cnt < INDEX_TOPK ? cnt : INDEX_TOPK;
    for (int i = filled + tid; i < INDEX_TOPK; i += blockDim.x) out[i] = -1;
}
__device__ __forceinline__ float block_sum128(float v, float *sm) {
    int tid = threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sm[tid] += sm[tid + off];
        __syncthreads();
    }
    float r = sm[0];
    __syncthreads();
    return r;
}
__device__ __forceinline__ void attn_accum(const __nv_bfloat16 *k, const float *q, float scale,
                                           float &m, float &l, float acc[4], float *sm) {
    int tid = threadIdx.x;
    float p = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) p += q[j] * __bfloat162float(k[tid * 4 + j]);
    float s = block_sum128(p, sm) * scale;
    if (s > m) {
        float a = expf(m - s);
        l = l * a + 1.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[j] *= a; acc[j] += __bfloat162float(k[tid * 4 + j]); }
        m = s;
    } else {
        float b = expf(s - m);
        l += b;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] += b * __bfloat162float(k[tid * 4 + j]);
    }
}
__device__ __forceinline__ int kv_swizzle(int d) {
    return d ^ ((d >> 5) & 15);
}
__global__ void k_sparse_attn(const __nv_bfloat16 *q, const __nv_bfloat16 *ring, const __nv_bfloat16 *cat,
                              const __nv_bfloat16 *prov_win_kv,
                              const __nv_bfloat16 *comp_kv, const __nv_bfloat16 *prov_comp_kv,
                              const int32_t *topk, const float *sink,
                              __nv_bfloat16 *out, int M, int heads, int start_pos, int ratio,
                              const DeviceStepState *step) {
    constexpr int TILE_KV = 8;
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = blockIdx.y * 8 + warp;
    const bool active = head < heads;
    const int use_comp = (ratio > 0) ? 1 : 0;

    __shared__ float s_kv[TILE_KV][HEAD_DIM];
    __shared__ const __nv_bfloat16 *s_ptrs[TILE_KV];
    __shared__ int s_cnt;
    __shared__ int s_g2row[MAX_VERIFY_ROWS];

    const int sp = step ? step->start_pos : start_pos;
    const int pos = step ? step->positions[row] : start_pos + row;
    const uint32_t amask = step ? step->anc_mask[row] : 0xffffffffu;
    const int committed_g = (step && ratio > 0) ? (sp / ratio) : 0x7fffffff;
    const float scale = rsqrtf(512.0f);
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;

    if (step && use_comp) {
        if (tid < MAX_VERIFY_ROWS) s_g2row[tid] = -1;
        __syncthreads();
        if (tid < MAX_VERIFY_ROWS && tid < M && ((amask >> tid) & 1u)) {
            int pc = step->positions[tid];
            if (ratio == 1 || (pc & 1) == 1) {
                int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = tid;
            }
        }
        __syncthreads();
    }

    float qv[16], acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { qv[j] = 0.f; acc[j] = 0.f; }
    if (active) {
        const __nv_bfloat16 *qptr = q + ((size_t)row * heads + head) * HEAD_DIM + lane * 16;
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162 *>(qptr + j);
            float2 f = __bfloat1622float2(b);
            qv[j] = f.x; qv[j + 1] = f.y;
        }
    }
    float m = -1e30f, l = 0.f;

    int cur_p = lo;
    int cur_prov = 0;
    int tki = 0;
    bool comp_done = !use_comp;
    const int32_t *tk = use_comp ? topk + (size_t)row * INDEX_TOPK : nullptr;
    const int comm_end = step ? sp : (pos + 1);

    for (;;) {
        if (tid == 0) {
            int n = 0;
            while (n < TILE_KV && cur_p < comm_end) {
                int p = cur_p++;
                const __nv_bfloat16 *kp = nullptr;
                if (step) {
                    kp = ring + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM;
                } else if (p < sp) {
                    kp = cat + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM;
                } else {
                    kp = cat + (size_t)(WINDOW_SIZE + (p - sp)) * HEAD_DIM;
                }
                s_ptrs[n++] = kp;
            }
            if (step) {
                while (n < TILE_KV && cur_prov < M) {
                    int c = cur_prov++;
                    if (!((amask >> c) & 1u)) continue;
                    int pc = step->positions[c];
                    if (pc < lo || pc > pos) continue;
                    s_ptrs[n++] = prov_win_kv + (size_t)c * HEAD_DIM;
                }
            }
            while (!comp_done && n < TILE_KV) {
                if (tki >= INDEX_TOPK) { comp_done = true; break; }
                int g = tk[tki++];
                if (g < 0) { comp_done = true; break; }
                if (!step || g < committed_g) {
                    s_ptrs[n++] = comp_kv + (size_t)g * HEAD_DIM;
                } else {
                    int dg = g - committed_g;
                    int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
                    if (prow >= 0 && prov_comp_kv) s_ptrs[n++] = prov_comp_kv + (size_t)prow * HEAD_DIM;
                }
            }
            s_cnt = n;
        }
        __syncthreads();
        const int n = s_cnt;
        if (n == 0) break;

        const int nwords = n * (HEAD_DIM / 2);
        for (int w = tid; w < nwords; w += blockDim.x) {
            int t = w >> 8;
            int c = w & 255;
            __nv_bfloat162 b = reinterpret_cast<const __nv_bfloat162 *>(s_ptrs[t])[c];
            float2 f = __bfloat1622float2(b);
            int d0 = c * 2;
            s_kv[t][kv_swizzle(d0)] = f.x;
            s_kv[t][kv_swizzle(d0 + 1)] = f.y;
        }
        __syncthreads();

        if (active) {
            const int base = lane * 16;
            const int sw = (lane >> 1) & 15;
            for (int t = 0; t < n; ++t) {
                float p[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int jj = g * 4 + j;
                        p[g] += qv[jj] * s_kv[t][base + (jj ^ sw)];
                    }
                }
                #pragma unroll
                for (int b = 4; b >= 0; --b) {
                    int off = 1 << b;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        float other = __shfl_xor_sync(0xffffffffu, p[g], off);
                        if ((lane & off) == 0) p[g] += other;
                    }
                }
                p[0] += p[2];
                p[1] += p[3];
                p[0] += p[1];
                float s = __shfl_sync(0xffffffffu, p[0], 0) * scale;
                if (s > m) {
                    float a = expf(m - s);
                    l = l * a + 1.f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        acc[j] = acc[j] * a + s_kv[t][base + (j ^ sw)];
                    m = s;
                } else {
                    float b = expf(s - m);
                    l += b;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        acc[j] += b * s_kv[t][base + (j ^ sw)];
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;
    l += expf(sink[head] - m);
    __nv_bfloat16 *optr = out + ((size_t)row * heads + head) * HEAD_DIM + lane * 16;
    float inv = 1.f / l;
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[j] * inv, acc[j + 1] * inv);
        *reinterpret_cast<__nv_bfloat162 *>(optr + j) = v;
    }
}

// Fast BF16 Tensor-Core MMA Prefill Sparse Attention (1 CTA per query row across all <=24 local heads!):
// Computes BOTH S[32, 16] = Q[32, 512] @ K[16, 512]^T AND Acc[32, 512] += P_bf16[32, 16] @ K[16, 512]
// on GB10 Tensor Cores via mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32!
__global__ __launch_bounds__(256, 2)
void k_sparse_attn_tc_prefill(const __nv_bfloat16 * __restrict__ q,
                              const __nv_bfloat16 * __restrict__ cat,
                              const __nv_bfloat16 * __restrict__ comp_kv,
                              const int32_t * __restrict__ topk,
                              const float * __restrict__ sink,
                              __nv_bfloat16 * __restrict__ out,
                              int M, int heads, int start_pos, int use_comp) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int group = lane >> 2; // 0..7
    const int t4 = lane & 3;     // 0..3

    constexpr int TILE_KV = 16;
    constexpr int K_STRIDE = 520; // 512 + 8 pad
    __shared__ __align__(16) __nv_bfloat16 s_kv[TILE_KV * K_STRIDE];
    __shared__ const __nv_bfloat16 *s_ptrs[TILE_KV];
    __shared__ int s_cnt;
    __shared__ float s_part_scores[24][8][17]; // padded inner dim 17 -> zero bank conflicts!
    __shared__ __align__(16) __nv_bfloat16 s_q1[8 * K_STRIDE]; // heads 16..23 in smem (-8 regs -> STACK:0 at 2 CTAs/SM!)
    __shared__ __align__(16) __nv_bfloat16 s_p[24 * 16];
    __shared__ float s_m[24];
    __shared__ float s_l[24];
    __shared__ float s_alpha[24];

    const int pos = start_pos + row;
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;
    const int win_cnt = pos - lo + 1;
    const int max_keys = win_cnt + (use_comp ? INDEX_TOPK : 0);
    const float scale = rsqrtf(512.0f);

    if (tid < 24) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.f;
        s_alpha[tid] = 1.f;
    }

    // Load heads 16..23 into s_q1[8, 520] (8 * 64 = 512 uint4 = 2 uint4/thread)
    if (heads > 16) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u * 256 + tid;
            const int h_loc = idx >> 6; // 0..7
            const int c = idx & 63;
            const int gh = 16 + h_loc;
            const uint4 v = (gh < heads)
                ? __ldg(reinterpret_cast<const uint4 *>(q + ((size_t)row * heads + gh) * HEAD_DIM + c * 8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(s_q1 + h_loc * K_STRIDE + c * 8) = v;
        }
    }

    // Each warp w (0..7) permanently holds its 64-dim slice [w*64 .. w*64+63] of Q[0..15, 512] in 16 registers!
    const int d_base = warp * 64;
    uint32_t q0_reg[4][4]; // heads 0..15 (16 regs)
    {
        const int h0 = group;
        const int h1 = group + 8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int koff = d_base + ks * 16 + t4 * 2;
            q0_reg[ks][0] = (h0 < heads) ? __ldg(reinterpret_cast<const uint32_t *>(q + ((size_t)row * heads + h0) * HEAD_DIM + koff)) : 0u;
            q0_reg[ks][1] = (h1 < heads) ? __ldg(reinterpret_cast<const uint32_t *>(q + ((size_t)row * heads + h1) * HEAD_DIM + koff)) : 0u;
            q0_reg[ks][2] = (h0 < heads) ? __ldg(reinterpret_cast<const uint32_t *>(q + ((size_t)row * heads + h0) * HEAD_DIM + koff + 8)) : 0u;
            q0_reg[ks][3] = (h1 < heads) ? __ldg(reinterpret_cast<const uint32_t *>(q + ((size_t)row * heads + h1) * HEAD_DIM + koff + 8)) : 0u;
        }
    }

    float acc0[8][4]; // heads 0..15  (32 regs)
    float acc1[8][2]; // heads 16..23 (16 regs)
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc0[nt][0] = 0.f; acc0[nt][1] = 0.f; acc0[nt][2] = 0.f; acc0[nt][3] = 0.f;
        acc1[nt][0] = 0.f; acc1[nt][1] = 0.f;
    }

    const int32_t *tk = use_comp ? topk + (size_t)row * INDEX_TOPK : nullptr;
    __syncthreads();

    for (int k0 = 0; k0 < max_keys; k0 += TILE_KV) {
        // 0. Parallel 16-lane coalesced pointer resolution (replaces serial tid==0 DRAM pointer chase!)
        if (tid < TILE_KV) {
            const int ki = k0 + tid;
            const __nv_bfloat16 *kp = nullptr;
            if (ki < win_cnt) {
                const int p = lo + ki;
                kp = (p < start_pos)
                    ? (cat + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM)
                    : (cat + (size_t)(WINDOW_SIZE + (p - start_pos)) * HEAD_DIM);
            } else if (use_comp) {
                const int ti = ki - win_cnt;
                if (ti < INDEX_TOPK) {
                    const int g = __ldg(&tk[ti]);
                    if (g >= 0) kp = comp_kv + (size_t)g * HEAD_DIM;
                }
            }
            s_ptrs[tid] = kp;
            const uint32_t valid_m = __ballot_sync(0x0000ffffu, kp != nullptr);
            if (tid == 0) s_cnt = __popc(valid_m);
        }
        __syncthreads();
        const int n = s_cnt;
        if (n == 0) break;

        // 1. Unrolled 4x-MLP BF16 load into s_kv[16, 520] (zeroes t >= n so MMA loops are branchless!)
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = u * 4 + (tid >> 6);
            const int c = tid & 63;
            const uint4 v = (t < n)
                ? __ldg(reinterpret_cast<const uint4 *>(s_ptrs[t] + c * 8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(s_kv + t * K_STRIDE + c * 8) = v;
        }
        __syncthreads();

        // 2. Score GEMM: warp w computes partial dot over dims [w*64 .. w*64+63] for <=24 heads x 16 KV tokens
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kv_row = nt * 8 + group;
            const int col0 = nt * 8 + t4 * 2;
            {
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int koff = d_base + ks * 16 + t4 * 2;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_kv + kv_row * K_STRIDE + koff);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_kv + kv_row * K_STRIDE + koff + 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                        : "r"(q0_reg[ks][0]), "r"(q0_reg[ks][1]),
                          "r"(q0_reg[ks][2]), "r"(q0_reg[ks][3]),
                          "r"(b0), "r"(b1));
#endif
                }
                const int h0 = group;
                const int h1 = group + 8;
                if (h0 < heads) {
                    s_part_scores[h0][warp][col0]     = s0;
                    s_part_scores[h0][warp][col0 + 1] = s1;
                }
                if (h1 < heads) {
                    s_part_scores[h1][warp][col0]     = s2;
                    s_part_scores[h1][warp][col0 + 1] = s3;
                }
            }
            if (heads > 16) {
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int koff = d_base + ks * 16 + t4 * 2;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t *>(s_q1 + group * K_STRIDE + koff);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t *>(s_q1 + group * K_STRIDE + koff + 8);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_kv + kv_row * K_STRIDE + koff);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_kv + kv_row * K_STRIDE + koff + 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                        : "r"(a0), "r"(0u),
                          "r"(a2), "r"(0u),
                          "r"(b0), "r"(b1));
#endif
                }
                const int h2 = 16 + group;
                if (h2 < heads) {
                    s_part_scores[h2][warp][col0]     = s0;
                    s_part_scores[h2][warp][col0 + 1] = s1;
                }
            }
        }
        __syncthreads();

        // 3. Parallel 256-thread (16 half-warps) bank-conflict-free online softmax (0 array regs, 2 expf/thread!)
        {
            const int hw_id = warp * 2 + (lane >> 4); // 0..15
            const int t = lane & 15;                  // 0..15
            const int passes = (heads > 16) ? 2 : 1;
            for (int pass = 0; pass < passes; ++pass) {
                const int h = pass * 16 + hw_id;
                float v = -1e30f;
                float m_old = -1e30f;
                if (h < heads) {
                    m_old = s_m[h];
                    if (t < n) {
                        v = (s_part_scores[h][0][t] + s_part_scores[h][1][t] +
                             s_part_scores[h][2][t] + s_part_scores[h][3][t] +
                             s_part_scores[h][4][t] + s_part_scores[h][5][t] +
                             s_part_scores[h][6][t] + s_part_scores[h][7][t]) * scale;
                    }
                }
                float vmax = v;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
                }
                const float m_new = fmaxf(m_old, vmax);
                const float p_val = (h < heads && t < n) ? expf(v - m_new) : 0.f;
                const __nv_bfloat16 pb = __float2bfloat16_rn(p_val);
                if (h < 24) s_p[h * 16 + t] = pb;
                float p_sum = __bfloat162float(pb);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    p_sum += __shfl_xor_sync(0xffffffffu, p_sum, off);
                }
                if (h < heads && t == 0) {
                    const float alpha = expf(m_old - m_new);
                    s_m[h] = m_new;
                    s_l[h] = s_l[h] * alpha + p_sum;
                    s_alpha[h] = alpha;
                }
            }
        }
        __syncthreads();

        // 4. Value GEMM: Acc[<=24, w*64..w*64+63] = alpha * Acc + s_p @ s_kv
        uint32_t p0_0, p0_1, p0_2, p0_3;
        uint32_t p1_0 = 0u, p1_1 = 0u;
        {
            const int h0 = group;
            const int h1 = group + 8;
            const int koff = t4 * 2;
            p0_0 = (h0 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h0 * 16 + koff) : 0u;
            p0_1 = (h1 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h1 * 16 + koff) : 0u;
            p0_2 = (h0 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h0 * 16 + koff + 8) : 0u;
            p0_3 = (h1 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h1 * 16 + koff + 8) : 0u;
            const float al0 = (h0 < heads) ? s_alpha[h0] : 1.f;
            const float al1 = (h1 < heads) ? s_alpha[h1] : 1.f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc0[nt][0] *= al0;
                acc0[nt][1] *= al0;
                acc0[nt][2] *= al1;
                acc0[nt][3] *= al1;
            }
            if (heads > 16) {
                const int h2 = 16 + group;
                p1_0 = (h2 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h2 * 16 + koff) : 0u;
                p1_1 = (h2 < heads) ? *reinterpret_cast<const uint32_t *>(s_p + h2 * 16 + koff + 8) : 0u;
                const float al2 = (h2 < heads) ? s_alpha[h2] : 1.f;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    acc1[nt][0] *= al2;
                    acc1[nt][1] *= al2;
                }
            }
        }
        const uint16_t *s_kv_u16 = reinterpret_cast<const uint16_t *>(s_kv);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt == 4) asm volatile("" ::: "memory");
            const int col = d_base + nt * 8 + group;
            const int t0 = t4 * 2;
            const uint16_t k0v = s_kv_u16[(t0 + 0) * K_STRIDE + col];
            const uint16_t k1v = s_kv_u16[(t0 + 1) * K_STRIDE + col];
            const uint16_t k2v = s_kv_u16[(t0 + 8) * K_STRIDE + col];
            const uint16_t k3v = s_kv_u16[(t0 + 9) * K_STRIDE + col];
            const uint32_t b0 = uint32_t(k0v) | (uint32_t(k1v) << 16);
            const uint32_t b1 = uint32_t(k2v) | (uint32_t(k3v) << 16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc0[nt][0]), "+f"(acc0[nt][1]),
                  "+f"(acc0[nt][2]), "+f"(acc0[nt][3])
                : "r"(p0_0), "r"(p0_1),
                  "r"(p0_2), "r"(p0_3),
                  "r"(b0), "r"(b1));
#endif
            if (heads > 16) {
                float d2 = 0.f, d3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc1[nt][0]), "+f"(acc1[nt][1]),
                      "+f"(d2), "+f"(d3)
                    : "r"(p1_0), "r"(0u),
                      "r"(p1_1), "r"(0u),
                      "r"(b0), "r"(b1));
#endif
            }
        }
        __syncthreads();
    }

    // 5. Add attention sink & write normalized BF16 output [heads, 512]
    if (tid < heads) {
        s_l[tid] = 1.0f / (s_l[tid] + expf(sink[tid] - s_m[tid]));
    }
    __syncthreads();
    {
        const int h0 = group;
        const int h1 = group + 8;
        const float inv0 = (h0 < heads) ? s_l[h0] : 0.f;
        const float inv1 = (h1 < heads) ? s_l[h1] : 0.f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = d_base + nt * 8 + t4 * 2;
            if (h0 < heads) {
                __nv_bfloat162 v0 = __floats2bfloat162_rn(acc0[nt][0] * inv0, acc0[nt][1] * inv0);
                *reinterpret_cast<__nv_bfloat162 *>(out + ((size_t)row * heads + h0) * HEAD_DIM + col0) = v0;
            }
            if (h1 < heads) {
                __nv_bfloat162 v1 = __floats2bfloat162_rn(acc0[nt][2] * inv1, acc0[nt][3] * inv1);
                *reinterpret_cast<__nv_bfloat162 *>(out + ((size_t)row * heads + h1) * HEAD_DIM + col0) = v1;
            }
        }
        if (heads > 16) {
            const int h2 = 16 + group;
            if (h2 < heads) {
                const float inv2 = s_l[h2];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col0 = d_base + nt * 8 + t4 * 2;
                    __nv_bfloat162 v2 = __floats2bfloat162_rn(acc1[nt][0] * inv2, acc1[nt][1] * inv2);
                    *reinterpret_cast<__nv_bfloat162 *>(out + ((size_t)row * heads + h2) * HEAD_DIM + col0) = v2;
                }
            }
        }
    }
}
__global__ void k_sparse_attn_split(const __nv_bfloat16 *q, const __nv_bfloat16 *ring,
                                    const __nv_bfloat16 *cat, const __nv_bfloat16 *prov_win_kv,
                                    const __nv_bfloat16 *comp_kv, const __nv_bfloat16 *prov_comp_kv,
                                    const int32_t *topk, const float *sink,
                                    int M, int heads, int start_pos, int ratio, const DeviceStepState *step,
                                    float *pm, float *pl, float *pacc) {
    (void)sink;
    const int head_groups = (heads + 3) / 4;
    const int row = blockIdx.x / head_groups;
    const int hg = blockIdx.x - row * head_groups;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = hg * 4 + warp;
    const int slice = blockIdx.y;

    const int sp = step ? step->start_pos : start_pos;
    const int pos = step ? step->positions[row] : start_pos + row;
    const uint32_t amask = step ? step->anc_mask[row] : 0xffffffffu;
    const int committed_g = (step && ratio > 0) ? (sp / ratio) : 0x7fffffff;
    const float scale = rsqrtf(512.0f);
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;

    __shared__ const __nv_bfloat16 *s_win[WINDOW_SIZE];
    __shared__ int s_wcount;
    __shared__ int s_g2row[MAX_VERIFY_ROWS];
    if (step) {
        if (tid < MAX_VERIFY_ROWS) s_g2row[tid] = -1;
        __syncthreads();
        if (tid < MAX_VERIFY_ROWS && tid < M && ((amask >> tid) & 1u)) {
            int pc = step->positions[tid];
            if (ratio == 1 || (pc & 1) == 1) {
                int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = tid;
            }
        }
    }
    if (step) {
        int ring_n = sp - lo;
        if (ring_n < 0) ring_n = 0;
        if (ring_n > WINDOW_SIZE) ring_n = WINDOW_SIZE;
        if (tid < ring_n) {
            s_win[tid] = ring + (size_t)((lo + tid) & (WINDOW_SIZE - 1)) * HEAD_DIM;
        }
        __syncthreads();
        if (tid == 0) {
            int n = ring_n;
            for (int c = 0; c < M && n < WINDOW_SIZE; ++c) {
                if (!((amask >> c) & 1u)) continue;
                int pc = step->positions[c];
                if (pc < lo || pc > pos) continue;
                s_win[n++] = prov_win_kv + (size_t)c * HEAD_DIM;
            }
            s_wcount = n;
        }
    } else {
        int win_n = pos - lo + 1;
        if (win_n < 0) win_n = 0;
        if (win_n > WINDOW_SIZE) win_n = WINDOW_SIZE;
        if (tid < win_n) {
            int p = lo + tid;
            s_win[tid] = (p < sp)
                ? (cat + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM)
                : (cat + (size_t)(WINDOW_SIZE + (p - sp)) * HEAD_DIM);
        }
        if (tid == 0) s_wcount = win_n;
    }
    __syncthreads();
    if (head >= heads) return;
    const int wcount = s_wcount;
    const int32_t *tk = topk + (size_t)row * INDEX_TOPK;
    int tlocal = 0;
    for (int i = lane; i < INDEX_TOPK; i += 32) if (tk[i] >= 0) ++tlocal;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tlocal += __shfl_xor_sync(0xffffffffu, tlocal, off);
    const int total = wcount + tlocal;

    auto resolve_comp = [&](int g) -> const __nv_bfloat16 * {
        if (!step || g < committed_g) return comp_kv + (size_t)g * HEAD_DIM;
        int dg = g - committed_g;
        int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
        return (prow >= 0 && prov_comp_kv) ? (prov_comp_kv + (size_t)prow * HEAD_DIM) : comp_kv;
    };

    float qv[16], acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { qv[j] = 0.f; acc[j] = 0.f; }
    const __nv_bfloat16 *qptr = q + ((size_t)row * heads + head) * HEAD_DIM + lane * 16;
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162 *>(qptr + j);
        float2 f = __bfloat1622float2(b);
        qv[j] = f.x; qv[j + 1] = f.y;
    }
    float m = -1e30f, l = 0.f;

    for (int j = slice; j < total; j += 2 * SPLIT_KV) {
        int j2 = j + SPLIT_KV;
        bool has2 = j2 < total;
        const __nv_bfloat16 *kp0 = j < wcount ? s_win[j] : resolve_comp(tk[j - wcount]);
        const __nv_bfloat16 *kp1 = has2 ? (j2 < wcount ? s_win[j2] : resolve_comp(tk[j2 - wcount])) : kp0;
        float kv0[16], kv1[16];
        const __nv_bfloat16 *kb0 = kp0 + lane * 16;
        const __nv_bfloat16 *kb1 = kp1 + lane * 16;
        #pragma unroll
        for (int e = 0; e < 16; e += 2) {
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162 *>(kb0 + e);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162 *>(kb1 + e);
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            kv0[e] = f0.x; kv0[e + 1] = f0.y;
            kv1[e] = f1.x; kv1[e + 1] = f1.y;
        }
        float p0[4] = {0.f, 0.f, 0.f, 0.f};
        float p1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int jj = g * 4 + e;
                p0[g] += qv[jj] * kv0[jj];
                p1[g] += qv[jj] * kv1[jj];
            }
        }
        #pragma unroll
        for (int b = 4; b >= 0; --b) {
            int off = 1 << b;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float o0 = __shfl_xor_sync(0xffffffffu, p0[g], off);
                float o1 = __shfl_xor_sync(0xffffffffu, p1[g], off);
                if ((lane & off) == 0) { p0[g] += o0; p1[g] += o1; }
            }
        }
        p0[0] += p0[2]; p0[1] += p0[3]; p0[0] += p0[1];
        p1[0] += p1[2]; p1[1] += p1[3]; p1[0] += p1[1];
        float s = __shfl_sync(0xffffffffu, p0[0], 0) * scale;
        if (s > m) {
            float a = expf(m - s);
            l = l * a + 1.f;
            #pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] = acc[e] * a + kv0[e];
            m = s;
        } else {
            float b = expf(s - m);
            l += b;
            #pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] += b * kv0[e];
        }
        if (has2) {
            float s2 = __shfl_sync(0xffffffffu, p1[0], 0) * scale;
            if (s2 > m) {
                float a = expf(m - s2);
                l = l * a + 1.f;
                #pragma unroll
                for (int e = 0; e < 16; ++e) acc[e] = acc[e] * a + kv1[e];
                m = s2;
            } else {
                float b = expf(s2 - m);
                l += b;
                #pragma unroll
                for (int e = 0; e < 16; ++e) acc[e] += b * kv1[e];
            }
        }
    }

    size_t pidx = ((size_t)row * heads + head) * SPLIT_KV + slice;
    if (lane == 0) {
        pm[pidx] = m;
        pl[pidx] = l;
    }
    float *pa = pacc + pidx * HEAD_DIM + lane * 16;
    #pragma unroll
    for (int e = 0; e < 16; ++e) pa[e] = acc[e];
}

__global__ void k_sparse_attn_merge(const float *pm, const float *pl, const float *pacc, const float *sink,
                                    __nv_bfloat16 *out, int M, int heads) {
    const int row = blockIdx.x / heads;
    const int head = blockIdx.x - row * heads;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int d0 = tid * 4;
    size_t base = ((size_t)row * heads + head) * SPLIT_KV;
    float ms[SPLIT_KV], ls[SPLIT_KV];
    float mmax = -1e30f;
    #pragma unroll
    for (int s = 0; s < SPLIT_KV; ++s) {
        ms[s] = pm[base + s];
        ls[s] = pl[base + s];
        mmax = fmaxf(mmax, ms[s]);
    }
    const float sk = sink[head];
    mmax = fmaxf(mmax, sk);
    float lsum = expf(sk - mmax);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < SPLIT_KV; ++s) {
        float w = expf(ms[s] - mmax);
        lsum += ls[s] * w;
        const float *pa = pacc + (base + s) * HEAD_DIM + d0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] += pa[e] * w;
    }
    float inv = 1.f / lsum;
    __nv_bfloat16 *optr = out + ((size_t)row * heads + head) * HEAD_DIM + d0;
    #pragma unroll
    for (int e = 0; e < 4; e += 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[e] * inv, acc[e + 1] * inv);
        *reinterpret_cast<__nv_bfloat162 *>(optr + e) = v;
    }
}

static inline void launch_sparse_attn(const __nv_bfloat16 *q, const __nv_bfloat16 *ring, const __nv_bfloat16 *cat,
                                      const __nv_bfloat16 *prov_win_kv,
                                      const __nv_bfloat16 *comp_kv, const __nv_bfloat16 *prov_comp_kv,
                                      const int32_t *topk, const float *sink,
                                      __nv_bfloat16 *out, int M, int heads, int start_pos, int ratio,
                                      const DeviceStepState *step, float *pm, float *pl, float *pacc,
                                      cudaStream_t s) {
    if (M <= 16 && M <= MAX_VERIFY_ROWS && ratio > 0 && pm && pl && pacc) {
        dim3 grid(M * ((heads + 3) / 4), SPLIT_KV);
        k_sparse_attn_split<<<grid, 128, 0, s>>>(q, ring, cat, prov_win_kv, comp_kv, prov_comp_kv,
                                                 topk, sink, M, heads, start_pos, ratio, step, pm, pl, pacc);
        k_sparse_attn_merge<<<M * heads, 128, 0, s>>>(pm, pl, pacc, sink, out, M, heads);
    } else if (!step && M > 16 && heads <= 24) {
        k_sparse_attn_tc_prefill<<<M, 256, 0, s>>>(q, cat, comp_kv, topk, sink, out,
                                                   M, heads, start_pos, ratio > 0 ? 1 : 0);
    } else {
        k_sparse_attn<<<dim3(M, (heads + 7) / 8), 256, 0, s>>>(q, ring, cat, prov_win_kv, comp_kv, prov_comp_kv,
                                                               topk, sink, out, M, heads, start_pos, ratio, step);
    }
}

__global__ void k_commit_tree_state(__nv_bfloat16 * __restrict__ rings,
                                    const __nv_bfloat16 * __restrict__ saved_rings,
                                    __nv_bfloat16 * __restrict__ comp_kv0,
                                    __nv_bfloat16 * __restrict__ comp_kv1,
                                    __nv_bfloat16 * __restrict__ comp_kv2,
                                    __nv_bfloat16 * __restrict__ comp_kv3,
                                    const __nv_bfloat16 * __restrict__ prov_kv0,
                                    const __nv_bfloat16 * __restrict__ prov_kv1,
                                    const __nv_bfloat16 * __restrict__ prov_kv2,
                                    const __nv_bfloat16 * __restrict__ prov_kv3,
                                    __nv_bfloat16 * __restrict__ index_k0,
                                    __nv_bfloat16 * __restrict__ index_k1,
                                    __nv_bfloat16 * __restrict__ index_k2,
                                    __nv_bfloat16 * __restrict__ index_k3,
                                    const __nv_bfloat16 * __restrict__ prov_ik0,
                                    const __nv_bfloat16 * __restrict__ prov_ik1,
                                    const __nv_bfloat16 * __restrict__ prov_ik2,
                                    const __nv_bfloat16 * __restrict__ prov_ik3,
                                    float * __restrict__ kv_tail,
                                    float * __restrict__ sc_tail,
                                    const float * __restrict__ prov_cv0,
                                    const float * __restrict__ prov_cv1,
                                    const float * __restrict__ prov_cv2,
                                    const float * __restrict__ prov_cg0,
                                    const float * __restrict__ prov_cg1,
                                    const float * __restrict__ prov_cg2,
                                    const int32_t * __restrict__ commit_rows,
                                    int start_pos, int accepted_count) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    if (bid < NUM_LAYERS) {
        const int l = bid;
        for (int i = 0; i < accepted_count; ++i) {
            const int r = commit_rows[i];
            const int slot = (start_pos + i) & (WINDOW_SIZE - 1);
            for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
                rings[((size_t)l * WINDOW_SIZE + slot) * HEAD_DIM + d] =
                    saved_rings[((size_t)l * MAX_VERIFY_ROWS + r) * HEAD_DIM + d];
            }
        }
        return;
    }
    const int bank = bid - NUM_LAYERS;
    if (bank >= 4) return;
    __nv_bfloat16 *ckv = (bank == 0) ? comp_kv0 : ((bank == 1) ? comp_kv1 : ((bank == 2) ? comp_kv2 : comp_kv3));
    const __nv_bfloat16 *pkv = (bank == 0) ? prov_kv0 : ((bank == 1) ? prov_kv1 : ((bank == 2) ? prov_kv2 : prov_kv3));
    __nv_bfloat16 *cik = (bank == 0) ? index_k0 : ((bank == 1) ? index_k1 : ((bank == 2) ? index_k2 : index_k3));
    const __nv_bfloat16 *pik = (bank == 0) ? prov_ik0 : ((bank == 1) ? prov_ik1 : ((bank == 2) ? prov_ik2 : prov_ik3));
    const int ratio = (bank < 3) ? 2 : 1;
    for (int i = 0; i < accepted_count; ++i) {
        const int pos = start_pos + i;
        if (ratio == 1 || (pos & 1) == 1) {
            const int g = pos / ratio;
            const int r = commit_rows[i];
            for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
                ckv[(size_t)g * HEAD_DIM + d] = pkv[(size_t)r * HEAD_DIM + d];
            }
            for (int d = tid; d < INDEX_HEAD_DIM; d += blockDim.x) {
                cik[(size_t)g * INDEX_HEAD_DIM + d] = pik[(size_t)r * INDEX_HEAD_DIM + d];
            }
        }
    }
    if (bank < 3) {
        const float *pcv = (bank == 0) ? prov_cv0 : ((bank == 1) ? prov_cv1 : prov_cv2);
        const float *pcg = (bank == 0) ? prov_cg0 : ((bank == 1) ? prov_cg1 : prov_cg2);
        float *kt = kv_tail + (size_t)bank * 2 * HEAD_DIM;
        float *st = sc_tail + (size_t)bank * 2 * HEAD_DIM;
        const int end_pos = start_pos + accepted_count;
        const int r_last = commit_rows[accepted_count - 1];
        for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
            if ((end_pos & 1) == 0) {
                kt[d] = 0.f; kt[HEAD_DIM + d] = 0.f;
                st[d] = -1e30f; st[HEAD_DIM + d] = -1e30f;
            } else {
                kt[d] = pcv[(size_t)r_last * HEAD_DIM + d]; kt[HEAD_DIM + d] = 0.f;
                st[d] = pcg[(size_t)r_last * HEAD_DIM + d]; st[HEAD_DIM + d] = -1e30f;
            }
        }
    }
}

template <typename OutT>
__global__ void k_small_bf16_gemm(const __nv_bfloat16 * __restrict__ A,
                                  const __nv_bfloat16 * __restrict__ W,
                                  OutT * __restrict__ C,
                                  int M, int N, int K, float alpha) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.f;
    const uint4 *wrow = reinterpret_cast<const uint4 *>(W + (size_t)n * K);
    const int chunks = K >> 3;
    for (int c = lane; c < chunks; c += 32) {
        uint4 wv = __ldg(wrow + c);
        const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 p = __bfloat1622float2(wb[i]);
            wf[2 * i] = p.x;
            wf[2 * i + 1] = p.y;
        }
        for (int m = 0; m < M; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4 *>(A + (size_t)m * K) + c);
            const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(xb[i]);
                s += wf[2 * i] * p.x + wf[2 * i + 1] * p.y;
            }
            acc[m] += s;
        }
    }
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) {
            float outv = v * alpha;
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(size_t)m * N + n] = __float2bfloat16_rn(outv);
            else
                C[(size_t)m * N + n] = outv;
        }
    }
}

// Fused split + RMSNorm for [M, 1792] = [qr (1280); kv (512)], plus fused KV RoPE + E4M3(UE8M0) grid
// rounding + saved_rings write when step != nullptr (eliminating 160 launches + 10.2 MB ring copies/step!)
__global__ void k_split_norm_qkv(const __nv_bfloat16 * __restrict__ qkv,
                                 const __nv_bfloat16 * __restrict__ q_norm,
                                 const __nv_bfloat16 * __restrict__ kv_norm,
                                 __nv_bfloat16 * __restrict__ qr_out,
                                 __nv_bfloat16 * __restrict__ kv_out,
                                 __nv_bfloat16 * __restrict__ saved_rings,
                                 const float * __restrict__ freq,
                                 const DeviceStepState * __restrict__ step,
                                 int layer_id, int M) {
    const int row = blockIdx.x;
    const int is_kv = blockIdx.y; // 0 = qr (1280), 1 = kv (512)
    if (row >= M) return;
    const int dim = is_kv ? HEAD_DIM : Q_LORA_RANK;
    const __nv_bfloat16 *src = qkv + (size_t)row * (Q_LORA_RANK + HEAD_DIM) + (is_kv ? Q_LORA_RANK : 0);
    const __nv_bfloat16 *w   = is_kv ? kv_norm : q_norm;
    __nv_bfloat16 *dst       = (is_kv ? kv_out : qr_out) + (size_t)row * dim;
    float sum = 0.f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        float v = __bfloat162float(src[j]);
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float ws[8];
    __shared__ float s_kv_f[HEAD_DIM];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? ws[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) ws[0] = rsqrtf(t / (float)dim + 1e-20f);
    }
    __syncthreads();
    const float inv = ws[0];
    if (!is_kv || !step) {
        for (int j = threadIdx.x; j < dim; j += 256) {
            dst[j] = __float2bfloat16(__bfloat162float(src[j]) * inv * __bfloat162float(w[j]));
        }
        return;
    }
    // Decode/Tree-Verify fused KV path: RMSNorm -> BF16 round -> RoPE tail64 -> E4M3(UE8M0) grid -> kv_out & saved_rings
    for (int j = threadIdx.x; j < HEAD_DIM; j += 256) {
        __nv_bfloat16 b = __float2bfloat16(__bfloat162float(src[j]) * inv * __bfloat162float(w[j]));
        s_kv_f[j] = __bfloat162float(b);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int i = threadIdx.x;
        const int pos = step->positions[row];
        const float *t = freq + (size_t)pos * 64;
        const float c = t[2 * i];
        const float sn = t[2 * i + 1];
        const int base = HEAD_DIM - 64 + 2 * i;
        const float re = s_kv_f[base + 0];
        const float im = s_kv_f[base + 1];
        s_kv_f[base + 0] = __bfloat162float(__float2bfloat16(re * c - im * sn));
        s_kv_f[base + 1] = __bfloat162float(__float2bfloat16(re * sn + im * c));
    }
    __syncthreads();
    __nv_bfloat16 *sav = (saved_rings && layer_id < NUM_LAYERS)
        ? (saved_rings + ((size_t)layer_id * MAX_VERIFY_ROWS + row) * HEAD_DIM)
        : nullptr;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int col = (pass * 8 + wid) * 32 + lane;
        const float val = s_kv_f[col];
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
        const float sf = ue8m0_to_float(ue);
        const float qv = fminf(fmaxf(val / sf, -448.f), 448.f);
        const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        const __half hv = __half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
        const __nv_bfloat16 qb = __float2bfloat16(__half2float(hv) * sf);
        dst[col] = qb;
        if (sav) sav[col] = qb;
    }
}

// Fused inverse RoPE (last 64 dims) + block-32 E4M3(UE8M0) grid rounding on d_attn_out_ [M, heads, 512]
__global__ void k_inv_rope_fp8_grid(__nv_bfloat16 * __restrict__ x,
                                    const float * __restrict__ freq,
                                    int M, int heads, int start_pos,
                                    const int32_t * __restrict__ d_positions) {
    const long long total_blocks = (long long)M * heads * (HEAD_DIM / 32);
    const long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int rh = (int)(wg >> 4); // row * heads + head
    const int kb = (int)(wg & 15); // 0..15 (32-elem block along HEAD_DIM=512)
    const int col = kb * 32 + lane;
    float val = __bfloat162float(x[(size_t)rh * HEAD_DIM + col]);
    if (kb >= 14) {
        const int row = rh / heads;
        const int pos = d_positions ? d_positions[row] : (start_pos + row);
        const int pair_i = (col - (HEAD_DIM - 64)) >> 1;
        const float *t = freq + (size_t)pos * 64;
        const float c = t[2 * pair_i];
        const float s_val = -t[2 * pair_i + 1]; // inverse RoPE
        const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        const float rot = (lane & 1) ? (partner * s_val + val * c) : (val * c - partner * s_val);
        val = __bfloat162float(__float2bfloat16(rot));
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const float sf = ue8m0_to_float(ue);
    const float qv = fminf(fmaxf(val / sf, -448.f), 448.f);
    const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    const __half hv = __half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
    x[(size_t)rh * HEAD_DIM + col] = __float2bfloat16(__half2float(hv) * sf);
}

// Fused inverse-RoPE + direct block-32 E4M3(UE8M0) activation quantization into Fp8GemmWorkspace buffers,
// eliminating 12.1 GB of redundant BF16 DRAM bounce on 4K prefill and 40 quantize_act launches per decode graph!
__global__ void k_inv_rope_to_fp8_act(const __nv_bfloat16 * __restrict__ x,
                                      uint8_t * __restrict__ out_fp8,
                                      uint8_t * __restrict__ out_scale,
                                      const float * __restrict__ freq,
                                      int M, int heads, int start_pos,
                                      const int32_t * __restrict__ d_positions) {
    const long long total_blocks = (long long)M * heads * (HEAD_DIM / 32);
    const long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int rh = (int)(wg >> 4); // row * heads + head
    const int kb = (int)(wg & 15); // 0..15
    const int col = kb * 32 + lane;
    float val = __bfloat162float(x[(size_t)rh * HEAD_DIM + col]);
    if (kb >= 14) {
        const int row = rh / heads;
        const int pos = d_positions ? d_positions[row] : (start_pos + row);
        const int pair_i = (col - (HEAD_DIM - 64)) >> 1;
        const float *t = freq + (size_t)pos * 64;
        const float c = t[2 * pair_i];
        const float s_val = -t[2 * pair_i + 1];
        const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        const float rot = (lane & 1) ? (partner * s_val + val * c) : (val * c - partner * s_val);
        val = __bfloat162float(__float2bfloat16(rot));
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const float inv_s = 1.0f / ue8m0_to_float(ue);
    const float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
    out_fp8[(size_t)rh * HEAD_DIM + col] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) out_scale[wg] = ue;
}

// 4-warp cooperative small-N BF16 GEMM (2 output rows per 256-thread CTA, 128 threads/row),
// eliminating 46 multi-kernel cuBLAS launches from decode graphs (idx_weights_proj N=32, idx_wk N=128).
template <typename OutT>
__global__ void k_small_bf16_gemm_coop4(const __nv_bfloat16 * __restrict__ A,
                                        const __nv_bfloat16 * __restrict__ W,
                                        OutT * __restrict__ C,
                                        int M, int N, int K, float alpha,
                                        const DeviceStepState * __restrict__ skip_step = nullptr,
                                        int skip_max_sp = -1) {
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;           // 0..7
    const int lane = tid & 31;
    const int sub_row = wid >> 2;       // 0 or 1
    const int sub_warp = wid & 3;       // 0..3
    const int rtid = sub_warp * 32 + lane; // 0..127
    const int n = blockIdx.x * 2 + sub_row;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.f;

    if (n < N) {
        const uint4 *wrow = reinterpret_cast<const uint4 *>(W + (size_t)n * K);
        const int chunks = K >> 3;
        for (int c = rtid; c < chunks; c += 128) {
            uint4 wv = __ldg(wrow + c);
            const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
            float wf[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(wb[i]);
                wf[2 * i] = p.x;
                wf[2 * i + 1] = p.y;
            }
            for (int m = 0; m < M; ++m) {
                uint4 xv = __ldg(reinterpret_cast<const uint4 *>(A + (size_t)m * K) + c);
                const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
                float s = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 p = __bfloat1622float2(xb[i]);
                    s += wf[2 * i] * p.x + wf[2 * i + 1] * p.y;
                }
                acc[m] += s;
            }
        }
    }

    __shared__ float s_red[2][4][16];
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_red[sub_row][sub_warp][m] = v;
    }
    __syncthreads();
    if (sub_warp == 0 && lane < M && n < N) {
        float sum = s_red[sub_row][0][lane] + s_red[sub_row][1][lane] +
                    s_red[sub_row][2][lane] + s_red[sub_row][3][lane];
        float outv = sum * alpha;
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
            C[(size_t)lane * N + n] = __float2bfloat16_rn(outv);
        else
            C[(size_t)lane * N + n] = outv;
    }
}

// Fused RoPE tail64 + block-32 FP4(UE8M0) inplace grid rounding for Indexer queries d_iq_ [M, 32, 128].
__global__ void k_iq_rope_fp4_fused(__nv_bfloat16 * __restrict__ iq,
                                    const float * __restrict__ freq,
                                    int M, int start_pos,
                                    const DeviceStepState * __restrict__ step,
                                    int skip_max_sp) {
    if (step && step->start_pos <= skip_max_sp) return;
    const long long total_groups = (long long)M * INDEX_HEADS * (INDEX_HEAD_DIM / 32);
    const long long wg = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const int kb = (int)(wg & 3);       // 0..3 (cols kb*32 .. kb*32+31 within 128-dim head)
    const int rh = (int)(wg >> 2);      // 0 .. M*INDEX_HEADS - 1
    const int r  = rh / INDEX_HEADS;
    const size_t idx = (size_t)rh * INDEX_HEAD_DIM + kb * 32 + lane;
    float val = __bfloat162float(iq[idx]);
    if (kb >= 2) {
        const int pos = step ? step->positions[r] : (start_pos + r);
        const int pair_i = (kb - 2) * 16 + (lane >> 1); // 0..31
        const float *t = freq + (size_t)pos * 64;
        const float c = t[2 * pair_i];
        const float sn = t[2 * pair_i + 1];
        const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        const float rot = (lane & 1) ? (partner * sn + val * c) : (val * c - partner * sn);
        val = __bfloat162float(__float2bfloat16(rot));
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
    const float scale = nsa_detail::nsa_ue8m0_ceil_scale(amax);
    iq[idx] = __float2bfloat16(nsa_detail::nsa_e2m1_round(val / scale) * scale);
}

static inline cudaError_t gemm_bf16_f32(cublasHandle_t h, const __nv_bfloat16 *A, const __nv_bfloat16 *W,
                                        float *C, int M, int N, int K, float alpha, cudaStream_t s,
                                        const DeviceStepState *skip_step = nullptr, int skip_max_sp = -1) {
    if (M <= 16 && (K & 7) == 0) {
        if (N >= 256 && !skip_step) {
            k_small_bf16_gemm<float><<<(N + 7) / 8, 256, 0, s>>>(A, W, C, M, N, K, alpha);
        } else {
            k_small_bf16_gemm_coop4<float><<<(N + 1) / 2, 256, 0, s>>>(
                A, W, C, M, N, K, alpha, skip_step, skip_max_sp);
        }
        return cudaGetLastError();
    }
    cublasSetStream(h, s);
    float beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                     W, CUDA_R_16BF, K, A, CUDA_R_16BF, K,
                                     &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}
static inline cudaError_t gemm_bf16_bf16(cublasHandle_t h, const __nv_bfloat16 *A, const __nv_bfloat16 *W,
                                         __nv_bfloat16 *C, int M, int N, int K, cudaStream_t s) {
    if (M <= 16 && (K & 7) == 0) {
        if (N >= 256) {
            k_small_bf16_gemm<__nv_bfloat16><<<(N + 7) / 8, 256, 0, s>>>(A, W, C, M, N, K, 1.0f);
        } else {
            k_small_bf16_gemm_coop4<__nv_bfloat16><<<(N + 1) / 2, 256, 0, s>>>(A, W, C, M, N, K, 1.0f);
        }
        return cudaGetLastError();
    }
    cublasSetStream(h, s);
    float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                     W, CUDA_R_16BF, K, A, CUDA_R_16BF, K,
                                     &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

template <class ImplT>
static cudaError_t run_attention(ImplT *im, int layer_id, const __nv_bfloat16 *x,
                                 const LayerAttnWeights &attn, Fp8GemmWorkspace &ws,
                                 int start_pos, int M, const DeviceStepState *step,
                                 __nv_bfloat16 *out_partial, cudaStream_t s) {
    if (!im || M <= 0) return cudaErrorInvalidValue;
    int heads = tp_heads_count(im->tp_rank, im->tp_size);
    int groups = tp_o_groups_count(im->tp_rank, im->tp_size);
    int bank = layer_kv_bank(layer_id);
    int ratio = attn.compress_ratio;
    const int skip_max_sp = (ratio > 0) ? ((INDEX_TOPK + 1) * ratio - 1 - M) : -1;
    const bool prefill_all_visible = (!step && ratio > 0 && start_pos <= skip_max_sp);
    const float *freq = (ratio > 0) ? im->d_freqs_[1] : im->d_freqs_[0];
    __nv_bfloat16 *ring = im->d_window_rings_ + (size_t)layer_id * WINDOW_SIZE * HEAD_DIM;
    const int32_t *dpos = step ? reinterpret_cast<const int32_t *>(
        reinterpret_cast<const uint8_t *>(step) + offsetof(DeviceStepState, positions)) : nullptr;
    int32_t *grp_pos = reinterpret_cast<int32_t *>(im->d_og_);
    cudaError_t e;
    if (attn.wqkv_a.weight) {
        e = ws.gemm_bf16_out(x, attn.wqkv_a, im->d_qkv_a_, M, s); if (e != cudaSuccess) return e;
        k_split_norm_qkv<<<dim3(M, 2), 256, 0, s>>>(
            im->d_qkv_a_, attn.q_norm, attn.kv_norm, im->d_qr_, im->d_kv_,
            im->d_saved_rings_, freq, step, layer_id, M);
    } else {
        e = ws.gemm_bf16_out(x, attn.wq_a, im->d_qr_, M, s); if (e != cudaSuccess) return e;
        e = ws.gemm_bf16_out_reuse(attn.wkv, im->d_kv_, M, s); if (e != cudaSuccess) return e;
        nsa_detail::launch_rmsnorm_inplace(im->d_qr_, attn.q_norm, M, Q_LORA_RANK, s);
        nsa_detail::launch_rmsnorm_inplace(im->d_kv_, attn.kv_norm, M, HEAD_DIM, s);
        if (step) {
            nsa_detail::launch_rope_tail64(im->d_kv_, freq, M, 1, HEAD_DIM, start_pos, 1, dpos, false, s);
            e = Fp8GemmWorkspace::quantize_inplace_fp8_grid(im->d_kv_, M, HEAD_DIM, s); if (e != cudaSuccess) return e;
            if (layer_id < NUM_LAYERS) {
                cudaMemcpyAsync(im->d_saved_rings_ + (size_t)layer_id * MAX_VERIFY_ROWS * HEAD_DIM,
                                im->d_kv_, (size_t)M * HEAD_DIM * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, s);
            }
        }
    }
    e = ws.gemm_bf16_out(im->d_qr_, attn.wq_b, im->d_q_, M, s); if (e != cudaSuccess) return e;
    if (ratio > 0 && attn.has_indexer && !prefill_all_visible) {
        e = ws.gemm_bf16_out_reuse_if_needed(attn.idx_wq_b, im->d_iq_, M, step, skip_max_sp, s);
        if (e != cudaSuccess) return e;
    }
    nsa_detail::launch_rope_tail64(im->d_q_, freq, M, heads, HEAD_DIM, start_pos, 1, dpos, false, s);
    if (!step) {
        nsa_detail::launch_rope_tail64(im->d_kv_, freq, M, 1, HEAD_DIM, start_pos, 1, dpos, false, s);
        e = Fp8GemmWorkspace::quantize_inplace_fp8_grid(im->d_kv_, M, HEAD_DIM, s); if (e != cudaSuccess) return e;
        k_copy_ring<<<WINDOW_SIZE * HEAD_DIM / 256, 256, 0, s>>>(im->d_window_cat_, ring);
        k_ring_prepare<<<(M * HEAD_DIM + 255) / 256, 256, 0, s>>>(ring, im->d_window_cat_, im->d_kv_,
            im->d_saved_rings_, M, start_pos, nullptr, layer_id);
    }
    __nv_bfloat16 *comp_kv = bank >= 0 ? im->d_comp_kv_[bank] : nullptr;
    __nv_bfloat16 *prov_comp_kv = (step && bank >= 0) ? im->d_prov_comp_kv_[bank] : nullptr;
    __nv_bfloat16 *prov_index_k = (step && bank >= 0) ? im->d_prov_index_k_[bank] : nullptr;
    __nv_bfloat16 *latent_buf = (step && bank >= 0) ? prov_comp_kv : im->d_latent_;
    __nv_bfloat16 *ik_buf     = (step && bank >= 0) ? prov_index_k : im->d_ik_;
    if (ratio > 0) {
        if (attn.has_compressor) {
            e = gemm_bf16_f32(ws.cublas(), x, attn.comp_wkv, im->d_cval_, M, HEAD_DIM, HIDDEN_DIM, 1.f, s);
            if (e != cudaSuccess) return e;
            if (ratio == 2 && attn.comp_wgate) {
                e = gemm_bf16_f32(ws.cublas(), x, attn.comp_wgate, im->d_cgate_, M, HEAD_DIM, HIDDEN_DIM, 1.f, s);
                if (e != cudaSuccess) return e;
            }
            k_group_positions<<<(M + 127) / 128, 128, 0, s>>>(grp_pos, M, ratio, start_pos, step);
            if (step) {
                float *pcv = (ratio == 2 && bank >= 0 && bank < 3) ? im->d_prov_cval_[bank] : nullptr;
                float *pcg = (ratio == 2 && bank >= 0 && bank < 3) ? im->d_prov_cgate_[bank] : nullptr;
                k_pool_comp_tree<<<dim3(M, (HEAD_DIM + 127) / 128), 128, 0, s>>>(
                    im->d_cval_, ratio == 2 ? im->d_cgate_ : nullptr, latent_buf,
                    im->d_comp_kv_tail_, im->d_comp_score_tail_, pcv, pcg, M, ratio, bank, step);
            } else {
                k_pool_comp_prefill_rows<<<dim3(M, (HEAD_DIM + 127) / 128), 128, 0, s>>>(
                    im->d_cval_, ratio == 2 ? im->d_cgate_ : nullptr, latent_buf,
                    im->d_comp_kv_tail_, im->d_comp_score_tail_, start_pos, M, ratio, bank);
                if (ratio == 2 && bank >= 0 && bank < 3) {
                    k_pool_comp_update_tail<<<(HEAD_DIM + 127) / 128, 128, 0, s>>>(
                        im->d_cval_, attn.comp_wgate ? im->d_cgate_ : nullptr,
                        im->d_comp_kv_tail_, im->d_comp_score_tail_, start_pos, M, bank);
                }
            }
            nsa_detail::launch_rmsnorm_inplace(latent_buf, attn.comp_norm, M, HEAD_DIM, s);
        }
        if (attn.has_indexer) {
            if (attn.owns_index_k && attn.has_compressor) {
                e = gemm_bf16_bf16(ws.cublas(), latent_buf, attn.idx_wk, ik_buf, M, INDEX_HEAD_DIM, HEAD_DIM, s);
                if (e != cudaSuccess) return e;
                nsa_detail::launch_rmsnorm_inplace(ik_buf, attn.idx_k_norm, M, INDEX_HEAD_DIM, s);
                nsa_detail::launch_rope_tail64(ik_buf, freq, M, 1, INDEX_HEAD_DIM, 0, 1, grp_pos, false, s);
                nsa_detail::launch_fp4_inplace_grid(ik_buf, M, INDEX_HEAD_DIM, 32, false, s);
                if (!step) {
                    k_store_comp<<<(M * INDEX_HEAD_DIM + 255) / 256, 256, 0, s>>>(
                        ik_buf, im->d_index_k_[bank], M, ratio, INDEX_HEAD_DIM, start_pos, nullptr);
                }
            }
            if (!prefill_all_visible) {
                const long long iq_groups = (long long)M * INDEX_HEADS * (INDEX_HEAD_DIM / 32);
                k_iq_rope_fp4_fused<<<(int)((iq_groups + 7) / 8), 256, 0, s>>>(
                    im->d_iq_, freq, M, start_pos, step, skip_max_sp);
                e = gemm_bf16_f32(ws.cublas(), x, attn.idx_weights_proj, im->d_iw_, M,
                                  INDEX_HEADS, HIDDEN_DIM, 1.f / 64.f, s, step, skip_max_sp);
                if (e != cudaSuccess) return e;
            }
            for (int r0 = 0; r0 < M; r0 += 256) {
                int tile = M - r0 < 256 ? M - r0 : 256;
                const bool tile_all_visible =
                    (!step && ((start_pos + r0 + tile) / ratio) <= INDEX_TOPK);
                if (!tile_all_visible) {
                    if (!step && M > 16) {
                        int max_tile_vis = ((start_pos + r0 + tile) / ratio);
                        if (max_tile_vis > im->max_seq_len) max_tile_vis = im->max_seq_len;
                        int gy = (max_tile_vis + 31) / 32;
                        if (gy > 16) gy = 16;
                        if (gy < 1) gy = 1;
                        k_index_scores_tc4_prefill<<<dim3((tile + 3) / 4, gy), 256, 0, s>>>(
                            im->d_iq_, im->d_iw_, im->d_index_k_[bank], im->d_scores_,
                            tile, r0, im->max_seq_len, start_pos, ratio);
                    } else {
                        k_index_scores<<<dim3(tile, 32), 128, 0, s>>>(
                            im->d_iq_, im->d_iw_, im->d_index_k_[bank], prov_index_k, im->d_scores_,
                            tile, r0, im->max_seq_len, start_pos, ratio, step);
                    }
                    if (layer_id == CANDIDATE_SOURCE_L)
                        k_candidate_mask<<<tile, 128, 0, s>>>(im->d_scores_, im->d_cand_mask_, tile,
                            r0, im->max_seq_len, start_pos, ratio, step);
                }
                k_topk_row<<<tile, 128, 0, s>>>(im->d_scores_, im->d_cand_mask_, im->d_topk_idxs_,
                    tile, r0, im->max_seq_len, start_pos, ratio, step, layer_id > CANDIDATE_SOURCE_L ? 1 : 0);
            }
        }
        if (attn.has_compressor) {
            nsa_detail::launch_rope_tail64(latent_buf, freq, M, 1, HEAD_DIM, 0, 1, grp_pos, false, s);
            nsa_detail::launch_fp4_inplace_grid(latent_buf, M, HEAD_DIM, 16, true, s);
            if (!step) {
                k_store_comp<<<(M * HEAD_DIM + 255) / 256, 256, 0, s>>>(
                    latent_buf, comp_kv, M, ratio, HEAD_DIM, start_pos, nullptr);
            }
        }
    }
    launch_sparse_attn(im->d_q_, ring, im->d_window_cat_, im->d_kv_, comp_kv, prov_comp_kv,
        im->d_topk_idxs_, attn.attn_sink, im->d_attn_out_, M, heads, start_pos, ratio, step,
        im->d_attn_partial_m_, im->d_attn_partial_l_, im->d_attn_partial_acc_, s);
    {
        const long long total_blk = (long long)M * heads * (HEAD_DIM / 32);
        k_inv_rope_to_fp8_act<<<(int)((total_blk + 7) / 8), 256, 0, s>>>(
            im->d_attn_out_, ws.act_fp8_buf(), ws.act_scale_buf(), freq, M, heads, start_pos, dpos);
    }
    e = ws.grouped_woa_prequant_bf16(attn.wo_a, im->d_og_, M, groups, s);
    if (e != cudaSuccess) return e;
    e = ws.gemm_bf16_out(im->d_og_, attn.wo_b, out_partial, M, s);
    if (e != cudaSuccess) return e;
    return cudaGetLastError();
}

NsaMhcState::NsaMhcState() : impl_(new Impl()), bytes_(0) {}
NsaMhcState::~NsaMhcState() { shutdown(); delete impl_; impl_ = nullptr; }

cudaError_t NsaMhcState::init(int tp_rank, int max_seq_len, int max_rows, int tp_size) {
    if (!impl_ || max_seq_len <= 0 || max_rows <= 0) return cudaErrorInvalidValue;
    if ((tp_size != 3 && tp_size != 4) || tp_rank < 0 || tp_rank >= tp_size) return cudaErrorInvalidValue;
    shutdown();
    impl_->tp_rank = tp_rank;
    impl_->tp_size = tp_size;
    impl_->max_seq_len = max_seq_len;
    impl_->max_rows = max_rows;
    auto alloc = [&](void **p, size_t n) -> cudaError_t {
        cudaError_t e = cudaMalloc(p, n);
        if (e == cudaSuccess) bytes_ += n;
        return e;
    };
    size_t nf = (size_t)max_seq_len * ROPE_DIM * sizeof(float);
    std::vector<float> hf;
    nsa_detail::build_yarn_cos_sin_host(hf, max_seq_len, false);
    cudaError_t e = alloc((void **)&impl_->d_freqs_[0], nf);
    if (e != cudaSuccess) return e;
    e = cudaMemcpy(impl_->d_freqs_[0], hf.data(), nf, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return e;
    hf.clear();
    nsa_detail::build_yarn_cos_sin_host(hf, max_seq_len, true);
    e = alloc((void **)&impl_->d_freqs_[1], nf);
    if (e != cudaSuccess) return e;
    e = cudaMemcpy(impl_->d_freqs_[1], hf.data(), nf, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_window_rings_, (size_t)TOTAL_LAYERS * WINDOW_SIZE * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    for (int i = 0; i < 4; ++i) {
        e = alloc((void **)&impl_->d_comp_kv_[i], (size_t)max_seq_len * HEAD_DIM * 2);
        if (e != cudaSuccess) return e;
        e = alloc((void **)&impl_->d_index_k_[i], (size_t)max_seq_len * INDEX_HEAD_DIM * 2);
        if (e != cudaSuccess) return e;
        e = alloc((void **)&impl_->d_prov_comp_kv_[i], (size_t)MAX_VERIFY_ROWS * HEAD_DIM * 2);
        if (e != cudaSuccess) return e;
        e = alloc((void **)&impl_->d_prov_index_k_[i], (size_t)MAX_VERIFY_ROWS * INDEX_HEAD_DIM * 2);
        if (e != cudaSuccess) return e;
    }
    for (int i = 0; i < 3; ++i) {
        e = alloc((void **)&impl_->d_prov_cval_[i], (size_t)MAX_VERIFY_ROWS * HEAD_DIM * sizeof(float));
        if (e != cudaSuccess) return e;
        e = alloc((void **)&impl_->d_prov_cgate_[i], (size_t)MAX_VERIFY_ROWS * HEAD_DIM * sizeof(float));
        if (e != cudaSuccess) return e;
    }
    e = alloc((void **)&impl_->d_commit_rows_, (size_t)MAX_VERIFY_ROWS * sizeof(int32_t));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_comp_kv_tail_, (size_t)3 * 2 * HEAD_DIM * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_comp_score_tail_, (size_t)3 * 2 * HEAD_DIM * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_saved_rings_, (size_t)NUM_LAYERS * MAX_VERIFY_ROWS * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    size_t st = (size_t)3 * (MAX_VERIFY_ROWS + 1) * 2 * HEAD_DIM * sizeof(float);
    e = alloc((void **)&impl_->d_saved_kv_tails_, st);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_saved_sc_tails_, st);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_qkv_a_, (size_t)max_rows * (Q_LORA_RANK + HEAD_DIM) * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_qr_, (size_t)max_rows * Q_LORA_RANK * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_q_, (size_t)max_rows * 24 * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_kv_, (size_t)max_rows * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_window_cat_, (size_t)(WINDOW_SIZE + max_rows) * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_latent_, (size_t)max_rows * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_cval_, (size_t)max_rows * HEAD_DIM * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_cgate_, (size_t)max_rows * HEAD_DIM * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_ik_, (size_t)max_rows * INDEX_HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_iq_, (size_t)max_rows * INDEX_HEADS * INDEX_HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_iw_, (size_t)max_rows * INDEX_HEADS * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_scores_, (size_t)256 * max_seq_len * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_cand_mask_, (size_t)max_rows * max_seq_len);
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_topk_idxs_, (size_t)max_rows * INDEX_TOPK * sizeof(int32_t));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_attn_out_, (size_t)max_rows * 24 * HEAD_DIM * 2);
    if (e != cudaSuccess) return e;
    size_t npartial = (size_t)MAX_VERIFY_ROWS * 24 * SPLIT_KV;
    e = alloc((void **)&impl_->d_attn_partial_m_, npartial * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_attn_partial_l_, npartial * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_attn_partial_acc_, npartial * HEAD_DIM * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_og_, (size_t)max_rows * 3072 * 2);
    if (e != cudaSuccess) return e;
    size_t mhc_rows = (size_t)max_rows * 4 > (size_t)(8 * 64) ? (size_t)max_rows * 4 : (size_t)(8 * 64);
    e = alloc((void **)&impl_->d_mhc_rms_, mhc_rows * sizeof(float));
    if (e != cudaSuccess) return e;
    e = alloc((void **)&impl_->d_mhc_mix_, mhc_rows * HC_MIX_DIM * sizeof(float));
    if (e != cudaSuccess) return e;
    cudaFuncSetAttribute(k_sparse_attn_tc_prefill,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    e = reset(nullptr);
    return e;
}

void NsaMhcState::shutdown() {
    if (!impl_) { bytes_ = 0; return; }
    auto freep = [](auto *&p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(impl_->d_freqs_[0]); freep(impl_->d_freqs_[1]);
    freep(impl_->d_window_rings_);
    for (int i = 0; i < 4; ++i) {
        freep(impl_->d_comp_kv_[i]); freep(impl_->d_index_k_[i]);
        freep(impl_->d_prov_comp_kv_[i]); freep(impl_->d_prov_index_k_[i]);
    }
    for (int i = 0; i < 3; ++i) { freep(impl_->d_prov_cval_[i]); freep(impl_->d_prov_cgate_[i]); }
    freep(impl_->d_commit_rows_);
    freep(impl_->d_comp_kv_tail_); freep(impl_->d_comp_score_tail_);
    freep(impl_->d_saved_rings_); freep(impl_->d_saved_kv_tails_); freep(impl_->d_saved_sc_tails_);
    freep(impl_->d_qkv_a_); freep(impl_->d_qr_); freep(impl_->d_q_); freep(impl_->d_kv_); freep(impl_->d_window_cat_);
    freep(impl_->d_latent_); freep(impl_->d_ik_); freep(impl_->d_iq_);
    freep(impl_->d_attn_out_); freep(impl_->d_og_);
    freep(impl_->d_attn_partial_m_); freep(impl_->d_attn_partial_l_); freep(impl_->d_attn_partial_acc_);
    freep(impl_->d_cval_); freep(impl_->d_cgate_); freep(impl_->d_iw_); freep(impl_->d_scores_);
    freep(impl_->d_mhc_rms_); freep(impl_->d_mhc_mix_);
    freep(impl_->d_cand_mask_); freep(impl_->d_topk_idxs_);
    bytes_ = 0;
}

cudaError_t NsaMhcState::reset(cudaStream_t s) {
    if (!impl_) return cudaErrorInvalidValue;
    cudaMemsetAsync(impl_->d_window_rings_, 0, (size_t)TOTAL_LAYERS * WINDOW_SIZE * HEAD_DIM * 2, s);
    cudaMemsetAsync(impl_->d_comp_kv_tail_, 0, (size_t)3 * 2 * HEAD_DIM * sizeof(float), s);
    k_fill_f32<<<12, 256, 0, s>>>(impl_->d_comp_score_tail_, (size_t)3 * 2 * HEAD_DIM, -1e30f);
    return cudaGetLastError();
}

cudaError_t NsaMhcState::init_identity_pre_mix(float *out, int rows, cudaStream_t s) {
    mhc_detail::launch_init_identity_pre_mix(out, rows, s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_compute_coeffs(const __nv_bfloat16 *x, const float *fn, const float *base,
                                            const float *scale, float *a, float *b, float *c,
                                            int rows, cudaStream_t s) {
    mhc_detail::launch_mhc_compute_coeffs(x, fn, base, scale, impl_->d_mhc_rms_, impl_->d_mhc_mix_, nullptr,
                                          a, b, c, rows, s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_coeffs_and_collapse(const __nv_bfloat16 *x, const float *fn, const float *hc_scale,
                                                 const float *hc_base, const float *cur_pre_mix,
                                                 const __nv_bfloat16 *rms_weight,
                                                 float *out_next_pre, float *out_post, float *out_comb,
                                                 __nv_bfloat16 *out_x_norm, int rows, cudaStream_t s) {
    mhc_detail::launch_mhc_coeffs_and_collapse(x, fn, hc_scale, hc_base, cur_pre_mix, rms_weight,
                                               impl_->d_mhc_rms_, impl_->d_mhc_mix_,
                                               out_next_pre, out_post, out_comb, out_x_norm, rows, s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_collapse_rmsnorm(const __nv_bfloat16 *x, const float *mix, const __nv_bfloat16 *w,
                                              __nv_bfloat16 *out, int rows, cudaStream_t s) {
    mhc_detail::launch_mhc_collapse_rmsnorm(x, mix, w, out, rows, s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_collapse_only(const __nv_bfloat16 *x, const float *mix, __nv_bfloat16 *out,
                                           int rows, cudaStream_t s) {
    mhc_detail::launch_mhc_collapse_rmsnorm(x, mix, nullptr, out, rows, s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_post_expand(const __nv_bfloat16 *x, const __nv_bfloat16 *r, const float *a,
                                         const float *b, __nv_bfloat16 *out, int rows, cudaStream_t s) {
    mhc_detail::launch_mhc_post_expand(x, r, a, b, out, rows, s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_post_and_next_collapse(const __nv_bfloat16 *branch, const __nv_bfloat16 *residual,
                                                    const float *post, const float *comb, __nv_bfloat16 *out_h,
                                                    const float *next_pre_mix, const __nv_bfloat16 *next_rms_weight,
                                                    __nv_bfloat16 *out_next_x_norm,
                                                    __nv_bfloat16 *opt_tap_15360, int opt_tap_slot,
                                                    int rows, cudaStream_t s) {
    mhc_detail::launch_mhc_post_and_next_collapse(
        branch, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
        out_next_x_norm, opt_tap_15360, opt_tap_slot, rows, s);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::extract_dspark_tap(const __nv_bfloat16 *x, __nv_bfloat16 *out, int rows, int tap,
                                            cudaStream_t s) {
    mhc_detail::launch_extract_dspark_tap(x, out, rows, tap, s);
    return cudaGetLastError();
}

cudaError_t NsaMhcState::attention_prefill(int layer_id, const __nv_bfloat16 *x, const LayerAttnWeights &attn,
                                           Fp8GemmWorkspace &ws, int start_pos, int M,
                                           __nv_bfloat16 *out_partial, cudaStream_t s) {
    return run_attention(impl_, layer_id, x, attn, ws, start_pos, M, nullptr, out_partial, s);
}
cudaError_t NsaMhcState::attention_decode_graph(int layer_id, const __nv_bfloat16 *x, const LayerAttnWeights &attn,
                                                Fp8GemmWorkspace &ws, const DeviceStepState *d_step, int M,
                                                __nv_bfloat16 *out_partial, cudaStream_t s) {
    return run_attention(impl_, layer_id, x, attn, ws, 0, M, d_step, out_partial, s);
}
cudaError_t NsaMhcState::commit_verified_tree(int start_pos, const int32_t *accepted_row_ids,
                                              int accepted_count, cudaStream_t s) {
    if (!impl_ || accepted_count <= 0 || !accepted_row_ids) return cudaSuccess;
    if (accepted_count > MAX_VERIFY_ROWS) return cudaErrorInvalidValue;
    cudaError_t e = cudaMemcpyAsync(impl_->d_commit_rows_, accepted_row_ids,
                                    (size_t)accepted_count * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    k_commit_tree_state<<<NUM_LAYERS + 4, 256, 0, s>>>(
        impl_->d_window_rings_, impl_->d_saved_rings_,
        impl_->d_comp_kv_[0], impl_->d_comp_kv_[1], impl_->d_comp_kv_[2], impl_->d_comp_kv_[3],
        impl_->d_prov_comp_kv_[0], impl_->d_prov_comp_kv_[1], impl_->d_prov_comp_kv_[2], impl_->d_prov_comp_kv_[3],
        impl_->d_index_k_[0], impl_->d_index_k_[1], impl_->d_index_k_[2], impl_->d_index_k_[3],
        impl_->d_prov_index_k_[0], impl_->d_prov_index_k_[1], impl_->d_prov_index_k_[2], impl_->d_prov_index_k_[3],
        impl_->d_comp_kv_tail_, impl_->d_comp_score_tail_,
        impl_->d_prov_cval_[0], impl_->d_prov_cval_[1], impl_->d_prov_cval_[2],
        impl_->d_prov_cgate_[0], impl_->d_prov_cgate_[1], impl_->d_prov_cgate_[2],
        impl_->d_commit_rows_, start_pos, accepted_count);
    return cudaGetLastError();
}

cudaError_t NsaMhcState::commit_verified_chain(int start_pos, int verified_M, int accepted_rows, cudaStream_t s) {
    (void)verified_M;
    if (!impl_ || accepted_rows <= 0) return cudaSuccess;
    int32_t linear_ids[MAX_VERIFY_ROWS];
    int n = accepted_rows <= MAX_VERIFY_ROWS ? accepted_rows : MAX_VERIFY_ROWS;
    for (int i = 0; i < n; ++i) linear_ids[i] = i;
    return commit_verified_tree(start_pos, linear_ids, n, s);
}
__nv_bfloat16 *NsaMhcState::mtp_window_ring(int i) {
    if (!impl_ || !impl_->d_window_rings_) return nullptr;
    return impl_->d_window_rings_ + (size_t)(NUM_LAYERS + i) * WINDOW_SIZE * HEAD_DIM;
}
const float *NsaMhcState::mtp_freqs_cos_sin() const {
    return impl_ ? impl_->d_freqs_[0] : nullptr;
}
} // namespace aldrise_dsv41
