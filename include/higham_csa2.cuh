#pragma once
// Extracted from results/dsv41_v2_work/w_attn/tp4_fast_attn_idx.cuh.
// The prior CSA2 kernels are retained with a warp fence before radix scratch reuse.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <climits>
#include <vector>
#include <algorithm>

namespace tp4fast {

static constexpr int HEAD_DIM = 512;
static constexpr int ROPE_DIM = 64;
static constexpr int WINDOW_SIZE = 128;
static constexpr int INDEX_HEADS = 32;
static constexpr int INDEX_HEAD_DIM = 128;
static constexpr int INDEX_TOPK = 512;
static constexpr int IDX_PAGE = 64;
static constexpr int IDX_SEED_KEYS = 2048;
static constexpr int IDX_PAGE_VALUE_BYTES = IDX_PAGE * (INDEX_HEAD_DIM / 2);
static constexpr int IDX_PAGE_SCALE_BYTES = IDX_PAGE * (INDEX_HEAD_DIM / 32);

__device__ __forceinline__ uint8_t ue8m0_ceil_scale(float amax, float inv_max_val) {
    float s = fmaxf(amax, 1e-30f) * inv_max_val;
    uint32_t bits = __float_as_uint(s);
    int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (exp_u < 0) exp_u = 0;
    if (exp_u > 254) exp_u = 254;
    return static_cast<uint8_t>(exp_u);
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(e) << 23);
}

static inline void build_cos_sin_table(std::vector<float>& table, int max_seq_len,
                                       float base = 160000.0f, float rope_factor = 16.0f,
                                       int original_seq_len = 65536, int beta_fast = 32,
                                       int beta_slow = 1) {
    table.assign((size_t)max_seq_len * ROPE_DIM, 0.0f);
    const float kPi = 3.14159265358979323846f;
    float low = 0.0f, high = (float)(ROPE_DIM - 1);
    if (original_seq_len > 0) {
        auto corr = [&](float rot) {
            return (float)ROPE_DIM * logf((float)original_seq_len / (rot * 2.0f * kPi)) /
                   (2.0f * logf(base));
        };
        low = fmaxf(floorf(corr((float)beta_fast)), 0.0f);
        high = fminf(ceilf(corr((float)beta_slow)), (float)(ROPE_DIM - 1));
    }
    float freq[ROPE_DIM / 2];
    for (int i = 0; i < ROPE_DIM / 2; ++i) {
        float f = 1.0f / powf(base, (float)(2 * i) / (float)ROPE_DIM);
        if (original_seq_len > 0) {
            float ramp = fminf(fmaxf(((float)i - low) / fmaxf(high - low, 1e-3f), 0.0f), 1.0f);
            float smooth = 1.0f - ramp;
            f = (f / rope_factor) * (1.0f - smooth) + f * smooth;
        }
        freq[i] = f;
    }
    for (int pos = 0; pos < max_seq_len; ++pos) {
        float* row = table.data() + (size_t)pos * ROPE_DIM;
        for (int i = 0; i < ROPE_DIM / 2; ++i) {
            float angle = (float)pos * freq[i];
            row[2 * i] = cosf(angle);
            row[2 * i + 1] = sinf(angle);
        }
    }
}


// ===================== Indexer: packed FP4 pages, Higham-certified page pruner =====================

struct alignas(8) PageEnvelope {
    uint16_t max_abs[INDEX_HEAD_DIM];
    float block_scale;
    uint8_t finalized;
    uint8_t pad[3];
};

__device__ __forceinline__ float e2m1_decode(int nib) {
    const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float v = mag[nib & 7];
    return (nib & 8) ? -v : v;
}

__device__ __forceinline__ int e2m1_encode(float v) {
    float a = fabsf(v);
    int q;
    if (a <= 0.25f) q = 0;
    else if (a < 0.75f) q = 1;
    else if (a <= 1.25f) q = 2;
    else if (a < 1.75f) q = 3;
    else if (a <= 2.5f) q = 4;
    else if (a < 3.5f) q = 5;
    else if (a <= 5.0f) q = 6;
    else q = 7;
    return q | (v < 0.f ? 8 : 0);
}

__device__ __forceinline__ uint16_t bf16_up_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t bits = __bfloat16_as_ushort(b);
    if (__bfloat162float(b) < v) bits++;
    return bits;
}

__global__ void k_idx_pack_keys(const float* __restrict__ keys, int N,
                                uint8_t* __restrict__ page_vals,
                                uint8_t* __restrict__ page_scales) {
    const int warp_in_block = threadIdx.x >> 5;
    const int key = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (key >= N) return;
    const int lane = threadIdx.x & 31;
    const int p = key >> 6;
    const int k64 = key & 63;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float val = keys[(size_t)key * INDEX_HEAD_DIM + b * 32 + lane];
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
        const uint8_t sb = ue8m0_ceil_scale(amax, 1.0f / 6.0f);
        const float scale = ue8m0_to_float(sb);
        const int nib = e2m1_encode(val / scale) & 15;
        const int other = __shfl_xor_sync(0xffffffffu, nib, 1);
        if ((lane & 1) == 0) {
            const uint8_t packed = (uint8_t)((nib & 0xf) | ((other & 0xf) << 4));
            page_vals[(size_t)p * IDX_PAGE_VALUE_BYTES + k64 * 64 + b * 16 + (lane >> 1)] = packed;
        }
        if (lane == 0) page_scales[(size_t)p * IDX_PAGE_SCALE_BYTES + k64 * 4 + b] = sb;
    }
}

__global__ void k_idx_build_envelopes(const uint8_t* __restrict__ page_vals,
                                      const uint8_t* __restrict__ page_scales,
                                      PageEnvelope* __restrict__ envs,
                                      int N, int npages) {
    const int p = blockIdx.x;
    if (p >= npages) return;
    const int d = threadIdx.x;
    __shared__ float warp_max[4];
    const int base_key = p * 64;
    const int valid = min(64, N - base_key);
    float mx = 0.f;
    if (d < INDEX_HEAD_DIM) {
        for (int i = 0; i < valid; ++i) {
            const uint8_t by = page_vals[(size_t)p * IDX_PAGE_VALUE_BYTES + i * 64 + (d >> 1)];
            const int nib = (d & 1) ? (by >> 4) : (by & 0xf);
            const float sc = ue8m0_to_float(page_scales[(size_t)p * IDX_PAGE_SCALE_BYTES + i * 4 + (d >> 5)]);
            mx = fmaxf(mx, fabsf(e2m1_decode(nib) * sc));
        }
        envs[p].max_abs[d] = bf16_up_bits(mx);
    }
    float wm = mx;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    const int warp = d >> 5;
    const int lane = d & 31;
    if (lane == 0) warp_max[warp] = wm;
    __syncthreads();
    if (d == 0) {
        float bs = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
        envs[p].block_scale = bs;
        envs[p].finalized = (base_key + 64 <= N) ? 1 : 0;
        envs[p].pad[0] = envs[p].pad[1] = envs[p].pad[2] = 0;
    }
}

__device__ __forceinline__ uint32_t f2ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <class GetKey>
__device__ uint32_t radix_topk_thr(int n, int k, int tid, int nth, GetKey get, int* sh) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int* wh = sh + warp * 256;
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
                if (lane == (__ffs(peers) - 1)) wh[b] += __popc(peers);
            }
            __syncwarp();
        }
        __syncthreads();
        for (int b = tid; b < 256; b += nth) sh[b] = sh[b] + sh[256 + b] + sh[512 + b] + sh[768 + b];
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
            // Finish every lane's histogram reads before lane 0 reuses bins 0 and 1.
            __syncwarp();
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

template <bool USE_REJECT>
__global__ __launch_bounds__(256)
void k_idx_score_pages(const __nv_bfloat16* __restrict__ q,
                       const float* __restrict__ w,
                       const uint8_t* __restrict__ page_vals,
                       const uint8_t* __restrict__ page_scales,
                       const uint8_t* __restrict__ reject,
                       float* __restrict__ scores,
                       int Mq, int N, int npages,
                       int page_begin, int page_end) {
    const int lr0 = blockIdx.x * 4;
    if (lr0 >= Mq) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qm = warp >> 1;
    const int qhalf = warp & 1;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int lr = lr0 + qm;
    const bool row_valid = lr < Mq;
    const int h0 = qhalf * 16 + group;
    const int h1 = h0 + 8;

    uint32_t a_reg[8][4];
    float w0 = 0.f, w1 = 0.f;
    if (row_valid) {
        const __nv_bfloat16* qr = q + (size_t)lr * INDEX_HEADS * INDEX_HEAD_DIM;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int koff = ki * 16 + t4 * 2;
            a_reg[ki][0] = __ldg(reinterpret_cast<const uint32_t*>(qr + h0 * INDEX_HEAD_DIM + koff));
            a_reg[ki][1] = __ldg(reinterpret_cast<const uint32_t*>(qr + h1 * INDEX_HEAD_DIM + koff));
            a_reg[ki][2] = __ldg(reinterpret_cast<const uint32_t*>(qr + h0 * INDEX_HEAD_DIM + koff + 8));
            a_reg[ki][3] = __ldg(reinterpret_cast<const uint32_t*>(qr + h1 * INDEX_HEAD_DIM + koff + 8));
        }
        w0 = w[(size_t)lr * INDEX_HEADS + h0];
        w1 = w[(size_t)lr * INDEX_HEADS + h1];
    }

    constexpr int K_STRIDE = 136;
    __shared__ __align__(16) __nv_bfloat16 s_ik[32 * K_STRIDE];
    __shared__ float s_partial[4][32];

    for (int p = page_begin + (int)blockIdx.y; p < page_end; p += (int)gridDim.y) {
        bool row_active = row_valid;
        if constexpr (USE_REJECT) {
            if (row_valid && reject[(size_t)lr * npages + p]) row_active = false;
        }
        int any_active;
        if constexpr (USE_REJECT) any_active = __syncthreads_or((int)row_active);
        else any_active = 1;
        if (!any_active) continue;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int krow = tid >> 3;
            const int sub = tid & 7;
            const int b = sub >> 1;
            const int hb = sub & 1;
            const int dims_base = b * 32 + hb * 16;
            const int k64 = half * 32 + krow;
            const int gkey = p * 64 + k64;
            uint32_t outw[8];
            if (gkey < N) {
                const uint8_t* vptr = page_vals + (size_t)p * IDX_PAGE_VALUE_BYTES + k64 * 64 + b * 16 + hb * 8;
                const uint8_t sb = page_scales[(size_t)p * IDX_PAGE_SCALE_BYTES + k64 * 4 + b];
                const float sc = ue8m0_to_float(sb);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint8_t by = vptr[i];
                    const float lo = e2m1_decode(by & 0xf) * sc;
                    const float hi = e2m1_decode(by >> 4) * sc;
                    const uint32_t blo = __bfloat16_as_ushort(__float2bfloat16_rn(lo));
                    const uint32_t bhi = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
                    outw[i] = blo | (bhi << 16);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) outw[i] = 0;
            }
            __nv_bfloat16* dst = s_ik + krow * K_STRIDE + dims_base;
            *reinterpret_cast<uint4*>(dst) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
            __syncthreads();

            float sc0[4], sc1[4];
            if (row_active) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    const int kb_row = nt * 8 + group;
                    #pragma unroll
                    for (int ki = 0; ki < 8; ++ki) {
                        const int koff = ki * 16 + t4 * 2;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_ik + kb_row * K_STRIDE + koff);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_ik + kb_row * K_STRIDE + koff + 8);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                            : "r"(a_reg[ki][0]), "r"(a_reg[ki][1]), "r"(a_reg[ki][2]), "r"(a_reg[ki][3]),
                              "r"(b0), "r"(b1));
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
                        s_partial[qm][nt * 8 + t4 * 2] = c0;
                        s_partial[qm][nt * 8 + t4 * 2 + 1] = c1;
                    }
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) { sc0[nt] = 0.f; sc1[nt] = 0.f; }
            }
            __syncthreads();

            if (qhalf == 0 && row_active && group == 0) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c = nt * 8 + t4 * 2;
                    const int g0 = p * 64 + half * 32 + c;
                    if (g0 < N) scores[(size_t)lr * N + g0] = sc0[nt] + s_partial[qm][c];
                    if (g0 + 1 < N) scores[(size_t)lr * N + g0 + 1] = sc1[nt] + s_partial[qm][c + 1];
                }
            }
            __syncthreads();
        }
    }
}

__global__ void k_idx_seed_threshold(const float* __restrict__ scores,
                                     uint32_t* __restrict__ thr_out,
                                     int Mq, int N, int seed_start, int topk) {
    const int row = blockIdx.x;
    if (row >= Mq) return;
    const int tid = threadIdx.x;
    const int n = N - seed_start;
    const int k = min(topk, n);
    __shared__ int hist[4 * 256];
    struct Key {
        const float* p;
        __device__ uint32_t operator()(int i) const { return f2ord(p[i]); }
    } key{scores + (size_t)row * N + seed_start};
    const uint32_t thr = radix_topk_thr(n, k, tid, 128, key, hist);
    if (tid == 0) thr_out[row] = thr;
}

__global__ void k_idx_screen_pages(const __nv_bfloat16* __restrict__ q,
                                   const float* __restrict__ w,
                                   const PageEnvelope* __restrict__ envs,
                                   const uint32_t* __restrict__ thr,
                                   uint8_t* __restrict__ reject,
                                   int Mq, int npages, int page_limit) {
    const int row = blockIdx.x;
    if (row >= Mq) return;
    const int tid = threadIdx.x;
    __shared__ float s_qeff[INDEX_HEAD_DIM];
    float acc = 0.f;
    for (int h = 0; h < INDEX_HEADS; ++h) {
        const float qv = __bfloat162float(q[((size_t)row * INDEX_HEADS + h) * INDEX_HEAD_DIM + tid]);
        const float wp = fmaxf(w[(size_t)row * INDEX_HEADS + h], 0.f);
        acc = __fmaf_ru(wp, fabsf(qv), acc);
    }
    s_qeff[tid] = acc;
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr double hi_u = 0x1p-24;
    constexpr double hi_gamma = 512.0 * hi_u / (1.0 - 512.0 * hi_u);
    const float gmul = (float)(1.0 + hi_gamma);
    const uint32_t tr = thr[row];
    const float inf = __int_as_float(0x7f800000);
    for (int p = warp; p < page_limit; p += 4) {
        float bnd = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            const float qd = s_qeff[d];
            const float km = __bfloat162float(__ushort_as_bfloat16(envs[p].max_abs[d]));
            bnd = __fmaf_ru(qd, km, bnd);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            bnd = __fadd_ru(bnd, __shfl_xor_sync(0xffffffffu, bnd, off));
        bnd = __fmul_ru(bnd, gmul);
        bnd = __uint_as_float(__float_as_uint(bnd) + 1u);
        const bool fin = envs[p].finalized != 0;
        const bool skip = fin && (f2ord(bnd) < tr);
        if (lane == 0) reject[(size_t)row * npages + p] = skip ? 1 : 0;
    }
}

__device__ __forceinline__ int ordered_slot_idx(bool flag, int* warp_counts, int& count) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned mask = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) warp_counts[warp] = __popc(mask);
    __syncthreads();
    int slot = count + __popc(mask & ((1u << lane) - 1u));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int n = warp_counts[i];
        if (i < warp) slot += n;
        count += n;
    }
    __syncthreads();
    return slot;
}

__global__ void k_idx_topk(const float* __restrict__ scores,
                           const uint8_t* __restrict__ reject,
                           int32_t* __restrict__ topk_out,
                           int Mq, int N, int npages) {
    const int row = blockIdx.x;
    if (row >= Mq) return;
    const int tid = threadIdx.x;
    const float* sc = scores + (size_t)row * N;
    const uint8_t* rej = reject ? reject + (size_t)row * npages : nullptr;
    const bool use_rej = reject != nullptr;
    struct Key {
        const float* sc;
        const uint8_t* rej;
        bool use;
        __device__ uint32_t operator()(int g) const {
            if (use && rej[g >> 6]) return 0u;
            return f2ord(sc[g]);
        }
    } key{sc, rej, use_rej};

    int local = 0;
    for (int g = tid; g < N; g += 128) {
        if (!use_rej || !rej[g >> 6]) ++local;
    }
    __shared__ int s_valid;
    if (tid == 0) s_valid = 0;
    __syncthreads();
    if (local) atomicAdd(&s_valid, local);
    __syncthreads();
    const int valid = s_valid;
    const int k = valid < INDEX_TOPK ? valid : INDEX_TOPK;
    int32_t* out = topk_out + (size_t)row * INDEX_TOPK;
    if (k <= 0) {
        for (int i = tid; i < INDEX_TOPK; i += 128) out[i] = -1;
        return;
    }
    __shared__ int hist[4 * 256];
    __shared__ int s_slot;
    __shared__ int s_eqpref[129];
    const uint32_t thr = radix_topk_thr(N, k, tid, 128, key, hist);
    if (tid == 0) s_slot = 0;
    const int chunk = (N + 127) / 128;
    const int beg = tid * chunk;
    const int end = min(N, beg + chunk);
    int cgt = 0, ceq = 0;
    for (int g = beg; g < end; ++g) {
        const uint32_t kk = key(g);
        if (kk == 0u) continue;
        if (kk > thr) ++cgt;
        else if (kk == thr) ++ceq;
    }
    s_eqpref[tid] = ceq;
    __syncthreads();
    if (tid == 0) {
        int pe = 0;
        for (int i = 0; i < 128; ++i) { const int c = s_eqpref[i]; s_eqpref[i] = pe; pe += c; }
        s_eqpref[128] = pe;
    }
    __syncthreads();
    const int total_eq = s_eqpref[128];
    // total_gt = number of keys with kk > thr; computed from k and total_eq? Not if valid>k. Count via atomic-free ballot block reduce:
    __shared__ int s_total_gt;
    if (tid == 0) s_total_gt = 0;
    __syncthreads();
    // count total gt using warp reduce of per-thread cgt
    {
        int v = cgt;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0 && v) atomicAdd(&s_total_gt, v);
    }
    __syncthreads();
    const int total_gt = s_total_gt;
    const int need_ties = (k > total_gt) ? (k - total_gt) : 0;
    const int before_ties = s_eqpref[tid];
    (void)total_eq;
    int my_ties = 0;
    for (int g = beg; g < end; ++g) {
        const uint32_t kk = key(g);
        if (kk == 0u) continue;
        if (kk > thr) {
            const int slot = atomicAdd(&s_slot, 1);
            if (slot < k) out[slot] = g;
        } else if (kk == thr) {
            if (before_ties + my_ties < need_ties) {
                const int slot = atomicAdd(&s_slot, 1);
                if (slot < k) out[slot] = g;
            }
            ++my_ties;
        }
    }
    __syncthreads();
    constexpr int SENT = 0x7fffffff;
    __shared__ int s_sort[INDEX_TOPK];
    for (int i = tid; i < k; i += 128) s_sort[i] = out[i];
    for (int i = k + tid; i < INDEX_TOPK; i += 128) s_sort[i] = SENT;
    __syncthreads();
    for (int size = 2; size <= INDEX_TOPK; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < INDEX_TOPK; i += 128) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool asc = ((i & size) == 0);
                    const int a = s_sort[i], b = s_sort[j];
                    if ((a > b) == asc) { s_sort[i] = b; s_sort[j] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < INDEX_TOPK; i += 128) {
        const int v = s_sort[i];
        out[i] = (v == SENT) ? -1 : v;
    }
}

static inline void idx_pack_keys_launch(const float* keys, int N, uint8_t* page_vals,
                                        uint8_t* page_scales, cudaStream_t s) {
    const int warps = 8;
    const int blocks = (N + warps - 1) / warps;
    k_idx_pack_keys<<<blocks, 256, 0, s>>>(keys, N, page_vals, page_scales);
}

static inline void idx_build_envelopes_launch(const uint8_t* page_vals, const uint8_t* page_scales,
                                              PageEnvelope* envs, int N, int npages, cudaStream_t s) {
    k_idx_build_envelopes<<<npages, 128, 0, s>>>(page_vals, page_scales, envs, N, npages);
}

template<bool USE_REJECT>
static inline void idx_score_pages_launch(const __nv_bfloat16* q, const float* w,
                                          const uint8_t* page_vals, const uint8_t* page_scales,
                                          const uint8_t* reject, float* scores,
                                          int Mq, int N, int npages,
                                          int page_begin, int page_end,
                                          int grid_y, cudaStream_t s) {
    dim3 g((Mq + 3) / 4, grid_y);
    k_idx_score_pages<USE_REJECT><<<g, 256, 0, s>>>(
        q, w, page_vals, page_scales, reject, scores, Mq, N, npages, page_begin, page_end);
}

static inline void idx_seed_threshold_launch(const float* scores, uint32_t* thr,
                                             int Mq, int N, int seed_start, int topk, cudaStream_t s) {
    k_idx_seed_threshold<<<Mq, 128, 0, s>>>(scores, thr, Mq, N, seed_start, topk);
}

static inline void idx_screen_pages_launch(const __nv_bfloat16* q, const float* w,
                                           const PageEnvelope* envs, const uint32_t* thr,
                                           uint8_t* reject, int Mq, int npages, int page_limit,
                                           cudaStream_t s) {
    k_idx_screen_pages<<<Mq, 128, 0, s>>>(q, w, envs, thr, reject, Mq, npages, page_limit);
}

static inline void idx_topk_launch(const float* scores, const uint8_t* reject,
                                   int32_t* topk_out, int Mq, int N, int npages, cudaStream_t s) {
    k_idx_topk<<<Mq, 128, 0, s>>>(scores, reject, topk_out, Mq, N, npages);
}

}  // namespace tp4fast
