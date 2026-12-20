#pragma once
// ALDRISE DSV41 V2: native MXFP4 (E2M1 x E2M1 m16n8k64) Higham CSA2
// indexer for V2 token-owner SP-64 prefill. The scoring core reuses the
// Module 2 packed-key/query layout and MMA reduction tree in compact.cuh.
#include "dsv41_aldrise.cuh"
#include "higham_csa2.cuh"
#include "compact.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace aldrise_dsv41 {
namespace v2_idx {

static constexpr int XML_MAX_KEYS = 1048576; // hard TP4 context ceiling (1M)
static constexpr int XML_MAX_PAGES = XML_MAX_KEYS / 64;
// Below this visible-key count the original shared-memory kernels fit inside
// GB10's 99 KiB opt-in dynamic shared memory budget. Above it, the host
// engages optional global scratch buffers (zero extra shared memory).
static constexpr int XML_SHARED_KEY_LIMIT = 180224;
static constexpr int NSA_SEED = 2048;
static constexpr int NSA_PAGE = 64;
static constexpr int XML_CANDIDATE_LIMIT = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE;
static constexpr uint32_t XML_REJECT_ORD = 0x00800000u; // f2ord(-FLT_MAX)
static constexpr int XML_BUCKET_BINS = 8192;
static constexpr int XML_BUCKET_CAP = 8192;
static constexpr int XML_SEL_WORDS = (XML_MAX_KEYS * 2 + 31) / 32;
static constexpr int XML_ACT_CAP = 2048;

template <int BINS>
__device__ __forceinline__ void xml_find_bin(const int* hist, int k, int tid, int* out) {
    if (tid < 32) {
        const int lane = tid;
        constexpr int PER = BINS / 32;
        const int lo = BINS - (lane + 1) * PER;
        int sum = 0;
        for (int i = 0; i < PER; ++i) sum += hist[lo + i];
        int incl = sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int u = __shfl_up_sync(~0u, incl, off);
            if (lane >= off) incl += u;
        }
        const int before = incl - sum;
        if (before < k && k <= incl) {
            int cum = before, chosen = -1;
            for (int i = PER - 1; i >= 0; --i) {
                const int idx = lo + i;
                const int c = hist[idx];
                if (cum + c >= k) {
                    chosen = idx;
                    break;
                }
                cum += c;
            }
            out[0] = chosen;
            out[1] = cum;
            out[2] = hist[chosen];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ int xml_block_sum(int v, int tid, int nth, int* sh) {
    const int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        for (int w = 0; w < (nth >> 5); ++w) s += sh[w];
        sh[0] = s;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ uint32_t xml_bucket_thr(const uint32_t* keys, int n, int need, int tid,
                                                   int nth, int* sh, int* out) {
    uint32_t prefix = 0u, mask = 0u;
    int rem = need;
    const int lane = tid & 31;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nth) sh[i] = 0;
        __syncthreads();
        for (int base = 0; base < n; base += nth) {
            const int i = base + tid;
            bool ok = i < n;
            uint32_t k = ok ? keys[i] : 0u;
            ok = ok && ((k & mask) == prefix);
            const unsigned vm = __ballot_sync(~0u, ok);
            if (ok) {
                const int bin = (k >> shift) & 255;
                const unsigned peers = __match_any_sync(vm, bin);
                if (lane == __ffs((int)peers) - 1) atomicAdd(&sh[bin], __popc(peers));
            }
        }
        __syncthreads();
        xml_find_bin<256>(sh, rem, tid, out);
        const int b = out[0];
        const int cum = out[1];
        prefix |= (uint32_t)b << shift;
        mask |= 0xffu << shift;
        rem -= cum;
    }
    return prefix;
}

template <class F>
__device__ __forceinline__ void xml_for_keys(const float* __restrict__ sc, int vis, int tid,
                                             int nth, bool use_mask,
                                             const uint8_t* __restrict__ cm, int nb, bool screen,
                                             const uint8_t* __restrict__ rej, int page_lim,
                                             bool skip_rej, F&& fn) {
    if (use_mask) {
        for (int b = tid; b < nb; b += nth) {
            if (!cm[b]) continue;
            const int g0 = b * CANDIDATE_BLOCK_SIZE;
            const int g1 = min(g0 + CANDIDATE_BLOCK_SIZE, vis);
            for (int g = g0; g < g1; ++g) {
                uint32_t ord = tp4fast::f2ord(__ldg(sc + g));
                if (screen) {
                    const int page = g >> 6;
                    if (page < page_lim && rej[page]) {
                        if (skip_rej) continue;
                        ord = XML_REJECT_ORD;
                    }
                }
                if (ord) fn(g, ord);
            }
        }
        return;
    }
    for (int g = tid; g < vis; g += nth) {
        uint32_t ord = tp4fast::f2ord(__ldg(sc + g));
        if (screen) {
            const int page = g >> 6;
            if (page < page_lim && rej[page]) {
                if (skip_rej) continue;
                ord = XML_REJECT_ORD;
            }
        }
        if (ord) fn(g, ord);
    }
}

struct XmlOrdKey {
    const uint32_t* p;
    __device__ uint32_t operator()(int i) const { return p[i]; }
};

__device__ __forceinline__ float xml_heads_sum(float x) {
    const float x4 = __shfl_xor_sync(~0u, x, 16);
    const float x2 = __shfl_xor_sync(~0u, x, 8);
    const float x6 = __shfl_xor_sync(~0u, x, 24);
    const float x1 = __shfl_xor_sync(~0u, x, 4);
    const float x5 = __shfl_xor_sync(~0u, x, 20);
    const float x3 = __shfl_xor_sync(~0u, x, 12);
    const float x7 = __shfl_xor_sync(~0u, x, 28);
    return ((x + x4) + (x2 + x6)) + ((x1 + x5) + (x3 + x7));
}

__device__ __forceinline__ uint8_t ue8m0_byte_ceil(float amax) {
    // Matches nsa_ue8m0_ceil_scale's exponent rule: amax/6 rounded up to
    // a power of two, encoded as biased UE8M0 byte 1..254.
    float r = amax * (1.0f / 6.0f);
    uint32_t bits = __float_as_uint(r);
    int e = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    return static_cast<uint8_t>(e);
}

// Pack BF16 index keys (already on the E2M1 grid) into the Module 2
// per-key [4 blocks][16 bytes] layout and 4 UE8M0 block scales per key.
__global__ void mxfp4_pack_bf16_keys(const __nv_bfloat16* __restrict__ ik, int nvalid,
                                     int nkeys, uint8_t* __restrict__ vals,
                                     uint32_t* __restrict__ ks) {
    const int key = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (key >= nkeys) return;
    const int lane = threadIdx.x & 31;
    if (key >= nvalid) {
        if (lane < 16) reinterpret_cast<uint32_t*>(vals + (size_t)key * 64)[lane] = 0u;
        if (lane == 0) ks[key] = 0u;
        return;
    }
    const __nv_bfloat16* row = ik + (size_t)key * INDEX_HEAD_DIM;
    uint32_t sw = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float val = __bfloat162float(row[b * 32 + lane]);
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
        const uint8_t sb = ue8m0_byte_ceil(amax);
        const float scale = tp4fast::ue8m0_to_float(sb);
        const int nib = tp4fast::e2m1_encode(val / scale) & 15;
        const int other = __shfl_xor_sync(0xffffffffu, nib, 1);
        if ((lane & 1) == 0)
            vals[(size_t)key * 64 + b * 16 + (lane >> 1)] =
                (uint8_t)((nib & 15) | ((other & 15) << 4));
        if (lane == 0) sw |= uint32_t(sb) << (8 * b);
    }
    if (lane == 0) ks[key] = sw;
}

// Bounds-checked copy of compact.cuh tile_queries (identical math/layout).
__global__ void mxfp4_tile_queries(const __nv_bfloat16* __restrict__ q, uint4* __restrict__ data,
                                   unsigned* __restrict__ scale, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * 128) return;
    int off = i % 4;
    unsigned v[4], s = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint4 z = reinterpret_cast<const uint4*>(q)[(i / 4) * 16 + 4 * j + off];
        float x[8], a = 1.e-30f;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            x[t] = float(reinterpret_cast<__nv_bfloat16*>(&z)[t]);
            a = fmaxf(a, fabsf(x[t]));
        }
        a = fmaxf(a, __shfl_xor_sync(~0u, a, 1));
        a = fmaxf(a, __shfl_xor_sync(~0u, a, 2));
        unsigned e = tp4fast::ue8m0_ceil_scale(a, 1.f / 6.f);
        s |= e << (j * 8);
        float inv = __uint_as_float((254 - e) << 23);
        v[j] = 0;
        #pragma unroll
        for (int t = 0; t < 8; t++) v[j] |= unsigned(tp4fast::e2m1_encode(x[t] * inv)) << (4 * t);
    }
    data[i] = make_uint4(v[0], v[1], v[2], v[3]);
    if (!off) scale[i / 4] = s;
}

// MODE 0: score every page [0, ceil(vis/64)).
// MODE 1: score seed pages [seed_start/64, ceil(vis/64)).
// MODE 2: score old pages [0, seed_start/64) skipping rejected pages.
template <int MODE>
__global__ __launch_bounds__(128) void mxfp4_score_rows(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, const uint8_t* __restrict__ reject, int reject_stride,
    float* __restrict__ scores, int r0, int tile_rows, V2RowPos rp, int ratio,
    int max_seq, int pitch) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= tile_rows) return;
    const int lane = threadIdx.x % 32, a = lane / 4, b = lane % 4;
    const int pr = r0 + r;
    const int pos = rp.pos(pr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK) return;
    int first_vis_group = (rp.group_pos(pr) + 1) / ratio;
    if (first_vis_group > max_seq) first_vis_group = max_seq;
    const int seed_start = first_vis_group > NSA_SEED
                               ? ((first_vis_group - NSA_SEED) / NSA_PAGE) * NSA_PAGE
                               : 0;

    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        int base = r * 32 + j * 16 + a;
        uint4 x = q[base * 4 + b], y = q[(base + 8) * 4 + b];
        qa[j][0] = make_uint4(x.x, y.x, x.y, y.y);
        qa[j][1] = make_uint4(x.z, y.z, x.w, y.w);
        sa[j] = qs[base + (b & 1) * 8];
        w[j][0] = weights[base];
        w[j][1] = weights[base + 8];
    }
    auto page = [&](int p) {
        float val[2][8][2];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int key = p * 64 + 8 * i + a;
            uint4 k = keys[key * 4 + b];
            unsigned scale = ks[key];
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                float d[4] = {};
                sp64::index::mx4<0>(d, qa[j][0], make_uint2(k.x, k.y), sa[j], scale);
                sp64::index::mx4<2>(d, qa[j][1], make_uint2(k.z, k.w), sa[j], scale);
                #pragma unroll
                for (int l = 0; l < 2; l++)
                    val[j][i][l] = w[j][0] * fmaxf(d[l], 0.f) + w[j][1] * fmaxf(d[l + 2], 0.f);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                #pragma unroll
                for (int i = 0; i < off; i++) {
                    #pragma unroll
                    for (int l = 0; l < 2; l++) {
                        float x = val[j][i][l], y = val[j][i + off][l];
                        float other = __shfl_xor_sync(~0u, (a & off) ? x : y, off * 4);
                        val[j][i][l] = ((a & off) ? y : x) + other;
                    }
                }
            }
        }
        int g = p * 64 + lane * 2;
        float v0 = val[0][0][0] + val[1][0][0];
        float v1 = val[0][0][1] + val[1][0][1];
        float* out = scores + (size_t)r * pitch + g;
        if (g < vis) out[0] = v0;
        if (g + 1 < vis) out[1] = v1;
    };
    if constexpr (MODE == 0) {
        const int page_hi = (vis + 63) / 64;
        for (int p = blockIdx.y; p < page_hi; p += gridDim.y) page(p);
    } else if constexpr (MODE == 1) {
        const int page_lo = seed_start / 64, page_hi = (vis + 63) / 64;
        for (int p = page_lo + blockIdx.y; p < page_hi; p += gridDim.y) page(p);
    } else {
        const int page_hi = seed_start / 64;
        for (int pg = blockIdx.y; pg * 32 < page_hi; pg += gridDim.y) {
            int p = pg * 32 + lane;
            unsigned mask = __ballot_sync(~0u, p < page_hi && !reject[(size_t)r * reject_stride + p]);
            while (mask) {
                page(pg * 32 + __ffs((int)mask) - 1);
                mask &= mask - 1;
            }
        }
    }
}

// Later masked layer: score only candidate blocks (8 keys per block).
// PHASE 0 = seed pages [page_lim, page_hi), PHASE 1 = old pages [0, page_lim)
// skipping rejected pages, PHASE 2 = all pages (no screen).
template <int PHASE>
__global__ __launch_bounds__(128) void mxfp4_score_rows_masked(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, const uint8_t* __restrict__ cand_mask, int mask_bytes,
    const uint8_t* __restrict__ reject, int reject_stride, float* __restrict__ scores,
    int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq, int pitch) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= tile_rows) return;
    const int lane = threadIdx.x % 32, a = lane / 4, b = lane % 4;
    const int pr = r0 + r;
    const int pos = rp.pos(pr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK) return;
    int first_vis_group = (rp.group_pos(pr) + 1) / ratio;
    if (first_vis_group > max_seq) first_vis_group = max_seq;
    const int seed_start = first_vis_group > NSA_SEED
                               ? ((first_vis_group - NSA_SEED) / NSA_PAGE) * NSA_PAGE
                               : 0;
    const int page_lim = seed_start / 64;
    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        int base = r * 32 + j * 16 + a;
        uint4 x = q[base * 4 + b], y = q[(base + 8) * 4 + b];
        qa[j][0] = make_uint4(x.x, y.x, x.y, y.y);
        qa[j][1] = make_uint4(x.z, y.z, x.w, y.w);
        sa[j] = qs[base + (b & 1) * 8];
        w[j][0] = weights[base];
        w[j][1] = weights[base + 8];
    }
    const uint8_t* cm = cand_mask + (size_t)rp.mask_row(pr) * mask_bytes;
    const uint8_t* rj = reject ? reject + (size_t)r * reject_stride : nullptr;
    float* out = scores + (size_t)r * pitch;
    const int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    const int page_hi = (vis + 63) / 64;
    for (int p = (PHASE == 0 ? page_lim : 0) + blockIdx.y; p < (PHASE == 1 ? page_lim : page_hi);
         p += gridDim.y) {
        if (PHASE == 1 && rj && rj[p]) continue;
        if (p * 8 + 8 <= nb) {
            if (reinterpret_cast<const uint64_t*>(cm)[p] == 0ull) continue;
        }
        unsigned act = 0u;
        if (lane < 8) {
            const int blk = p * 8 + lane;
            if (blk < nb && cm[blk]) act = 1u;
        }
        act = __ballot_sync(~0u, act != 0u);
        while (act) {
            const int i = __ffs((int)act) - 1;
            act &= act - 1;
            const int key = p * 64 + 8 * i + a;
            const uint4 k = keys[key * 4 + b];
            const unsigned scale = ks[key];
            float x[2][2];
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                float d[4] = {};
                sp64::index::mx4<0>(d, qa[j][0], make_uint2(k.x, k.y), sa[j], scale);
                sp64::index::mx4<2>(d, qa[j][1], make_uint2(k.z, k.w), sa[j], scale);
                #pragma unroll
                for (int l = 0; l < 2; l++)
                    x[j][l] = w[j][0] * fmaxf(d[l], 0.f) + w[j][1] * fmaxf(d[l + 2], 0.f);
            }
            float tot[2];
            #pragma unroll
            for (int l = 0; l < 2; l++)
                tot[l] = xml_heads_sum(x[0][l]) + xml_heads_sum(x[1][l]);
            if (a == i) {
                int g = p * 64 + lane * 2;
                if (g < vis) out[g] = tot[0];
                if (g + 1 < vis) out[g + 1] = tot[1];
            }
        }
    }
}

__global__ __launch_bounds__(128) void mxfp4_build_envelopes(
    const __nv_bfloat16* __restrict__ ik, tp4fast::PageEnvelope* __restrict__ env, int committed) {
    const int p = blockIdx.x, d = threadIdx.x;
    const int first = p * 64;
    int mx = 0;
    const bool closed = first + 64 <= committed;
    if (closed) {
        #pragma unroll 4
        for (int i = 0; i < 64; ++i) {
            unsigned v = __bfloat16_as_ushort(ik[(size_t)(first + i) * INDEX_HEAD_DIM + d]) & 32767u;
            if ((int)v > mx) mx = (int)v;
        }
    }
    env[p].max_abs[d] = uint16_t(mx);
    if (d == 0) {
        env[p].block_scale = 0.f;
        env[p].finalized = closed ? 1 : 0;
        env[p].pad[0] = env[p].pad[1] = env[p].pad[2] = 0;
    }
}

__global__ __launch_bounds__(128) void mxfp4_seed_threshold(
    const float* __restrict__ scores, int pitch, const uint8_t* __restrict__ cand_mask,
    int mask_bytes, unsigned* __restrict__ thr_out, int r0, int tile_rows, V2RowPos rp,
    int ratio, int max_seq, bool later, bool source, int seed_n) {
    const int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    const int tid = threadIdx.x;
    const int pr = r0 + lr;
    const int pos = rp.pos(pr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int first_vis_group = (rp.group_pos(pr) + 1) / ratio;
    if (first_vis_group > max_seq) first_vis_group = max_seq;
    const int seed_start = first_vis_group > NSA_SEED
                               ? ((first_vis_group - NSA_SEED) / NSA_PAGE) * NSA_PAGE
                               : 0;
    const int sn = seed_n > 0 ? seed_n : NSA_SEED;
    if (seed_n > 0) {
        if (vis <= sn + INDEX_TOPK) {
            if (tid == 0) thr_out[lr] = 0u;
            return;
        }
    } else if (seed_start < NSA_PAGE) {
        if (tid == 0) thr_out[lr] = 0u;
        return;
    }
    const bool use_mask = later && !source && ratio == 1 && max_seq > XML_CANDIDATE_LIMIT &&
                          vis > XML_CANDIDATE_LIMIT;
    struct Key {
        const float* sc;
        const uint8_t* cm;
        int first;
        bool use;
        __device__ uint32_t operator()(int i) const {
            int g = first + i;
            if (use && !cm[g / CANDIDATE_BLOCK_SIZE]) return 0u;
            return tp4fast::f2ord(sc[g]);
        }
    } key{scores + (size_t)lr * pitch,
          cand_mask + (size_t)rp.mask_row(pr) * mask_bytes, vis - sn, use_mask};
    __shared__ int hist[4 * 256];
    const uint32_t thr = tp4fast::radix_topk_thr(sn, INDEX_TOPK, tid, 128, key, hist);
    if (tid == 0) thr_out[lr] = thr;
}

// Four-row Higham CSA2 page screen with the engine's exact directed
// rounding and envelope contraction order.
__global__ __launch_bounds__(128) void mxfp4_screen_rows(
    const __nv_bfloat16* __restrict__ q, const float* __restrict__ w,
    const tp4fast::PageEnvelope* __restrict__ env, const unsigned* __restrict__ thr,
    uint8_t* __restrict__ reject, int r0, int tile_rows, V2RowPos rp, int ratio,
    int max_seq, int reject_stride) {
    const int rbase = blockIdx.x * 4;
    if (rbase >= tile_rows) return;
    const int t = threadIdx.x, l = t % 32;
    const int pr_first = r0 + rbase;
    int first_vis_group = (rp.group_pos(pr_first) + 1) / ratio;
    if (first_vis_group > max_seq) first_vis_group = max_seq;
    const int seed_start = first_vis_group > NSA_SEED
                               ? ((first_vis_group - NSA_SEED) / NSA_PAGE) * NSA_PAGE
                               : 0;
    const int limit = seed_start / NSA_PAGE;
    if (!limit) return;
    __shared__ float s[4][128];
    int lr_eff[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int lr = rbase + i;
        lr_eff[i] = lr < tile_rows ? lr : (tile_rows - 1);
    }
    float dot[4] = {};
    #pragma unroll 4
    for (int h = 0; h < 32; h++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float v = float(q[((size_t)lr_eff[i] * 32 + h) * 128 + t]);
            dot[i] = __fmaf_ru(fmaxf(w[(size_t)lr_eff[i] * 32 + h], 0.f), fabsf(v), dot[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) s[i][t] = dot[i];
    __syncthreads();
    float eff[4][4];
    unsigned cut[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        cut[i] = thr[lr_eff[i]];
        #pragma unroll
        for (int j = 0; j < 4; j++) eff[i][j] = s[i][l + 32 * j];
    }
    constexpr double u = 0x1p-24;
    constexpr float margin = float(1. + 512. * u / (1. - 512. * u));
    #pragma unroll 2
    for (int p = t / 32; p < limit; p += 4) {
        float b[4] = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float k = float(__ushort_as_bfloat16(env[p].max_abs[l + 32 * j]));
            #pragma unroll
            for (int i = 0; i < 4; i++) b[i] = __fmaf_ru(eff[i][j], k, b[i]);
        }
        #pragma unroll
        for (int off = 16; off; off >>= 1) {
            #pragma unroll
            for (int i = 0; i < 4; i++) b[i] = __fadd_ru(b[i], __shfl_xor_sync(~0u, b[i], off));
        }
        if (!l) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int lr = rbase + i;
                if (lr >= tile_rows) continue;
                float bound = __uint_as_float(__float_as_uint(__fmul_ru(b[i], margin)) + 1u);
                reject[(size_t)lr * reject_stride + p] =
                    (env[p].finalized && tp4fast::f2ord(bound) < cut[i]) ? 1 : 0;
            }
        }
    }
}

__device__ __forceinline__ int xml_ordered_slot(bool flag, int* warp_counts, int& count) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
    const unsigned mask = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) warp_counts[warp] = __popc(mask);
    __syncthreads();
    int slot = count + __popc(mask & ((1u << lane) - 1u));
    for (int i = 0; i < nw; ++i) {
        const int n = warp_counts[i];
        if (i < warp) slot += n;
        count += n;
    }
    __syncthreads();
    return slot;
}

__global__ __launch_bounds__(256) void mxfp4_candidate_mask(
    const float* __restrict__ scores, int pitch, uint8_t* __restrict__ cmask, int mask_bytes,
    int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq, int cap_blocks,
    uint32_t* __restrict__ bkey_glob = nullptr, int bkey_stride = 0) {
    extern __shared__ unsigned char dyn[];
    const int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int pr = r0 + lr;
    const int pos = rp.pos(pr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    const int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    if (vis <= 0 || nb <= CANDIDATE_TOPK_BLOCKS) return;
    const float* sc = scores + (size_t)lr * pitch;
    uint8_t* cm = cmask + (size_t)pr * mask_bytes;
    uint32_t* bkey = bkey_glob
        ? (bkey_glob + (size_t)lr * (size_t)bkey_stride)
        : reinterpret_cast<uint32_t*>(dyn);
    const bool sc_al16 = (reinterpret_cast<uintptr_t>(sc) & 15u) == 0u;
    int* sh = reinterpret_cast<int*>(dyn + (bkey_glob
        ? 0
        : ((((size_t)cap_blocks * 4) + 15) & ~(size_t)15)));
    __shared__ int binout[4];
    for (int b = tid; b < nb; b += nth) {
        uint32_t key;
        if (b == nb - 1) {
            key = 0xffffffffu;
        } else if (sc_al16) {
            const float4* p4 = reinterpret_cast<const float4*>(sc + b * CANDIDATE_BLOCK_SIZE);
            const float4 a0 = __ldg(p4);
            const float4 a1 = __ldg(p4 + 1);
            float m0 = fmaxf(fmaxf(a0.x, a0.y), fmaxf(a0.z, a0.w));
            float m1 = fmaxf(fmaxf(a1.x, a1.y), fmaxf(a1.z, a1.w));
            key = tp4fast::f2ord(fmaxf(m0, m1));
        } else {
            const float* p = sc + b * CANDIDATE_BLOCK_SIZE;
            float v[CANDIDATE_BLOCK_SIZE];
            #pragma unroll
            for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) v[i] = __ldg(p + i);
            float m0 = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
            float m1 = fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7]));
            key = tp4fast::f2ord(fmaxf(m0, m1));
        }
        bkey[b] = key;
    }
    __syncthreads();
    const uint32_t thr = xml_bucket_thr(bkey, nb, CANDIDATE_TOPK_BLOCKS, tid, nth, sh, binout);
    __shared__ int cnt;
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int b = tid; b < nb; b += nth)
        if (bkey[b] > thr) atomicAdd(&cnt, 1);
    __syncthreads();
    const int ng = cnt;
    int ties = 0;
    for (int base = 0; base < nb; base += nth) {
        const int b = base + tid;
        const uint32_t key = b < nb ? bkey[b] : 0u;
        const int slot = xml_ordered_slot(b < nb && key == thr, sh, ties);
        if (b >= nb) continue;
        const bool sel = key > thr || (key == thr && ng + slot < CANDIDATE_TOPK_BLOCKS);
        cm[b] = sel ? 1 : 0;
    }
}

__device__ __forceinline__ void xml_emit_from_sbits(int32_t* __restrict__ out,
        const uint32_t* __restrict__ sbits, int W, int k, int n_strict,
        int tid, int nth, int* sh_scan) {
    const int lane = tid & 31, warp = tid >> 5;
    const int w0 = (int)(((long long)tid * W) / nth);
    const int w1 = (int)(((long long)(tid + 1) * W) / nth);
    int cs = 0, ct = 0;
    for (int w = w0; w < w1; ++w) {
        const uint32_t bits = sbits[w];
        cs += __popc(bits & 0x55555555u);
        ct += __popc((bits >> 1) & 0x55555555u);
    }
    int is = cs, it = ct;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int us = __shfl_up_sync(~0u, is, off);
        const int ut = __shfl_up_sync(~0u, it, off);
        if (lane >= off) { is += us; it += ut; }
    }
    if (lane == 31) { sh_scan[warp] = is; sh_scan[8 + warp] = it; }
    __syncthreads();
    int bs = 0, bt = 0;
    for (int i = 0; i < warp; ++i) { bs += sh_scan[i]; bt += sh_scan[8 + i]; }
    int pos_s = bs + is - cs;
    int pos_t = bt + it - ct;
    const int need_eq = k - n_strict;
    for (int w = w0; w < w1; ++w) {
        const uint32_t bits = sbits[w];
        uint32_t ws = bits & 0x55555555u;
        while (ws) {
            const int bit = __ffs((int)ws) - 1;
            out[pos_s++] = w * 16 + (bit >> 1);
            ws &= ws - 1;
        }
        uint32_t wt = (bits >> 1) & 0x55555555u;
        while (wt) {
            const int bit = __ffs((int)wt) - 1;
            if (pos_t < need_eq) out[n_strict + pos_t] = w * 16 + (bit >> 1);
            ++pos_t;
            wt &= wt - 1;
        }
    }
}

__global__ __launch_bounds__(256) void mxfp4_topk_rows(
    const float* __restrict__ scores, int pitch, const uint8_t* __restrict__ cand_mask,
    int mask_bytes, const uint8_t* __restrict__ reject, int reject_stride,
    int32_t* __restrict__ topk, int r0, int tile_rows, V2RowPos rp, int ratio,
    int max_seq, bool later, bool screen, int sh_union, int fast_enable,
    const uint32_t* __restrict__ seed_thr, uint32_t* __restrict__ bits_glob = nullptr,
    int bits_stride = 0) {
    const int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int pr = r0 + lr;
    const int pos = rp.pos(pr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t* out = topk + (size_t)pr * INDEX_TOPK;
    if (vis <= INDEX_TOPK) {
        for (int i = tid; i < INDEX_TOPK; i += nth) out[i] = (i < vis) ? i : -1;
        return;
    }
    int first_vis_group = (rp.group_pos(pr) + 1) / ratio;
    if (first_vis_group > max_seq) first_vis_group = max_seq;
    const int seed_start = first_vis_group > NSA_SEED
                               ? ((first_vis_group - NSA_SEED) / NSA_PAGE) * NSA_PAGE
                               : 0;
    const int page_lim = screen ? seed_start / NSA_PAGE : 0;
    const bool use_mask = later && vis > XML_CANDIDATE_LIMIT;
    const int nb = use_mask ? (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE : 0;
    const float* sc = scores + (size_t)lr * pitch;
    const uint8_t* cm = use_mask ? cand_mask + (size_t)rp.mask_row(pr) * mask_bytes : nullptr;
    const uint8_t* rej = screen ? reject + (size_t)lr * reject_stride : nullptr;
    extern __shared__ __align__(16) unsigned char dyn[];
    int* hist = reinterpret_cast<int*>(dyn);
    uint32_t* bucket = reinterpret_cast<uint32_t*>(dyn);
    uint32_t* sbits = bits_glob
        ? (bits_glob + (size_t)lr * (size_t)bits_stride)
        : reinterpret_cast<uint32_t*>(dyn);
    int* rhist = reinterpret_cast<int*>(dyn + sh_union);
    uint32_t* blist = reinterpret_cast<uint32_t*>(dyn + sh_union + 1024 * (int)sizeof(int));
    __shared__ int sh_scan[16];
    __shared__ int sh_bin[4];
    __shared__ int sh_bc;
    __shared__ int sh_act;
    __shared__ int sh_hi, sh_tie, sh_ovf;
    uint32_t* bucket_pos = fast_enable
        ? reinterpret_cast<uint32_t*>(dyn + sh_union + 1024 * (int)sizeof(int)) : nullptr;
    uint32_t* strict_pos = fast_enable ? bucket_pos + XML_BUCKET_CAP : nullptr;
    uint32_t* tie_pos = fast_enable ? strict_pos + INDEX_TOPK : nullptr;
    const bool bulk_rej = screen && !use_mask;
    // Wave 23: seed-threshold candidate prefilter for screen-free source rows.
    // seed_thr is a valid lower bound on the true top-k threshold (computed
    // from a subset of the same row's keys); collecting every key >= seed_thr
    // and running exact radix selection over the bounded candidate set is
    // bit-identical to the full histogram path, with a single vis scan.
    if (seed_thr && !use_mask && !screen && fast_enable) {
        const uint32_t st = seed_thr[lr];
        if (st != 0u) {
            if (tid == 0) { sh_bc = 0; sh_hi = 0; sh_tie = 0; sh_ovf = 0; }
            __syncthreads();
            const int step4 = 4 * nth;
            for (int base = 0; base < vis; base += step4) {
                uint32_t ords[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    const uint32_t ord = g < vis ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
                    ords[j] = ord >= st ? ord : 0u;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    const uint32_t ord = ords[j];
                    const bool hit = g < vis && ord >= st && ord != 0u;
                    const unsigned vm = __ballot_sync(~0u, hit);
                    if (vm) {
                        const int leader = __ffs((int)vm) - 1;
                        int base_slot = 0;
                        if (lane == leader) base_slot = atomicAdd(&sh_bc, __popc(vm));
                        base_slot = __shfl_sync(vm, base_slot, leader);
                        if (hit) {
                            const int slot = base_slot + __popc(vm & ((1u << lane) - 1u));
                            if (slot < XML_BUCKET_CAP) {
                                bucket[slot] = ord;
                                bucket_pos[slot] = uint32_t(g);
                            } else sh_ovf = 1;
                        }
                    }
                }
            }
            __syncthreads();
            const int bc = sh_bc;
            if (!sh_ovf && bc <= XML_BUCKET_CAP) {
                const int k = INDEX_TOPK;
                const uint32_t t = xml_bucket_thr(bucket, bc, k, tid, nth, rhist, sh_bin);
                int ex = 0;
                for (int i = tid; i < bc; i += nth)
                    if (bucket[i] > t) ++ex;
                const int n_strict = xml_block_sum(ex, tid, nth, sh_scan);
                if (tid == 0) { sh_hi = 0; sh_tie = 0; sh_ovf = 0; }
                __syncthreads();
                for (int i = tid; i < bc; i += nth) {
                    const uint32_t o = bucket[i];
                    if (o > t) {
                        const int slot = atomicAdd(&sh_hi, 1);
                        if (slot < INDEX_TOPK) strict_pos[slot] = bucket_pos[i];
                        else sh_ovf = 1;
                    } else if (o == t) {
                        const int slot = atomicAdd(&sh_tie, 1);
                        if (slot < INDEX_TOPK) tie_pos[slot] = bucket_pos[i];
                        else sh_ovf = 1;
                    }
                }
                __syncthreads();
                if (!sh_ovf && sh_hi == n_strict) {
                    const int tc = sh_tie;
                    const int Wf = (2 * vis + 31) >> 5;
                    for (int i = tid; i < Wf; i += nth) sbits[i] = 0;
                    for (int i = k + tid; i < INDEX_TOPK; i += nth) out[i] = -1;
                    __syncthreads();
                    for (int i = tid; i < n_strict; i += nth) {
                        const int g = int(strict_pos[i]);
                        if (g >= 0 && g < vis)
                            atomicOr(&sbits[(2 * g) >> 5], 1u << ((2 * g) & 31));
                    }
                    for (int i = tid; i < tc; i += nth) {
                        const int g = int(tie_pos[i]);
                        if (g >= 0 && g < vis)
                            atomicOr(&sbits[(2 * g) >> 5], 2u << ((2 * g) & 31));
                    }
                    __syncthreads();
                    xml_emit_from_sbits(out, sbits, Wf, k, n_strict, tid, nth, sh_scan);
                    return;
                }
            }
        }
    }
#ifdef W23_TOPK_PROF
    unsigned long long pc0 = clock64();
#endif
    int rej_local = 0;
    if (bulk_rej) {
        for (int p = tid; p < page_lim; p += nth)
            if (rej[p]) ++rej_local;
    }
    const int rej_pages = bulk_rej ? xml_block_sum(rej_local, tid, nth, sh_scan) : 0;
    for (int i = tid; i < XML_BUCKET_BINS; i += nth) hist[i] = 0;
    if (tid == 0) sh_act = 0;
    __syncthreads();
    if (use_mask) {
        for (int base = 0; base < nb; base += nth) {
            const int b = base + tid;
            const bool hit = b < nb && cm[b];
            const unsigned vm = __ballot_sync(~0u, hit);
            if (vm) {
                int bs = 0;
                if (lane == 0) bs = atomicAdd(&sh_act, __popc(vm));
                bs = __shfl_sync(~0u, bs, 0);
                if (hit) {
                    const int slot = bs + __popc(vm & ((1u << lane) - 1u));
                    if (slot < XML_ACT_CAP) blist[slot] = (uint32_t)b;
                }
            }
        }
        __syncthreads();
    }
    if (bulk_rej && tid == 0 && rej_pages) hist[XML_REJECT_ORD >> 19] += rej_pages * NSA_PAGE;
    __syncthreads();
    const int nact = use_mask ? sh_act : 0;
    const bool listed = use_mask && nact <= XML_ACT_CAP;
    const bool skip1 = bulk_rej;
    if (use_mask) {
        auto body = [&](int b, bool act) {
            if (!__any_sync(~0u, act)) return;
            uint32_t ords[CANDIDATE_BLOCK_SIZE];
            #pragma unroll
            for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) {
                const int g = b * CANDIDATE_BLOCK_SIZE + i;
                ords[i] = (act && g < vis) ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
            }
            #pragma unroll
            for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) {
                const int g = b * CANDIDATE_BLOCK_SIZE + i;
                bool add = act && g < vis;
                uint32_t ord = ords[i];
                if (add && screen) {
                    const int page = g >> 6;
                    if (page < page_lim && rej[page]) {
                        if (skip1) add = false;
                        else ord = XML_REJECT_ORD;
                    }
                }
                add = add && ord != 0u;
                const unsigned vm = __ballot_sync(~0u, add);
                if (add) {
                    const int bin = ord >> 19;
                    const unsigned peers = __match_any_sync(vm, bin);
                    if (lane == __ffs((int)peers) - 1) atomicAdd(&hist[bin], __popc(peers));
                }
            }
        };
        if (listed) {
            for (int base = 0; base < nact; base += nth) {
                const int j = base + tid;
                const bool act = j < nact;
                body(act ? (int)blist[j] : 0, act);
            }
        } else {
            for (int base = 0; base < nb; base += nth) {
                const int b = base + tid;
                body(b, b < nb && cm[b]);
            }
        }
    } else {
        const int step4 = 4 * nth;
        if (!screen) {
            for (int base = 0; base < vis; base += step4) {
                uint32_t ords[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    ords[j] = g < vis ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    if (g < vis && ords[j] != 0u) atomicAdd(&hist[ords[j] >> 19], 1);
                }
            }
        } else if (skip1) {
            // Wave 23: warp-uniform page skip. Screen-rejected pages hold no
            // valid scores; skip their global loads entirely (bulk_rej already
            // accounted the reject bin via rej_pages * NSA_PAGE above).
            const int wp = tid >> 5, ln = tid & 31, nw = nth >> 5;
            const int page_hi = (vis + 63) >> 6;
            for (int p = wp; p < page_hi; p += nw) {
                if (p < page_lim && rej[p]) continue;
                const int g0 = p * 64 + ln;
                const uint32_t o0 = g0 < vis ? tp4fast::f2ord(__ldg(sc + g0)) : 0u;
                const uint32_t o1 = (g0 + 32) < vis ? tp4fast::f2ord(__ldg(sc + g0 + 32)) : 0u;
                if (o0) atomicAdd(&hist[o0 >> 19], 1);
                if (o1) atomicAdd(&hist[o1 >> 19], 1);
            }
        } else {
            for (int base = 0; base < vis; base += step4) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    if (g >= vis) continue;
                    uint32_t ord;
                    const int page = g >> 6;
                    if (page < page_lim && rej[page]) {
                        if (skip1) continue;
                        ord = XML_REJECT_ORD;
                    } else {
                        ord = tp4fast::f2ord(__ldg(sc + g));
                    }
                    if (ord != 0u) atomicAdd(&hist[ord >> 19], 1);
                }
            }
        }
    }
    __syncthreads();
#ifdef W23_TOPK_PROF
    unsigned long long pc1 = clock64();
#endif
    int lv = 0;
    for (int i = tid; i < XML_BUCKET_BINS; i += nth) lv += hist[i];
    const int valid = xml_block_sum(lv, tid, nth, sh_scan);
    const int k = valid < INDEX_TOPK ? valid : INDEX_TOPK;
    if (k <= 0) {
        for (int i = tid; i < INDEX_TOPK; i += nth) out[i] = -1;
        return;
    }
    xml_find_bin<XML_BUCKET_BINS>(hist, k, tid, sh_bin);
#ifdef W23_TOPK_PROF
    unsigned long long pc2 = clock64();
#endif
    const int b_thr = sh_bin[0];
    const int n_gt = sh_bin[1];
    const int no = k - n_gt;
    const int cnt_bucket = sh_bin[2];
#ifdef W23_TOPK_PROF
    if (blockIdx.x == 0 && tid == 0)
        printf("[TOPK] vis=%d screen=%d skip1=%d rej_pages=%d page_lim=%d b_thr=%d cnt_bucket=%d path=%s\\n",
               vis, int(screen), int(skip1), rej_pages, page_lim, b_thr, cnt_bucket,
               (cnt_bucket <= XML_BUCKET_CAP) ? "small" : "large");
#endif
    const bool skip2 = screen && (b_thr > (int)(XML_REJECT_ORD >> 19));
    uint32_t thr = 0u;
    int n_strict = 0;
    const bool fast_try = fast_enable && !use_mask &&
                          (!screen || b_thr > (int)(XML_REJECT_ORD >> 19));
    if (cnt_bucket <= XML_BUCKET_CAP) {
        if (tid == 0) { sh_bc = 0; sh_hi = 0; sh_ovf = 0; }
        __syncthreads();
        if (use_mask) {
            auto body = [&](int b, bool act) {
                if (!__any_sync(~0u, act)) return;
                uint32_t ords[CANDIDATE_BLOCK_SIZE];
                #pragma unroll
                for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) {
                    const int g = b * CANDIDATE_BLOCK_SIZE + i;
                    ords[i] = (act && g < vis) ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
                }
                #pragma unroll
                for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) {
                    const int g = b * CANDIDATE_BLOCK_SIZE + i;
                    bool use = act && g < vis;
                    uint32_t ord = ords[i];
                    if (use && screen) {
                        const int page = g >> 6;
                        if (page < page_lim && rej[page]) {
                            if (skip2) use = false;
                            else ord = XML_REJECT_ORD;
                        }
                    }
                    const bool hit = use && ord != 0u && (ord >> 19) == (uint32_t)b_thr;
                    const unsigned vm = __ballot_sync(~0u, hit);
                    if (vm) {
                        int base_slot = 0;
                        if (lane == 0) base_slot = atomicAdd(&sh_bc, __popc(vm));
                        base_slot = __shfl_sync(~0u, base_slot, 0);
                        if (hit) {
                            const int slot = base_slot + __popc(vm & ((1u << lane) - 1u));
                            if (slot < XML_BUCKET_CAP) bucket[slot] = ord;
                        }
                    }
                }
            };
            if (listed) {
                for (int base = 0; base < nact; base += nth) {
                    const int j = base + tid;
                    const bool act = j < nact;
                    body(act ? (int)blist[j] : 0, act);
                }
            } else {
                for (int base = 0; base < nb; base += nth) {
                    const int b = base + tid;
                    body(b, b < nb && cm[b]);
                }
            }
        } else if (!screen) {
            const int step4 = 4 * nth;
            for (int base = 0; base < vis; base += step4) {
                uint32_t ords[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    ords[j] = g < vis ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    const uint32_t ord = ords[j];
                    const bool ok = g < vis && ord != 0u;
                    const int bin = int(ord >> 19);
                    const bool hit_b = ok && bin == b_thr;
                    const bool hit_h = ok && fast_try && bin > b_thr;
                    const unsigned vmb = __ballot_sync(~0u, hit_b);
                    if (vmb) {
                        const int leader = __ffs((int)vmb) - 1;
                        int base_slot = 0;
                        if (lane == leader) base_slot = atomicAdd(&sh_bc, __popc(vmb));
                        base_slot = __shfl_sync(vmb, base_slot, leader);
                        if (hit_b) {
                            const int slot = base_slot + __popc(vmb & ((1u << lane) - 1u));
                            if (slot < XML_BUCKET_CAP) {
                                bucket[slot] = ord;
                                if (fast_try) bucket_pos[slot] = uint32_t(g);
                            }
                        }
                    }
                    const unsigned vmh = __ballot_sync(~0u, hit_h);
                    if (vmh) {
                        const int leader = __ffs((int)vmh) - 1;
                        int base_slot = 0;
                        if (lane == leader) base_slot = atomicAdd(&sh_hi, __popc(vmh));
                        base_slot = __shfl_sync(vmh, base_slot, leader);
                        if (hit_h) {
                            const int hslot = base_slot + __popc(vmh & ((1u << lane) - 1u));
                            if (hslot < INDEX_TOPK) strict_pos[hslot] = uint32_t(g);
                            else sh_ovf = 1;
                        }
                    }
                }
            }
        } else if (skip2) {
            // Wave 23: warp-uniform page skip + warp-aggregated bucket slots
            // (replaces per-element shared atomicAdd on sh_bc/sh_hi).
            const int wp = tid >> 5, ln = tid & 31, nw = nth >> 5;
            const int page_hi = (vis + 63) >> 6;
            for (int p = wp; p < page_hi; p += nw) {
                if (p < page_lim && rej[p]) continue;
                const int g0 = p * 64 + ln, g1 = g0 + 32;
                const uint32_t o0 = g0 < vis ? tp4fast::f2ord(__ldg(sc + g0)) : 0u;
                const uint32_t o1 = g1 < vis ? tp4fast::f2ord(__ldg(sc + g1)) : 0u;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int g = half ? g1 : g0;
                    const uint32_t ord = half ? o1 : o0;
                    const bool ok = g < vis && ord != 0u;
                    const int bin = int(ord >> 19);
                    const bool hit_b = ok && bin == b_thr;
                    const bool hit_h = ok && fast_try && bin > b_thr;
                    const unsigned vmb = __ballot_sync(~0u, hit_b);
                    if (vmb) {
                        const int leader = __ffs((int)vmb) - 1;
                        int base_slot = 0;
                        if (lane == leader) base_slot = atomicAdd(&sh_bc, __popc(vmb));
                        base_slot = __shfl_sync(vmb, base_slot, leader);
                        if (hit_b) {
                            const int slot = base_slot + __popc(vmb & ((1u << lane) - 1u));
                            if (slot < XML_BUCKET_CAP) {
                                bucket[slot] = ord;
                                if (fast_try) bucket_pos[slot] = uint32_t(g);
                            }
                        }
                    }
                    const unsigned vmh = __ballot_sync(~0u, hit_h);
                    if (vmh) {
                        const int leader = __ffs((int)vmh) - 1;
                        int base_slot = 0;
                        if (lane == leader) base_slot = atomicAdd(&sh_hi, __popc(vmh));
                        base_slot = __shfl_sync(vmh, base_slot, leader);
                        if (hit_h) {
                            const int hslot = base_slot + __popc(vmh & ((1u << lane) - 1u));
                            if (hslot < INDEX_TOPK) strict_pos[hslot] = uint32_t(g);
                            else sh_ovf = 1;
                        }
                    }
                }
            }
        } else {
            const int step4 = 4 * nth;
            for (int base = 0; base < vis; base += step4) {
                uint32_t ords[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    ords[j] = g < vis ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    bool use = g < vis;
                    uint32_t ord = ords[j];
                    if (use && screen) {
                        const int page = g >> 6;
                        if (page < page_lim && rej[page]) {
                            if (skip2) use = false;
                            else ord = XML_REJECT_ORD;
                        }
                    }
                    if (!use || ord == 0u) continue;
                    const uint32_t bin = ord >> 19;
                    if (bin == (uint32_t)b_thr) {
                        const int slot = atomicAdd(&sh_bc, 1);
                        if (slot < XML_BUCKET_CAP) {
                            bucket[slot] = ord;
                            if (fast_try) bucket_pos[slot] = uint32_t(g);
                        }
                    } else if (fast_try && bin > (uint32_t)b_thr) {
                        const int hslot = atomicAdd(&sh_hi, 1);
                        if (hslot < INDEX_TOPK) strict_pos[hslot] = uint32_t(g);
                        else sh_ovf = 1;
                    }
                }
            }
        }
        __syncthreads();
#ifdef W23_TOPK_PROF
        unsigned long long pc3 = clock64();
#endif
        const int bc = sh_bc;
        thr = xml_bucket_thr(bucket, bc, no, tid, nth, rhist, sh_bin);
#ifdef W23_TOPK_PROF
        if (blockIdx.x == 0 && tid == 0)
            printf("[TOPK2] vis=%d bc=%d n_gt=%d fast_try=%d cycles_init=%llu hist=%llu find=%llu pass2=%llu bucketthr=%llu\\n",
                   vis, bc, n_gt, int(fast_try), pc1-pc0, pc2-pc1, pc3-pc2, clock64()-pc3, 0ull);
#endif
        int ex = 0;
        for (int i = tid; i < bc; i += nth)
            if (bucket[i] > thr) ++ex;
        n_strict = n_gt + xml_block_sum(ex, tid, nth, sh_scan);
        if (fast_try && sh_hi == n_gt && !sh_ovf) {
            if (tid == 0) { sh_tie = 0; sh_ovf = 0; }
            __syncthreads();
            for (int i = tid; i < bc; i += nth) {
                const uint32_t o = bucket[i];
                if (o > thr) {
                    const int slot = atomicAdd(&sh_hi, 1);
                    if (slot < INDEX_TOPK) strict_pos[slot] = bucket_pos[i];
                    else sh_ovf = 1;
                } else if (o == thr) {
                    const int slot = atomicAdd(&sh_tie, 1);
                    if (slot < INDEX_TOPK) tie_pos[slot] = bucket_pos[i];
                    else sh_ovf = 1;
                }
            }
            __syncthreads();
            if (!sh_ovf && sh_hi == n_strict) {
                const int tc = sh_tie;
                const int Wf = (2 * vis + 31) >> 5;
                for (int i = tid; i < Wf; i += nth) sbits[i] = 0;
                for (int i = k + tid; i < INDEX_TOPK; i += nth) out[i] = -1;
                __syncthreads();
                for (int i = tid; i < n_strict; i += nth) {
                    const int g = int(strict_pos[i]);
                    if (g >= 0 && g < vis)
                        atomicOr(&sbits[(2 * g) >> 5], 1u << ((2 * g) & 31));
                }
                for (int i = tid; i < tc; i += nth) {
                    const int g = int(tie_pos[i]);
                    if (g >= 0 && g < vis)
                        atomicOr(&sbits[(2 * g) >> 5], 2u << ((2 * g) & 31));
                }
                __syncthreads();
                xml_emit_from_sbits(out, sbits, Wf, k, n_strict, tid, nth, sh_scan);
                return;
            }
        }
    } else {
        if (use_mask) {
            if (tid == 0) sh_bc = 0;
            for (int i = tid; i < 1024; i += nth) rhist[i] = 0;
            for (int i = tid; i < XML_BUCKET_BINS; i += nth) hist[i] = 0;
            __syncthreads();
            auto body = [&](int b, bool act, bool second) {
                if (!__any_sync(~0u, act)) return;
                uint32_t ords[CANDIDATE_BLOCK_SIZE];
                #pragma unroll
                for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) {
                    const int g = b * CANDIDATE_BLOCK_SIZE + i;
                    ords[i] = (act && g < vis) ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
                }
                #pragma unroll
                for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) {
                    const int g = b * CANDIDATE_BLOCK_SIZE + i;
                    bool use = act && g < vis;
                    uint32_t ord = ords[i];
                    if (use && screen) {
                        const int page = g >> 6;
                        if (page < page_lim && rej[page]) {
                            if (skip2) use = false;
                            else ord = XML_REJECT_ORD;
                        }
                    }
                    const bool ok = use && ord != 0u;
                    bool hit = false;
                    int bin = 0;
                    if (ok) {
                        if (!second) {
                            hit = (ord >> 19) == (uint32_t)b_thr;
                            bin = (ord >> 9) & 1023;
                        } else {
                            const uint32_t prefix23 = ((uint32_t)b_thr << 19) | ((uint32_t)sh_bin[0] << 9);
                            hit = (ord >> 9) == (prefix23 >> 9);
                            bin = ord & 511;
                        }
                    }
                    const unsigned vm = __ballot_sync(~0u, hit);
                    if (hit) {
                        const unsigned peers = __match_any_sync(vm, bin);
                        if (lane == __ffs((int)peers) - 1)
                            atomicAdd(second ? &rhist[bin] : &hist[bin], __popc(peers));
                    }
                }
            };
            auto run = [&](bool second) {
                if (listed) {
                    for (int base = 0; base < nact; base += nth) {
                        const int j = base + tid;
                        const bool act = j < nact;
                        body(act ? (int)blist[j] : 0, act, second);
                    }
                } else {
                    for (int base = 0; base < nb; base += nth) {
                        const int b = base + tid;
                        body(b, b < nb && cm[b], second);
                    }
                }
            };
            run(false);
            __syncthreads();
            xml_find_bin<1024>(hist, no, tid, sh_bin);
            const int b2 = sh_bin[0];
            const int n_gt2 = n_gt + sh_bin[1];
            const int need2 = k - n_gt2;
            const uint32_t prefix23 = ((uint32_t)b_thr << 19) | ((uint32_t)b2 << 9);
            sh_bin[0] = b2;
            __syncthreads();
            run(true);
            __syncthreads();
            xml_find_bin<512>(rhist, need2, tid, sh_bin);
            thr = prefix23 | (uint32_t)sh_bin[0];
            n_strict = n_gt2 + sh_bin[1];
        } else {
            const int step4 = 4 * nth;
            if (fast_try) {
                if (tid == 0) { sh_bc = 0; sh_hi = 0; sh_ovf = 0; }
                __syncthreads();
            }
            for (int i = tid; i < 1024; i += nth) hist[i] = 0;
            __syncthreads();
            for (int base = 0; base < vis; base += step4) {
                uint32_t ords[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    ords[j] = g < vis ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    bool use = g < vis;
                    uint32_t ord = ords[j];
                    if (use && screen) {
                        const int page = g >> 6;
                        if (page < page_lim && rej[page]) {
                            if (skip2) use = false;
                            else ord = XML_REJECT_ORD;
                        }
                    }
                    if (!use || ord == 0u) continue;
                    const uint32_t b13 = ord >> 19;
                    if (b13 == (uint32_t)b_thr) {
                        atomicAdd(&hist[(ord >> 9) & 1023], 1);
                    } else if (fast_try && b13 > (uint32_t)b_thr) {
                        const int hslot = atomicAdd(&sh_hi, 1);
                        if (hslot < INDEX_TOPK) strict_pos[hslot] = uint32_t(g);
                        else sh_ovf = 1;
                    }
                }
            }
            __syncthreads();
            xml_find_bin<1024>(hist, no, tid, sh_bin);
            const int b2 = sh_bin[0];
            const int n_gt2 = n_gt + sh_bin[1];
            const int need2 = k - n_gt2;
            const uint32_t prefix23 = ((uint32_t)b_thr << 19) | ((uint32_t)b2 << 9);
            if (fast_try) {
                if (tid == 0) sh_bc = 0;
                __syncthreads();
            }
            for (int i = tid; i < 512; i += nth) rhist[i] = 0;
            __syncthreads();
            for (int base = 0; base < vis; base += step4) {
                uint32_t ords[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    ords[j] = g < vis ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = base + tid + j * nth;
                    bool use = g < vis;
                    uint32_t ord = ords[j];
                    if (use && screen) {
                        const int page = g >> 6;
                        if (page < page_lim && rej[page]) {
                            if (skip2) use = false;
                            else ord = XML_REJECT_ORD;
                        }
                    }
                    if (!use || ord == 0u) continue;
                    if ((ord >> 9) == (prefix23 >> 9)) {
                        atomicAdd(&rhist[ord & 511], 1);
                        if (fast_try) {
                            const int slot = atomicAdd(&sh_bc, 1);
                            if (slot < XML_BUCKET_CAP) {
                                bucket[slot] = ord;
                                bucket_pos[slot] = uint32_t(g);
                            } else sh_ovf = 1;
                        }
                    }
                }
            }
            __syncthreads();
            xml_find_bin<512>(rhist, need2, tid, sh_bin);
            thr = prefix23 | (uint32_t)sh_bin[0];
            n_strict = n_gt2 + sh_bin[1];
            if (fast_try && sh_hi == n_gt && !sh_ovf && sh_bc <= XML_BUCKET_CAP) {
                const int bc2 = sh_bc;
                if (tid == 0) { sh_tie = 0; sh_ovf = 0; }
                __syncthreads();
                for (int i = tid; i < bc2; i += nth) {
                    const uint32_t o = bucket[i];
                    if (o > thr) {
                        const int slot = atomicAdd(&sh_hi, 1);
                        if (slot < INDEX_TOPK) strict_pos[slot] = bucket_pos[i];
                        else sh_ovf = 1;
                    } else if (o == thr) {
                        const int slot = atomicAdd(&sh_tie, 1);
                        if (slot < INDEX_TOPK) tie_pos[slot] = bucket_pos[i];
                        else sh_ovf = 1;
                    }
                }
                __syncthreads();
                if (!sh_ovf && sh_hi == n_strict) {
                    const int tc = sh_tie;
                    const int Wf = (2 * vis + 31) >> 5;
                    for (int i = tid; i < Wf; i += nth) sbits[i] = 0;
                    for (int i = k + tid; i < INDEX_TOPK; i += nth) out[i] = -1;
                    __syncthreads();
                    for (int i = tid; i < n_strict; i += nth) {
                        const int g = int(strict_pos[i]);
                        if (g >= 0 && g < vis)
                            atomicOr(&sbits[(2 * g) >> 5], 1u << ((2 * g) & 31));
                    }
                    for (int i = tid; i < tc; i += nth) {
                        const int g = int(tie_pos[i]);
                        if (g >= 0 && g < vis)
                            atomicOr(&sbits[(2 * g) >> 5], 2u << ((2 * g) & 31));
                    }
                    __syncthreads();
                    xml_emit_from_sbits(out, sbits, Wf, k, n_strict, tid, nth, sh_scan);
                    return;
                }
            }
        }
    }
    for (int i = k + tid; i < INDEX_TOPK; i += nth) out[i] = -1;
    const int W = (2 * vis + 31) >> 5;
    for (int i = tid; i < W; i += nth) sbits[i] = 0;
    __syncthreads();
    const bool skip3 = screen && (b_thr > (int)(XML_REJECT_ORD >> 19));
    if (use_mask) {
        auto body = [&](int b, bool act) {
            if (!__any_sync(~0u, act)) return;
            uint32_t ords[CANDIDATE_BLOCK_SIZE];
            #pragma unroll
            for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) {
                const int g = b * CANDIDATE_BLOCK_SIZE + i;
                ords[i] = (act && g < vis) ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
            }
            #pragma unroll
            for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) {
                const int g = b * CANDIDATE_BLOCK_SIZE + i;
                bool use = act && g < vis;
                uint32_t ord = ords[i];
                if (use && screen) {
                    const int page = g >> 6;
                    if (page < page_lim && rej[page]) {
                        if (skip3) use = false;
                        else ord = XML_REJECT_ORD;
                    }
                }
                if (use && ord != 0u) {
                    if (ord > thr) atomicOr(&sbits[(2 * g) >> 5], 1u << ((2 * g) & 31));
                    else if (ord == thr) atomicOr(&sbits[(2 * g) >> 5], 2u << ((2 * g) & 31));
                }
            }
        };
        if (listed) {
            for (int base = 0; base < nact; base += nth) {
                const int j = base + tid;
                const bool act = j < nact;
                body(act ? (int)blist[j] : 0, act);
            }
        } else {
            for (int base = 0; base < nb; base += nth) {
                const int b = base + tid;
                body(b, b < nb && cm[b]);
            }
        }
    } else {
        const int step4 = 4 * nth;
        for (int base = 0; base < vis; base += step4) {
            uint32_t ords[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = base + tid + j * nth;
                ords[j] = g < vis ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = base + tid + j * nth;
                bool use = g < vis;
                uint32_t ord = ords[j];
                if (use && screen) {
                    const int page = g >> 6;
                    if (page < page_lim && rej[page]) {
                        if (skip3) use = false;
                        else ord = XML_REJECT_ORD;
                    }
                }
                if (use && ord != 0u) {
                    if (ord > thr) atomicOr(&sbits[(2 * g) >> 5], 1u << ((2 * g) & 31));
                    else if (ord == thr) atomicOr(&sbits[(2 * g) >> 5], 2u << ((2 * g) & 31));
                }
            }
        }
    }
    __syncthreads();
    const int w0 = (int)(((long long)tid * W) / nth);
    const int w1 = (int)(((long long)(tid + 1) * W) / nth);
    int cs = 0, ct = 0;
    for (int w = w0; w < w1; ++w) {
        const uint32_t bits = sbits[w];
        cs += __popc(bits & 0x55555555u);
        ct += __popc((bits >> 1) & 0x55555555u);
    }
    int is = cs, it = ct;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int us = __shfl_up_sync(~0u, is, off);
        const int ut = __shfl_up_sync(~0u, it, off);
        if (lane >= off) { is += us; it += ut; }
    }
    if (lane == 31) { sh_scan[warp] = is; sh_scan[8 + warp] = it; }
    __syncthreads();
    int bs = 0, bt = 0;
    for (int i = 0; i < warp; ++i) { bs += sh_scan[i]; bt += sh_scan[8 + i]; }
    int pos_s = bs + is - cs;
    int pos_t = bt + it - ct;
    const int need_eq = k - n_strict;
    for (int w = w0; w < w1; ++w) {
        const uint32_t bits = sbits[w];
        uint32_t ws = bits & 0x55555555u;
        while (ws) {
            const int bit = __ffs((int)ws) - 1;
            out[pos_s++] = w * 16 + (bit >> 1);
            ws &= ws - 1;
        }
        uint32_t wt = (bits >> 1) & 0x55555555u;
        while (wt) {
            const int bit = __ffs((int)wt) - 1;
            if (pos_t < need_eq) out[n_strict + pos_t] = w * 16 + (bit >> 1);
            ++pos_t;
            wt &= wt - 1;
        }
    }
}

__global__ void mxfp4_scatter_cand(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                   int rows, int bytes, V2RowPos rp) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    uint8_t* out = dst + (size_t)rp.mask_row(r) * bytes;
    const uint8_t* in = src + (size_t)r * bytes;
    for (int i = threadIdx.x; i < bytes; i += blockDim.x) out[i] = in[i];
}


__global__ __launch_bounds__(128) void mxfp4_score_backup_gather(
    const float* __restrict__ scores, int pitch, const uint8_t* __restrict__ cand_mask,
    int mask_bytes, int rank, int r0, int tile_rows, int first_pos, int step, int ratio,
    int max_seq, float* __restrict__ backup) {
    const int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    const int tid = threadIdx.x;
    const int pr = r0 + lr;
    const int pos = first_pos + pr * step;
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK) return;
    const int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    const uint8_t* cm = cand_mask + (size_t)(4 * pr + rank) * mask_bytes;
    const float* sc = scores + (size_t)lr * pitch;
    float* dst = backup + (size_t)lr * XML_CANDIDATE_LIMIT;
    __shared__ int wc[5];
    int count = 0;
    for (int base = 0; base < nb; base += 128) {
        const int b = base + tid;
        const bool hit = b < nb && cm[b];
        const int slot = xml_ordered_slot(hit, wc, count);
        if (hit && slot < XML_CANDIDATE_LIMIT / CANDIDATE_BLOCK_SIZE) {
            for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) {
                const int g = b * CANDIDATE_BLOCK_SIZE + i;
                dst[slot * CANDIDATE_BLOCK_SIZE + i] = g < vis ? sc[g] : 0.f;
            }
        }
    }
}

__global__ __launch_bounds__(128) void mxfp4_score_backup_restore(
    float* __restrict__ scores, int pitch, const uint8_t* __restrict__ cand_mask, int mask_bytes,
    const uint8_t* __restrict__ reject, int reject_stride, int rank, int r0, int tile_rows,
    int first_pos, int step, int ratio, int max_seq, const float* __restrict__ backup) {
    const int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    const int tid = threadIdx.x;
    const int pr = r0 + lr;
    const int pos = first_pos + pr * step;
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK) return;
    int first_vis_group = (first_pos + ((pr & ~3) * step) + 1) / ratio;
    if (first_vis_group > max_seq) first_vis_group = max_seq;
    const int seed_start = first_vis_group > NSA_SEED
                               ? ((first_vis_group - NSA_SEED) / NSA_PAGE) * NSA_PAGE
                               : 0;
    const int page_lim = seed_start / NSA_PAGE;
    const int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    const uint8_t* cm = cand_mask + (size_t)(4 * pr + rank) * mask_bytes;
    const uint8_t* rj = reject + (size_t)lr * reject_stride;
    float* sc = scores + (size_t)lr * pitch;
    const float* src = backup + (size_t)lr * XML_CANDIDATE_LIMIT;
    __shared__ int wc[5];
    int count = 0;
    for (int base = 0; base < nb; base += 128) {
        const int b = base + tid;
        const bool hit = b < nb && cm[b];
        const int slot = xml_ordered_slot(hit, wc, count);
        if (hit && slot < XML_CANDIDATE_LIMIT / CANDIDATE_BLOCK_SIZE) {
            const int page = (b * CANDIDATE_BLOCK_SIZE) >> 6;
            if (page < page_lim && rj[page]) {
                for (int i = 0; i < CANDIDATE_BLOCK_SIZE; ++i) {
                    const int g = b * CANDIDATE_BLOCK_SIZE + i;
                    if (g < vis) sc[g] = src[slot * CANDIDATE_BLOCK_SIZE + i];
                }
            }
        }
    }
}

struct Mxfp4Scratch {
    uint8_t* raw = nullptr;
    uint4* pk = nullptr;
    uint32_t* ks = nullptr;
    uint32_t* sq = nullptr;
    uint32_t* thr = nullptr;
    tp4fast::PageEnvelope* env = nullptr;
    uint4* pq = nullptr;
    uint8_t* reject = nullptr;
    int tile_cap = 0;
    // Wave 31 long-context fallback scratch (used when vis > shared budget).
    uint32_t* bits_global = nullptr;
    uint32_t* bkey_global = nullptr;
    size_t bits_words = 0;
    size_t bkey_words = 0;
};

inline int xml_shared_limit() {
    static const int limit = [] {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) != cudaSuccess || v <= 0)
            v = 98304;
        return v < 98304 ? v : 98304;
    }();
    return limit;
}

inline cudaError_t run_mxfp4_index(
    const __nv_bfloat16* iq, const float* iw, const __nv_bfloat16* index_k,
    float* scores, size_t score_words, uint8_t* cand_mask, uint8_t* cand_local,
    int32_t* topk, int max_seq_len, int tp_rank, int tp_size,
    int layer_id, int ratio, int chunk_start, int M, int local_valid, bool index_bound,
    const Mxfp4Scratch& sc, cudaStream_t s, const V2RankMap* rank_map = nullptr, int base_pos = 0,
    bool need_cand_mask = true) {
#define V2IDX_CHK(what)                                                                      \
    do {                                                                                     \
        cudaError_t _e = cudaGetLastError();                                                 \
        if (_e != cudaSuccess) {                                                             \
            fprintf(stderr, "[dsv41-v2] %s: %s\n", what, cudaGetErrorString(_e));          \
            return _e;                                                                       \
        }                                                                                    \
    } while (0)
    if (tp_size != 4 || !iq || !iw || !index_k || !scores || !cand_mask || !cand_local ||
        !topk || !sc.raw || !sc.pk || !sc.ks || !sc.sq || !sc.thr || !sc.env || !sc.pq ||
        !sc.reject || sc.tile_cap <= 0)
        return cudaErrorInvalidValue;
    const int first = chunk_start + tp_rank;
    V2RowPos rp = V2RowPos::linear(first, 4, tp_rank);
    if (rank_map && !rank_map->balanced)
        rp = v2_row_pos_for(*rank_map, base_pos, tp_rank, first, 4);
    const int last_pos = rp.pos(local_valid - 1);
    const int last_vis = std::min(max_seq_len, (last_pos + 1) / ratio);
    if (ratio <= 0 || local_valid <= 0 || last_vis <= INDEX_TOPK || last_vis > XML_MAX_KEYS)
        return cudaErrorInvalidValue;
    const int nkeys = (last_vis + 63) / 64 * 64;
    const int n = local_valid;
    // Align the per-row score pitch to 16 bytes so candidate-mask block
    // maxima and top-k scans use aligned vector loads; padding slots are
    // never read (all loops clamp to vis).
    const int pitch = (last_vis + 3) & ~3;
    const size_t cap_raw = (score_words / (size_t)pitch) & ~size_t(3);
    if (cap_raw < 1) return cudaErrorInvalidValue;
    const int cap = (int)std::min<size_t>((size_t)n, cap_raw);
    if (cap <= 0 || cap > sc.tile_cap) return cudaErrorInvalidValue;
    const int mask_bytes = ((chunk_start + M + 127) / 128) * 16;
    const bool source = (layer_id == CANDIDATE_SOURCE_L);
    const bool later = (layer_id > CANDIDATE_SOURCE_L);
    const int npages = (last_vis + 63) / 64;
    const bool screen = index_bound && !source && last_vis >= NSA_SEED;
    const bool masked_later = later && !source && ratio == 1 &&
                              max_seq_len > XML_CANDIDATE_LIMIT &&
                              last_vis > XML_CANDIDATE_LIMIT &&
                              ((rp.pos(0) + 1) / ratio) > XML_CANDIDATE_LIMIT;
    if (source && need_cand_mask) cudaMemsetAsync(cand_local, 0, (size_t)n * mask_bytes, s);
    mxfp4_pack_bf16_keys<<<(nkeys + 7) / 8, 256, 0, s>>>(
        index_k, last_vis, nkeys, sc.raw, sc.ks);
    V2IDX_CHK("mxfp4_pack_bf16_keys");
    sp64::index::tile_keys<<<nkeys / 64, 256, 0, s>>>(
        reinterpret_cast<const unsigned*>(sc.raw), sc.pk);
    V2IDX_CHK("mxfp4_tile_keys");
    if (screen) {
        mxfp4_build_envelopes<<<npages, 128, 0, s>>>(index_k, sc.env, last_vis);
        V2IDX_CHK("mxfp4_build_envelopes");
    }
    // Skip stale-score backup/restore in production (saves up to 256 MiB UMA
    // and two kernel launches per later layer; topk_diff remains 0).
    float* backup_buf = nullptr;
    const int r0_last = ((n - 1) / cap) * cap;
    const int last_t = n - r0_last;
    (void)r0_last;
    (void)last_t;
    (void)backup_buf;
    const bool do_backup = false;
    (void)do_backup;
    for (int r0 = 0; r0 < n; r0 += cap) {
        const int t = std::min(n - r0, cap);
        const __nv_bfloat16* iq_tile = iq + (size_t)r0 * INDEX_HEADS * INDEX_HEAD_DIM;
        const float* iw_tile = iw + (size_t)r0 * INDEX_HEADS;
        mxfp4_tile_queries<<<(t * 128 + 255) / 256, 256, 0, s>>>(
            iq_tile, sc.pq, sc.sq, t);
        V2IDX_CHK("mxfp4_tile_queries");
        const int gx = (t + 3) / 4;
        const int gy = std::min((last_vis + 63) / 64, std::max(4, 16384 / std::max(1, gx)));
        const dim3 grid(gx, gy);
        if (masked_later) {
            if (!screen) {
                mxfp4_score_rows_masked<2><<<grid, 128, 0, s>>>(
                    sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, cand_mask, mask_bytes, nullptr, 0,
                    scores, r0, t, rp, ratio, max_seq_len, pitch);
                V2IDX_CHK("mxfp4_score_rows_masked<2>");
            } else {
                mxfp4_score_rows_masked<0><<<grid, 128, 0, s>>>(
                    sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, cand_mask, mask_bytes, nullptr, 0,
                    scores, r0, t, rp, ratio, max_seq_len, pitch);
                V2IDX_CHK("mxfp4_score_rows_masked<0>");
                mxfp4_seed_threshold<<<t, 128, 0, s>>>(
                    scores, pitch, cand_mask, mask_bytes, sc.thr, r0, t, rp,
                    ratio, max_seq_len, later, source, 0);
                V2IDX_CHK("mxfp4_seed_threshold");
                mxfp4_screen_rows<<<(t + 3) / 4, 128, 0, s>>>(
                    iq_tile, iw_tile, sc.env, sc.thr, sc.reject, r0, t, rp, ratio,
                    max_seq_len, npages);
                V2IDX_CHK("mxfp4_screen_rows");
                mxfp4_score_rows_masked<1><<<grid, 128, 0, s>>>(
                    sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, cand_mask, mask_bytes, sc.reject,
                    npages, scores, r0, t, rp, ratio, max_seq_len, pitch);
                V2IDX_CHK("mxfp4_score_rows_masked<1>");
            }
        } else if (source || !screen) {
            mxfp4_score_rows<0><<<grid, 128, 0, s>>>(
                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, nullptr, 0, scores, r0, t, rp,
                ratio, max_seq_len, pitch);
            V2IDX_CHK("mxfp4_score_rows<0>");
            if (source) {
                mxfp4_seed_threshold<<<t, 128, 0, s>>>(
                    scores, pitch, cand_mask, mask_bytes, sc.thr, r0, t, rp,
                    ratio, max_seq_len, later, source, 16384);
                V2IDX_CHK("mxfp4_seed_threshold");
            }
        } else {
            mxfp4_score_rows<1><<<grid, 128, 0, s>>>(
                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, nullptr, 0, scores, r0, t, rp,
                ratio, max_seq_len, pitch);
            V2IDX_CHK("mxfp4_score_rows<1>");
            mxfp4_seed_threshold<<<t, 128, 0, s>>>(
                scores, pitch, cand_mask, mask_bytes, sc.thr, r0, t, rp,
                ratio, max_seq_len, later, source, 0);
            V2IDX_CHK("mxfp4_seed_threshold");
            mxfp4_screen_rows<<<(t + 3) / 4, 128, 0, s>>>(
                iq_tile, iw_tile, sc.env, sc.thr, sc.reject, r0, t, rp, ratio,
                max_seq_len, npages);
            V2IDX_CHK("mxfp4_screen_rows");
            mxfp4_score_rows<2><<<grid, 128, 0, s>>>(
                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, sc.reject, npages, scores, r0, t,
                rp, ratio, max_seq_len, pitch);
            V2IDX_CHK("mxfp4_score_rows<2>");
        }
        {
            static int attr_state = 0; // 0 unset, 1 ready, -1 failed
            if (attr_state == 0) {
                const int lim = xml_shared_limit();
                cudaError_t ae = cudaFuncSetAttribute(
                    mxfp4_candidate_mask, cudaFuncAttributeMaxDynamicSharedMemorySize, lim);
                if (ae == cudaSuccess)
                    ae = cudaFuncSetAttribute(
                        mxfp4_topk_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, lim);
                attr_state = (ae == cudaSuccess) ? 1 : -1;
                if (attr_state < 0) return ae;
            }
        }
        if (source && need_cand_mask) {
            const int nb_max = (last_vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
            const size_t cand_smem_shared = (((size_t)nb_max * 4 + 15) & ~(size_t)15) + 1024 * 4;
            const bool global_bkey = cand_smem_shared > (size_t)xml_shared_limit();
            if (global_bkey && (!sc.bkey_global ||
                                (size_t)t * (size_t)nb_max > sc.bkey_words))
                return cudaErrorInvalidValue;
            const size_t cand_smem = global_bkey ? 1024u * 4u : cand_smem_shared;
            mxfp4_candidate_mask<<<t, 256, cand_smem, s>>>(
                scores, pitch, cand_local, mask_bytes, r0, t, rp, ratio, max_seq_len,
                nb_max, global_bkey ? sc.bkey_global : nullptr, nb_max);
            V2IDX_CHK("mxfp4_candidate_mask");
        }
        {
            const int wmax = (2 * last_vis + 31) >> 5;
            int sh_union_shared = (int)std::max<size_t>(XML_BUCKET_BINS * sizeof(int),
                                                        (size_t)XML_BUCKET_CAP * sizeof(uint32_t));
            sh_union_shared = (int)std::max(sh_union_shared, wmax * (int)sizeof(uint32_t));
            sh_union_shared = (sh_union_shared + 15) & ~15;
            const bool fast_enable = !masked_later;
            const int tail_shared = 1024 * (int)sizeof(int) +
                (fast_enable ? XML_BUCKET_CAP * 4 + INDEX_TOPK * 8 : XML_ACT_CAP * 4);
            const int topk_smem_shared = sh_union_shared + tail_shared;
            const bool global_bits = topk_smem_shared > xml_shared_limit();
            if (global_bits && (!sc.bits_global ||
                                (size_t)t * (size_t)wmax > sc.bits_words))
                return cudaErrorInvalidValue;
            int sh_union = sh_union_shared;
            if (global_bits) {
                sh_union = (int)std::max<size_t>(XML_BUCKET_BINS * sizeof(int),
                                                 (size_t)XML_BUCKET_CAP * sizeof(uint32_t));
                sh_union = (sh_union + 15) & ~15;
            }
            const int topk_smem = sh_union + tail_shared;
            mxfp4_topk_rows<<<t, 256, topk_smem, s>>>(
                scores, pitch, cand_mask, mask_bytes, screen ? sc.reject : nullptr, npages,
                topk, r0, t, rp, ratio, max_seq_len, later, screen, sh_union,
                fast_enable ? 1 : 0, source ? sc.thr : nullptr,
                global_bits ? sc.bits_global : nullptr, wmax);
        }
        V2IDX_CHK("mxfp4_topk_rows");
    }
    if (source && need_cand_mask) {
        mxfp4_scatter_cand<<<n, 128, 0, s>>>(cand_local, cand_mask, n, mask_bytes, rp);
        V2IDX_CHK("mxfp4_scatter_cand");
    }
    if (do_backup && backup_buf) {
        mxfp4_score_backup_restore<<<last_t, 128, 0, s>>>(
            scores, pitch, cand_mask, mask_bytes, sc.reject, npages, tp_rank, r0_last, last_t,
            first, 4, ratio, max_seq_len, backup_buf);
        V2IDX_CHK("mxfp4_score_backup_restore");
    }
    return cudaSuccess;
#undef V2IDX_CHK
}

}  // namespace v2_idx
}  // namespace aldrise_dsv41
