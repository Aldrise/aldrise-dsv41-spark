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
// Wave 72-r12b: keep fast barrier-free Q4 (__launch_bounds__(128)) for score_rows
// with __ldg + st.global.cs.v2.f32 streaming stores and zero-overhead fused bmax
// for MODE 0 (0-ULP bit-exact).
template <int MODE>
__global__ __launch_bounds__(128) void mxfp4_score_rows(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, const uint8_t* __restrict__ reject, int reject_stride,
    float* __restrict__ scores, int r0, int tile_rows, V2RowPos rp, int ratio,
    int max_seq, int pitch, uint32_t* __restrict__ bkey_out = nullptr, int bkey_pitch = 0) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= tile_rows) return;
    const int lane = threadIdx.x & 31, a = lane / 4, b = lane % 4;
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
    const int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;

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
            uint4 k = __ldg(keys + (size_t)key * 4 + b);
            unsigned scale = __ldg(ks + key);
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
        const int g = p * 64 + lane * 2;
        const float v0 = val[0][0][0] + val[1][0][0];
        const float v1 = val[0][0][1] + val[1][0][1];
        float* out = scores + (size_t)r * pitch + g;
        if (g + 1 < vis) {
            asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};"
                         :: "l"(out), "f"(v0), "f"(v1) : "memory");
        } else if (g < vis) {
            out[0] = v0;
        }
        if constexpr (MODE == 0) {
            if (bkey_out != nullptr) {
                const int blk = p * 8 + a;
                float bm = (g + 1 < vis) ? fmaxf(v0, v1)
                                         : ((g < vis) ? v0 : -3.402823466e+38f);
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                if (b == 0 && blk < nb) {
                    bkey_out[(size_t)r * (size_t)bkey_pitch + blk] =
                        (blk == nb - 1) ? 0xffffffffu : tp4fast::f2ord(bm);
                }
            }
        }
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
// Wave 72-r12 (Block A1): Q8 (256 threads) + masked_q8_batch8 (batch up to 8
// active candidate blocks -> single butterfly reduce-scatter -> st.global.cs.v2.f32, 0-ULP).
template <int PHASE>
__global__ __launch_bounds__(256) void mxfp4_score_rows_masked(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, const uint8_t* __restrict__ cand_mask, int mask_bytes,
    const uint8_t* __restrict__ reject, int reject_stride, float* __restrict__ scores,
    int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq, int pitch) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= tile_rows) return;
    const int lane = threadIdx.x & 31, a = lane / 4, b = lane % 4;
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

    int blks[8];
    int nb_bat = 0;
    auto flush_batch = [&]() {
        if (nb_bat == 0) return;
        float val[2][8][2];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < nb_bat) {
                const int key = blks[i] * 8 + a;
                const uint4 k = __ldg(keys + (size_t)key * 4 + b);
                const unsigned scale = __ldg(ks + key);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float d[4] = {};
                    sp64::index::mx4<0>(d, qa[j][0], make_uint2(k.x, k.y), sa[j], scale);
                    sp64::index::mx4<2>(d, qa[j][1], make_uint2(k.z, k.w), sa[j], scale);
                    #pragma unroll
                    for (int l = 0; l < 2; ++l)
                        val[j][i][l] = w[j][0] * fmaxf(d[l], 0.f) + w[j][1] * fmaxf(d[l + 2], 0.f);
                }
            } else {
                val[0][i][0] = 0.f; val[0][i][1] = 0.f;
                val[1][i][0] = 0.f; val[1][i][1] = 0.f;
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                #pragma unroll
                for (int i = 0; i < off; ++i) {
                    #pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        float x = val[j][i][l], y = val[j][i + off][l];
                        float other = __shfl_xor_sync(~0u, (a & off) ? x : y, off * 4);
                        val[j][i][l] = ((a & off) ? y : x) + other;
                    }
                }
            }
        }
        if (a < nb_bat) {
            const int g = blks[a] * 8 + b * 2;
            const float v0 = val[0][0][0] + val[1][0][0];
            const float v1 = val[0][0][1] + val[1][0][1];
            if (g + 1 < vis) {
                asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};"
                             :: "l"(out + g), "f"(v0), "f"(v1) : "memory");
            } else if (g < vis) {
                out[g] = v0;
            }
        }
        nb_bat = 0;
    };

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
            blks[nb_bat++] = p * 8 + i;
            if (nb_bat == 8) flush_batch();
        }
    }
    flush_batch();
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
    uint32_t* __restrict__ bkey_glob = nullptr, int bkey_stride = 0,
    bool bkey_precomputed = false, bool cache_bkey_smem = false) {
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
    const bool use_smem_copy = (bkey_glob != nullptr) && bkey_precomputed && cache_bkey_smem;
    uint32_t* bkey = (bkey_glob && !use_smem_copy)
        ? (bkey_glob + (size_t)lr * (size_t)bkey_stride)
        : reinterpret_cast<uint32_t*>(dyn);
    const bool sc_al16 = (reinterpret_cast<uintptr_t>(sc) & 15u) == 0u;
    int* sh = reinterpret_cast<int*>(dyn + ((bkey_glob && !use_smem_copy)
        ? 0
        : ((((size_t)cap_blocks * 4) + 15) & ~(size_t)15)));
    __shared__ int binout[4];
    if (use_smem_copy) {
        const uint32_t* src = bkey_glob + (size_t)lr * (size_t)bkey_stride;
        if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
            const int nb4 = nb >> 2;
            const uint4* src4 = reinterpret_cast<const uint4*>(src);
            uint4* dst4 = reinterpret_cast<uint4*>(bkey);
            for (int i = tid; i < nb4; i += nth) dst4[i] = __ldg(src4 + i);
            for (int b = (nb4 << 2) + tid; b < nb; b += nth) bkey[b] = __ldg(src + b);
        } else {
            for (int b = tid; b < nb; b += nth) bkey[b] = __ldg(src + b);
        }
        __syncthreads();
    } else if (!(bkey_glob && bkey_precomputed)) {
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
    }
    const uint32_t thr = xml_bucket_thr(bkey, nb, CANDIDATE_TOPK_BLOCKS, tid, nth, sh, binout);
    __shared__ int sh_ng[16];
    int ng_loc = 0;
    for (int b = tid; b < nb; b += nth)
        if (bkey[b] > thr) ++ng_loc;
    const int ng = xml_block_sum(ng_loc, tid, nth, sh_ng);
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
    if (seed_thr && !use_mask && fast_enable) {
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
                    bool ok = g < vis;
                    if (ok && screen) {
                        const int p = g >> 6;
                        if (p < page_lim && rej[p]) ok = false;
                    }
                    const uint32_t ord = ok ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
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
            if (!sh_ovf && bc >= INDEX_TOPK && bc <= XML_BUCKET_CAP) {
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

// ==================== Wave 73: Zero-DRAM-Scores Fused Indexer ====================
// Opt-in runtime controls (all default 0 so Wave 72 can A/B independently):
//   DSV41_W73_IDX_FUSED=1     : Fused score+filter (zero full FP32 scores DRAM),
//                               multi-region (sink+local+strided) exact seed,
//                               Q8 SMEM-shared key reuse, fused pack+tile+env,
//                               SMEM-cached candidate_mask, zero-sync exact fallback.
//   DSV41_W73_IDX_FAST_KEY=1  : Standalone toggle for fused pack+tile+env & L24..36 reuse.
//   DSV41_W73_IDX_CAND_SMEM=1 : Standalone toggle for SMEM-cached mxfp4_candidate_mask.
//   DSV41_W73_IDX_SMEM_Q8=0|1 : Override Q8 SMEM key sharing inside W73_IDX_FUSED (default 1).
//   DSV41_W73_IDX_PROF=1      : Per-stage cudaEvent timing breakdown on rank 0.

inline bool w73_idx_fused_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_IDX_FUSED");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}
inline bool w73_idx_fast_key_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_IDX_FAST_KEY");
        if (v && v[0]) return std::atoi(v) != 0;
        return w73_idx_fused_on();
    }();
    return on;
}
inline bool w73_idx_cand_smem_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_IDX_CAND_SMEM");
        if (v && v[0]) return std::atoi(v) != 0;
        return w73_idx_fused_on();
    }();
    return on;
}
inline bool w73_idx_smem_q8_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_IDX_SMEM_Q8");
        if (v && v[0]) return std::atoi(v) != 0;
        return true;
    }();
    return on;
}
inline bool w73_idx_prof_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_IDX_PROF");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}
inline bool w73_idx_r2_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_IDX_R2");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}
inline int w73_idx_main_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_IDX_MAIN_MODE");
        if (v && v[0]) {
            int m = std::atoi(v);
            return (m >= 0 && m <= 2) ? m : 0;
        }
        return w73_idx_r2_on() ? 1 : 0;
    }();
    return mode;
}
inline bool w73_idx_fast_topk_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_IDX_FAST_TOPK");
        if (v && v[0]) return std::atoi(v) != 0;
        return w73_idx_r2_on();
    }();
    return on;
}
inline bool w73_idx_fast_cand_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_IDX_FAST_CAND");
        if (v && v[0]) return std::atoi(v) != 0;
        return w73_idx_r2_on();
    }();
    return on;
}
inline bool w73_idx_noscreen_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_IDX_NOSCREEN");
        if (v && v[0]) return std::atoi(v) != 0;
        return w73_idx_r2_on();
    }();
    return on;
}
// Wave 73 (r40):
//   DSV41_W73_IDX_R3=1 : Both Cut 1A (zero-DRAM fused masked_later L24..36) +
//                        Cut 1B (4-page SMEM-shared 8-warp main/tail scorer for L2/8/14/20).
//   DSV41_W73_IDX_R3=2 : Cut 1A (masked_later) only.
//   DSV41_W73_IDX_R3=3 : Cut 1B (smem4_w8 main/tail) only.
inline int w73_idx_r3_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_IDX_R3");
        return (v && v[0]) ? std::atoi(v) : 0;
    }();
    return mode;
}
inline int w73_idx_min_fused_vis() {
    static const int min_vis = [] {
        const char* v = std::getenv("DSV41_W73_IDX_MIN_VIS");
        if (v && v[0]) {
            const int m = std::atoi(v);
            return (m >= 2048) ? m : 2048;
        }
        return (w73_idx_r2_on() || w73_idx_r3_mode() > 0) ? 4096 : 8192;
    }();
    return min_vis;
}

// Single-pass fused BF16 key pack -> tiled uint4 pk + ks + optional Higham envelope.
// 100% bit-exact vs mxfp4_pack_bf16_keys + sp64::index::tile_keys + mxfp4_build_envelopes;
// eliminates sc.raw write/read and the second full BF16 index_k pass for envelopes.
template <bool BUILD_ENV>
__global__ __launch_bounds__(256) void mxfp4_pack_tile_env_fused(
    const __nv_bfloat16* __restrict__ ik, int nvalid, int nkeys,
    uint4* __restrict__ pk, uint32_t* __restrict__ ks,
    tp4fast::PageEnvelope* __restrict__ env, int page_off = 0) {
    const int p = page_off + blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base_key = p * 64;
    if (base_key >= nkeys) return;

    __shared__ uint16_t sh_mx[8][128];
    uint32_t mx_abs[4] = {0u, 0u, 0u, 0u};

    #pragma unroll 2
    for (int i = 0; i < 8; ++i) {
        const int key = base_key + warp * 8 + i;
        if (key >= nvalid) {
            if ((lane & 7) == 0) pk[(size_t)key * 4 + (lane >> 3)] = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) ks[key] = 0u;
            continue;
        }
        const __nv_bfloat16* row = ik + (size_t)key * INDEX_HEAD_DIM;
        uint32_t sw = 0u;
        uint32_t wb[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __nv_bfloat16 bv = row[b * 32 + lane];
            if constexpr (BUILD_ENV) {
                const uint32_t ab = uint32_t(__bfloat16_as_ushort(bv) & 32767u);
                if (ab > mx_abs[b]) mx_abs[b] = ab;
            }
            const float val = __bfloat162float(bv);
            float amax = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
            const uint8_t sb = ue8m0_byte_ceil(amax);
            const float scale = tp4fast::ue8m0_to_float(sb);
            const uint32_t nib = uint32_t(tp4fast::e2m1_encode(val / scale) & 15);
            const uint32_t other = __shfl_xor_sync(0xffffffffu, nib, 1);
            const uint32_t byte_v = (nib & 15u) | ((other & 15u) << 4);
            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, byte_v, 2);
            const uint32_t b2 = __shfl_xor_sync(0xffffffffu, byte_v, 4);
            const uint32_t b3 = __shfl_xor_sync(0xffffffffu, byte_v, 6);
            if ((lane & 7) == 0)
                wb[b] = byte_v | (b1 << 8) | (b2 << 16) | (b3 << 24);
            sw |= uint32_t(sb) << (8 * b);
        }
        if ((lane & 7) == 0)
            pk[(size_t)key * 4 + (lane >> 3)] = make_uint4(wb[0], wb[1], wb[2], wb[3]);
        if (lane == 0) ks[key] = sw;
    }

    if constexpr (BUILD_ENV) {
        const bool closed = (base_key + 64 <= nvalid);
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            sh_mx[warp][b * 32 + lane] = closed ? uint16_t(mx_abs[b]) : uint16_t(0);
        __syncthreads();
        if (tid < 128) {
            uint16_t m = sh_mx[0][tid];
            #pragma unroll
            for (int w = 1; w < 8; ++w)
                if (sh_mx[w][tid] > m) m = sh_mx[w][tid];
            env[p].max_abs[tid] = m;
            if (tid == 0) {
                env[p].block_scale = 0.f;
                env[p].finalized = closed ? 1 : 0;
                env[p].pad[0] = env[p].pad[1] = env[p].pad[2] = 0;
            }
        }
    }
}

struct XmlSeedGeom {
    int cta_lim;
    int n_sinks;
    int n_strided;
    int stride;
    int n_extra;

    __device__ __forceinline__ static XmlSeedGeom make(
            int rbase, int r0, V2RowPos rp, int ratio, int max_seq, int k_stride) {
        const int pos0 = rp.pos(r0 + rbase);
        int vis0 = (pos0 + 1) / ratio;
        if (vis0 > max_seq) vis0 = max_seq;
        const int cl = (vis0 > NSA_SEED) ? ((vis0 - NSA_SEED) / NSA_PAGE) : 0;
        const int ns = cl < 8 ? cl : 8;
        const int rem = cl - ns;
        int st = 1, nst = 0;
        if (rem > 0 && k_stride > 0) {
            if (rem <= k_stride) { st = 1; nst = rem; }
            else { st = rem / k_stride; nst = k_stride; }
        }
        return XmlSeedGeom{cl, ns, nst, st, ns + nst};
    }
    __device__ __forceinline__ int extra_page(int si) const {
        return (si < n_sinks) ? si : (n_sinks + (si - n_sinks) * stride);
    }
    __device__ __forceinline__ bool is_extra(int p) const {
        if (p < n_sinks) return true;
        if (n_strided <= 0 || p >= cta_lim) return false;
        const int off = p - n_sinks;
        const int q = off / stride;
        return (q < n_strided) && (q * stride == off);
    }
};

struct alignas(16) XmlPageStage {
    uint4 pk[256];    // 64 keys * 4 uint4 = 4,096 B
    uint32_t ks[64];  // 64 keys * 4 B     =   256 B
};

__device__ __forceinline__ void xml_cp16_page(
        XmlPageStage& dst, const uint4* __restrict__ keys, const uint32_t* __restrict__ ks,
        int p, int tid) {
    const unsigned spk = static_cast<unsigned>(__cvta_generic_to_shared(&dst.pk[tid]));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(spk), "l"(keys + (size_t)p * 256 + tid) : "memory");
    if (tid < 16) {
        const unsigned sks = static_cast<unsigned>(
            __cvta_generic_to_shared(reinterpret_cast<uint4*>(dst.ks) + tid));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(sks), "l"(reinterpret_cast<const uint4*>(ks + (size_t)p * 64) + tid)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <bool FROM_SMEM>
__device__ __forceinline__ void xml_score_page_regs(
        const uint4 qa[2][2], const unsigned sa[2], const float w[2][2],
        const XmlPageStage* sh_stage, const uint4* __restrict__ keys,
        const unsigned* __restrict__ ks, int p, int lane, int a, int b,
        float& v0, float& v1) {
    float val[2][8][2];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint4 k;
        unsigned scale;
        if constexpr (FROM_SMEM) {
            k = sh_stage->pk[i * 32 + lane];
            scale = sh_stage->ks[i * 8 + a];
        } else {
            const int key = p * 64 + 8 * i + a;
            k = __ldg(keys + (size_t)key * 4 + b);
            scale = __ldg(ks + key);
        }
        float d0[4] = {}, d1[4] = {};
        const uint2 k_lo = make_uint2(k.x, k.y);
        const uint2 k_hi = make_uint2(k.z, k.w);
        sp64::index::mx4<0>(d0, qa[0][0], k_lo, sa[0], scale);
        sp64::index::mx4<0>(d1, qa[1][0], k_lo, sa[1], scale);
        sp64::index::mx4<2>(d0, qa[0][1], k_hi, sa[0], scale);
        sp64::index::mx4<2>(d1, qa[1][1], k_hi, sa[1], scale);
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            val[0][i][l] = w[0][0] * fmaxf(d0[l], 0.f) + w[0][1] * fmaxf(d0[l + 2], 0.f);
            val[1][i][l] = w[1][0] * fmaxf(d1[l], 0.f) + w[1][1] * fmaxf(d1[l + 2], 0.f);
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            #pragma unroll
            for (int i = 0; i < off; ++i) {
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const float x = val[j][i][l], y = val[j][i + off][l];
                    const float other = __shfl_xor_sync(~0u, (a & off) ? x : y, off * 4);
                    val[j][i][l] = ((a & off) ? y : x) + other;
                }
            }
        }
    }
    v0 = val[0][0][0] + val[1][0][0];
    v1 = val[0][0][1] + val[1][0][1];
}

// Phase 1 of W73 fused indexer: score compact multi-region seed pages (sinks + strided + recent)
// using Q8 SMEM-shared key reuse. Writes ordinal scores into compact seed_ord [t, seed_pitch]
// (L2-resident!) and, on SOURCE (L20), also emits exact bkey_out for all seed pages.
template <bool SOURCE, bool USE_SMEM>
__global__ __launch_bounds__(256) void mxfp4_score_seed_q8(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, uint32_t* __restrict__ seed_ord, int seed_pitch,
    int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq, int k_stride,
    uint32_t* __restrict__ bkey_out, int bkey_pitch, int real_max_seq = 0) {
    const int rbase = blockIdx.x * 8;
    if (rbase >= tile_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31, a = lane >> 2, b = lane & 3;
    const int r = rbase + warp;
    const int r_last = (rbase + 7 < tile_rows) ? (rbase + 7) : (tile_rows - 1);
    int vis_last = (rp.pos(r0 + r_last) + 1) / ratio;
    if (vis_last > max_seq) vis_last = max_seq;
    if (vis_last <= INDEX_TOPK) return;

    const XmlSeedGeom sg = XmlSeedGeom::make(rbase, r0, rp, ratio, max_seq, k_stride);
    const int cta_page_hi = (vis_last + 63) / 64;
    const int total_sp = sg.n_extra + (cta_page_hi - sg.cta_lim);
    if (total_sp <= 0) return;

    int vis = 0;
    bool active_row = false;
    int page_hi = 0;
    int nb = 0;
    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    if (r < tile_rows) {
        const int pos = rp.pos(r0 + r);
        vis = (pos + 1) / ratio;
        if (vis > max_seq) vis = max_seq;
        if (vis > INDEX_TOPK) {
            active_row = true;
            page_hi = (vis + 63) / 64;
            int rvis = (pos + 1) / ratio;
            const int rmax = real_max_seq > 0 ? real_max_seq : max_seq;
            if (rvis > rmax) rvis = rmax;
            nb = (rvis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int base = r * 32 + j * 16 + a;
                const uint4 x = q[base * 4 + b], y = q[(base + 8) * 4 + b];
                qa[j][0] = make_uint4(x.x, y.x, x.y, y.y);
                qa[j][1] = make_uint4(x.z, y.z, x.w, y.w);
                sa[j] = qs[base + (b & 1) * 8];
                w[j][0] = weights[base];
                w[j][1] = weights[base + 8];
            }
        }
    }

    __shared__ XmlPageStage sh_p[2];
    auto page_for = [&](int si) -> int {
        return (si < sg.n_extra) ? sg.extra_page(si) : (sg.cta_lim + (si - sg.n_extra));
    };
    auto emit_seed = [&](int si, int p, int stage) {
        if (!active_row || p >= page_hi) return;
        float v0, v1;
        xml_score_page_regs<USE_SMEM>(qa, sa, w, &sh_p[stage], keys, ks, p, lane, a, b, v0, v1);
        const int g = p * 64 + lane * 2;
        const uint32_t o0 = (g < vis) ? tp4fast::f2ord(v0) : 0u;
        const uint32_t o1 = (g + 1 < vis) ? tp4fast::f2ord(v1) : 0u;
        uint32_t* dst = seed_ord + (size_t)r * (size_t)seed_pitch + si * 64 + lane * 2;
        asm volatile("st.global.v2.u32 [%0], {%1, %2};" :: "l"(dst), "r"(o0), "r"(o1) : "memory");
        if constexpr (SOURCE) {
            if (bkey_out != nullptr) {
                const int blk = p * 8 + a;
                float bm = (g + 1 < vis) ? fmaxf(v0, v1)
                                         : ((g < vis) ? v0 : -3.402823466e+38f);
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                if (b == 0 && blk < nb) {
                    bkey_out[(size_t)r * (size_t)bkey_pitch + blk] =
                        (blk == nb - 1) ? 0xffffffffu : tp4fast::f2ord(bm);
                }
            }
        }
    };

    if constexpr (USE_SMEM) {
        xml_cp16_page(sh_p[0], keys, ks, page_for(0), tid);
        for (int si = 0; si < total_sp; ++si) {
            const int cur = si & 1;
            const int nxt = cur ^ 1;
            if (si + 1 < total_sp) {
                xml_cp16_page(sh_p[nxt], keys, ks, page_for(si + 1), tid);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();
            emit_seed(si, page_for(si), cur);
            if (si + 1 < total_sp) __syncthreads();
        }
    } else {
        for (int si = 0; si < total_sp; ++si) emit_seed(si, page_for(si), 0);
    }
}

// Phase 2 of W73 fused indexer: compute exact 512th-largest seed threshold from seed_ord
// AND emit all seed keys with ord >= thr directly into cand[lr].
__global__ __launch_bounds__(128) void mxfp4_seed_threshold_emit(
    const uint32_t* __restrict__ seed_ord, int seed_pitch,
    uint32_t* __restrict__ thr_out, uint2* __restrict__ cand, int cand_cap,
    uint32_t* __restrict__ cand_cnt, int r0, int tile_rows, V2RowPos rp,
    int ratio, int max_seq, int k_stride) {
    const int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int pos = rp.pos(r0 + lr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK) {
        if (tid == 0) { thr_out[lr] = 0u; cand_cnt[lr] = 0u; }
        return;
    }
    const int rbase = lr & ~7;
    const XmlSeedGeom sg = XmlSeedGeom::make(rbase, r0, rp, ratio, max_seq, k_stride);
    const int page_hi = (vis + 63) / 64;
    const int n_sp = sg.n_extra + (page_hi - sg.cta_lim);
    const int n_seed_keys = n_sp * 64;
    const uint32_t* srow = seed_ord + (size_t)lr * (size_t)seed_pitch;

    struct SeedKey {
        const uint32_t* p;
        __device__ uint32_t operator()(int i) const { return __ldg(p + i); }
    } key{srow};
    __shared__ int hist[4 * 256];
    const uint32_t thr = tp4fast::radix_topk_thr(n_seed_keys, INDEX_TOPK, tid, 128, key, hist);
    __shared__ int sh_cnt;
    if (tid == 0) {
        thr_out[lr] = thr;
        sh_cnt = 0;
    }
    __syncthreads();
    if (thr == 0u) {
        if (tid == 0) cand_cnt[lr] = 0u;
        return;
    }

    uint2* cdst = cand + (size_t)lr * (size_t)cand_cap;
    for (int base = 0; base < n_seed_keys; base += 128) {
        const int idx = base + tid;
        bool hit = false;
        uint32_t ord = 0u;
        uint32_t g = 0u;
        if (idx < n_seed_keys) {
            ord = __ldg(srow + idx);
            if (ord >= thr && ord != 0u) {
                const int si = idx >> 6;
                const int p = (si < sg.n_extra) ? sg.extra_page(si) : (sg.cta_lim + (si - sg.n_extra));
                const int gg = p * 64 + (idx & 63);
                if (gg < vis) {
                    hit = true;
                    g = uint32_t(gg);
                }
            }
        }
        const unsigned vm = __ballot_sync(0xffffffffu, hit);
        if (vm) {
            const int leader = __ffs((int)vm) - 1;
            int base_slot = 0;
            if (lane == leader) base_slot = atomicAdd(&sh_cnt, __popc(vm));
            base_slot = __shfl_sync(vm, base_slot, leader);
            if (hit) {
                const int slot = base_slot + __popc(vm & ((1u << lane) - 1u));
                if (slot < cand_cap) {
                    uint2* dst = cdst + slot;
                    asm volatile("st.global.v2.u32 [%0], {%1, %2};" :: "l"(dst), "r"(ord), "r"(g) : "memory");
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) cand_cnt[lr] = uint32_t(sh_cnt);
}

// Phase 3 of W73 fused indexer: score all remaining non-seed, non-rejected pages in [0, cta_lim)
// using Q8 SMEM-shared key reuse and emit ONLY keys with ord >= seed_thr directly into cand[r].
// NEVER writes full FP32 scores to DRAM! On SOURCE (L20), also writes bkey_out[r, blk] (0-ULP).
template <bool SOURCE, bool SCREEN, bool USE_SMEM>
__global__ __launch_bounds__(256) void mxfp4_score_main_q8(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, const uint8_t* __restrict__ reject, int reject_stride,
    const uint32_t* __restrict__ thr_in, uint2* __restrict__ cand, int cand_cap,
    uint32_t* __restrict__ cand_cnt, int r0, int tile_rows, V2RowPos rp, int ratio,
    int max_seq, int k_stride, uint32_t* __restrict__ bkey_out, int bkey_pitch) {
    const int rbase = blockIdx.x * 8;
    if (rbase >= tile_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31, a = lane >> 2, b = lane & 3;
    const int r = rbase + warp;
    const int r_last = (rbase + 7 < tile_rows) ? (rbase + 7) : (tile_rows - 1);
    int vis_last = (rp.pos(r0 + r_last) + 1) / ratio;
    if (vis_last > max_seq) vis_last = max_seq;
    if (vis_last <= INDEX_TOPK) return;

    const XmlSeedGeom sg = XmlSeedGeom::make(rbase, r0, rp, ratio, max_seq, k_stride);
    if (sg.cta_lim <= 0) return;

    int vis = 0;
    bool active_row = false;
    int nb = 0;
    uint32_t my_thr = 0xffffffffu;
    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    const uint8_t* rj = nullptr;
    uint2* cdst = nullptr;
    const bool single_y = (gridDim.y == 1);
    int local_cnt = 0;
    if (r < tile_rows) {
        const int pos = rp.pos(r0 + r);
        vis = (pos + 1) / ratio;
        if (vis > max_seq) vis = max_seq;
        if (vis > INDEX_TOPK) {
            active_row = true;
            nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
            my_thr = thr_in[r];
            if constexpr (SCREEN) rj = reject + (size_t)r * (size_t)reject_stride;
            cdst = cand + (size_t)r * (size_t)cand_cap;
            if (single_y && lane == 0) local_cnt = int(cand_cnt[r]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int base = r * 32 + j * 16 + a;
                const uint4 x = q[base * 4 + b], y = q[(base + 8) * 4 + b];
                qa[j][0] = make_uint4(x.x, y.x, x.y, y.y);
                qa[j][1] = make_uint4(x.z, y.z, x.w, y.w);
                sa[j] = qs[base + (b & 1) * 8];
                w[j][0] = weights[base];
                w[j][1] = weights[base + 8];
            }
        }
    }

    __shared__ XmlPageStage sh_p[2];
    __shared__ unsigned sh_wmask[8];
    __shared__ int sh_plist[32];

    auto process_page = [&](int p, int stage) {
        float v0, v1;
        xml_score_page_regs<USE_SMEM>(qa, sa, w, &sh_p[stage], keys, ks, p, lane, a, b, v0, v1);
        const int g = p * 64 + lane * 2;
        if constexpr (SOURCE) {
            if (bkey_out != nullptr) {
                const int blk = p * 8 + a;
                float bm = (g + 1 < vis) ? fmaxf(v0, v1)
                                         : ((g < vis) ? v0 : -3.402823466e+38f);
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                if (b == 0 && blk < nb) {
                    bkey_out[(size_t)r * (size_t)bkey_pitch + blk] =
                        (blk == nb - 1) ? 0xffffffffu : tp4fast::f2ord(bm);
                }
            }
        }
        if (my_thr == 0u) return;
        const uint32_t o0 = (g < vis) ? tp4fast::f2ord(v0) : 0u;
        const uint32_t o1 = (g + 1 < vis) ? tp4fast::f2ord(v1) : 0u;
        const bool h0 = (o0 >= my_thr) && (o0 != 0u);
        const bool h1 = (o1 >= my_thr) && (o1 != 0u);
        const unsigned m0 = __ballot_sync(0xffffffffu, h0);
        const unsigned m1 = __ballot_sync(0xffffffffu, h1);
        const int n0 = __popc(m0), n1 = __popc(m1);
        const int ntot = n0 + n1;
        if (ntot) {
            int base_slot = 0;
            if (lane == 0) {
                if (single_y) {
                    base_slot = local_cnt;
                    local_cnt += ntot;
                } else {
                    base_slot = int(atomicAdd(&cand_cnt[r], uint32_t(ntot)));
                }
            }
            base_slot = __shfl_sync(0xffffffffu, base_slot, 0);
            if (h0) {
                const int s0 = base_slot + __popc(m0 & ((1u << lane) - 1u));
                if (s0 < cand_cap) {
                    uint2* dst = cdst + s0;
                    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                 :: "l"(dst), "r"(o0), "r"(uint32_t(g)) : "memory");
                }
            }
            if (h1) {
                const int s1 = base_slot + n0 + __popc(m1 & ((1u << lane) - 1u));
                if (s1 < cand_cap) {
                    uint2* dst = cdst + s1;
                    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                 :: "l"(dst), "r"(o1), "r"(uint32_t(g + 1)) : "memory");
                }
            }
        }
    };

    for (int pg = blockIdx.y; pg * 32 < sg.cta_lim; pg += gridDim.y) {
        const int p = pg * 32 + lane;
        bool need = active_row && (p < sg.cta_lim) && !sg.is_extra(p);
        if constexpr (SCREEN) {
            if (need && rj[p]) need = false;
        }
        const unsigned wmask = __ballot_sync(0xffffffffu, need);
        if constexpr (USE_SMEM) {
            if (lane == 0) sh_wmask[warp] = wmask;
            __syncthreads();
            const unsigned cta_mask = sh_wmask[0] | sh_wmask[1] | sh_wmask[2] | sh_wmask[3] |
                                      sh_wmask[4] | sh_wmask[5] | sh_wmask[6] | sh_wmask[7];
            __syncthreads();
            if (!cta_mask) continue;
            const int n_act = __popc(cta_mask);
            if (tid < 32 && ((cta_mask >> tid) & 1u)) {
                const int pos_l = __popc(cta_mask & ((1u << tid) - 1u));
                sh_plist[pos_l] = pg * 32 + tid;
            }
            __syncthreads();
            xml_cp16_page(sh_p[0], keys, ks, sh_plist[0], tid);
            for (int idx = 0; idx < n_act; ++idx) {
                const int cur = idx & 1;
                const int nxt = cur ^ 1;
                if (idx + 1 < n_act) {
                    xml_cp16_page(sh_p[nxt], keys, ks, sh_plist[idx + 1], tid);
                    asm volatile("cp.async.wait_group 1;" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
                __syncthreads();
                const int pp = sh_plist[idx];
                if ((wmask >> (pp - pg * 32)) & 1u) process_page(pp, cur);
                if (idx + 1 < n_act) __syncthreads();
            }
        } else {
            unsigned m = wmask;
            while (m) {
                const int bit = __ffs((int)m) - 1;
                m &= m - 1;
                process_page(pg * 32 + bit, 0);
            }
        }
    }
    if (single_y && active_row && lane == 0) cand_cnt[r] = uint32_t(local_cnt);
}

__device__ __forceinline__ uint32_t xml_bucket_thr_u2(
    const uint2* pairs, int n, int need, int tid, int nth, int* sh, int* out) {
    uint32_t prefix = 0u, mask = 0u;
    int rem = need;
    const int lane = tid & 31;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nth) sh[i] = 0;
        __syncthreads();
        for (int base = 0; base < n; base += nth) {
            const int i = base + tid;
            bool ok = i < n;
            uint32_t k = ok ? __ldg(&pairs[i].x) : 0u;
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

// Phase 4 of W73 fused indexer: exact top-512 selection from compact cand[lr] with
// bit-exact ascending-key tie-breaking via sbits. Any row with cnt < 512 or cnt > cand_cap
// appends itself to ovf_rows for the zero-sync exact fallback.
__global__ __launch_bounds__(256) void mxfp4_topk_from_cand(
    const uint2* __restrict__ cand, int cand_cap, const uint32_t* __restrict__ cand_cnt,
    int32_t* __restrict__ topk, int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq,
    int smem_cache_cap, int sbits_off, uint32_t* __restrict__ bits_glob, int bits_stride,
    uint32_t* __restrict__ ovf_cnt, uint32_t* __restrict__ ovf_rows) {
    const int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int pr = r0 + lr;
    const int pos = rp.pos(pr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t* out = topk + (size_t)pr * INDEX_TOPK;
    if (vis <= INDEX_TOPK) {
        for (int i = tid; i < INDEX_TOPK; i += nth) out[i] = (i < vis) ? i : -1;
        return;
    }
    const int cnt = int(cand_cnt[lr]);
    if (cnt < INDEX_TOPK || cnt > cand_cap) {
        if (tid == 0) {
            const uint32_t slot = atomicAdd(ovf_cnt, 1u);
            ovf_rows[slot] = uint32_t(lr);
        }
        return;
    }

    extern __shared__ __align__(16) unsigned char dyn[];
    __shared__ int rhist[256];
    __shared__ int sh_bin[4];
    __shared__ int sh_scan[16];

    const uint2* crow = cand + (size_t)lr * (size_t)cand_cap;
    const int W = (2 * vis + 31) >> 5;
    uint32_t* sbits = bits_glob
        ? (bits_glob + (size_t)lr * (size_t)bits_stride)
        : reinterpret_cast<uint32_t*>(dyn + sbits_off);

    const bool use_cache = (smem_cache_cap > 0) && (cnt <= smem_cache_cap);
    uint32_t thr = 0u;
    int n_strict = 0;

    if (use_cache) {
        uint32_t* sh_ord = reinterpret_cast<uint32_t*>(dyn);
        uint32_t* sh_pos = sh_ord + smem_cache_cap;
        for (int i = tid; i < cnt; i += nth) {
            const uint2 p = __ldg(crow + i);
            sh_ord[i] = p.x;
            sh_pos[i] = p.y;
        }
        for (int i = tid; i < W; i += nth) sbits[i] = 0u;
        __syncthreads();
        thr = xml_bucket_thr(sh_ord, cnt, INDEX_TOPK, tid, nth, rhist, sh_bin);
        int ex = 0;
        for (int i = tid; i < cnt; i += nth) {
            const uint32_t o = sh_ord[i];
            if (o > thr) {
                ++ex;
                const int g = int(sh_pos[i]);
                atomicOr(&sbits[(2 * g) >> 5], 1u << ((2 * g) & 31));
            } else if (o == thr) {
                const int g = int(sh_pos[i]);
                atomicOr(&sbits[(2 * g) >> 5], 2u << ((2 * g) & 31));
            }
        }
        n_strict = xml_block_sum(ex, tid, nth, sh_scan);
    } else {
        for (int i = tid; i < W; i += nth) sbits[i] = 0u;
        __syncthreads();
        thr = xml_bucket_thr_u2(crow, cnt, INDEX_TOPK, tid, nth, rhist, sh_bin);
        int ex = 0;
        for (int i = tid; i < cnt; i += nth) {
            const uint2 p = __ldg(crow + i);
            if (p.x > thr) {
                ++ex;
                const int g = int(p.y);
                atomicOr(&sbits[(2 * g) >> 5], 1u << ((2 * g) & 31));
            } else if (p.x == thr) {
                const int g = int(p.y);
                atomicOr(&sbits[(2 * g) >> 5], 2u << ((2 * g) & 31));
            }
        }
        n_strict = xml_block_sum(ex, tid, nth, sh_scan);
    }
    xml_emit_from_sbits(out, sbits, W, INDEX_TOPK, n_strict, tid, nth, sh_scan);
}

// Zero-sync exact overflow fallback scorer (exits in < 3 us when *ovf_cnt == 0).
__global__ __launch_bounds__(128) void mxfp4_score_ovf_rows(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, float* __restrict__ scores,
    const uint32_t* __restrict__ ovf_cnt, const uint32_t* __restrict__ ovf_rows,
    int r0, V2RowPos rp, int ratio, int max_seq, int pitch, int max_ovf = 0, int ovf_off = 0) {
    const int n_ovf = int(*ovf_cnt);
    const int slot = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int oi = ovf_off + slot;
    if (oi >= n_ovf || (max_ovf > 0 && slot >= max_ovf)) return;
    const int r = int(ovf_rows[oi]);
    const int lane = threadIdx.x & 31, a = lane >> 2, b = lane & 3;
    const int pos = rp.pos(r0 + r);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK) return;
    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int base = r * 32 + j * 16 + a;
        const uint4 x = q[base * 4 + b], y = q[(base + 8) * 4 + b];
        qa[j][0] = make_uint4(x.x, y.x, x.y, y.y);
        qa[j][1] = make_uint4(x.z, y.z, x.w, y.w);
        sa[j] = qs[base + (b & 1) * 8];
        w[j][0] = weights[base];
        w[j][1] = weights[base + 8];
    }
    const int page_hi = (vis + 63) / 64;
    for (int p = blockIdx.y; p < page_hi; p += gridDim.y) {
        float v0, v1;
        xml_score_page_regs<false>(qa, sa, w, nullptr, keys, ks, p, lane, a, b, v0, v1);
        const int g = p * 64 + lane * 2;
        float* out = scores + (size_t)slot * (size_t)pitch + g;
        if (g + 1 < vis) {
            asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};"
                         :: "l"(out), "f"(v0), "f"(v1) : "memory");
        } else if (g < vis) {
            out[0] = v0;
        }
    }
}

// Zero-sync exact overflow fallback top-k (exits in < 3 us when *ovf_cnt == 0).
__global__ __launch_bounds__(256) void mxfp4_topk_ovf_rows(
    const float* __restrict__ scores, int pitch, int32_t* __restrict__ topk,
    const uint32_t* __restrict__ ovf_cnt, const uint32_t* __restrict__ ovf_rows,
    int r0, V2RowPos rp, int ratio, int max_seq, int sh_union,
    uint32_t* __restrict__ bits_glob, int bits_stride, int max_ovf = 0, int ovf_off = 0) {
    const int n_ovf = int(*ovf_cnt);
    const int slot = blockIdx.x;
    const int oi = ovf_off + slot;
    if (oi >= n_ovf || (max_ovf > 0 && slot >= max_ovf)) return;
    const int lr = int(ovf_rows[oi]);
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int lane = tid & 31;
    const int pr = r0 + lr;
    const int pos = rp.pos(pr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t* out = topk + (size_t)pr * INDEX_TOPK;
    if (vis <= INDEX_TOPK) {
        for (int i = tid; i < INDEX_TOPK; i += nth) out[i] = (i < vis) ? i : -1;
        return;
    }
    const float* sc = scores + (size_t)slot * (size_t)pitch;
    extern __shared__ __align__(16) unsigned char dyn[];
    int* hist = reinterpret_cast<int*>(dyn);
    uint32_t* bucket = reinterpret_cast<uint32_t*>(dyn);
    uint32_t* sbits = bits_glob
        ? (bits_glob + (size_t)slot * (size_t)bits_stride)
        : reinterpret_cast<uint32_t*>(dyn);
    int* rhist = reinterpret_cast<int*>(dyn + sh_union);
    __shared__ int sh_scan[16];
    __shared__ int sh_bin[4];
    __shared__ int sh_bc;

    for (int i = tid; i < XML_BUCKET_BINS; i += nth) hist[i] = 0;
    __syncthreads();
    const int step4 = 4 * nth;
    for (int base = 0; base < vis; base += step4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int g = base + tid + j * nth;
            if (g < vis) {
                const uint32_t ord = tp4fast::f2ord(__ldg(sc + g));
                if (ord != 0u) atomicAdd(&hist[ord >> 19], 1);
            }
        }
    }
    __syncthreads();
    int lv = 0;
    for (int i = tid; i < XML_BUCKET_BINS; i += nth) lv += hist[i];
    const int valid = xml_block_sum(lv, tid, nth, sh_scan);
    const int k = valid < INDEX_TOPK ? valid : INDEX_TOPK;
    if (k <= 0) {
        for (int i = tid; i < INDEX_TOPK; i += nth) out[i] = -1;
        return;
    }
    xml_find_bin<XML_BUCKET_BINS>(hist, k, tid, sh_bin);
    const int b_thr = sh_bin[0];
    const int n_gt = sh_bin[1];
    const int no = k - n_gt;
    const int cnt_bucket = sh_bin[2];
    uint32_t thr = 0u;
    int n_strict = 0;
    if (cnt_bucket <= XML_BUCKET_CAP) {
        if (tid == 0) sh_bc = 0;
        __syncthreads();
        for (int base = 0; base < vis; base += step4) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = base + tid + j * nth;
                const uint32_t ord = (g < vis) ? tp4fast::f2ord(__ldg(sc + g)) : 0u;
                const bool hit = (g < vis) && (ord != 0u) && (int(ord >> 19) == b_thr);
                const unsigned vm = __ballot_sync(~0u, hit);
                if (vm) {
                    const int leader = __ffs((int)vm) - 1;
                    int bs = 0;
                    if (lane == leader) bs = atomicAdd(&sh_bc, __popc(vm));
                    bs = __shfl_sync(vm, bs, leader);
                    if (hit) {
                        const int slot = bs + __popc(vm & ((1u << lane) - 1u));
                        if (slot < XML_BUCKET_CAP) bucket[slot] = ord;
                    }
                }
            }
        }
        __syncthreads();
        const int bc = sh_bc;
        thr = xml_bucket_thr(bucket, bc, no, tid, nth, rhist, sh_bin);
        int ex = 0;
        for (int i = tid; i < bc; i += nth)
            if (bucket[i] > thr) ++ex;
        n_strict = n_gt + xml_block_sum(ex, tid, nth, sh_scan);
    } else {
        for (int i = tid; i < 1024; i += nth) hist[i] = 0;
        __syncthreads();
        for (int base = 0; base < vis; base += step4) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = base + tid + j * nth;
                if (g < vis) {
                    const uint32_t ord = tp4fast::f2ord(__ldg(sc + g));
                    if (ord != 0u && int(ord >> 19) == b_thr) atomicAdd(&hist[(ord >> 9) & 1023], 1);
                }
            }
        }
        __syncthreads();
        xml_find_bin<1024>(hist, no, tid, sh_bin);
        const int b2 = sh_bin[0];
        const int n_gt2 = n_gt + sh_bin[1];
        const int need2 = k - n_gt2;
        const uint32_t prefix23 = ((uint32_t)b_thr << 19) | ((uint32_t)b2 << 9);
        for (int i = tid; i < 512; i += nth) rhist[i] = 0;
        __syncthreads();
        for (int base = 0; base < vis; base += step4) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = base + tid + j * nth;
                if (g < vis) {
                    const uint32_t ord = tp4fast::f2ord(__ldg(sc + g));
                    if (ord != 0u && (ord >> 9) == (prefix23 >> 9)) atomicAdd(&rhist[ord & 511], 1);
                }
            }
        }
        __syncthreads();
        xml_find_bin<512>(rhist, need2, tid, sh_bin);
        thr = prefix23 | (uint32_t)sh_bin[0];
        n_strict = n_gt2 + sh_bin[1];
    }
    for (int i = k + tid; i < INDEX_TOPK; i += nth) out[i] = -1;
    const int W = (2 * vis + 31) >> 5;
    for (int i = tid; i < W; i += nth) sbits[i] = 0u;
    __syncthreads();
    for (int base = 0; base < vis; base += step4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int g = base + tid + j * nth;
            if (g < vis) {
                const uint32_t ord = tp4fast::f2ord(__ldg(sc + g));
                if (ord > thr) atomicOr(&sbits[(2 * g) >> 5], 1u << ((2 * g) & 31));
                else if (ord == thr && ord != 0u) atomicOr(&sbits[(2 * g) >> 5], 2u << ((2 * g) & 31));
            }
        }
    }
    __syncthreads();
    xml_emit_from_sbits(out, sbits, W, k, n_strict, tid, nth, sh_scan);
}

// ==================== Wave 73 Round 2: L2-Direct Interleaved Main + Fast TopK/Cand + PRE/TAIL Overlap ====================
template <bool MERGE_J>
__device__ __forceinline__ void xml_score_page_l2_fast(
    const uint4 qa[2][2], const unsigned sa[2], const float w[2][2],
    const uint4* __restrict__ keys, const unsigned* __restrict__ ks,
    int p, int a, int b, float& v0, float& v1) {
    if constexpr (MERGE_J) {
        float val[8][2];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = p * 64 + 8 * i + a;
            const uint4 k = __ldg(keys + (size_t)key * 4 + b);
            const unsigned scale = __ldg(ks + key);
            float d0[4] = {}, d1[4] = {};
            const uint2 k_lo = make_uint2(k.x, k.y);
            const uint2 k_hi = make_uint2(k.z, k.w);
            sp64::index::mx4<0>(d0, qa[0][0], k_lo, sa[0], scale);
            sp64::index::mx4<0>(d1, qa[1][0], k_lo, sa[1], scale);
            sp64::index::mx4<2>(d0, qa[0][1], k_hi, sa[0], scale);
            sp64::index::mx4<2>(d1, qa[1][1], k_hi, sa[1], scale);
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                const float s0 = w[0][0] * fmaxf(d0[l], 0.f) + w[0][1] * fmaxf(d0[l + 2], 0.f);
                const float s1 = w[1][0] * fmaxf(d1[l], 0.f) + w[1][1] * fmaxf(d1[l + 2], 0.f);
                val[i][l] = s0 + s1;
            }
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            #pragma unroll
            for (int i = 0; i < off; ++i) {
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const float x = val[i][l], y = val[i + off][l];
                    const float other = __shfl_xor_sync(~0u, (a & off) ? x : y, off * 4);
                    val[i][l] = ((a & off) ? y : x) + other;
                }
            }
        }
        v0 = val[0][0];
        v1 = val[0][1];
    } else {
        float val[2][8][2];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = p * 64 + 8 * i + a;
            const uint4 k = __ldg(keys + (size_t)key * 4 + b);
            const unsigned scale = __ldg(ks + key);
            float d0[4] = {}, d1[4] = {};
            const uint2 k_lo = make_uint2(k.x, k.y);
            const uint2 k_hi = make_uint2(k.z, k.w);
            sp64::index::mx4<0>(d0, qa[0][0], k_lo, sa[0], scale);
            sp64::index::mx4<0>(d1, qa[1][0], k_lo, sa[1], scale);
            sp64::index::mx4<2>(d0, qa[0][1], k_hi, sa[0], scale);
            sp64::index::mx4<2>(d1, qa[1][1], k_hi, sa[1], scale);
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                val[0][i][l] = w[0][0] * fmaxf(d0[l], 0.f) + w[0][1] * fmaxf(d0[l + 2], 0.f);
                val[1][i][l] = w[1][0] * fmaxf(d1[l], 0.f) + w[1][1] * fmaxf(d1[l + 2], 0.f);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                #pragma unroll
                for (int i = 0; i < off; ++i) {
                    #pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const float x = val[j][i][l], y = val[j][i + off][l];
                        const float other = __shfl_xor_sync(~0u, (a & off) ? x : y, off * 4);
                        val[j][i][l] = ((a & off) ? y : x) + other;
                    }
                }
            }
        }
        v0 = val[0][0][0] + val[1][0][0];
        v1 = val[0][0][1] + val[1][0][1];
    }
}

// Barrier-free L2-direct main scorer (pk+ks is 4.25-8.5 MiB <= 24 MiB GB10 L2).
// Eliminates 2 __syncthreads()/page + cp.async overhead and interleaves mx4<0>(j=0,1)
// before mx4<2>(j=0,1). MERGE_J=false is literal 0-ULP; MERGE_J=true hits REG:75 (6 CTAs/SM).
template <bool SOURCE, bool MERGE_J>
__global__ __launch_bounds__(128) void mxfp4_score_main_l2(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, const uint32_t* __restrict__ thr_in,
    uint2* __restrict__ cand, int cand_cap, uint32_t* __restrict__ cand_cnt,
    int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq, int k_stride,
    uint32_t* __restrict__ bkey_out, int bkey_pitch, int real_max_seq = 0) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= tile_rows) return;
    const int lane = threadIdx.x & 31, a = lane >> 2, b = lane & 3;
    const int rbase = r & ~7;
    const XmlSeedGeom sg = XmlSeedGeom::make(rbase, r0, rp, ratio, max_seq, k_stride);
    if (sg.cta_lim <= 0) return;

    const int pos = rp.pos(r0 + r);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK) return;
    int rvis = (pos + 1) / ratio;
    const int rmax = real_max_seq > 0 ? real_max_seq : max_seq;
    if (rvis > rmax) rvis = rmax;
    const int nb = (rvis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    const uint32_t my_thr = thr_in[r];
    uint2* cdst = cand + (size_t)r * (size_t)cand_cap;
    const bool single_y = (gridDim.y == 1);
    int local_cnt = (single_y && lane == 0) ? int(cand_cnt[r]) : 0;

    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int base = r * 32 + j * 16 + a;
        const uint4 x = q[base * 4 + b], y = q[(base + 8) * 4 + b];
        qa[j][0] = make_uint4(x.x, y.x, x.y, y.y);
        qa[j][1] = make_uint4(x.z, y.z, x.w, y.w);
        sa[j] = qs[base + (b & 1) * 8];
        w[j][0] = weights[base];
        w[j][1] = weights[base + 8];
    }

    for (int p = blockIdx.y; p < sg.cta_lim; p += gridDim.y) {
        if (sg.is_extra(p)) continue;
        float v0, v1;
        xml_score_page_l2_fast<MERGE_J>(qa, sa, w, keys, ks, p, a, b, v0, v1);
        const int g = p * 64 + lane * 2;
        if constexpr (SOURCE) {
            if (bkey_out != nullptr) {
                const int blk = p * 8 + a;
                float bm = (g + 1 < vis) ? fmaxf(v0, v1) : ((g < vis) ? v0 : -3.402823466e+38f);
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                if (b == 0 && blk < nb) {
                    bkey_out[(size_t)r * (size_t)bkey_pitch + blk] =
                        (blk == nb - 1) ? 0xffffffffu : tp4fast::f2ord(bm);
                }
            }
        }
        if (my_thr == 0u) continue;
        const uint32_t o0 = (g < vis) ? tp4fast::f2ord(v0) : 0u;
        const uint32_t o1 = (g + 1 < vis) ? tp4fast::f2ord(v1) : 0u;
        const bool h0 = (o0 >= my_thr) && (o0 != 0u);
        const bool h1 = (o1 >= my_thr) && (o1 != 0u);
        const unsigned m0 = __ballot_sync(0xffffffffu, h0);
        const unsigned m1 = __ballot_sync(0xffffffffu, h1);
        const int n0 = __popc(m0), n1 = __popc(m1);
        const int ntot = n0 + n1;
        if (ntot) {
            int base_slot = 0;
            if (lane == 0) {
                if (single_y) { base_slot = local_cnt; local_cnt += ntot; }
                else          { base_slot = int(atomicAdd(&cand_cnt[r], uint32_t(ntot))); }
            }
            base_slot = __shfl_sync(0xffffffffu, base_slot, 0);
            if (h0) {
                const int s0 = base_slot + __popc(m0 & ((1u << lane) - 1u));
                if (s0 < cand_cap) {
                    uint2* dst = cdst + s0;
                    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                 :: "l"(dst), "r"(o0), "r"(uint32_t(g)) : "memory");
                }
            }
            if (h1) {
                const int s1 = base_slot + n0 + __popc(m1 & ((1u << lane) - 1u));
                if (s1 < cand_cap) {
                    uint2* dst = cdst + s1;
                    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                 :: "l"(dst), "r"(o1), "r"(uint32_t(g + 1)) : "memory");
                }
            }
        }
    }
    if (single_y && lane == 0) cand_cnt[r] = uint32_t(local_cnt);
}

// Tail scorer for PRE+TAIL compressor overlap: scores ONLY the new chunk's pages
// [page_lo, page_hi) into the existing cand_buf / cand_cnt / bkey_out produced by PRE.
template <bool SOURCE, bool MERGE_J>
__global__ __launch_bounds__(128) void mxfp4_score_tail_l2(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, const uint32_t* __restrict__ thr_in,
    uint2* __restrict__ cand, int cand_cap, uint32_t* __restrict__ cand_cnt,
    int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq, int page_lo,
    uint32_t* __restrict__ bkey_out, int bkey_pitch) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= tile_rows) return;
    const int lane = threadIdx.x & 31, a = lane >> 2, b = lane & 3;
    const int pos = rp.pos(r0 + r);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK) return;
    const int page_hi = (vis + 63) / 64;
    if (page_lo >= page_hi) return;
    const int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    const uint32_t my_thr = thr_in[r];
    uint2* cdst = cand + (size_t)r * (size_t)cand_cap;
    const bool single_y = (gridDim.y == 1);
    int local_cnt = (single_y && lane == 0) ? int(cand_cnt[r]) : 0;

    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int base = r * 32 + j * 16 + a;
        const uint4 x = q[base * 4 + b], y = q[(base + 8) * 4 + b];
        qa[j][0] = make_uint4(x.x, y.x, x.y, y.y);
        qa[j][1] = make_uint4(x.z, y.z, x.w, y.w);
        sa[j] = qs[base + (b & 1) * 8];
        w[j][0] = weights[base];
        w[j][1] = weights[base + 8];
    }

    for (int p = page_lo + blockIdx.y; p < page_hi; p += gridDim.y) {
        float v0, v1;
        xml_score_page_l2_fast<MERGE_J>(qa, sa, w, keys, ks, p, a, b, v0, v1);
        const int g = p * 64 + lane * 2;
        if constexpr (SOURCE) {
            if (bkey_out != nullptr) {
                const int blk = p * 8 + a;
                float bm = (g + 1 < vis) ? fmaxf(v0, v1) : ((g < vis) ? v0 : -3.402823466e+38f);
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                if (b == 0 && blk < nb) {
                    bkey_out[(size_t)r * (size_t)bkey_pitch + blk] =
                        (blk == nb - 1) ? 0xffffffffu : tp4fast::f2ord(bm);
                }
            }
        }
        if (my_thr == 0u) continue;
        const uint32_t o0 = (g < vis) ? tp4fast::f2ord(v0) : 0u;
        const uint32_t o1 = (g + 1 < vis) ? tp4fast::f2ord(v1) : 0u;
        const bool h0 = (o0 >= my_thr) && (o0 != 0u);
        const bool h1 = (o1 >= my_thr) && (o1 != 0u);
        const unsigned m0 = __ballot_sync(0xffffffffu, h0);
        const unsigned m1 = __ballot_sync(0xffffffffu, h1);
        const int n0 = __popc(m0), n1 = __popc(m1);
        const int ntot = n0 + n1;
        if (ntot) {
            int base_slot = 0;
            if (lane == 0) {
                if (single_y) { base_slot = local_cnt; local_cnt += ntot; }
                else          { base_slot = int(atomicAdd(&cand_cnt[r], uint32_t(ntot))); }
            }
            base_slot = __shfl_sync(0xffffffffu, base_slot, 0);
            if (h0) {
                const int s0 = base_slot + __popc(m0 & ((1u << lane) - 1u));
                if (s0 < cand_cap) {
                    uint2* dst = cdst + s0;
                    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                 :: "l"(dst), "r"(o0), "r"(uint32_t(g)) : "memory");
                }
            }
            if (h1) {
                const int s1 = base_slot + n0 + __popc(m1 & ((1u << lane) - 1u));
                if (s1 < cand_cap) {
                    uint2* dst = cdst + s1;
                    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                 :: "l"(dst), "r"(o1), "r"(uint32_t(g + 1)) : "memory");
                }
            }
        }
    }
    if (single_y && lane == 0) cand_cnt[r] = uint32_t(local_cnt);
}

// ==================== Wave 73 (r40): 4-Page SMEM-Shared 8-Warp Main/Tail + Zero-DRAM Masked-Later ====================
// Literal 0-BIT SMEM page scorer (j-interleaved mx4<0>/mx4<2>, identical FP32 reduction tree).
// 8 warps share 4 pages (17 KiB SMEM -> 3 CTAs/SM, REG:80 STACK:0), cutting L2 traffic 8x vs l2_fast!
__device__ __forceinline__ void xml_score_page_smem_exact(
    const uint4 qa[2][2], const unsigned sa[2], const float w[2][2],
    const uint4* __restrict__ s_pk_page, const uint32_t* __restrict__ s_ks_page,
    int a, int b, float& v0, float& v1) {
    float val[2][8][2];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int key = 8 * i + a;
        const uint4 k = s_pk_page[key * 4 + b];
        const unsigned scale = s_ks_page[key];
        float d0[4] = {}, d1[4] = {};
        const uint2 k_lo = make_uint2(k.x, k.y);
        const uint2 k_hi = make_uint2(k.z, k.w);
        sp64::index::mx4<0>(d0, qa[0][0], k_lo, sa[0], scale);
        sp64::index::mx4<0>(d1, qa[1][0], k_lo, sa[1], scale);
        sp64::index::mx4<2>(d0, qa[0][1], k_hi, sa[0], scale);
        sp64::index::mx4<2>(d1, qa[1][1], k_hi, sa[1], scale);
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            val[0][i][l] = w[0][0] * fmaxf(d0[l], 0.f) + w[0][1] * fmaxf(d0[l + 2], 0.f);
            val[1][i][l] = w[1][0] * fmaxf(d1[l], 0.f) + w[1][1] * fmaxf(d1[l + 2], 0.f);
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            #pragma unroll
            for (int i = 0; i < off; ++i) {
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const float x = val[j][i][l], y = val[j][i + off][l];
                    const float other = __shfl_xor_sync(~0u, (a & off) ? x : y, off * 4);
                    val[j][i][l] = ((a & off) ? y : x) + other;
                }
            }
        }
    }
    v0 = val[0][0][0] + val[1][0][0];
    v1 = val[0][0][1] + val[1][0][1];
}

template <bool SOURCE>
__global__ __launch_bounds__(256) void mxfp4_score_main_smem4(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, const uint32_t* __restrict__ thr_in,
    uint2* __restrict__ cand, int cand_cap, uint32_t* __restrict__ cand_cnt,
    int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq, int k_stride,
    uint32_t* __restrict__ bkey_out, int bkey_pitch, int real_max_seq = 0) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31, a = lane >> 2, b = lane & 3;
    const int rbase = blockIdx.x * 8;
    if (rbase >= tile_rows) return;
    const XmlSeedGeom sg = XmlSeedGeom::make(rbase, r0, rp, ratio, max_seq, k_stride);
    const int cta_lim = sg.cta_lim;
    if (cta_lim <= 0) return;

    const int r = rbase + warp;
    bool active_row = false;
    int vis = 0, nb = 0;
    uint32_t my_thr = 0u;
    uint2* cdst = nullptr;
    const bool single_y = (gridDim.y == 1);
    int local_cnt = 0;
    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    if (r < tile_rows) {
        const int pos = rp.pos(r0 + r);
        vis = (pos + 1) / ratio;
        if (vis > max_seq) vis = max_seq;
        if (vis > INDEX_TOPK) {
            active_row = true;
            int rvis = (pos + 1) / ratio;
            const int rmax = real_max_seq > 0 ? real_max_seq : max_seq;
            if (rvis > rmax) rvis = rmax;
            nb = (rvis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
            my_thr = thr_in[r];
            cdst = cand + (size_t)r * (size_t)cand_cap;
            if (single_y && lane == 0) local_cnt = int(cand_cnt[r]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int base = r * 32 + j * 16 + a;
                const uint4 x = q[base * 4 + b], y = q[(base + 8) * 4 + b];
                qa[j][0] = make_uint4(x.x, y.x, x.y, y.y);
                qa[j][1] = make_uint4(x.z, y.z, x.w, y.w);
                sa[j] = qs[base + (b & 1) * 8];
                w[j][0] = weights[base];
                w[j][1] = weights[base + 8];
            }
        }
    }

    __shared__ uint4 s_pk[4 * 256];
    __shared__ uint32_t s_ks[4 * 64];

    for (int p0 = blockIdx.y * 4; p0 < cta_lim; p0 += gridDim.y * 4) {
        const int n_p = (p0 + 4 <= cta_lim) ? 4 : (cta_lim - p0);
        const int n_u4 = n_p * 256;
        const int n_k  = n_p * 64;
        const uint4* gpk = keys + (size_t)p0 * 256u;
        const uint32_t* gks = ks + (size_t)p0 * 64u;
        for (int idx = tid; idx < n_u4; idx += 256) s_pk[idx] = __ldg(gpk + idx);
        for (int idx = tid; idx < n_k; idx += 256)  s_ks[idx] = __ldg(gks + idx);
        __syncthreads();

        if (active_row) {
            for (int dp = 0; dp < n_p; ++dp) {
                const int p = p0 + dp;
                if (sg.is_extra(p)) continue;
                float v0, v1;
                xml_score_page_smem_exact(qa, sa, w, s_pk + dp * 256, s_ks + dp * 64, a, b, v0, v1);
                const int g = p * 64 + lane * 2;
                if constexpr (SOURCE) {
                    if (bkey_out != nullptr) {
                        const int blk = p * 8 + a;
                        float bm = (g + 1 < vis) ? fmaxf(v0, v1) : ((g < vis) ? v0 : -3.402823466e+38f);
                        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                        if (b == 0 && blk < nb) {
                            bkey_out[(size_t)r * (size_t)bkey_pitch + blk] =
                                (blk == nb - 1) ? 0xffffffffu : tp4fast::f2ord(bm);
                        }
                    }
                }
                if (my_thr == 0u) continue;
                const uint32_t o0 = (g < vis) ? tp4fast::f2ord(v0) : 0u;
                const uint32_t o1 = (g + 1 < vis) ? tp4fast::f2ord(v1) : 0u;
                const bool h0 = (o0 >= my_thr) && (o0 != 0u);
                const bool h1 = (o1 >= my_thr) && (o1 != 0u);
                const unsigned m0 = __ballot_sync(0xffffffffu, h0);
                const unsigned m1 = __ballot_sync(0xffffffffu, h1);
                const int n0 = __popc(m0), n1 = __popc(m1);
                const int ntot = n0 + n1;
                if (ntot) {
                    int base_slot = 0;
                    if (lane == 0) {
                        if (single_y) { base_slot = local_cnt; local_cnt += ntot; }
                        else          { base_slot = int(atomicAdd(&cand_cnt[r], uint32_t(ntot))); }
                    }
                    base_slot = __shfl_sync(0xffffffffu, base_slot, 0);
                    if (h0) {
                        const int s0 = base_slot + __popc(m0 & ((1u << lane) - 1u));
                        if (s0 < cand_cap) {
                            uint2* dst = cdst + s0;
                            asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                         :: "l"(dst), "r"(o0), "r"(uint32_t(g)) : "memory");
                        }
                    }
                    if (h1) {
                        const int s1 = base_slot + n0 + __popc(m1 & ((1u << lane) - 1u));
                        if (s1 < cand_cap) {
                            uint2* dst = cdst + s1;
                            asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                         :: "l"(dst), "r"(o1), "r"(uint32_t(g + 1)) : "memory");
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (active_row && single_y && lane == 0) cand_cnt[r] = uint32_t(local_cnt);
}

template <bool SOURCE>
__global__ __launch_bounds__(256) void mxfp4_score_tail_smem4(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, const uint32_t* __restrict__ thr_in,
    uint2* __restrict__ cand, int cand_cap, uint32_t* __restrict__ cand_cnt,
    int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq, int page_lo,
    uint32_t* __restrict__ bkey_out, int bkey_pitch) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31, a = lane >> 2, b = lane & 3;
    const int rbase = blockIdx.x * 8;
    if (rbase >= tile_rows) return;
    const int r_last = (rbase + 7 < tile_rows) ? (rbase + 7) : (tile_rows - 1);
    int vis_last = (rp.pos(r0 + r_last) + 1) / ratio;
    if (vis_last > max_seq) vis_last = max_seq;
    const int cta_page_hi = (vis_last + 63) / 64;
    if (vis_last <= INDEX_TOPK || page_lo >= cta_page_hi) return;

    const int r = rbase + warp;
    bool active_row = false;
    int vis = 0, page_hi = 0, nb = 0;
    uint32_t my_thr = 0u;
    uint2* cdst = nullptr;
    const bool single_y = (gridDim.y == 1);
    int local_cnt = 0;
    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    if (r < tile_rows) {
        const int pos = rp.pos(r0 + r);
        vis = (pos + 1) / ratio;
        if (vis > max_seq) vis = max_seq;
        page_hi = (vis + 63) / 64;
        if (vis > INDEX_TOPK && page_lo < page_hi) {
            active_row = true;
            nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
            my_thr = thr_in[r];
            cdst = cand + (size_t)r * (size_t)cand_cap;
            if (single_y && lane == 0) local_cnt = int(cand_cnt[r]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int base = r * 32 + j * 16 + a;
                const uint4 x = q[base * 4 + b], y = q[(base + 8) * 4 + b];
                qa[j][0] = make_uint4(x.x, y.x, x.y, y.y);
                qa[j][1] = make_uint4(x.z, y.z, x.w, y.w);
                sa[j] = qs[base + (b & 1) * 8];
                w[j][0] = weights[base];
                w[j][1] = weights[base + 8];
            }
        }
    }

    __shared__ uint4 s_pk[4 * 256];
    __shared__ uint32_t s_ks[4 * 64];

    for (int p0 = page_lo + blockIdx.y * 4; p0 < cta_page_hi; p0 += gridDim.y * 4) {
        const int n_p = (p0 + 4 <= cta_page_hi) ? 4 : (cta_page_hi - p0);
        const int n_u4 = n_p * 256;
        const int n_k  = n_p * 64;
        const uint4* gpk = keys + (size_t)p0 * 256u;
        const uint32_t* gks = ks + (size_t)p0 * 64u;
        for (int idx = tid; idx < n_u4; idx += 256) s_pk[idx] = __ldg(gpk + idx);
        for (int idx = tid; idx < n_k; idx += 256)  s_ks[idx] = __ldg(gks + idx);
        __syncthreads();

        if (active_row) {
            for (int dp = 0; dp < n_p; ++dp) {
                const int p = p0 + dp;
                if (p >= page_hi) break;
                float v0, v1;
                xml_score_page_smem_exact(qa, sa, w, s_pk + dp * 256, s_ks + dp * 64, a, b, v0, v1);
                const int g = p * 64 + lane * 2;
                if constexpr (SOURCE) {
                    if (bkey_out != nullptr) {
                        const int blk = p * 8 + a;
                        float bm = (g + 1 < vis) ? fmaxf(v0, v1) : ((g < vis) ? v0 : -3.402823466e+38f);
                        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                        if (b == 0 && blk < nb) {
                            bkey_out[(size_t)r * (size_t)bkey_pitch + blk] =
                                (blk == nb - 1) ? 0xffffffffu : tp4fast::f2ord(bm);
                        }
                    }
                }
                if (my_thr == 0u) continue;
                const uint32_t o0 = (g < vis) ? tp4fast::f2ord(v0) : 0u;
                const uint32_t o1 = (g + 1 < vis) ? tp4fast::f2ord(v1) : 0u;
                const bool h0 = (o0 >= my_thr) && (o0 != 0u);
                const bool h1 = (o1 >= my_thr) && (o1 != 0u);
                const unsigned m0 = __ballot_sync(0xffffffffu, h0);
                const unsigned m1 = __ballot_sync(0xffffffffu, h1);
                const int n0 = __popc(m0), n1 = __popc(m1);
                const int ntot = n0 + n1;
                if (ntot) {
                    int base_slot = 0;
                    if (lane == 0) {
                        if (single_y) { base_slot = local_cnt; local_cnt += ntot; }
                        else          { base_slot = int(atomicAdd(&cand_cnt[r], uint32_t(ntot))); }
                    }
                    base_slot = __shfl_sync(0xffffffffu, base_slot, 0);
                    if (h0) {
                        const int s0 = base_slot + __popc(m0 & ((1u << lane) - 1u));
                        if (s0 < cand_cap) {
                            uint2* dst = cdst + s0;
                            asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                         :: "l"(dst), "r"(o0), "r"(uint32_t(g)) : "memory");
                        }
                    }
                    if (h1) {
                        const int s1 = base_slot + n0 + __popc(m1 & ((1u << lane) - 1u));
                        if (s1 < cand_cap) {
                            uint2* dst = cdst + s1;
                            asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                         :: "l"(dst), "r"(o1), "r"(uint32_t(g + 1)) : "memory");
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (active_row && single_y && lane == 0) cand_cnt[r] = uint32_t(local_cnt);
}

// Cut 1A: Zero-DRAM fused masked_later scorer (L24, L28, L32, L36).
// Emits compact (ord, g) pairs ONLY for the <=16,384 masked keys directly into cand_buf,
// eliminating full FP32 scores write/3x-read + seed + screen + 32 KiB sbits!
__global__ __launch_bounds__(256) void mxfp4_score_masked_fused_l2(
    const uint4* __restrict__ q, const unsigned* __restrict__ qs,
    const float* __restrict__ weights, const uint4* __restrict__ keys,
    const unsigned* __restrict__ ks, const uint8_t* __restrict__ cand_mask, int mask_bytes,
    uint2* __restrict__ cand, int cand_cap, uint32_t* __restrict__ cand_cnt,
    int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= tile_rows) return;
    const int lane = threadIdx.x & 31, a = lane >> 2, b = lane & 3;
    const int pr = r0 + r;
    const int pos = rp.pos(pr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis <= INDEX_TOPK) return;

    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int base = r * 32 + j * 16 + a;
        const uint4 x = q[base * 4 + b], y = q[(base + 8) * 4 + b];
        qa[j][0] = make_uint4(x.x, y.x, x.y, y.y);
        qa[j][1] = make_uint4(x.z, y.z, x.w, y.w);
        sa[j] = qs[base + (b & 1) * 8];
        w[j][0] = weights[base];
        w[j][1] = weights[base + 8];
    }
    const uint8_t* cm = cand_mask + (size_t)rp.mask_row(pr) * mask_bytes;
    const bool cm_al8 = ((reinterpret_cast<uintptr_t>(cm) & 7u) == 0u);
    uint2* cdst = cand + (size_t)r * (size_t)cand_cap;
    const bool single_y = (gridDim.y == 1);
    int local_cnt = 0;
    const int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    const int page_hi = (vis + 63) / 64;

    int blks[8];
    int nb_bat = 0;
    auto flush_batch = [&]() {
        if (nb_bat == 0) return;
        float val[2][8][2];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < nb_bat) {
                const int key = blks[i] * 8 + a;
                const uint4 k = __ldg(keys + (size_t)key * 4 + b);
                const unsigned scale = __ldg(ks + key);
                float d0[4] = {}, d1[4] = {};
                const uint2 k_lo = make_uint2(k.x, k.y);
                const uint2 k_hi = make_uint2(k.z, k.w);
                sp64::index::mx4<0>(d0, qa[0][0], k_lo, sa[0], scale);
                sp64::index::mx4<0>(d1, qa[1][0], k_lo, sa[1], scale);
                sp64::index::mx4<2>(d0, qa[0][1], k_hi, sa[0], scale);
                sp64::index::mx4<2>(d1, qa[1][1], k_hi, sa[1], scale);
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    val[0][i][l] = w[0][0] * fmaxf(d0[l], 0.f) + w[0][1] * fmaxf(d0[l + 2], 0.f);
                    val[1][i][l] = w[1][0] * fmaxf(d1[l], 0.f) + w[1][1] * fmaxf(d1[l + 2], 0.f);
                }
            } else {
                val[0][i][0] = 0.f; val[0][i][1] = 0.f;
                val[1][i][0] = 0.f; val[1][i][1] = 0.f;
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                #pragma unroll
                for (int i = 0; i < off; ++i) {
                    #pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const float x = val[j][i][l], y = val[j][i + off][l];
                        const float other = __shfl_xor_sync(~0u, (a & off) ? x : y, off * 4);
                        val[j][i][l] = ((a & off) ? y : x) + other;
                    }
                }
            }
        }
        const bool act_lane = (a < nb_bat);
        const int g = act_lane ? (blks[a] * 8 + b * 2) : 0;
        const uint32_t o0 = (act_lane && g < vis) ? tp4fast::f2ord(val[0][0][0] + val[1][0][0]) : 0u;
        const uint32_t o1 = (act_lane && g + 1 < vis) ? tp4fast::f2ord(val[0][0][1] + val[1][0][1]) : 0u;
        const bool h0 = (o0 != 0u);
        const bool h1 = (o1 != 0u);
        const unsigned m0 = __ballot_sync(0xffffffffu, h0);
        const unsigned m1 = __ballot_sync(0xffffffffu, h1);
        const int n0 = __popc(m0), n1 = __popc(m1);
        const int ntot = n0 + n1;
        if (ntot) {
            int base_slot = 0;
            if (lane == 0) {
                if (single_y) { base_slot = local_cnt; local_cnt += ntot; }
                else          { base_slot = int(atomicAdd(&cand_cnt[r], uint32_t(ntot))); }
            }
            base_slot = __shfl_sync(0xffffffffu, base_slot, 0);
            if (h0) {
                const int s0 = base_slot + __popc(m0 & ((1u << lane) - 1u));
                if (s0 < cand_cap) {
                    uint2* dst = cdst + s0;
                    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                 :: "l"(dst), "r"(o0), "r"(uint32_t(g)) : "memory");
                }
            }
            if (h1) {
                const int s1 = base_slot + n0 + __popc(m1 & ((1u << lane) - 1u));
                if (s1 < cand_cap) {
                    uint2* dst = cdst + s1;
                    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                                 :: "l"(dst), "r"(o1), "r"(uint32_t(g + 1)) : "memory");
                }
            }
        }
        nb_bat = 0;
    };

    for (int p = blockIdx.y; p < page_hi; p += gridDim.y) {
        if (cm_al8 && p * 8 + 8 <= nb) {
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
            blks[nb_bat++] = p * 8 + i;
            if (nb_bat == 8) flush_batch();
        }
    }
    flush_batch();
    if (single_y && lane == 0) cand_cnt[r] = uint32_t(local_cnt);
}

__device__ __forceinline__ void xml_bitonic_sort_512(int32_t* arr, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ix = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int ixj = ix | j;
            const int32_t a = arr[ix], b = arr[ixj];
            const bool dir = ((ix & k) == 0);
            if ((a > b) == dir) { arr[ix] = b; arr[ixj] = a; }
            __syncthreads();
        }
    }
}

// Fast 0-ULP Bitonic Top-512 from cand_buf: ZERO 32 KiB sbits, 13 KiB SMEM (6 CTAs/SM vs 1!).
// When AllowShort=false: any row with cnt < 512, cnt > cand_cap, or >512 ties routes to overflow fallback.
// When AllowShort=true (masked_later): handles cnt <= 512 AND >512 ties (via exact 2-pass 11+11-bit
// ascending key-index radix select inside hist[2048]) completely in-place with ZERO overflow fallback!
template <bool AllowShort = false>
__global__ __launch_bounds__(256) void mxfp4_topk_from_cand_fast(
    const uint2* __restrict__ cand, int cand_cap, const uint32_t* __restrict__ cand_cnt,
    int32_t* __restrict__ topk, int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq,
    uint32_t* __restrict__ ovf_cnt, uint32_t* __restrict__ ovf_rows) {
    const int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int pr = r0 + lr;
    const int pos = rp.pos(pr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t* out = topk + (size_t)pr * INDEX_TOPK;
    if (vis <= INDEX_TOPK) {
        for (int i = tid; i < INDEX_TOPK; i += 256) out[i] = (i < vis) ? i : -1;
        return;
    }
    const int cnt = int(cand_cnt[lr]);
    if constexpr (AllowShort) {
        if (cnt <= 0) {
            for (int i = tid; i < INDEX_TOPK; i += 256) out[i] = -1;
            return;
        }
        if (cnt > cand_cap) {
            if (tid == 0 && ovf_cnt && ovf_rows) {
                const uint32_t slot = atomicAdd(ovf_cnt, 1u);
                ovf_rows[slot] = uint32_t(lr);
            }
            return;
        }
    } else {
        if (cnt < INDEX_TOPK || cnt > cand_cap) {
            if (tid == 0) {
                const uint32_t slot = atomicAdd(ovf_cnt, 1u);
                ovf_rows[slot] = uint32_t(lr);
            }
            return;
        }
    }
    const int k = AllowShort ? (cnt < INDEX_TOPK ? cnt : INDEX_TOPK) : INDEX_TOPK;

    __shared__ int hist[2048];
    __shared__ int sh_bin[4];
    __shared__ int32_t sh_strict[512];
    __shared__ int32_t sh_tie[512];
    __shared__ int sh_ns, sh_nt, sh_tie_ovf;

    const uint2* crow = cand + (size_t)lr * (size_t)cand_cap;

    for (int i = tid; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();
    for (int base = 0; base < cnt; base += 256) {
        const int i = base + tid;
        const bool ok = i < cnt;
        const uint32_t kv = ok ? __ldg(&crow[i].x) : 0u;
        const unsigned vm = __ballot_sync(~0u, ok);
        if (ok) {
            const int bin = int(kv >> 21);
            const unsigned peers = __match_any_sync(vm, bin);
            if (lane == __ffs((int)peers) - 1) atomicAdd(&hist[bin], __popc(peers));
        }
    }
    __syncthreads();
    xml_find_bin<2048>(hist, k, tid, sh_bin);
    uint32_t prefix = uint32_t(sh_bin[0]) << 21;
    int rem = k - sh_bin[1];

    for (int i = tid; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();
    for (int base = 0; base < cnt; base += 256) {
        const int i = base + tid;
        bool ok = i < cnt;
        const uint32_t kv = ok ? __ldg(&crow[i].x) : 0u;
        ok = ok && ((kv & 0xFFE00000u) == prefix);
        const unsigned vm = __ballot_sync(~0u, ok);
        if (ok) {
            const int bin = int((kv >> 10) & 2047u);
            const unsigned peers = __match_any_sync(vm, bin);
            if (lane == __ffs((int)peers) - 1) atomicAdd(&hist[bin], __popc(peers));
        }
    }
    __syncthreads();
    xml_find_bin<2048>(hist, rem, tid, sh_bin);
    prefix |= uint32_t(sh_bin[0]) << 10;
    rem -= sh_bin[1];

    for (int i = tid; i < 1024; i += 256) hist[i] = 0;
    __syncthreads();
    for (int base = 0; base < cnt; base += 256) {
        const int i = base + tid;
        bool ok = i < cnt;
        const uint32_t kv = ok ? __ldg(&crow[i].x) : 0u;
        ok = ok && ((kv & 0xFFFFFC00u) == prefix);
        const unsigned vm = __ballot_sync(~0u, ok);
        if (ok) {
            const int bin = int(kv & 1023u);
            const unsigned peers = __match_any_sync(vm, bin);
            if (lane == __ffs((int)peers) - 1) atomicAdd(&hist[bin], __popc(peers));
        }
    }
    __syncthreads();
    xml_find_bin<1024>(hist, rem, tid, sh_bin);
    const uint32_t thr = prefix | uint32_t(sh_bin[0]);

    if (tid == 0) { sh_ns = 0; sh_nt = 0; sh_tie_ovf = 0; }
    sh_strict[tid] = 0x7fffffff;
    sh_strict[tid + 256] = 0x7fffffff;
    sh_tie[tid] = 0x7fffffff;
    sh_tie[tid + 256] = 0x7fffffff;
    __syncthreads();

    for (int base = 0; base < cnt; base += 256) {
        const int i = base + tid;
        const uint2 p = (i < cnt) ? __ldg(crow + i) : make_uint2(0u, 0u);
        const bool is_s = (i < cnt) && (p.x > thr);
        const bool is_t = (i < cnt) && (p.x == thr);
        const unsigned vms = __ballot_sync(~0u, is_s);
        if (vms) {
            const int leader = __ffs((int)vms) - 1;
            int bs = 0;
            if (lane == leader) bs = atomicAdd(&sh_ns, __popc(vms));
            bs = __shfl_sync(0xffffffffu, bs, leader);
            if (is_s) {
                const int sl = bs + __popc(vms & ((1u << lane) - 1u));
                if (sl < 512) sh_strict[sl] = int32_t(p.y);
            }
        }
        const unsigned vmt = __ballot_sync(~0u, is_t);
        if (vmt) {
            const int leader = __ffs((int)vmt) - 1;
            int bs = 0;
            if (lane == leader) bs = atomicAdd(&sh_nt, __popc(vmt));
            bs = __shfl_sync(0xffffffffu, bs, leader);
            if (is_t) {
                const int sl = bs + __popc(vmt & ((1u << lane) - 1u));
                if (sl < 512) sh_tie[sl] = int32_t(p.y);
                else sh_tie_ovf = 1;
            }
        }
    }
    __syncthreads();
    const int n_strict = sh_ns;
    int n_tie = sh_nt;
    if constexpr (AllowShort) {
        const int need_eq = k - n_strict;
        if (sh_tie_ovf && need_eq > 0 && n_strict <= 512) {
            // Exact 2-pass 11+11-bit ascending radix select on g = p.y via inverted 22-bit key.
            for (int i = tid; i < 2048; i += 256) hist[i] = 0;
            __syncthreads();
            for (int base = 0; base < cnt; base += 256) {
                const int i = base + tid;
                const uint2 p = (i < cnt) ? __ldg(crow + i) : make_uint2(0u, 0u);
                const bool ok = (i < cnt) && (p.x == thr);
                const unsigned vm = __ballot_sync(~0u, ok);
                if (ok) {
                    const uint32_t inv_g = 0x3fffffu ^ (p.y & 0x3fffffu);
                    const int bin = int(inv_g >> 11);
                    const unsigned peers = __match_any_sync(vm, bin);
                    if (lane == __ffs((int)peers) - 1) atomicAdd(&hist[bin], __popc(peers));
                }
            }
            __syncthreads();
            xml_find_bin<2048>(hist, need_eq, tid, sh_bin);
            const uint32_t g_pref = uint32_t(sh_bin[0]) << 11;
            const int g_rem = need_eq - sh_bin[1];

            for (int i = tid; i < 2048; i += 256) hist[i] = 0;
            __syncthreads();
            for (int base = 0; base < cnt; base += 256) {
                const int i = base + tid;
                const uint2 p = (i < cnt) ? __ldg(crow + i) : make_uint2(0u, 0u);
                const uint32_t inv_g = 0x3fffffu ^ (p.y & 0x3fffffu);
                const bool ok = (i < cnt) && (p.x == thr) && ((inv_g & 0x3ff800u) == g_pref);
                const unsigned vm = __ballot_sync(~0u, ok);
                if (ok) {
                    const int bin = int(inv_g & 2047u);
                    const unsigned peers = __match_any_sync(vm, bin);
                    if (lane == __ffs((int)peers) - 1) atomicAdd(&hist[bin], __popc(peers));
                }
            }
            __syncthreads();
            xml_find_bin<2048>(hist, g_rem, tid, sh_bin);
            const uint32_t g_thr = 0x3fffffu ^ (g_pref | uint32_t(sh_bin[0]));

            if (tid == 0) sh_nt = 0;
            sh_tie[tid] = 0x7fffffff;
            sh_tie[tid + 256] = 0x7fffffff;
            __syncthreads();
            for (int base = 0; base < cnt; base += 256) {
                const int i = base + tid;
                const uint2 p = (i < cnt) ? __ldg(crow + i) : make_uint2(0u, 0u);
                const bool take = (i < cnt) && (p.x == thr) && (p.y <= g_thr);
                const unsigned vmt = __ballot_sync(~0u, take);
                if (vmt) {
                    const int leader = __ffs((int)vmt) - 1;
                    int bs = 0;
                    if (lane == leader) bs = atomicAdd(&sh_nt, __popc(vmt));
                    bs = __shfl_sync(0xffffffffu, bs, leader);
                    if (take) {
                        const int sl = bs + __popc(vmt & ((1u << lane) - 1u));
                        if (sl < 512) sh_tie[sl] = int32_t(p.y);
                    }
                }
            }
            __syncthreads();
            n_tie = sh_nt;
        } else if (n_strict > 512) {
            if (tid == 0 && ovf_cnt && ovf_rows) {
                const uint32_t slot = atomicAdd(ovf_cnt, 1u);
                ovf_rows[slot] = uint32_t(lr);
            }
            return;
        }
    } else {
        if (sh_tie_ovf || n_strict > 512) {
            if (tid == 0) {
                const uint32_t slot = atomicAdd(ovf_cnt, 1u);
                ovf_rows[slot] = uint32_t(lr);
            }
            return;
        }
    }

    xml_bitonic_sort_512(sh_strict, tid);
    const int need_eq = k - n_strict;
    if (need_eq > 0 && n_tie > 1) xml_bitonic_sort_512(sh_tie, tid);

    for (int i = tid; i < INDEX_TOPK; i += 256) {
        if (i < n_strict) out[i] = sh_strict[i];
        else if (i < k)   out[i] = sh_tie[i - n_strict];
        else              out[i] = -1;
    }
}

// Fast 0-ULP L20 Candidate Mask: 9 KiB SMEM (6 CTAs/SM vs 1!), 11+11+10-bit exact radix,
// alignment-safe uint4 vectorized loads, 0-barrier vectorized emit (1-barrier on rare tie split).
__global__ __launch_bounds__(256) void mxfp4_candidate_mask_fast(
    const uint32_t* __restrict__ bkey_glob, int bkey_stride,
    uint8_t* __restrict__ cmask, int mask_bytes,
    int r0, int tile_rows, V2RowPos rp, int ratio, int max_seq) {
    const int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int pr = r0 + lr;
    const int pos = rp.pos(pr);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    const int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    if (vis <= 0 || nb <= CANDIDATE_TOPK_BLOCKS) return;

    const uint32_t* bkey = bkey_glob + (size_t)lr * (size_t)bkey_stride;
    uint8_t* cm = cmask + (size_t)pr * mask_bytes;
    const bool bk_al16 = ((reinterpret_cast<uintptr_t>(bkey) & 15u) == 0u);
    const bool cm_al4 = ((reinterpret_cast<uintptr_t>(cm) & 3u) == 0u);
    const int nb4 = bk_al16 ? (nb >> 2) : 0;
    const uint4* bkey4 = reinterpret_cast<const uint4*>(bkey);

    __shared__ int hist[2048];
    __shared__ int sh_bin[4];
    __shared__ int sh_wsum[16];

    for (int i = tid; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < nb4; i += 256) {
        const uint4 v = __ldg(bkey4 + i);
        atomicAdd(&hist[v.x >> 21], 1);
        atomicAdd(&hist[v.y >> 21], 1);
        atomicAdd(&hist[v.z >> 21], 1);
        atomicAdd(&hist[v.w >> 21], 1);
    }
    for (int b = (nb4 << 2) + tid; b < nb; b += 256) atomicAdd(&hist[__ldg(bkey + b) >> 21], 1);
    __syncthreads();
    xml_find_bin<2048>(hist, CANDIDATE_TOPK_BLOCKS, tid, sh_bin);
    uint32_t prefix = uint32_t(sh_bin[0]) << 21;
    int n_gt = sh_bin[1];
    int rem = CANDIDATE_TOPK_BLOCKS - n_gt;

    for (int i = tid; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < nb4; i += 256) {
        const uint4 v = __ldg(bkey4 + i);
        if ((v.x & 0xFFE00000u) == prefix) atomicAdd(&hist[(v.x >> 10) & 2047u], 1);
        if ((v.y & 0xFFE00000u) == prefix) atomicAdd(&hist[(v.y >> 10) & 2047u], 1);
        if ((v.z & 0xFFE00000u) == prefix) atomicAdd(&hist[(v.z >> 10) & 2047u], 1);
        if ((v.w & 0xFFE00000u) == prefix) atomicAdd(&hist[(v.w >> 10) & 2047u], 1);
    }
    for (int b = (nb4 << 2) + tid; b < nb; b += 256) {
        const uint32_t k = __ldg(bkey + b);
        if ((k & 0xFFE00000u) == prefix) atomicAdd(&hist[(k >> 10) & 2047u], 1);
    }
    __syncthreads();
    xml_find_bin<2048>(hist, rem, tid, sh_bin);
    prefix |= uint32_t(sh_bin[0]) << 10;
    n_gt += sh_bin[1];
    rem -= sh_bin[1];

    for (int i = tid; i < 1024; i += 256) hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < nb4; i += 256) {
        const uint4 v = __ldg(bkey4 + i);
        if ((v.x & 0xFFFFFC00u) == prefix) atomicAdd(&hist[v.x & 1023u], 1);
        if ((v.y & 0xFFFFFC00u) == prefix) atomicAdd(&hist[v.y & 1023u], 1);
        if ((v.z & 0xFFFFFC00u) == prefix) atomicAdd(&hist[v.z & 1023u], 1);
        if ((v.w & 0xFFFFFC00u) == prefix) atomicAdd(&hist[v.w & 1023u], 1);
    }
    for (int b = (nb4 << 2) + tid; b < nb; b += 256) {
        const uint32_t k = __ldg(bkey + b);
        if ((k & 0xFFFFFC00u) == prefix) atomicAdd(&hist[k & 1023u], 1);
    }
    __syncthreads();
    xml_find_bin<1024>(hist, rem, tid, sh_bin);
    const uint32_t thr = prefix | uint32_t(sh_bin[0]);
    const int ng = n_gt + sh_bin[1];
    const int n_tie_tot = sh_bin[2];
    const int need_eq = CANDIDATE_TOPK_BLOCKS - ng;

    if (need_eq <= 0 || need_eq >= n_tie_tot) {
        const bool keep_eq = (need_eq >= n_tie_tot);
        if (bk_al16 && cm_al4) {
            uint32_t* cm4 = reinterpret_cast<uint32_t*>(cm);
            for (int i = tid; i < nb4; i += 256) {
                const uint4 v = __ldg(bkey4 + i);
                const uint32_t b0 = keep_eq ? (v.x >= thr) : (v.x > thr);
                const uint32_t b1 = keep_eq ? (v.y >= thr) : (v.y > thr);
                const uint32_t b2 = keep_eq ? (v.z >= thr) : (v.z > thr);
                const uint32_t b3 = keep_eq ? (v.w >= thr) : (v.w > thr);
                cm4[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            for (int b = (nb4 << 2) + tid; b < nb; b += 256) {
                const uint32_t k = __ldg(bkey + b);
                cm[b] = (keep_eq ? (k >= thr) : (k > thr)) ? 1 : 0;
            }
        } else {
            for (int b = tid; b < nb; b += 256) {
                const uint32_t k = __ldg(bkey + b);
                cm[b] = (keep_eq ? (k >= thr) : (k > thr)) ? 1 : 0;
            }
        }
        return;
    }

    const int chunk = (nb + 7) >> 3;
    const int w0 = warp * chunk;
    const int w1 = min(nb, w0 + chunk);
    int wt = 0;
    for (int base = w0; base < w1; base += 32) {
        const int b = base + lane;
        wt += __popc(__ballot_sync(~0u, (b < w1) && (__ldg(bkey + b) == thr)));
    }
    if (lane == 0) sh_wsum[warp] = wt;
    __syncthreads();
    int budget = need_eq;
    for (int i = 0; i < warp; ++i) budget -= sh_wsum[i];
    for (int base = w0; base < w1; base += 32) {
        const int b = base + lane;
        const uint32_t k = (b < w1) ? __ldg(bkey + b) : 0u;
        const bool is_t = (b < w1) && (k == thr);
        const unsigned tm = __ballot_sync(~0u, is_t);
        if (b < w1) {
            const bool sel = (k > thr) || (is_t && (__popc(tm & ((1u << lane) - 1u)) < budget));
            cm[b] = sel ? 1 : 0;
        }
        budget -= __popc(tm);
    }
}

struct V2IdxOverlapState {
    bool active = false;
    bool source = false;
    bool need_cand_mask = false;
    bool fuse_bmax = false;
    int old_vis = 0;
    int old_pages = 0;
    int last_vis = 0;
    int npages = 0;
    int nkeys = 0;
    int n = 0;
    int cand_cap = 0;
    int bkey_stride = 0;
    int mask_bytes = 0;
    int ratio = 1;
    int layer_id = 0;
    int max_seq_len = 0;
    int pitch = 0;
    int cap_ovf = 0;
    size_t seed_words = 0;
    V2RowPos rp{};
};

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
    bool need_cand_mask = true, bool reuse_packed_keys = false) {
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
    const bool fast_key = w73_idx_fast_key_on();
    const bool cand_smem_opt = w73_idx_cand_smem_on();
    const int idx_r3 = w73_idx_r3_mode();
    const bool r3_masked = (idx_r3 == 1 || idx_r3 == 2) && masked_later && fast_key &&
                           (!rank_map || rank_map->balanced);
    const bool r3_smem4  = (idx_r3 == 1 || idx_r3 == 3);
    const int min_fused_vis = w73_idx_min_fused_vis();
    const bool fused_idx = w73_idx_fused_on() && fast_key && !masked_later &&
                           (!rank_map || rank_map->balanced) &&
                           last_vis >= min_fused_vis && cap >= 8;
    const int main_mode = fused_idx ? w73_idx_main_mode() : 0;
    const bool fast_topk = fused_idx && w73_idx_fast_topk_on();
    const bool fast_cand = fused_idx && w73_idx_fast_cand_on();
    const bool skip_screen_fused = fused_idx && (w73_idx_noscreen_on() || main_mode > 0);
    const bool do_prof = w73_idx_prof_on() && (tp_rank == 0);
    static cudaEvent_t ip_ev[8] = {};
    static bool ip_init = false;
    if (do_prof && !ip_init) {
        for (int i = 0; i < 8; ++i) cudaEventCreate(&ip_ev[i]);
        ip_init = true;
    }
    if (do_prof) cudaEventRecord(ip_ev[0], s);

    if (source && need_cand_mask) cudaMemsetAsync(cand_local, 0, (size_t)n * mask_bytes, s);
    if (fast_key) {
        if (!reuse_packed_keys) {
            // Build envelopes on SOURCE too so later L24..36 can reuse pk/ks/env directly;
            // skip useless env build on L2/8/14 when skip_screen_fused is active!
            const bool build_env = source || (screen && !skip_screen_fused);
            if (build_env)
                mxfp4_pack_tile_env_fused<true><<<npages, 256, 0, s>>>(
                    index_k, last_vis, nkeys, sc.pk, sc.ks, sc.env);
            else
                mxfp4_pack_tile_env_fused<false><<<npages, 256, 0, s>>>(
                    index_k, last_vis, nkeys, sc.pk, sc.ks, nullptr);
            V2IDX_CHK("mxfp4_pack_tile_env_fused");
        }
    } else {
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
    }
    if (do_prof) cudaEventRecord(ip_ev[1], s);

    // Wave 73 (r40 Cut 1A): Zero-DRAM fused masked_later (L24, L28, L32, L36).
    // Scores ONLY the <=16,384 masked keys directly into compact cand_buf and selects top-512 in SMEM.
    if (r3_masked) {
        constexpr int kMaskedCandCap = XML_CANDIDATE_LIMIT; // 16,384 (2048 blocks * 8 keys)
        const size_t max_t_by_scores = score_words / ((size_t)kMaskedCandCap * 2u);
        int t_cap = (int)std::min<size_t>((size_t)n, std::min<size_t>((size_t)sc.tile_cap, max_t_by_scores));
        if (t_cap > 1024) t_cap = 1024;
        if (t_cap > 8) t_cap &= ~7;
        const size_t raw_words = ((size_t)nkeys * 64u) / sizeof(uint32_t);
        const size_t meta_need = (size_t)t_cap + 64u;
        if (t_cap >= 1 && raw_words >= meta_need) {
            uint2* cand_buf = reinterpret_cast<uint2*>(scores);
            uint32_t* cand_cnt = reinterpret_cast<uint32_t*>(sc.raw);
            for (int r0 = 0; r0 < n; r0 += t_cap) {
                const int t = std::min(n - r0, t_cap);
                const __nv_bfloat16* iq_tile = iq + (size_t)r0 * INDEX_HEADS * INDEX_HEAD_DIM;
                const float* iw_tile = iw + (size_t)r0 * INDEX_HEADS;
                mxfp4_tile_queries<<<(t * 128 + 255) / 256, 256, 0, s>>>(iq_tile, sc.pq, sc.sq, t);
                V2IDX_CHK("mxfp4_tile_queries(r3_masked)");
                const int gx8 = (t + 7) / 8;
                const int gy_m = (gx8 >= 96) ? 1 : std::min(std::max(1, npages), std::max(1, (192 + gx8 - 1) / gx8));
                if (gy_m > 1) cudaMemsetAsync(cand_cnt, 0, (size_t)t * sizeof(uint32_t), s);
                mxfp4_score_masked_fused_l2<<<dim3(gx8, gy_m), 256, 0, s>>>(
                    sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, cand_mask, mask_bytes,
                    cand_buf, kMaskedCandCap, cand_cnt, r0, t, rp, ratio, max_seq_len);
                V2IDX_CHK("mxfp4_score_masked_fused_l2");
                mxfp4_topk_from_cand_fast<true><<<t, 256, 0, s>>>(
                    cand_buf, kMaskedCandCap, cand_cnt, topk, r0, t, rp, ratio, max_seq_len,
                    nullptr, nullptr);
                V2IDX_CHK("mxfp4_topk_from_cand_fast<true>");
            }
            return cudaSuccess;
        }
    }

    // Wave 73 Fused Zero-DRAM-Scores Path (0-ULP bit-exact):
    // Eliminates the 1.07-2.15 GB/L FP32 scores write & 2-3x DRAM reads in topk.
    if (fused_idx) {
        static int fused_attr_state = 0;
        if (fused_attr_state == 0) {
            const int lim = xml_shared_limit();
            cudaError_t ae = cudaFuncSetAttribute(
                mxfp4_candidate_mask, cudaFuncAttributeMaxDynamicSharedMemorySize, lim);
            if (ae == cudaSuccess)
                ae = cudaFuncSetAttribute(
                    mxfp4_topk_from_cand, cudaFuncAttributeMaxDynamicSharedMemorySize, lim);
            if (ae == cudaSuccess)
                ae = cudaFuncSetAttribute(
                    mxfp4_topk_ovf_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, lim);
            fused_attr_state = (ae == cudaSuccess) ? 1 : -1;
            if (fused_attr_state < 0) return ae;
        }
        const bool need_cand_src = source && need_cand_mask;
        const int k_stride = need_cand_src ? 56 : ((last_vis <= 8192) ? 8 : 24);
        const int seed_max_pages = need_cand_src ? 104 : ((last_vis <= 8192) ? 56 : 72);
        const int seed_pitch = seed_max_pages * 64;
        const int nb_max = (last_vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
        const int bkey_stride = (nb_max + 3) & ~3;
        // Tile size stays <= cap (so zero-sync overflow fallback always fits in d_scores_)
        // and <= 1024 (so seed_ord & cand stay L2-hot on GB10's 24 MiB L2).
        int t_cap = std::min(cap, 1024);
        if (source && need_cand_mask && sc.bkey_global && bkey_stride > 0) {
            const int bkey_t = (int)(sc.bkey_words / (size_t)bkey_stride);
            if (bkey_t >= 8) t_cap = std::min(t_cap, bkey_t);
        }
        t_cap = std::min(t_cap, sc.tile_cap);
        if (t_cap < n && t_cap > 8) t_cap &= ~7;
        // Compute cand_cap inside d_scores_ (disjoint from seed_ord[t_cap * seed_pitch]):
        const size_t seed_words = (((size_t)t_cap * (size_t)seed_pitch) + 3u) & ~size_t(3);
        const size_t rem_words = (score_words > seed_words) ? (score_words - seed_words) : 0;
        int cand_cap = (t_cap > 0) ? (int)(rem_words / ((size_t)t_cap * 2u)) : 0;
        if (cand_cap > 24576) cand_cap = 24576;
        cand_cap &= ~15;
        // Metadata (cand_cnt[t_cap], ovf_cnt[1], ovf_rows[t_cap]) lives in unused sc.raw.
        const size_t raw_words = ((size_t)nkeys * 64u) / sizeof(uint32_t);
        const size_t meta_need = (size_t)t_cap * 2u + 64u;
        if (cand_cap >= 4096 && raw_words >= meta_need) {
            uint32_t* seed_ord = reinterpret_cast<uint32_t*>(scores);
            uint2* cand_buf = reinterpret_cast<uint2*>(scores + seed_words);
            uint32_t* meta_base = reinterpret_cast<uint32_t*>(sc.raw);
            uint32_t* cand_cnt = meta_base;
            uint32_t* ovf_cnt = meta_base + ((size_t)t_cap + 16u);
            uint32_t* ovf_rows = ovf_cnt + 16u;
            const bool use_smem = w73_idx_smem_q8_on();
            const int lim_smem = xml_shared_limit();
            const int wmax = (2 * last_vis + 31) >> 5;
            const int wmax_al = (wmax * 4 + 15) & ~15;
            const bool topk_global_bits = (wmax_al + 4096 > lim_smem);
            if (topk_global_bits && (!sc.bits_global || (size_t)t_cap * (size_t)wmax > sc.bits_words))
                return cudaErrorInvalidValue;
            const int avail_cache = topk_global_bits ? (lim_smem - 2048) : (lim_smem - wmax_al - 2048);
            int smem_cache_cap = (avail_cache >= 8192) ? std::min(8192, (avail_cache / 8) & ~15) : 0;
            const int sbits_off = (smem_cache_cap * 8 + 15) & ~15;
            const size_t topk_cand_smem = topk_global_bits
                ? (size_t)sbits_off
                : (size_t)(sbits_off + wmax * 4);

            const bool ovf_gb = topk_global_bits;
            int ovf_sh_union = (int)std::max<size_t>(XML_BUCKET_BINS * sizeof(int),
                                                     (size_t)XML_BUCKET_CAP * sizeof(uint32_t));
            if (!ovf_gb) ovf_sh_union = std::max(ovf_sh_union, wmax_al);
            ovf_sh_union = (ovf_sh_union + 15) & ~15;
            const size_t ovf_topk_smem = (size_t)(ovf_sh_union + 1024 * 4);
            double p_seed = 0.0, p_scr = 0.0, p_main = 0.0, p_cand = 0.0, p_topk = 0.0;

            for (int r0 = 0; r0 < n; r0 += t_cap) {
                const int t = std::min(n - r0, t_cap);
                const __nv_bfloat16* iq_tile = iq + (size_t)r0 * INDEX_HEADS * INDEX_HEAD_DIM;
                const float* iw_tile = iw + (size_t)r0 * INDEX_HEADS;
                const bool fuse_bmax = source && need_cand_mask && sc.bkey_global &&
                                       ((size_t)t * (size_t)bkey_stride <= sc.bkey_words);
                mxfp4_tile_queries<<<(t * 128 + 255) / 256, 256, 0, s>>>(iq_tile, sc.pq, sc.sq, t);
                V2IDX_CHK("mxfp4_tile_queries");
                const int gx8 = (t + 7) / 8;
                // Step 1: Compact multi-region seed score (sinks + strided + recent).
                if (do_prof) cudaEventRecord(ip_ev[2], s);
                if (source) {
                    if (use_smem)
                        mxfp4_score_seed_q8<true, true><<<gx8, 256, 0, s>>>(
                            sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, seed_ord, seed_pitch,
                            r0, t, rp, ratio, max_seq_len, k_stride,
                            fuse_bmax ? sc.bkey_global : nullptr, bkey_stride);
                    else
                        mxfp4_score_seed_q8<true, false><<<gx8, 256, 0, s>>>(
                            sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, seed_ord, seed_pitch,
                            r0, t, rp, ratio, max_seq_len, k_stride,
                            fuse_bmax ? sc.bkey_global : nullptr, bkey_stride);
                } else {
                    if (use_smem)
                        mxfp4_score_seed_q8<false, true><<<gx8, 256, 0, s>>>(
                            sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, seed_ord, seed_pitch,
                            r0, t, rp, ratio, max_seq_len, k_stride, nullptr, 0);
                    else
                        mxfp4_score_seed_q8<false, false><<<gx8, 256, 0, s>>>(
                            sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, seed_ord, seed_pitch,
                            r0, t, rp, ratio, max_seq_len, k_stride, nullptr, 0);
                }
                V2IDX_CHK("mxfp4_score_seed_q8");
                // Step 2: Exact seed threshold + emit seed survivors into cand_buf.
                mxfp4_seed_threshold_emit<<<t, 128, 0, s>>>(
                    seed_ord, seed_pitch, sc.thr, cand_buf, cand_cap, cand_cnt,
                    r0, t, rp, ratio, max_seq_len, k_stride);
                V2IDX_CHK("mxfp4_seed_threshold_emit");
                if (do_prof) cudaEventRecord(ip_ev[3], s);
                // Step 3: Exact Higham CSA2 page screen (skipped when skip_screen_fused).
                const bool run_screen = screen && !skip_screen_fused;
                if (run_screen) {
                    mxfp4_screen_rows<<<(t + 3) / 4, 128, 0, s>>>(
                        iq_tile, iw_tile, sc.env, sc.thr, sc.reject, r0, t, rp, ratio,
                        max_seq_len, npages);
                    V2IDX_CHK("mxfp4_screen_rows");
                }
                if (do_prof) cudaEventRecord(ip_ev[4], s);
                // Step 4: Main score + inline threshold filter (ZERO full FP32 scores write!).
                if (r3_smem4 && main_mode == 1) {
                    const int np_bat = std::max(1, (npages + 3) / 4);
                    const int gy_sm4 = (gx8 >= 96) ? 1 : std::min(np_bat, std::max(1, (192 + gx8 - 1) / gx8));
                    const dim3 grid_sm4(gx8, gy_sm4);
                    if (source) {
                        mxfp4_score_main_smem4<true><<<grid_sm4, 256, 0, s>>>(
                            sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap,
                            cand_cnt, r0, t, rp, ratio, max_seq_len, k_stride,
                            fuse_bmax ? sc.bkey_global : nullptr, bkey_stride);
                    } else {
                        mxfp4_score_main_smem4<false><<<grid_sm4, 256, 0, s>>>(
                            sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap,
                            cand_cnt, r0, t, rp, ratio, max_seq_len, k_stride, nullptr, 0);
                    }
                    V2IDX_CHK("mxfp4_score_main_smem4");
                } else if (main_mode > 0) {
                    const int gx4 = (t + 3) / 4;
                    const int gy_l2 = (gx4 >= 192) ? 1 : std::min(std::max(1, npages), std::max(1, (288 + gx4 - 1) / gx4));
                    const dim3 grid_l2(gx4, gy_l2);
                    if (source) {
                        if (main_mode == 2)
                            mxfp4_score_main_l2<true, true><<<grid_l2, 128, 0, s>>>(
                                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap,
                                cand_cnt, r0, t, rp, ratio, max_seq_len, k_stride,
                                fuse_bmax ? sc.bkey_global : nullptr, bkey_stride);
                        else
                            mxfp4_score_main_l2<true, false><<<grid_l2, 128, 0, s>>>(
                                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap,
                                cand_cnt, r0, t, rp, ratio, max_seq_len, k_stride,
                                fuse_bmax ? sc.bkey_global : nullptr, bkey_stride);
                    } else {
                        if (main_mode == 2)
                            mxfp4_score_main_l2<false, true><<<grid_l2, 128, 0, s>>>(
                                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap,
                                cand_cnt, r0, t, rp, ratio, max_seq_len, k_stride, nullptr, 0);
                        else
                            mxfp4_score_main_l2<false, false><<<grid_l2, 128, 0, s>>>(
                                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap,
                                cand_cnt, r0, t, rp, ratio, max_seq_len, k_stride, nullptr, 0);
                    }
                    V2IDX_CHK("mxfp4_score_main_l2");
                } else {
                    const int pg_tot = std::max(1, (npages + 31) / 32);
                    const int gy_main = (gx8 >= 128) ? 1 : std::min(pg_tot, std::max(1, (192 + gx8 - 1) / gx8));
                    const dim3 grid_main(gx8, gy_main);
                    if (source) {
                        if (use_smem)
                            mxfp4_score_main_q8<true, false, true><<<grid_main, 256, 0, s>>>(
                                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, nullptr, 0, sc.thr,
                                cand_buf, cand_cap, cand_cnt, r0, t, rp, ratio, max_seq_len,
                                k_stride, fuse_bmax ? sc.bkey_global : nullptr, bkey_stride);
                        else
                            mxfp4_score_main_q8<true, false, false><<<grid_main, 256, 0, s>>>(
                                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, nullptr, 0, sc.thr,
                                cand_buf, cand_cap, cand_cnt, r0, t, rp, ratio, max_seq_len,
                                k_stride, fuse_bmax ? sc.bkey_global : nullptr, bkey_stride);
                    } else if (run_screen) {
                        if (use_smem)
                            mxfp4_score_main_q8<false, true, true><<<grid_main, 256, 0, s>>>(
                                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, sc.reject, npages, sc.thr,
                                cand_buf, cand_cap, cand_cnt, r0, t, rp, ratio, max_seq_len,
                                k_stride, nullptr, 0);
                        else
                            mxfp4_score_main_q8<false, true, false><<<grid_main, 256, 0, s>>>(
                                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, sc.reject, npages, sc.thr,
                                cand_buf, cand_cap, cand_cnt, r0, t, rp, ratio, max_seq_len,
                                k_stride, nullptr, 0);
                    } else {
                        if (use_smem)
                            mxfp4_score_main_q8<false, false, true><<<grid_main, 256, 0, s>>>(
                                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, nullptr, 0, sc.thr,
                                cand_buf, cand_cap, cand_cnt, r0, t, rp, ratio, max_seq_len,
                                k_stride, nullptr, 0);
                        else
                            mxfp4_score_main_q8<false, false, false><<<grid_main, 256, 0, s>>>(
                                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, nullptr, 0, sc.thr,
                                cand_buf, cand_cap, cand_cnt, r0, t, rp, ratio, max_seq_len,
                                k_stride, nullptr, 0);
                    }
                    V2IDX_CHK("mxfp4_score_main_q8");
                }
                if (do_prof) cudaEventRecord(ip_ev[5], s);
                // Step 5: L20 candidate mask from precomputed bkey_global.
                if (source && need_cand_mask) {
                    if (fast_cand && fuse_bmax) {
                        mxfp4_candidate_mask_fast<<<t, 256, 0, s>>>(
                            sc.bkey_global, bkey_stride, cand_local, mask_bytes,
                            r0, t, rp, ratio, max_seq_len);
                        V2IDX_CHK("mxfp4_candidate_mask_fast");
                    } else {
                        const size_t cand_smem_shared = (((size_t)nb_max * 4 + 15) & ~(size_t)15) + 1024 * 4;
                        const bool fits_smem = cand_smem_shared <= (size_t)lim_smem;
                        const bool cache_smem = cand_smem_opt && fuse_bmax && fits_smem;
                        const bool global_bkey = fuse_bmax || !fits_smem;
                        if (global_bkey && (!sc.bkey_global || (size_t)t * (size_t)bkey_stride > sc.bkey_words))
                            return cudaErrorInvalidValue;
                        const size_t cand_smem = (cache_smem || !global_bkey) ? cand_smem_shared : (1024u * 4u);
                        mxfp4_candidate_mask<<<t, 256, cand_smem, s>>>(
                            scores, pitch, cand_local, mask_bytes, r0, t, rp, ratio, max_seq_len,
                            nb_max, global_bkey ? sc.bkey_global : nullptr, bkey_stride, fuse_bmax, cache_smem);
                        V2IDX_CHK("mxfp4_candidate_mask");
                    }
                }
                if (do_prof) cudaEventRecord(ip_ev[6], s);
                // Step 6: Exact top-512 from compact cand_buf + zero-sync overflow fallback.
                cudaMemsetAsync(ovf_cnt, 0, sizeof(uint32_t), s);
                if (fast_topk) {
                    mxfp4_topk_from_cand_fast<<<t, 256, 0, s>>>(
                        cand_buf, cand_cap, cand_cnt, topk, r0, t, rp, ratio, max_seq_len,
                        ovf_cnt, ovf_rows);
                    V2IDX_CHK("mxfp4_topk_from_cand_fast");
                } else {
                    mxfp4_topk_from_cand<<<t, 256, topk_cand_smem, s>>>(
                        cand_buf, cand_cap, cand_cnt, topk, r0, t, rp, ratio, max_seq_len,
                        smem_cache_cap, sbits_off,
                        topk_global_bits ? sc.bits_global : nullptr, wmax, ovf_cnt, ovf_rows);
                    V2IDX_CHK("mxfp4_topk_from_cand");
                }
                const int gx_ovf = (t + 3) / 4;
                const int gy_ovf = std::min(npages, std::max(1, 256 / std::max(1, gx_ovf)));
                mxfp4_score_ovf_rows<<<dim3(gx_ovf, gy_ovf), 128, 0, s>>>(
                    sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, scores, ovf_cnt, ovf_rows,
                    r0, rp, ratio, max_seq_len, pitch);
                V2IDX_CHK("mxfp4_score_ovf_rows");
                mxfp4_topk_ovf_rows<<<t, 256, ovf_topk_smem, s>>>(
                    scores, pitch, topk, ovf_cnt, ovf_rows, r0, rp, ratio, max_seq_len,
                    ovf_sh_union, ovf_gb ? sc.bits_global : nullptr, wmax);
                V2IDX_CHK("mxfp4_topk_ovf_rows");
                if (do_prof) {
                    cudaEventRecord(ip_ev[7], s);
                    cudaEventSynchronize(ip_ev[7]);
                    float a = 0, b = 0, c = 0, d = 0, e = 0;
                    cudaEventElapsedTime(&a, ip_ev[2], ip_ev[3]);
                    cudaEventElapsedTime(&b, ip_ev[3], ip_ev[4]);
                    cudaEventElapsedTime(&c, ip_ev[4], ip_ev[5]);
                    cudaEventElapsedTime(&d, ip_ev[5], ip_ev[6]);
                    cudaEventElapsedTime(&e, ip_ev[6], ip_ev[7]);
                    p_seed += a; p_scr += b; p_main += c; p_cand += d; p_topk += e;
                }
            }
            if (source && need_cand_mask) {
                mxfp4_scatter_cand<<<n, 128, 0, s>>>(cand_local, cand_mask, n, mask_bytes, rp);
                V2IDX_CHK("mxfp4_scatter_cand");
            }
            if (do_prof) {
                float p_pack = 0.f;
                cudaEventElapsedTime(&p_pack, ip_ev[0], ip_ev[1]);
                uint32_t last_ovf = 0;
                cudaMemcpy(&last_ovf, ovf_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                fprintf(stderr,
                        "[W73_IDX_PROF] L=%d vis=%d n=%d tcap=%d ccap=%d q8=%d pack=%.2f seed=%.2f "
                        "scr=%.2f main=%.2f cand=%.2f topk=%.2f ovf=%u sum=%.2f ms\n",
                        layer_id, last_vis, n, t_cap, cand_cap, int(use_smem),
                        p_pack, p_seed, p_scr, p_main, p_cand, p_topk, last_ovf,
                        p_pack + p_seed + p_scr + p_main + p_cand + p_topk);
            }
            return cudaSuccess;
        }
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
        const int gx_mask = (t + 7) / 8;
        const int gy_mask_base = std::min((last_vis + 63) / 64, std::max(4, 16384 / std::max(1, gx_mask)));
        const int gy_mask = (gx_mask >= 32) ? std::min(gy_mask_base, 32) : gy_mask_base;
        const dim3 grid(gx, gy);
        const dim3 grid_mask(gx_mask, gy_mask);
        const int nb_max = (last_vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
        const bool fuse_bmax = source && need_cand_mask && sc.bkey_global &&
                               ((size_t)t * (size_t)nb_max <= sc.bkey_words);
        if (masked_later) {
            if (!screen) {
                mxfp4_score_rows_masked<2><<<grid_mask, 256, 0, s>>>(
                    sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, cand_mask, mask_bytes, nullptr, 0,
                    scores, r0, t, rp, ratio, max_seq_len, pitch);
                V2IDX_CHK("mxfp4_score_rows_masked<2>");
            } else {
                mxfp4_score_rows_masked<0><<<grid_mask, 256, 0, s>>>(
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
                mxfp4_score_rows_masked<1><<<grid_mask, 256, 0, s>>>(
                    sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, cand_mask, mask_bytes, sc.reject,
                    npages, scores, r0, t, rp, ratio, max_seq_len, pitch);
                V2IDX_CHK("mxfp4_score_rows_masked<1>");
            }
        } else if (source || !screen) {
            mxfp4_score_rows<0><<<grid, 128, 0, s>>>(
                sc.pq, sc.sq, iw_tile, sc.pk, sc.ks, nullptr, 0, scores, r0, t, rp,
                ratio, max_seq_len, pitch, fuse_bmax ? sc.bkey_global : nullptr, nb_max);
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
            const size_t cand_smem_shared = (((size_t)nb_max * 4 + 15) & ~(size_t)15) + 1024 * 4;
            const bool fits_smem = cand_smem_shared <= (size_t)xml_shared_limit();
            const bool cache_smem = cand_smem_opt && fuse_bmax && fits_smem;
            const bool global_bkey = fuse_bmax || !fits_smem;
            if (global_bkey && (!sc.bkey_global ||
                                (size_t)t * (size_t)nb_max > sc.bkey_words))
                return cudaErrorInvalidValue;
            const size_t cand_smem = (cache_smem || !global_bkey) ? cand_smem_shared : (1024u * 4u);
            mxfp4_candidate_mask<<<t, 256, cand_smem, s>>>(
                scores, pitch, cand_local, mask_bytes, r0, t, rp, ratio, max_seq_len,
                nb_max, global_bkey ? sc.bkey_global : nullptr, nb_max, fuse_bmax, cache_smem);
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
                fast_enable ? 1 : 0, (source || (screen && !masked_later)) ? sc.thr : nullptr,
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

// ==================== Wave 73 Round 2: L2/L8/L14/L20 Historical-Key PRE + TAIL Overlap ====================
// PRE launches on shared_stream right after v2_attn_prep_rest (concurrent with kv_ag + comp_ag + wq_b + v2_attn_state!).
// Reads ONLY historical keys index_k[0..old_vis) (written in previous chunks, 100% disjoint from v2_attn_state's
// writes to [old_vis..last_vis)) and writes ONLY private indexer scratch (pk, ks, env, pq, sq, thr, cand_buf, bkey).
inline cudaError_t run_mxfp4_index_pre(
    const __nv_bfloat16* iq, const float* iw, const __nv_bfloat16* index_k,
    float* scores, size_t score_words, uint8_t* cand_local,
    int max_seq_len, int tp_rank, int tp_size,
    int layer_id, int ratio, int row_chunk_start, int old_key_end, int M, int local_valid,
    const Mxfp4Scratch& sc, cudaStream_t s, const V2RankMap* rank_map,
    bool need_cand_mask, V2IdxOverlapState& st) {
    st = V2IdxOverlapState{};
    if (tp_size != 4 || !iq || !iw || !index_k || !scores || !cand_local ||
        !sc.raw || !sc.pk || !sc.ks || !sc.sq || !sc.thr || !sc.env || !sc.pq ||
        sc.tile_cap <= 0 || ratio <= 0 || local_valid <= 0)
        return cudaSuccess;
    if (rank_map && !rank_map->balanced) return cudaSuccess;
    if (old_key_end <= 0 || (old_key_end % (ratio * 64)) != 0) return cudaSuccess;

    const int old_vis = std::min(max_seq_len, old_key_end / ratio);
    if (old_vis < 8192 || (old_vis & 63) != 0) return cudaSuccess;
    const int first = row_chunk_start + tp_rank;
    const V2RowPos rp = V2RowPos::linear(first, 4, tp_rank);
    const int last_pos = rp.pos(local_valid - 1);
    const int last_vis = std::min(max_seq_len, (last_pos + 1) / ratio);
    if (last_vis <= old_vis || last_vis > XML_MAX_KEYS || local_valid > sc.tile_cap)
        return cudaSuccess;
    // Every row in this tile must have >= old_vis visible keys so max_seq=old_vis is a valid subset.
    const int first_vis = std::min(max_seq_len, (rp.pos(0) + 1) / ratio);
    if (first_vis < old_vis) return cudaSuccess;

    const int n = local_valid;
    const int nkeys = (last_vis + 63) / 64 * 64;
    const int npages = nkeys / 64;
    const int old_pages = old_vis / 64;
    const int nb_max = (last_vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    const int bkey_stride = (nb_max + 3) & ~3;
    const int mask_bytes = ((row_chunk_start + M + 127) / 128) * 16;
    const bool source = (layer_id == CANDIDATE_SOURCE_L);
    const int pitch = (last_vis + 3) & ~3;
    const size_t cap_raw = (score_words / (size_t)pitch) & ~size_t(3);
    if (cap_raw < 1) return cudaSuccess;
    const int cap_ovf = (int)std::min<size_t>((size_t)n, cap_raw);
    const int wmax = (2 * last_vis + 31) >> 5;
    const int lim_smem = xml_shared_limit();
    const int ovf_need_smem = (int)std::max<size_t>(
        std::max<size_t>(XML_BUCKET_BINS * sizeof(int), (size_t)XML_BUCKET_CAP * sizeof(uint32_t)),
        (size_t)wmax * sizeof(uint32_t));
    if (ovf_need_smem + 1024 * 4 > lim_smem &&
        (!sc.bits_global || (size_t)cap_ovf * (size_t)wmax > sc.bits_words))
        return cudaSuccess;

    const bool fuse_bmax = source && need_cand_mask && sc.bkey_global &&
                           ((size_t)n * (size_t)bkey_stride <= sc.bkey_words);
    if (source && need_cand_mask && !fuse_bmax) return cudaSuccess;

    const int k_stride = source ? 56 : 24;
    const int seed_max_pages = source ? 104 : 72;
    const int seed_pitch = seed_max_pages * 64;
    const int seed_tile = std::min(n, 512);
    const size_t seed_words = (((size_t)seed_tile * (size_t)seed_pitch) + 3u) & ~size_t(3);
    const size_t rem_words = (score_words > seed_words) ? (score_words - seed_words) : 0;
    int cand_cap = (n > 0) ? (int)(rem_words / ((size_t)n * 2u)) : 0;
    if (cand_cap > 24576) cand_cap = 24576;
    cand_cap &= ~15;
    const size_t raw_words = ((size_t)nkeys * 64u) / sizeof(uint32_t);
    const size_t meta_need = (size_t)n * 2u + 64u;
    if (cand_cap < 4096 || raw_words < meta_need) return cudaSuccess;

    uint32_t* seed_ord = reinterpret_cast<uint32_t*>(scores);
    uint2* cand_buf = reinterpret_cast<uint2*>(scores + seed_words);
    uint32_t* cand_cnt = reinterpret_cast<uint32_t*>(sc.raw);
    const bool use_smem = w73_idx_smem_q8_on();
    const int main_mode = w73_idx_main_mode();

    if (source && need_cand_mask)
        cudaMemsetAsync(cand_local, 0, (size_t)n * mask_bytes, s);

    // 1. Pack ONLY historical keys [0, old_vis). Build env on SOURCE so L24..36 reuse pk/ks/env.
    if (source)
        mxfp4_pack_tile_env_fused<true><<<old_pages, 256, 0, s>>>(
            index_k, old_vis, old_vis, sc.pk, sc.ks, sc.env, 0);
    else
        mxfp4_pack_tile_env_fused<false><<<old_pages, 256, 0, s>>>(
            index_k, old_vis, old_vis, sc.pk, sc.ks, nullptr, 0);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // 2. Tile all n queries once.
    mxfp4_tile_queries<<<(n * 128 + 255) / 256, 256, 0, s>>>(iq, sc.pq, sc.sq, n);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // 3. Seed threshold + emit seed survivors from [0, old_vis) in compact 512-row sub-tiles.
    for (int r0 = 0; r0 < n; r0 += seed_tile) {
        const int t = std::min(n - r0, seed_tile);
        const int gx8 = (t + 7) / 8;
        const uint4* pq_t = sc.pq + (size_t)r0 * 128;
        const uint32_t* sq_t = sc.sq + (size_t)r0 * 32;
        const float* iw_t = iw + (size_t)r0 * INDEX_HEADS;
        uint32_t* bkey_t = fuse_bmax ? (sc.bkey_global + (size_t)r0 * (size_t)bkey_stride) : nullptr;
        if (source) {
            if (use_smem)
                mxfp4_score_seed_q8<true, true><<<gx8, 256, 0, s>>>(
                    pq_t, sq_t, iw_t, sc.pk, sc.ks, seed_ord, seed_pitch,
                    r0, t, rp, ratio, old_vis, k_stride, bkey_t, bkey_stride, max_seq_len);
            else
                mxfp4_score_seed_q8<true, false><<<gx8, 256, 0, s>>>(
                    pq_t, sq_t, iw_t, sc.pk, sc.ks, seed_ord, seed_pitch,
                    r0, t, rp, ratio, old_vis, k_stride, bkey_t, bkey_stride, max_seq_len);
        } else {
            if (use_smem)
                mxfp4_score_seed_q8<false, true><<<gx8, 256, 0, s>>>(
                    pq_t, sq_t, iw_t, sc.pk, sc.ks, seed_ord, seed_pitch,
                    r0, t, rp, ratio, old_vis, k_stride, nullptr, 0, max_seq_len);
            else
                mxfp4_score_seed_q8<false, false><<<gx8, 256, 0, s>>>(
                    pq_t, sq_t, iw_t, sc.pk, sc.ks, seed_ord, seed_pitch,
                    r0, t, rp, ratio, old_vis, k_stride, nullptr, 0, max_seq_len);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;

        mxfp4_seed_threshold_emit<<<t, 128, 0, s>>>(
            seed_ord, seed_pitch, sc.thr + r0, cand_buf + (size_t)r0 * (size_t)cand_cap,
            cand_cap, cand_cnt + r0, r0, t, rp, ratio, old_vis, k_stride);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }

    // 4. Score all remaining non-seed historical pages in [0, old_pages) into cand_buf[0..n-1].
    const int idx_r3 = w73_idx_r3_mode();
    if ((idx_r3 == 1 || idx_r3 == 3) && main_mode == 1) {
        const int gx8 = (n + 7) / 8;
        const int np_bat = std::max(1, (old_pages + 3) / 4);
        const int gy_sm4 = (gx8 >= 96) ? 1 : std::min(np_bat, std::max(1, (192 + gx8 - 1) / gx8));
        const dim3 grid_sm4(gx8, gy_sm4);
        if (source) {
            mxfp4_score_main_smem4<true><<<grid_sm4, 256, 0, s>>>(
                sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap, cand_cnt,
                0, n, rp, ratio, old_vis, k_stride, fuse_bmax ? sc.bkey_global : nullptr,
                bkey_stride, max_seq_len);
        } else {
            mxfp4_score_main_smem4<false><<<grid_sm4, 256, 0, s>>>(
                sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap, cand_cnt,
                0, n, rp, ratio, old_vis, k_stride, nullptr, 0, max_seq_len);
        }
    } else {
        const int gx4 = (n + 3) / 4;
        const int gy_l2 = (gx4 >= 192) ? 1 : std::min(std::max(1, old_pages), std::max(1, (288 + gx4 - 1) / gx4));
        const dim3 grid_l2(gx4, gy_l2);
        if (source) {
            if (main_mode == 2)
                mxfp4_score_main_l2<true, true><<<grid_l2, 128, 0, s>>>(
                    sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap, cand_cnt,
                    0, n, rp, ratio, old_vis, k_stride, fuse_bmax ? sc.bkey_global : nullptr,
                    bkey_stride, max_seq_len);
            else
                mxfp4_score_main_l2<true, false><<<grid_l2, 128, 0, s>>>(
                    sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap, cand_cnt,
                    0, n, rp, ratio, old_vis, k_stride, fuse_bmax ? sc.bkey_global : nullptr,
                    bkey_stride, max_seq_len);
        } else {
            if (main_mode == 2)
                mxfp4_score_main_l2<false, true><<<grid_l2, 128, 0, s>>>(
                    sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap, cand_cnt,
                    0, n, rp, ratio, old_vis, k_stride, nullptr, 0, max_seq_len);
            else
                mxfp4_score_main_l2<false, false><<<grid_l2, 128, 0, s>>>(
                    sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, cand_cap, cand_cnt,
                    0, n, rp, ratio, old_vis, k_stride, nullptr, 0, max_seq_len);
        }
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    st.active = true;
    st.source = source;
    st.need_cand_mask = need_cand_mask;
    st.fuse_bmax = fuse_bmax;
    st.old_vis = old_vis;
    st.old_pages = old_pages;
    st.last_vis = last_vis;
    st.npages = npages;
    st.nkeys = nkeys;
    st.n = n;
    st.cand_cap = cand_cap;
    st.bkey_stride = bkey_stride;
    st.mask_bytes = mask_bytes;
    st.ratio = ratio;
    st.layer_id = layer_id;
    st.max_seq_len = max_seq_len;
    st.pitch = pitch;
    st.cap_ovf = (int)std::min<size_t>((size_t)n, cap_raw);
    st.seed_words = seed_words;
    st.rp = rp;
    return cudaSuccess;
}

// TAIL finishes ONLY the new chunk's keys [old_vis, last_vis) + fast cand_mask + fast topk on stream s
// AFTER v2_attn_state has persisted the new index_k rows AND stream s has waited for ev_shared_done!
inline cudaError_t run_mxfp4_index_tail(
    const float* iw, const __nv_bfloat16* index_k,
    float* scores, uint8_t* cand_mask, uint8_t* cand_local, int32_t* topk,
    int tp_rank, const Mxfp4Scratch& sc, cudaStream_t s, const V2IdxOverlapState& st) {
    if (!st.active) return cudaErrorInvalidValue;
    static int tail_attr_state = 0;
    if (tail_attr_state == 0) {
        const int lim = xml_shared_limit();
        cudaError_t ae = cudaFuncSetAttribute(
            mxfp4_topk_ovf_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, lim);
        tail_attr_state = (ae == cudaSuccess) ? 1 : -1;
        if (tail_attr_state < 0) return ae;
    }

    const bool do_prof = w73_idx_prof_on() && (tp_rank == 0);
    static cudaEvent_t tp_ev[5] = {};
    static bool tp_init = false;
    if (do_prof && !tp_init) {
        for (int i = 0; i < 5; ++i) cudaEventCreate(&tp_ev[i]);
        tp_init = true;
    }
    if (do_prof) cudaEventRecord(tp_ev[0], s);

    uint2* cand_buf = reinterpret_cast<uint2*>(scores + st.seed_words);
    uint32_t* meta_base = reinterpret_cast<uint32_t*>(sc.raw);
    uint32_t* cand_cnt = meta_base;
    uint32_t* ovf_cnt = meta_base + ((size_t)st.n + 16u);
    uint32_t* ovf_rows = ovf_cnt + 16u;
    const int main_mode = w73_idx_main_mode();

    // 1. Pack ONLY new chunk pages [old_pages, npages).
    const int tail_pages = st.npages - st.old_pages;
    if (tail_pages > 0) {
        if (st.source)
            mxfp4_pack_tile_env_fused<true><<<tail_pages, 256, 0, s>>>(
                index_k, st.last_vis, st.nkeys, sc.pk, sc.ks, sc.env, st.old_pages);
        else
            mxfp4_pack_tile_env_fused<false><<<tail_pages, 256, 0, s>>>(
                index_k, st.last_vis, st.nkeys, sc.pk, sc.ks, nullptr, st.old_pages);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    if (do_prof) cudaEventRecord(tp_ev[1], s);

    // 2. Score ONLY new chunk pages [old_pages, page_hi) into existing cand_buf / bkey_global.
    const int idx_r3 = w73_idx_r3_mode();
    if ((idx_r3 == 1 || idx_r3 == 3) && main_mode == 1) {
        const int gx8 = (st.n + 7) / 8;
        const int np_bat = std::max(1, (tail_pages + 3) / 4);
        const int gy_sm4 = (gx8 >= 96) ? 1 : std::min(np_bat, std::max(1, (192 + gx8 - 1) / gx8));
        const dim3 grid_sm4(gx8, gy_sm4);
        if (st.source) {
            mxfp4_score_tail_smem4<true><<<grid_sm4, 256, 0, s>>>(
                sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, st.cand_cap, cand_cnt,
                0, st.n, st.rp, st.ratio, st.max_seq_len, st.old_pages,
                st.fuse_bmax ? sc.bkey_global : nullptr, st.bkey_stride);
        } else {
            mxfp4_score_tail_smem4<false><<<grid_sm4, 256, 0, s>>>(
                sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, st.cand_cap, cand_cnt,
                0, st.n, st.rp, st.ratio, st.max_seq_len, st.old_pages, nullptr, 0);
        }
    } else {
        const int gx4 = (st.n + 3) / 4;
        const int gy_tail = (gx4 >= 192) ? 1 : std::min(std::max(1, tail_pages), std::max(1, (288 + gx4 - 1) / gx4));
        const dim3 grid_tail(gx4, gy_tail);
        if (st.source) {
            if (main_mode == 2)
                mxfp4_score_tail_l2<true, true><<<grid_tail, 128, 0, s>>>(
                    sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, st.cand_cap, cand_cnt,
                    0, st.n, st.rp, st.ratio, st.max_seq_len, st.old_pages,
                    st.fuse_bmax ? sc.bkey_global : nullptr, st.bkey_stride);
            else
                mxfp4_score_tail_l2<true, false><<<grid_tail, 128, 0, s>>>(
                    sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, st.cand_cap, cand_cnt,
                    0, st.n, st.rp, st.ratio, st.max_seq_len, st.old_pages,
                    st.fuse_bmax ? sc.bkey_global : nullptr, st.bkey_stride);
        } else {
            if (main_mode == 2)
                mxfp4_score_tail_l2<false, true><<<grid_tail, 128, 0, s>>>(
                    sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, st.cand_cap, cand_cnt,
                    0, st.n, st.rp, st.ratio, st.max_seq_len, st.old_pages, nullptr, 0);
            else
                mxfp4_score_tail_l2<false, false><<<grid_tail, 128, 0, s>>>(
                    sc.pq, sc.sq, iw, sc.pk, sc.ks, sc.thr, cand_buf, st.cand_cap, cand_cnt,
                    0, st.n, st.rp, st.ratio, st.max_seq_len, st.old_pages, nullptr, 0);
        }
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (do_prof) cudaEventRecord(tp_ev[2], s);

    // 3. L20 candidate mask + scatter (if source).
    if (st.source && st.need_cand_mask) {
        mxfp4_candidate_mask_fast<<<st.n, 256, 0, s>>>(
            sc.bkey_global, st.bkey_stride, cand_local, st.mask_bytes,
            0, st.n, st.rp, st.ratio, st.max_seq_len);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        mxfp4_scatter_cand<<<st.n, 128, 0, s>>>(cand_local, cand_mask, st.n, st.mask_bytes, st.rp);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    if (do_prof) cudaEventRecord(tp_ev[3], s);

    // 4. Fast 0-ULP bitonic top-512 + zero-sync exact overflow fallback.
    cudaMemsetAsync(ovf_cnt, 0, sizeof(uint32_t), s);
    mxfp4_topk_from_cand_fast<<<st.n, 256, 0, s>>>(
        cand_buf, st.cand_cap, cand_cnt, topk, 0, st.n, st.rp, st.ratio, st.max_seq_len,
        ovf_cnt, ovf_rows);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    const int lim_smem = xml_shared_limit();
    const int wmax = (2 * st.last_vis + 31) >> 5;
    const int wmax_al = (wmax * 4 + 15) & ~15;
    const bool ovf_gb = (wmax_al + 1024 * 4 > lim_smem);
    int ovf_sh_union = (int)std::max<size_t>(XML_BUCKET_BINS * sizeof(int),
                                             (size_t)XML_BUCKET_CAP * sizeof(uint32_t));
    if (!ovf_gb) ovf_sh_union = std::max(ovf_sh_union, wmax_al);
    ovf_sh_union = (ovf_sh_union + 15) & ~15;
    const size_t ovf_topk_smem = (size_t)(ovf_sh_union + 1024 * 4);
    for (int ovf_off = 0; ovf_off < st.n; ovf_off += st.cap_ovf) {
        const int ovf_t = std::min(st.cap_ovf, st.n - ovf_off);
        const int gx_ovf = (ovf_t + 3) / 4;
        const int gy_ovf = std::min(st.npages, std::max(1, 256 / std::max(1, gx_ovf)));
        mxfp4_score_ovf_rows<<<dim3(gx_ovf, gy_ovf), 128, 0, s>>>(
            sc.pq, sc.sq, iw, sc.pk, sc.ks, scores, ovf_cnt, ovf_rows,
            0, st.rp, st.ratio, st.max_seq_len, st.pitch, ovf_t, ovf_off);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        mxfp4_topk_ovf_rows<<<ovf_t, 256, ovf_topk_smem, s>>>(
            scores, st.pitch, topk, ovf_cnt, ovf_rows, 0, st.rp, st.ratio, st.max_seq_len,
            ovf_sh_union, ovf_gb ? sc.bits_global : nullptr, wmax, ovf_t, ovf_off);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }

    if (do_prof) {
        cudaEventRecord(tp_ev[4], s);
        cudaEventSynchronize(tp_ev[4]);
        float t_pk = 0.f, t_sc = 0.f, t_cm = 0.f, t_tk = 0.f;
        cudaEventElapsedTime(&t_pk, tp_ev[0], tp_ev[1]);
        cudaEventElapsedTime(&t_sc, tp_ev[1], tp_ev[2]);
        cudaEventElapsedTime(&t_cm, tp_ev[2], tp_ev[3]);
        cudaEventElapsedTime(&t_tk, tp_ev[3], tp_ev[4]);
        uint32_t ov = 0;
        cudaMemcpy(&ov, ovf_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        fprintf(stderr,
                "[W73_IDX_TAIL] L=%d old=%d vis=%d n=%d ccap=%d tpack=%.2f tscore=%.2f cand=%.2f topk=%.2f ovf=%u tail_sum=%.2f ms\n",
                st.layer_id, st.old_vis, st.last_vis, st.n, st.cand_cap,
                t_pk, t_sc, t_cm, t_tk, ov, t_pk + t_sc + t_cm + t_tk);
    }
    return cudaSuccess;
}

}  // namespace v2_idx
}  // namespace aldrise_dsv41
