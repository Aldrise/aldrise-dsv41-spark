#pragma once
// Deterministic proposal head for the 5120-wide DeepSeek V4.1 MTP draft head.
// Screens every vocab row with a 1-bit sign matrix (tile-16 x word tiled
// layout) and a 5-plane (levels +-1..+-31) mid-rise query quantization via
// native sm_121a INT8 tensor-core MMA (m16n8k32 s8.s8.s32). The INT8 dot is
// bit-identical to the 5-plane popc integer sum. Top-K=256 shortlist is built
// from an in-screen 4096-bin histogram + fused-rank selection; candidates are
// rescored from an int8 (+80 block scales/row) zero-copy weight cache and any
// near-top logit (within 3% + 0.05 of the max) is re-evaluated with exact BF16
// weight dot. Same public API and output contract as the original LowRankHead.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <math_constants.h>
#include <algorithm>
#include <type_traits>

namespace aldrise_dsv41 {
namespace svd_detail {
using BF = __nv_bfloat16;

constexpr int H_VAL = 5120;
constexpr int K = 256;
constexpr int B = 8;
constexpr int PLANES = 5;
constexpr int WORDS = H_VAL / 32;
constexpr int LEVELS = (1 << PLANES) - 1;
constexpr int HBINS = 4096;
static_assert(H_VAL == 5120 && WORDS == 160 && LEVELS == 31);

template <class T> struct Device {
    T *ptr = nullptr;
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void clear() { if (ptr) cudaFree(ptr); ptr = nullptr; }
    ~Device() { clear(); }
    cudaError_t alloc(size_t n) { return cudaMalloc((void**)&ptr, n * sizeof(T)); }
};

__global__ __launch_bounds__(160) void build_sign(const BF *__restrict__ w,
                                                  uint32_t *__restrict__ bits,
                                                  float *__restrict__ norm,
                                                  int8_t *__restrict__ wq,
                                                  float *__restrict__ wscale,
                                                  int v) {
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    if (row >= v) return;
    const uint4 *src = reinterpret_cast<const uint4 *>(w + (size_t)row * H_VAL) + 4 * t;
    float vals[32];
    uint32_t word = 0;
    float acc = 0.f, mx = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 d = __ldg(src + i);
        const uint16_t *h = reinterpret_cast<const uint16_t *>(&d);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t u = h[j];
            word |= uint32_t(u >> 15) << ((i * 8 + j) & 31);
            const float f = __bfloat162float(*reinterpret_cast<const BF *>(&u));
            vals[i * 8 + j] = f;
            acc = fmaf(f, f, acc);
            mx = fmaxf(mx, fabsf(f));
        }
    }
    const int tile = row >> 4, sub = row & 15;
    bits[((size_t)tile * WORDS + t) * 16 + sub] = word;
    float s = acc, m = mx;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(~0u, s, off);
        m = fmaxf(m, __shfl_down_sync(~0u, m, off));
    }
    __shared__ float warp[5];
    if ((t & 31) == 0) warp[t >> 5] = s;
    __syncthreads();
    if (t == 0) {
        float a = 0.f;
        #pragma unroll
        for (int i = 0; i < 5; ++i) a += warp[i];
        norm[row] = sqrtf(a);
    }
    float bm = m;
    bm = fmaxf(bm, __shfl_xor_sync(~0u, bm, 1));
    if ((t & 1) == 0) wscale[(size_t)row * 80 + (t >> 1)] = bm / 127.f;
    const float inv = bm > 0.f ? 127.f / bm : 0.f;
    int8_t *dst = wq + (size_t)row * H_VAL + t * 32;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        int8_t b[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float v = vals[w * 4 + u];
            b[u] = (int8_t)max(-127, min(127, __float2int_rn(v * inv)));
        }
        *reinterpret_cast<uint32_t *>(dst + w * 4) =
            uint32_t(uint8_t(b[0])) | (uint32_t(uint8_t(b[1])) << 8) |
            (uint32_t(uint8_t(b[2])) << 16) | (uint32_t(uint8_t(b[3])) << 24);
    }
}

__device__ __forceinline__ float bf16_to_float_bits(uint16_t u) {
    uint32_t f = uint32_t(u) << 16;
    return __uint_as_float(f);
}

// Quantize each query x[m][H] into PLANES sign bit-planes (levels ±1..±31)
// and zero this query's screen histogram slot.
__global__ __launch_bounds__(160) void pack_query(const BF *__restrict__ x,
                                                  int8_t *__restrict__ levels,
                                                  float *__restrict__ qscale,
                                                  uint32_t *__restrict__ hist,
                                                  uint32_t *__restrict__ thresh,
                                                  int m) {
    const int q = blockIdx.x;
    const int t = threadIdx.x;
    if (q >= m) return;
    uint32_t *gh = hist + (size_t)q * HBINS;
    {
        uint4 *g4 = reinterpret_cast<uint4 *>(gh);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = t; i < HBINS / 4; i += 160) g4[i] = z;
    }
    if (t == 0) thresh[q] = 0u;
    const uint4 *src = reinterpret_cast<const uint4 *>(x + (size_t)q * H_VAL) + 4 * t;
    float vals[32];
    float local = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 d = __ldg(src + i);
        const uint16_t *h = reinterpret_cast<const uint16_t *>(&d);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float f = bf16_to_float_bits(h[j]);
            vals[i * 8 + j] = f;
            local = fmaxf(local, fabsf(f));
        }
    }
    float mx = local;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, off));
    __shared__ float wm[5];
    if ((t & 31) == 0) wm[t >> 5] = mx;
    __syncthreads();
    float hmax = wm[0];
    #pragma unroll
    for (int i = 1; i < 5; ++i) hmax = fmaxf(hmax, wm[i]);
    const float scale = hmax / float(LEVELS);
    if (t == 0) qscale[q] = scale;
    const float inv = hmax > 0.f ? float(LEVELS) / hmax : 0.f;
    int8_t *dst = levels + (size_t)q * H_VAL + t * 32;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        int8_t b[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float v = vals[w * 4 + u];
            const int neg = (__float_as_uint(v) >> 31) & 1;
            const float av = fabsf(v) * inv;
            int mag = __float2int_rd(av * 0.5f);
            if (mag < 0) mag = 0;
            if (mag > 15) mag = 15;
            const int lv = 1 + 2 * mag;
            b[u] = (int8_t)(neg ? -lv : lv);
        }
        *reinterpret_cast<uint32_t *>(dst + w * 4) =
            uint32_t(uint8_t(b[0])) | (uint32_t(uint8_t(b[1])) << 8) |
            (uint32_t(uint8_t(b[2])) << 16) | (uint32_t(uint8_t(b[3])) << 24);
    }
}

__device__ __forceinline__ uint32_t sign_nibble(uint32_t n) {
    const uint32_t m = (n * 0x00204081u) & 0x01010101u;
    return (m * 0xFEu) ^ 0x01010101u;
}

__device__ __forceinline__ void mma_s8(int &d0, int &d1, int &d2, int &d3,
                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ordered_key(float score) {
    const uint32_t u = score == 0.f ? 0u : __float_as_uint(score);
    return (u >> 31) ? ~u : (u | 0x80000000u);
}

template <int MQ>
__global__ __launch_bounds__(512) void screen_planes(
        const uint32_t *__restrict__ bits, const float *__restrict__ norm,
        const int8_t *__restrict__ qlevels, const float *__restrict__ qscale,
        uint32_t *__restrict__ hist, uint32_t *__restrict__ keys,
        float *__restrict__ output, int m, int v, int valid, int ntiles) {
    constexpr int QSTRIDE = H_VAL + 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tsub = lane & 3;
    extern __shared__ __align__(16) uint8_t qsh[];
    __shared__ float qs[8];
    if (tid < 8) qs[tid] = tid < MQ ? qscale[tid] : 0.f;
    // One vector of bank padding per row, never consumed by MMA.
    for (int i = tid; i < MQ * (H_VAL/16); i += 512) {
        const int q = i / (H_VAL/16);
        reinterpret_cast<uint4*>(qsh)[i+q] = reinterpret_cast<const uint4*>(qlevels)[i];
    }
    __syncthreads();
    const int tile = warp * gridDim.x + blockIdx.x;
    if (tile < ntiles) {
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        const uint32_t *tbase = bits + (size_t)tile * WORDS * 16;
        unsigned long long policy;
        // The TP3 sketch exceeds GB10 L2. Prefer the first 17.6 MiB,
        // leaving cache space for the query, histograms and candidate rows.
        constexpr int hot_tiles = 1800;
        if (tile >= hot_tiles)
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        else
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
        for (int ks0 = 0; ks0 < WORDS; ks0 += 4) {
            uint32_t wl[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                wl[u] = 0u;
                if (lane < 16) {
                    const auto* addr = tbase + (ks0 + u) * 16 + lane;
                    asm("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(wl[u]) : "l"(addr),"l"(policy));
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w0 = __shfl_sync(~0u, wl[u], g);
                const uint32_t w1 = __shfl_sync(~0u, wl[u], g + 8);
                const uint32_t a0 = sign_nibble((w0 >> (4 * tsub)) & 0xFu);
                const uint32_t a1 = sign_nibble((w1 >> (4 * tsub)) & 0xFu);
                const uint32_t a2 = sign_nibble((w0 >> (16 + 4 * tsub)) & 0xFu);
                const uint32_t a3 = sign_nibble((w1 >> (16 + 4 * tsub)) & 0xFu);
                uint32_t b0 = 0u, b1 = 0u;
                if (g < MQ) {
                    const uint8_t *qbase = qsh + g * QSTRIDE + (ks0 + u) * 32;
                    b0 = *reinterpret_cast<const uint32_t *>(qbase + 4 * tsub);
                    b1 = *reinterpret_cast<const uint32_t *>(qbase + 16 + 4 * tsub);
                }
                mma_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        const int row0 = tile * 16 + g;
        const int row1 = row0 + 8;
        const int q0 = 2 * tsub;
        const int q1 = q0 + 1;
        auto emit = [&](int row, int q, int dot) {
            if (row < valid && q < MQ) {
                const float sc = norm[row] * qs[q] * float(dot);
                const uint32_t key = ordered_key(sc);
                keys[(size_t)q * v + row] = key;
                output[(size_t)q * v + row] = -CUDART_INF_F;
                atomicAdd(hist + (size_t)q * HBINS + (key >> 20), 1u);

            } else if (row < v && q < MQ) {
                keys[(size_t)q * v + row] = ordered_key(0.f);
                output[(size_t)q * v + row] = -CUDART_INF_F;
            }
        };
        if (row0 < v) {
            if (q0 < MQ) emit(row0, q0, d0);
            if (q1 < MQ) emit(row0, q1, d1);
            if (row1 < v) {
                if (q0 < MQ) emit(row1, q0, d2);
                if (q1 < MQ) emit(row1, q1, d3);
            }
        }
    }
}

using Key = unsigned long long;
__device__ __forceinline__ Key key_of(const uint32_t *keys, int i) {
    return (Key(keys[i]) << 16) | (65535u - unsigned(i));
}
template <int N>
__device__ __forceinline__ int find_digit(int *hist, int *prefix, int &need) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int group = (511 - t) * N;
    int n = 0;
    #pragma unroll
    for (int j = 0; j < N; ++j) n += hist[group + j];
    int acc = n;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int x = __shfl_up_sync(~0u, acc, d);
        if (lane >= d) acc += x;
    }
    if (lane == 31) prefix[w] = acc;
    __syncthreads();
    if (w == 0) {
        int x = lane < 16 ? prefix[lane] : 0;
        int total = x;
        #pragma unroll
        for (int d = 1; d < 16; d *= 2) {
            int y = __shfl_up_sync(~0u, total, d);
            if (lane >= d) total += y;
        }
        if (lane < 16) prefix[lane] = total - x;
    }
    __syncthreads();
    int left = need - prefix[w] - (acc - n);
    if (left > 0 && left <= n) {
        #pragma unroll
        for (int j = N - 1; j >= 0; --j) {
            if (left <= hist[group + j]) {
                prefix[16] = group + j;
                prefix[17] = left;
                break;
            }
            left -= hist[group + j];
        }
    }
    __syncthreads();
    int digit = prefix[16];
    need = prefix[17];
    __syncthreads();
    return digit;
}
__device__ __forceinline__ void histogram(int *hist, int digit, bool active) {
    const unsigned peers = __match_any_sync(~0u, active ? digit : -1);
    if (active && (threadIdx.x & 31) == unsigned(__ffs(peers) - 1))
        atomicAdd(hist + digit, __popc(peers));
}
__device__ __forceinline__ int reserve(int *count, bool use) {
    unsigned mask = __ballot_sync(~0u, use);
    int start = 0;
    if ((threadIdx.x & 31) == 0 && mask) start = atomicAdd(count, __popc(mask));
    start = __shfl_sync(~0u, start, 0);
    return start + __popc(mask & ((1u << (threadIdx.x & 31)) - 1u));
}
static __global__ void shortlist(const uint32_t *all, const uint32_t *allhist,
                                 int *all_ids, int v, int valid) {
    const int r = blockIdx.x, t = threadIdx.x;
    auto *ids = all_ids + K * r;
    auto *keys = all + v * r;
    auto *gh = allhist + (size_t)HBINS * r;
    __shared__ int hist[4096], prefix[18], matches, accepted;
    __shared__ Key cache[1024];
    {
        const uint4 *gh4 = reinterpret_cast<const uint4 *>(gh);
        const uint4 v0 = __ldg(gh4 + t);
        const uint4 v1 = __ldg(gh4 + t + 512);
        int4 *hi4 = reinterpret_cast<int4 *>(hist);
        hi4[t] = make_int4(int(v0.x), int(v0.y), int(v0.z), int(v0.w));
        hi4[t + 512] = make_int4(int(v1.x), int(v1.y), int(v1.z), int(v1.w));
    }
    if (!t) { matches = 0; accepted = 0; }
    __syncthreads();
    int need = K;
    const int digit = find_digit<8>(hist, prefix, need);
    auto handle = [&](uint32_t k, int i) {
        const int d = int(k >> 20);
        if (d > digit) {
            const int p = atomicAdd(&accepted, 1);
            ids[p] = i;
        } else if (d == digit) {
            const int p = atomicAdd(&matches, 1);
            if (p < 1024) cache[p] = (Key(k) << 16) | (65535u - unsigned(i));
        }
    };
    const int stride = 512 * 4;
    int base = 0;
    for (; base + 2048 * 4 <= valid; base += 2048 * 4) {
        const int i0 = base + t * 4;
        uint32_t mhi = 0, meq = 0;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint4 kv = __ldg(reinterpret_cast<const uint4 *>(keys + i0 + u * 2048));
            const uint32_t vals[4] = {kv.x, kv.y, kv.z, kv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = int(vals[j] >> 20);
                const int idx = u * 4 + j;
                if (d > digit) mhi |= 1u << idx;
                else if (d == digit) meq |= 1u << idx;
            }
        }
        while (mhi) {
            const int u = __ffs(mhi) - 1; mhi &= mhi - 1u;
            const int ii = i0 + (u >> 2) * 2048 + (u & 3);
            const int p = atomicAdd(&accepted, 1);
            ids[p] = ii;
        }
        while (meq) {
            const int u = __ffs(meq) - 1; meq &= meq - 1u;
            const int ii = i0 + (u >> 2) * 2048 + (u & 3);
            const int p = atomicAdd(&matches, 1);
            if (p < 1024) cache[p] = (Key(__ldg(keys + ii)) << 16) | (65535u - unsigned(ii));
        }
    }
    for (; base < valid; base += stride) {
        const int i0 = base + t * 4;
        if (i0 + 3 < valid) {
            const uint4 kv = *reinterpret_cast<const uint4 *>(keys + i0);
            handle(kv.x, i0);
            handle(kv.y, i0 + 1);
            handle(kv.z, i0 + 2);
            handle(kv.w, i0 + 3);
        } else {
            for (int u = 0; u < 4; ++u) {
                const int ii = i0 + u;
                if (ii < valid) handle(keys[ii], ii);
            }
        }
    }
    __syncthreads();
    const bool compact = matches <= 1024;
    if (compact) {
        // The tie bin can contain twice as many keys as CTA threads.
        for (int i=t; i<matches; i+=blockDim.x) {
            const Key ki = cache[i];
            int rank = 0;
            for (int j = 0; j < matches; ++j)
                rank += (cache[j] > ki);
            if (rank < need) {
                const int p = atomicAdd(&accepted, 1);
                ids[p] = int(65535u - unsigned(ki & 65535u));
            }
        }
    } else {
        const int count = valid;
        Key cut = Key(digit) << 36;
        for (int shift = 27; shift >= 0; shift -= 9) {
            hist[t] = 0;
            __syncthreads();
            for (int first = 0; first < count; first += 512) {
                int i = first + t;
                Key k = i < count ? key_of(keys, i) : 0;
                histogram(hist, int(k >> shift) & 511,
                          i < count && (k >> (shift + 9)) == (cut >> (shift + 9)));
            }
            __syncthreads();
            cut |= Key(find_digit<1>(hist, prefix, need)) << shift;
        }
        for (int first = 0; first < count; first += 512) {
            int i = first + t;
            Key k = i < count ? key_of(keys, i) : 0;
            bool win = i < count && k >= cut && int(k >> 36) == digit;
            int p = reserve(&accepted, win);
            if (win) ids[p] = int(65535u - unsigned(k & 65535u));
        }
    }
    // Atomic reservations determine membership only. Publish the same
    // token order to the Markov head on every graph replay.
    __syncthreads();
    if (t < K) hist[t] = ids[t];
    __syncthreads();
    if (t < K) {
        int rank = 0;
        const int id = hist[t];
        #pragma unroll 8
        for (int j=0; j<K; ++j) rank += hist[j] < id;
        ids[rank] = id;
    }
}
static __global__ void rescore(const BF *__restrict__ x,
                               const int8_t *__restrict__ wq, const float *__restrict__ wscale,
                               const int *ids, float *logits, uint32_t *thresh, int v) {
    const int j = blockIdx.x / K, token = ids[blockIdx.x], t = threadIdx.x;
    const uint4 *a = reinterpret_cast<const uint4 *>(x + (size_t)j * H_VAL);
    const uint4 *b = reinterpret_cast<const uint4 *>(wq + (size_t)token * H_VAL);
    const float *ws = wscale + (size_t)token * 80;
    float sum = 0.f;
    #pragma unroll
    for (int d = t; d < H_VAL / 16; d += 128) {
        const uint4 av0 = __ldg(a + 2 * d), av1 = __ldg(a + 2 * d + 1);
        const uint4 bv = __ldcs(b + d);
        const BF *xf0 = reinterpret_cast<const BF *>(&av0);
        const BF *xf1 = reinterpret_cast<const BF *>(&av1);
        const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
        float ps = 0.f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int idx = w * 4 + u;
                const int8_t by = (int8_t)((bw[w] >> (8 * u)) & 0xFFu);
                const float xv = __bfloat162float(idx < 8 ? xf0[idx] : xf1[idx - 8]);
                ps = fmaf(xv, float(by), ps);
            }
        }
        sum = fmaf(ps, ws[d >> 2], sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(~0u, sum, off);
    __shared__ float partial[4];
    if (!(t & 31)) partial[t >> 5] = sum;
    __syncthreads();
    if (!t) {
        const float val = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        logits[(size_t)j * v + token] = val;
        atomicMax(thresh + j, ordered_key(val));
    }
}
static __global__ void refine_top(const BF *__restrict__ x, const BF *__restrict__ w,
                                  const int *__restrict__ ids, const uint32_t *__restrict__ thresh,
                                  float *__restrict__ logits, int v) {
    const int j = blockIdx.x / K, token = ids[blockIdx.x], t = threadIdx.x;
    const float cur = logits[(size_t)j * v + token];
    const uint32_t tu = thresh[j];
    const float mx = (tu & 0x80000000u) ? __uint_as_float(tu & 0x7fffffffu) : __uint_as_float(~tu);
    if (cur < mx - (0.03f * fabsf(mx) + 0.05f)) return;
    auto *a = reinterpret_cast<const uint4 *>(x + size_t(j) * H_VAL);
    auto *b = reinterpret_cast<const uint4 *>(w + size_t(token) * H_VAL);
    float sum = 0.f;
    #pragma unroll
    for (int d = t; d < H_VAL / 8; d += 128) {
        uint4 av = __ldg(a + d), bv = __ldcs(b + d);
        #pragma unroll
        for (int u = 0; u < 8; u++)
            sum = fmaf(__bfloat162float(reinterpret_cast<BF *>(&av)[u]),
                       __bfloat162float(reinterpret_cast<BF *>(&bv)[u]), sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(~0u, sum, off);
    __shared__ float partial[4];
    if (!(t & 31)) partial[t >> 5] = sum;
    __syncthreads();
    if (!t) logits[(size_t)j * v + token] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
}
} // namespace svd_detail

class LowRankHead {
    using BF = __nv_bfloat16;
    const BF *weight_ = nullptr;
    int vocab_ = 0;
    int valid_ = 0;
    svd_detail::Device<uint32_t> bits_, keys_, hist_;
    svd_detail::Device<int8_t> levels_, wq_;
    svd_detail::Device<float> wscale_;
    svd_detail::Device<uint32_t> thresh_;
    svd_detail::Device<float> norm_, qscale_;
    svd_detail::Device<int> ids_;
    size_t bytes_ = 0;

public:
    LowRankHead() = default;
    LowRankHead(const LowRankHead&) = delete;
    LowRankHead& operator=(const LowRankHead&) = delete;
    bool ready() const { return weight_ != nullptr; }
    static constexpr int shortlist_size = svd_detail::K;
    static constexpr int max_batch = svd_detail::B;
    const int* shortlist_ids() const { return ids_.ptr; }
    size_t bytes() const { return bytes_; }
    int valid_rows() const { return valid_; }
    void shutdown() {
        weight_ = nullptr; vocab_ = 0; valid_ = 0; bytes_ = 0;
        bits_.clear(); levels_.clear(); wq_.clear(); keys_.clear(); hist_.clear(); wscale_.clear(); thresh_.clear();
        norm_.clear(); qscale_.clear(); ids_.clear();
    }
    cudaError_t init(const BF *w, int v, int h, cudaStream_t s) {
        return init(w, v, v, h, s);
    }
    cudaError_t init(const BF *w, int v, int valid, int h, cudaStream_t s) {
        using namespace svd_detail;
        shutdown();
        if (!w || v < K || v > 65535 || h != H_VAL) return cudaErrorInvalidValue;
        if (valid < K || valid > v) return cudaErrorInvalidValue;
#define LR_TRY(expr) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) { shutdown(); return e_; } } while (0)
        const int ntiles_ = (v + 15) / 16;
        LR_TRY(bits_.alloc((size_t)ntiles_ * 16 * WORDS));
        LR_TRY(norm_.alloc(v));
        LR_TRY(levels_.alloc((size_t)B * H_VAL));
        LR_TRY(wq_.alloc((size_t)v * H_VAL));
        LR_TRY(wscale_.alloc((size_t)v * 80));
        LR_TRY(thresh_.alloc(B));
        LR_TRY(qscale_.alloc(B));
        LR_TRY(keys_.alloc((size_t)B * v));
        LR_TRY(hist_.alloc((size_t)B * HBINS));
        LR_TRY(ids_.alloc((size_t)B * K));
        build_sign<<<v, 160, 0, s>>>(w, bits_.ptr, norm_.ptr, wq_.ptr, wscale_.ptr, v);
        LR_TRY(cudaGetLastError());
        LR_TRY(cudaStreamSynchronize(s));
#undef LR_TRY
        weight_ = w; vocab_ = v; valid_ = valid;
        bytes_ = (size_t)((v + 15) / 16) * 16 * WORDS * 4 + (size_t)v * 4 +
                 (size_t)B * H_VAL + B * 4 +
                 (size_t)v * H_VAL + (size_t)v * 80 * 4 + B * 4 +
                 (size_t)B * HBINS * 4 +
                 (size_t)B * v * 4 + (size_t)B * K * 4;
        return cudaSuccess;
    }
    cudaError_t run(const BF *x, int m, float *out, cudaStream_t s) {
        using namespace svd_detail;
        if (!ready() || !x || !out || m < 1 || m > B) return cudaErrorInvalidValue;
        pack_query<<<m, 160, 0, s>>>(x, levels_.ptr, qscale_.ptr, hist_.ptr, thresh_.ptr, m);
        const int ntiles_ = (vocab_ + 15) / 16;
        auto launch_screen = [&](auto tag) {
            constexpr int MQ = decltype(tag)::value;
            const size_t smem = (size_t)MQ * (H_VAL + 16);
            // One warp per tile. Avoid serial tile tails for the larger TP3 head.
            const int grid = (ntiles_ + 15) / 16;
            screen_planes<MQ><<<grid, 512, smem, s>>>(
                bits_.ptr, norm_.ptr, levels_.ptr, qscale_.ptr, hist_.ptr,
                keys_.ptr, out, m, vocab_, valid_, ntiles_);
        };
        switch (m) {
            case 1: launch_screen(std::integral_constant<int, 1>{}); break;
            case 2: launch_screen(std::integral_constant<int, 2>{}); break;
            case 3: launch_screen(std::integral_constant<int, 3>{}); break;
            case 4: launch_screen(std::integral_constant<int, 4>{}); break;
            case 5: launch_screen(std::integral_constant<int, 5>{}); break;
            case 6: launch_screen(std::integral_constant<int, 6>{}); break;
            case 7: launch_screen(std::integral_constant<int, 7>{}); break;
            default: launch_screen(std::integral_constant<int, 8>{}); break;
        }
        shortlist<<<m, 512, 0, s>>>(keys_.ptr, hist_.ptr, ids_.ptr, vocab_, valid_);
        rescore<<<m * K, 128, 0, s>>>(x, wq_.ptr, wscale_.ptr, ids_.ptr, out, thresh_.ptr, vocab_);
        refine_top<<<m * K, 128, 0, s>>>(x, weight_, ids_.ptr, thresh_.ptr, out, vocab_);
        return cudaGetLastError();
    }
};
} // namespace aldrise_dsv41
