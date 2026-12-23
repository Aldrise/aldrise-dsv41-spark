#include "dsv41_aldrise.cuh"
#include "v2_packed_cache.h"
#include "v2_rank_map.cuh"
#include "mxfp4_draft_gemv.cuh"
#include "v2_dec_fp4.cuh"
#include "v2_pf_dense_fp4.cuh"
#include "v2_w73_mxfp8_gemm.cuh"
#include "w22_router_opt.cuh"
#include "v2_router_bf16x.cuh"
#define DSV41_NO_BUILD_DECODE_PLAN_DEF 1
#include "v2_decode_plan.cuh"
#define DSV41_NO_TC_MOE_KERNELS_DEF 1
#include "v2_decode_moe_tc.cuh"

#include "checkpoint_math.cuh"
#include <cuda_fp8.h>
extern "C" __device__ float __nv_expf(float);
extern "C" __device__ float __nv_log1pf(float);
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace aldrise_dsv41 {

namespace {

[[maybe_unused]] constexpr int S1_N_TILES = 12;
constexpr int S2_N_TILES = 80;
constexpr int BN_TILE = 64;
constexpr int MAX_EXPERTS_CAP = 384;
constexpr int MAX_TOPK_CAP = 6;
constexpr int MAX_CHUNKS_CAP = 8192;
// Logical network quarter. Accumulator bands are narrower than a quarter.
constexpr int W2_SLICES = 4;
constexpr int W2_SLAB = HIDDEN_DIM / W2_SLICES;
constexpr int PREFETCH_ROWS = 768;
constexpr int W2_MAX_SLICES = 40;
[[maybe_unused]] constexpr int W2_CACHE_SLAB = HIDDEN_DIM / 20;
static_assert(HIDDEN_DIM % (BN_TILE * W2_MAX_SLICES) == 0);
static_assert(HIDDEN_DIM == S2_N_TILES * BN_TILE && W2_SLAB % BN_TILE == 0);

struct TileDesc {
    int32_t e;
    int32_t pair_start;
    int32_t count;
};

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint8_t quant_scale_u8(float amax) {
    amax = fmaxf(amax, 1e-4f);
    return float_to_ue8m0_ceil(amax, 1.0f / 448.0f);
}

// Fix the router's K reduction independently of the token count. Use
// exactly 320 BF16 MMA steps for one, several, or thousands of rows.
// Each warp owns 16 rows by 8*NT experts; a short last tile is masked.
template<int NT>
__global__ void router_mma(const __nv_bfloat16* x, const __nv_bfloat16* w,
                           float* logits, int M, int E) {
    const int lane = threadIdx.x & 31;
    const int g = lane / 4, col = 2 * (lane & 3);
    const int e0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8 * NT;
    if (e0 >= E) return;
    const int r = blockIdx.y * 16 + g;
    constexpr int KS = HIDDEN_DIM / 2;
    const auto* a = reinterpret_cast<const unsigned*>(x);
    const auto* b = reinterpret_cast<const unsigned*>(w);
    const auto* ar = a + min(r, M - 1) * KS;
    const auto* ah = a + min(r + 8, M - 1) * KS;
    float d[NT][4] = {};
    #pragma unroll 4
    for (int k = 0; k < KS; k += 8) {
        const int h = k + (lane & 3);
        const unsigned a0 = ar[h], a1 = ah[h], a2 = ar[h+4], a3 = ah[h+4];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            const unsigned* wr = b + min(e0 + 8 * j + g, E - 1) * KS;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wr[h]), "r"(wr[h+4]));
        }
    }
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r + (i / 2) * 8;
            const int e = e0 + j * 8 + col + (i & 1);
            if (row < M && e < E) logits[row * E + e] = d[j][i];
        }
    }
}

// Decode-width router GEMM: one warp per K slice of eight experts, then a
// fixed-order reduction across the eight warps. Keeps eight warps resident per
// SM instead of the single-warp-per-SM layout of router_mma<1>.
template<int WARPS>
__global__ void router_mma_split(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                 float* logits, int M, int E) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane / 4, col = 2 * (lane & 3);
    const int e0 = blockIdx.x * 8;
    if (e0 >= E) return;
    const int r = blockIdx.y * 16 + g;
    constexpr int KS = HIDDEN_DIM / 2;
    constexpr int CHUNK = KS / WARPS;
    const auto* a = reinterpret_cast<const unsigned*>(x);
    const auto* b = reinterpret_cast<const unsigned*>(w);
    const auto* ar = a + min(r, M - 1) * KS;
    const auto* ah = a + min(r + 8, M - 1) * KS;
    const int kbeg = warp * CHUNK;
    float d[4] = {};
    if (e0 + g < E) {
        const unsigned* wr = b + (e0 + g) * KS;
        #pragma unroll 4
        for (int k = kbeg; k < kbeg + CHUNK; k += 8) {
            const int h = k + (lane & 3);
            const unsigned a0 = ar[h], a1 = ah[h], a2 = ar[h + 4], a3 = ah[h + 4];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wr[h]), "r"(wr[h + 4]));
        }
    }
    __shared__ float part[WARPS][32][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) part[warp][lane][i] = d[i];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {};
        #pragma unroll
        for (int wp = 0; wp < WARPS; ++wp)
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += part[wp][lane][i];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r + (i / 2) * 8;
            const int e = e0 + col + (i & 1);
            if (row < M && e < E) logits[row * E + e] = s[i];
        }
    }
}

// Decode router GEMV for M <= 16: one warp per expert streams its contiguous
// 10 KiB BF16 row once and accumulates M dots, then warp-reduces in K order.
template<int MAXROWS>
__global__ void router_gemv_small(const __nv_bfloat16* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ w,
                                  float* __restrict__ logits, int M, int E) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int e = blockIdx.x * (blockDim.x >> 5) + wid;
    if (e >= E) return;
    constexpr int VEC = HIDDEN_DIM / 8; // 640 uint4 per row
    const auto* wr = reinterpret_cast<const uint4*>(w + (size_t)e * HIDDEN_DIM);
    float acc[MAXROWS] = {};
    #pragma unroll 4
    for (int i = lane; i < VEC; i += 32) {
        uint4 wv = __ldg(wr + i);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
        #pragma unroll
        for (int m = 0; m < MAXROWS; ++m) {
            if (m >= M) break;
            const auto* xr = reinterpret_cast<const uint4*>(x + (size_t)m * HIDDEN_DIM);
            uint4 xv = __ldg(xr + i);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float s = acc[m];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                s = fmaf(wf[j].x, xf.x, s);
                s = fmaf(wf[j].y, xf.y, s);
            }
            acc[m] = s;
        }
    }
    #pragma unroll
    for (int m = 0; m < MAXROWS; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (!lane) logits[m * E + e] = v;
    }
}

// Wave 16-B: exact staged decode router (0-ULP vs router_gemv_small<4> /
// router_mma_split<8>). M<=4: one 256-thread CTA per expert cp.async-stages
// the contiguous 10 KiB BF16 row into shared, then warp 0 runs the original
// per-lane FMA order. M=5..8: 4 experts/CTA staged into static 40 KiB shared,
// exact router_mma_split<8> MMA/partial-reduction order. No dynamic smem
// attribute calls (graph-capture safe; 43 KiB <= 48 KiB default).
template<int MAXROWS = 4, int NT = 256>
__global__ __launch_bounds__(NT)
void router_gemv_exact_staged_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ w,
                                     float* __restrict__ logits, int M, int E) {
    constexpr int VEC = HIDDEN_DIM / 8; // 640 uint4
    const int e = blockIdx.x;
    if (e >= E) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    __shared__ __align__(16) __nv_bfloat16 sw[HIDDEN_DIM];
    const auto* wsrc = reinterpret_cast<const uint4*>(w + (size_t)e * HIDDEN_DIM);
    auto* wdst = reinterpret_cast<uint4*>(sw);
    #pragma unroll
    for (int i = tid; i < VEC; i += NT) {
        unsigned dst = __cvta_generic_to_shared(wdst + i);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(wsrc + i) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (tid >= 32) return;
    const auto* wr = reinterpret_cast<const uint4*>(sw);
    float acc[MAXROWS] = {};
    #pragma unroll 4
    for (int i = lane; i < VEC; i += 32) {
        uint4 wv = wr[i];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
        #pragma unroll
        for (int m = 0; m < MAXROWS; ++m) {
            if (m >= M) break;
            const auto* xr = reinterpret_cast<const uint4*>(x + (size_t)m * HIDDEN_DIM);
            uint4 xv = __ldg(xr + i);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float s = acc[m];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                s = fmaf(wf[j].x, xf.x, s);
                s = fmaf(wf[j].y, xf.y, s);
            }
            acc[m] = s;
        }
    }
    #pragma unroll
    for (int m = 0; m < MAXROWS; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (!lane) logits[m * E + e] = v;
    }
}

template<int EPC = 4, int WARPS = 8>
__global__ __launch_bounds__(WARPS * 32)
void router_mma_exact_epc_kernel(const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ w,
                                 float* __restrict__ logits, int M, int E) {
    static_assert(EPC >= 1 && EPC <= 4);
    constexpr int KS = HIDDEN_DIM / 2;
    constexpr int VEC = HIDDEN_DIM / 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane / 4, tid4 = lane & 3;
    const int e0 = blockIdx.x * EPC;
    if (e0 >= E) return;
    const int r = blockIdx.y * 16 + g;
    constexpr int CHUNK = KS / WARPS;
    __shared__ __align__(16) unsigned sw[EPC * KS];
    __shared__ float part[WARPS][32][2];
    const int tid = threadIdx.x, nt = WARPS * 32;
    const int rows = min(EPC, E - e0);
    uint64_t wpol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
    for (int j = 0; j < rows; ++j) {
        const auto* wsrc = reinterpret_cast<const uint4*>(w + (size_t)(e0 + j) * HIDDEN_DIM);
        auto* wdst = reinterpret_cast<uint4*>(sw + (size_t)j * KS);
        #pragma unroll
        for (int i = tid; i < VEC; i += nt) {
            unsigned dst = __cvta_generic_to_shared(wdst + i);
            asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                         ::"r"(dst), "l"(wsrc + i), "l"(wpol) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const auto* a = reinterpret_cast<const unsigned*>(x);
    const auto* ar = a + min(r, M - 1) * KS;
    const auto* ah = a + min(r + 8, M - 1) * KS;
    const unsigned* wr = sw + (size_t)g * KS;
    const int kbeg = warp * CHUNK;
    float d[4] = {};
    const bool active_b = g < rows;
    #pragma unroll 4
    for (int k = kbeg; k < kbeg + CHUNK; k += 8) {
        const int h = k + tid4;
        const unsigned a0 = ar[h], a1 = ah[h], a2 = ar[h + 4], a3 = ah[h + 4];
        const unsigned b0 = active_b ? wr[h] : 0u;
        const unsigned b1 = active_b ? wr[h + 4] : 0u;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    part[warp][lane][0] = d[0];
    part[warp][lane][1] = d[1];
    __syncthreads();
    if (warp == 0) {
        float s0 = 0.f, s1 = 0.f;
        #pragma unroll
        for (int wp = 0; wp < WARPS; ++wp) {
            s0 = __fadd_rn(s0, part[wp][lane][0]);
            s1 = __fadd_rn(s1, part[wp][lane][1]);
        }
        const int col0 = 2 * tid4;
        if (r < M) {
            if (col0 < rows && e0 + col0 < E) logits[(size_t)r * E + e0 + col0] = s0;
            if (col0 + 1 < rows && e0 + col0 + 1 < E) logits[(size_t)r * E + e0 + col0 + 1] = s1;
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 45: staged decode router GEMMs. Same per-row MMA accumulation order as
// router_mma_split<8> (M=9..16) and router_mma<1> (M=17..48), bit-identical,
// but weights are streamed through shared memory with coalesced cp.async
// loads and a multi-chunk pipeline. router_mma<1> was address-divergent and
// latency-bound (~43 GB/s at M=24); these reach ~100-165 GB/s.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void rtr_cp16(void* dst, const void* src) {
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void rtr_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void rtr_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// Staged split-8 (M<=16): block = 8 warps; each warp owns a 320-word K slice of
// the same 8 experts. Exact router_mma_split<8> arithmetic and warp-order sum.
__global__ __launch_bounds__(256) void router_mma_staged_split8(
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
        float* __restrict__ logits, int M, int E) {
    constexpr int WARPS = 8;
    constexpr int KS = HIDDEN_DIM / 2;
    constexpr int CHUNK = KS / WARPS; // 320 words
    constexpr int STAGE_W = 64;
    constexpr int STRIDE = 68;
    constexpr int DEPTH = 2;
    constexpr int NCH = CHUNK / STAGE_W; // 5
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane / 4, t = lane & 3, col = 2 * t;
    const int e0 = blockIdx.x * 8;
    if (e0 >= E) return;
    const int r = blockIdx.y * 16 + g;
    const auto* a = reinterpret_cast<const unsigned*>(x);
    const auto* b = reinterpret_cast<const unsigned*>(w);
    const auto* ar = a + min(r, M - 1) * KS;
    const auto* ah = a + min(r + 8, M - 1) * KS;
    const int kbeg = warp * CHUNK;
    __shared__ __align__(16) unsigned sm[WARPS][DEPTH][8][STRIDE];
    auto issue = [&](int dslot, int c) {
        const int kb = kbeg + c * STAGE_W;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = q * 32 + lane;
            const int e = idx >> 4;
            const int word = (idx & 15) * 4;
            rtr_cp16(&sm[warp][dslot][e][word], b + (e0 + e) * KS + kb + word);
        }
        rtr_commit();
    };
    issue(0, 0);
    if (NCH > 1) issue(1, 1);
    float d[4] = {};
    for (int c = 0; c < NCH; ++c) {
        rtr_wait<1>();
        __syncwarp();
        const int slot = c % DEPTH;
        const int kb = kbeg + c * STAGE_W;
        #pragma unroll
        for (int st = 0; st < STAGE_W / 8; ++st) {
            const int h = kb + 8 * st + t;
            const unsigned wl = sm[warp][slot][g][8 * st + t];
            const unsigned wh = sm[warp][slot][g][8 * st + t + 4];
            const unsigned a0 = ar[h], a1 = ah[h], a2 = ar[h + 4], a3 = ah[h + 4];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wl), "r"(wh));
        }
        __syncwarp();
        if (c + DEPTH < NCH) issue(slot, c + DEPTH);
    }
    rtr_wait<0>();
    __shared__ float part[WARPS][32][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) part[warp][lane][i] = d[i];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {};
        #pragma unroll
        for (int wp = 0; wp < WARPS; ++wp)
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += part[wp][lane][i];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r + (i / 2) * 8;
            const int e = e0 + col + (i & 1);
            if (row < M && e < E) logits[row * E + e] = s[i];
        }
    }
}

// Staged multi-row-tile (M=17..48): one warp per 8 experts reads the expert
// weights ONCE for RT 16-row tiles. Per-row MMA order equals router_mma<1>.
template <int RT, int DEPTH>
__global__ __launch_bounds__(32) void router_mma_staged_multi(
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
        float* __restrict__ logits, int M, int E) {
    constexpr int KS = HIDDEN_DIM / 2;
    constexpr int STAGE_W = 64;
    constexpr int STRIDE = 68;
    constexpr int NCH = KS / STAGE_W; // 40
    const int lane = threadIdx.x & 31;
    const int g = lane / 4, t = lane & 3, col = 2 * t;
    const int e0 = blockIdx.x * 8;
    const int r0 = blockIdx.y * (16 * RT);
    const auto* a = reinterpret_cast<const unsigned*>(x);
    const auto* b = reinterpret_cast<const unsigned*>(w);
    const unsigned* ar[RT], *ah[RT];
    #pragma unroll
    for (int q = 0; q < RT; ++q) {
        const int r = r0 + q * 16 + g;
        ar[q] = a + min(r, M - 1) * KS;
        ah[q] = a + min(r + 8, M - 1) * KS;
    }
    __shared__ __align__(16) unsigned sm[DEPTH][8][STRIDE];
    auto issue = [&](int dslot, int c) {
        const int kb = c * STAGE_W;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = q * 32 + lane;
            const int e = idx >> 4;
            const int word = (idx & 15) * 4;
            rtr_cp16(&sm[dslot][e][word], b + (e0 + e) * KS + kb + word);
        }
        rtr_commit();
    };
    #pragma unroll
    for (int i = 0; i < DEPTH; ++i) issue(i, i);
    float d[RT][4];
    #pragma unroll
    for (int q = 0; q < RT; ++q) { d[q][0] = d[q][1] = d[q][2] = d[q][3] = 0.f; }
    #pragma unroll 1
    for (int c = 0; c < NCH; ++c) {
        rtr_wait<DEPTH - 1>();
        __syncwarp();
        const int slot = c % DEPTH;
        const int kb = c * STAGE_W;
        #pragma unroll
        for (int st = 0; st < STAGE_W / 8; ++st) {
            const int h = kb + 8 * st + t;
            const unsigned wl = sm[slot][g][8 * st + t];
            const unsigned wh = sm[slot][g][8 * st + t + 4];
            #pragma unroll
            for (int q = 0; q < RT; ++q) {
                const unsigned a0 = ar[q][h], a1 = ah[q][h], a2 = ar[q][h + 4], a3 = ah[q][h + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[q][0]), "+f"(d[q][1]), "+f"(d[q][2]), "+f"(d[q][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wl), "r"(wh));
            }
        }
        __syncwarp();
        if (c + DEPTH < NCH) issue(slot, c + DEPTH);
    }
    rtr_wait<0>();
    #pragma unroll
    for (int q = 0; q < RT; ++q) {
        const int r = r0 + q * 16 + g;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r + (i / 2) * 8;
            const int e = e0 + col + (i & 1);
            if (row < M && e < E) logits[row * E + e] = d[q][i];
        }
    }
}

static inline bool w50_router_fast() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W50_ROUTER_FAST");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

static inline bool w51_router_b1() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W51_ROUTER_B1");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

static inline bool w52_router_fast() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W52_ROUTER_FAST");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

static inline bool w52_router_cublas() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W52_ROUTER_CUBLAS");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

__device__ __forceinline__ void rtr_ld_nc_ef_u8(const uint32_t* ptr, uint32_t (&v)[8]) {
    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
                   "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
                 : "l"(ptr));
}

// ---------------------------------------------------------------------------
// Wave 52-A: Deterministic 100%-coalesced 8-expert/CTA streaming MMA router
// (evict_first.v8.u32, 4 warps/CTA split-K=4, 48 CTAs = 1 CTA/SM on GB10).
// Zero spills, 64-96 regs, 10-17 KiB SMEM. Measured clean 40L cold DRAM:
//   M=16: 0.853 ms/40L (184.3 GB/s) vs 1.259 ms live mma_four<Split>
//   M=28: 1.062 ms/40L (148.1 GB/s) vs 1.842 ms live mma_four<NoSp>
//   M=48: 1.387 ms/40L (113.4 GB/s) vs 5.806 ms live staged_multi<3,3>
//   M=64: 2.204 ms/40L ( 71.4 GB/s) vs 5.231 ms live router_mma<1>
// ---------------------------------------------------------------------------
template<int RT, int WARPS = 4>
__global__ __launch_bounds__(WARPS * 32)
void router_mma_epc8_ro_w52(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ w,
        float* __restrict__ logits, int M, int E) {
    constexpr int KS = HIDDEN_DIM / 2;
    constexpr int CHUNK = KS / WARPS;
    constexpr int STEP_W = 64;
    constexpr int NSTEP = CHUNK / STEP_W;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3, e0 = blockIdx.x * 8;
    const int kbeg = warp * CHUNK;
    const int l_sub = lane & 7, l_exp0 = lane >> 3, l_exp1 = l_exp0 + 4;
    const auto* wb = reinterpret_cast<const uint32_t*>(w);
    const auto* ab = reinterpret_cast<const uint32_t*>(x);
    const uint32_t* wp0 = wb + (size_t)(e0 + l_exp0) * KS + kbeg + l_sub * 8;
    const uint32_t* wp1 = wb + (size_t)(e0 + l_exp1) * KS + kbeg + l_sub * 8;
    __shared__ __align__(16) uint32_t sw[WARPS][8][68];
    const uint32_t* ar[RT], *ah[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        const int r = rt * 16 + g;
        ar[rt] = ab + min(r, M - 1) * KS;
        ah[rt] = ab + min(r + 8, M - 1) * KS;
    }
    float d[RT][4];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) d[rt][0] = d[rt][1] = d[rt][2] = d[rt][3] = 0.f;

    uint32_t r0[8], r1[8];
    rtr_ld_nc_ef_u8(wp0, r0);
    rtr_ld_nc_ef_u8(wp1, r1);
    for (int s = 0; s < NSTEP; ++s) {
        uint4* dst0 = reinterpret_cast<uint4*>(&sw[warp][l_exp0][l_sub * 8]);
        uint4* dst1 = reinterpret_cast<uint4*>(&sw[warp][l_exp1][l_sub * 8]);
        dst0[0] = make_uint4(r0[0], r0[1], r0[2], r0[3]);
        dst0[1] = make_uint4(r0[4], r0[5], r0[6], r0[7]);
        dst1[0] = make_uint4(r1[0], r1[1], r1[2], r1[3]);
        dst1[1] = make_uint4(r1[4], r1[5], r1[6], r1[7]);
        __syncwarp();
        if (s + 1 < NSTEP) {
            rtr_ld_nc_ef_u8(wp0 + (s + 1) * STEP_W, r0);
            rtr_ld_nc_ef_u8(wp1 + (s + 1) * STEP_W, r1);
        }
        const int kb = kbeg + s * STEP_W;
        #pragma unroll
        for (int st = 0; st < 8; ++st) {
            const int h = kb + st * 8 + t;
            const uint32_t wl = sw[warp][g][st * 8 + t];
            const uint32_t wh = sw[warp][g][st * 8 + t + 4];
            #pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                const uint32_t a0 = __ldg(ar[rt] + h), a1 = __ldg(ah[rt] + h);
                const uint32_t a2 = __ldg(ar[rt] + h + 4), a3 = __ldg(ah[rt] + h + 4);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[rt][0]), "+f"(d[rt][1]), "+f"(d[rt][2]), "+f"(d[rt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wl), "r"(wh));
            }
        }
        __syncwarp();
    }
    __shared__ float part[WARPS][32][RT * 4];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        part[warp][lane][rt * 4 + 0] = d[rt][0];
        part[warp][lane][rt * 4 + 1] = d[rt][1];
        part[warp][lane][rt * 4 + 2] = d[rt][2];
        part[warp][lane][rt * 4 + 3] = d[rt][3];
    }
    __syncthreads();
    if (warp == 0) {
        const int col0 = 2 * t;
        #pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            #pragma unroll
            for (int wp = 0; wp < WARPS; ++wp) {
                s0 = __fadd_rn(s0, part[wp][lane][rt * 4 + 0]);
                s1 = __fadd_rn(s1, part[wp][lane][rt * 4 + 1]);
                s2 = __fadd_rn(s2, part[wp][lane][rt * 4 + 2]);
                s3 = __fadd_rn(s3, part[wp][lane][rt * 4 + 3]);
            }
            const int rr0 = rt * 16 + g, rr1 = rr0 + 8;
            if (rr0 < M) {
                logits[(size_t)rr0 * E + e0 + col0] = s0;
                logits[(size_t)rr0 * E + e0 + col0 + 1] = s1;
            }
            if (rr1 < M) {
                logits[(size_t)rr1 * E + e0 + col0] = s2;
                logits[(size_t)rr1 * E + e0 + col0 + 1] = s3;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 51-A: Zero-ULP bit-exact v8.u32 streaming decode router for M=1..4 (GB10).
// Native 256-bit ld.global.nc.L2::evict_first.v8.u32 + warp-pair shuffle gives
// 2x fewer load instructions, 0 B SMEM, 0 barriers, and exact 0-ULP FMA order
// matching router_gemv_exact_staged_w22<4, 256>.
// Measured on GB10: M=1 GEMM 0.690 ms graph (227.9 GB/s) / 0.796 ms eager!
// ---------------------------------------------------------------------------
template<int MAXROWS, int WPC = 1, int UNR = 5>
__global__ __launch_bounds__(WPC * 32)
void router_gemv_v8_exact_w51(const __nv_bfloat16* __restrict__ x,
                              const __nv_bfloat16* __restrict__ w,
                              float* __restrict__ logits, int M, int E) {
    constexpr int VEC = HIDDEN_DIM / 8; // 640 uint4 (10 warp chunks of 64 uint4)
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int e = blockIdx.x * WPC + wid;
    if (e >= E) return;

    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w + (size_t)e * HIDDEN_DIM);
    const int src0 = lane >> 1;
    const int src1 = 16 + src0;
    const int odd = lane & 1;

    float acc[MAXROWS];
    #pragma unroll
    for (int m = 0; m < MAXROWS; ++m) acc[m] = 0.f;

    #pragma unroll 1
    for (int base = 0; base < VEC; base += 64 * UNR) {
        uint32_t wb[UNR][8];
        #pragma unroll
        for (int u = 0; u < UNR; ++u)
            rtr_ld_nc_ef_u8(wr + (base + u * 64 + lane * 2) * 4, wb[u]);

        #pragma unroll
        for (int u = 0; u < UNR; ++u) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int src = p ? src1 : src0;
                uint4 lo, hi;
                lo.x = __shfl_sync(0xffffffffu, wb[u][0], src);
                lo.y = __shfl_sync(0xffffffffu, wb[u][1], src);
                lo.z = __shfl_sync(0xffffffffu, wb[u][2], src);
                lo.w = __shfl_sync(0xffffffffu, wb[u][3], src);
                hi.x = __shfl_sync(0xffffffffu, wb[u][4], src);
                hi.y = __shfl_sync(0xffffffffu, wb[u][5], src);
                hi.z = __shfl_sync(0xffffffffu, wb[u][6], src);
                hi.w = __shfl_sync(0xffffffffu, wb[u][7], src);
                const uint4 wv = odd ? hi : lo;
                const int i = base + u * 64 + p * 32 + lane;
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 wf[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);

                if constexpr (MAXROWS == 1) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x) + i);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float s = acc[0];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xf = __bfloat1622float2(xp[j]);
                        s = fmaf(wf[j].x, xf.x, s);
                        s = fmaf(wf[j].y, xf.y, s);
                    }
                    acc[0] = s;
                } else {
                    #pragma unroll
                    for (int m = 0; m < MAXROWS; ++m) {
                        if (m >= M) break;
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * HIDDEN_DIM) + i);
                        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        float s = acc[m];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf = __bfloat1622float2(xp[j]);
                            s = fmaf(wf[j].x, xf.x, s);
                            s = fmaf(wf[j].y, xf.y, s);
                        }
                        acc[m] = s;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAXROWS; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (!lane) logits[(size_t)m * E + e] = v;
    }
}

// ---------------------------------------------------------------------------
// Wave 51-A: Zero-ULP bit-exact streaming MMA router for M=5..7 (and force_split).
// Replaces 40 KiB SMEM-staged router_mma_exact_epc_kernel<4, 8> with:
//   - Grid: (E+3)/4 = 96 CTAs (EXACTLY 2.0 CTAs/SM on 48 SMs, 4 experts/CTA).
//   - Block: 256 threads (8 warps, 16 warps/SM resident in 1 wave!).
//   - Drops static SMEM from 42 KiB -> 2 KiB (part[8][32][2] ONLY; 0 B for weights!).
//   - Zero initial __syncthreads(), zero cp.async!
//   - All 32 lanes per warp cooperatively load 4 experts x 32 uint32 (512 B =
//     4 full 128 B cache lines) via register-double-buffered
//     ld.global.nc.L2::evict_first.v4.u32, then unpack (b0, b1) via __shfl_sync.
//   - Exact same 40 MMA steps & warp-0 __fadd_rn order -> 0-ULP bit-exact!
// ---------------------------------------------------------------------------
template<int WARPS = 8>
__global__ __launch_bounds__(WARPS * 32, 2)
void router_mma_stream_epc4_w51(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ w,
                                float* __restrict__ logits, int M, int E) {
    constexpr int KS = HIDDEN_DIM / 2;       // 2560 uint32 words
    constexpr int CHUNK = KS / WARPS;        // 320 uint32 words
    constexpr int NCH = CHUNK / 64;          // 5 exact 256 B cache-line steps of 64 uint32 words
    static_assert(WARPS == 8 && CHUNK == 320);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int tid4 = lane & 3;
    const int e0 = blockIdx.x * 4;
    if (e0 >= E) return;

    const int rows = min(4, E - e0);
    const int r = blockIdx.y * 16 + g;
    const int kbeg = warp * CHUNK;

    const int l_exp = lane >> 3;             // 0..3
    const int l_sub = lane & 7;              // 0..7 -> 32 B (8 uint32 words = 1 full MMA step!)
    const bool load_ok = (l_exp < rows);
    const unsigned* w_base = reinterpret_cast<const unsigned*>(w) +
                             (size_t)(e0 + l_exp) * KS + kbeg + l_sub * 8;

    const auto* a = reinterpret_cast<const unsigned*>(x);
    const auto* ar = a + min(r, M - 1) * KS;
    const auto* ah = a + min(r + 8, M - 1) * KS;
    const bool active_b = (g < rows);

    auto load_b = [&](int c, uint32_t (&out)[8]) {
        if (!load_ok) {
            #pragma unroll
            for (int q = 0; q < 8; ++q) out[q] = 0u;
            return;
        }
        rtr_ld_nc_ef_u8(w_base + c * 64, out);
    };

    float d[4] = {};
    uint32_t bv[8];
    load_b(0, bv);
    #pragma unroll 1
    for (int c = 0; c < NCH; ++c) {
        uint32_t bv_next[8];
        if (c + 1 < NCH) load_b(c + 1, bv_next);
        const int k_block = kbeg + c * 64;
        #pragma unroll
        for (int st = 0; st < 8; ++st) {
            const int h = k_block + st * 8 + tid4;
            const int src = g * 8 + st;
            const unsigned x0 = __shfl_sync(0xffffffffu, bv[0], src);
            const unsigned y0 = __shfl_sync(0xffffffffu, bv[1], src);
            const unsigned z0 = __shfl_sync(0xffffffffu, bv[2], src);
            const unsigned w0 = __shfl_sync(0xffffffffu, bv[3], src);
            const unsigned b0 = active_b ? ((tid4 & 2) ? ((tid4 & 1) ? w0 : z0) : ((tid4 & 1) ? y0 : x0)) : 0u;
            const unsigned x1 = __shfl_sync(0xffffffffu, bv[4], src);
            const unsigned y1 = __shfl_sync(0xffffffffu, bv[5], src);
            const unsigned z1 = __shfl_sync(0xffffffffu, bv[6], src);
            const unsigned w1 = __shfl_sync(0xffffffffu, bv[7], src);
            const unsigned b1 = active_b ? ((tid4 & 2) ? ((tid4 & 1) ? w1 : z1) : ((tid4 & 1) ? y1 : x1)) : 0u;
            const unsigned a0 = __ldg(ar + h), a1 = __ldg(ah + h);
            const unsigned a2 = __ldg(ar + h + 4), a3 = __ldg(ah + h + 4);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        if (c + 1 < NCH) {
            #pragma unroll
            for (int q = 0; q < 8; ++q) bv[q] = bv_next[q];
        }
    }

    __shared__ float part[WARPS][32][2];
    part[warp][lane][0] = d[0];
    part[warp][lane][1] = d[1];
    __syncthreads();
    if (warp == 0) {
        float s0 = 0.f, s1 = 0.f;
        #pragma unroll
        for (int wp = 0; wp < WARPS; ++wp) {
            s0 = __fadd_rn(s0, part[wp][lane][0]);
            s1 = __fadd_rn(s1, part[wp][lane][1]);
        }
        const int col0 = 2 * tid4;
        if (r < M) {
            if (col0 < rows && e0 + col0 < E) logits[(size_t)r * E + e0 + col0] = s0;
            if (col0 + 1 < rows && e0 + col0 + 1 < E) logits[(size_t)r * E + e0 + col0 + 1] = s1;
        }
    }
}

// One CTA streams four complete BF16 rows. Warp pairs at M>16 cover
// disjoint tokens, never split K. Through M=16 preserve all eight K640
// partials, including the order in which warp zero adds them.
template<bool Split>
__global__ __launch_bounds__(Split ? 128 : 64, 2) void router_mma_four(
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
        float* __restrict__ logits, int M) {
    constexpr int KS = HIDDEN_DIM / 2, NT = Split ? 128 : 64;
    constexpr int LEN = Split ? KS / 8 : KS;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3, e0 = blockIdx.x * 4;
    const int r = (Split ? 0 : warp * 16) + g;
    const auto* weights = reinterpret_cast<const uint4*>(w + e0 * HIDDEN_DIM);
    __shared__ __align__(16) unsigned sw[4 * KS];
    __shared__ float part[Split ? 8 : 1][16][4];
#pragma unroll 4
    for (int i = tid; i < KS / 2; i += NT) {
        uint4 a0, a1;
        asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(a0.x), "=r"(a0.y), "=r"(a0.z), "=r"(a0.w),
                       "=r"(a1.x), "=r"(a1.y), "=r"(a1.z), "=r"(a1.w) : "l"(weights + 2 * i));
        reinterpret_cast<uint4*>(sw)[2 * i] = a0;
        reinterpret_cast<uint4*>(sw)[2 * i + 1] = a1;
    }
    __syncthreads();
    const auto* a = reinterpret_cast<const unsigned*>(x);
    const auto* ar = a + min(r, M - 1) * KS;
    const auto* ah = a + min(r + 8, M - 1) * KS;
    const auto* wr = sw + (g & 3) * KS;
    float d[4];
#pragma unroll
    for (int pass = 0; pass < (Split ? 2 : 1); ++pass) {
        const int slice = Split ? warp + pass * 4 : 0;
        d[0] = d[1] = d[2] = d[3] = 0.f;
#pragma unroll 8
        for (int k = 0; k < LEN; k += 8) {
            const int h = slice * LEN + k + t;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(ar[h]), "r"(ah[h]), "r"(ar[h + 4]), "r"(ah[h + 4]),
                  "r"(wr[h]), "r"(wr[h + 4]));
        }
        if constexpr (Split) {
            if (t < 2) {
#pragma unroll
                for (int i = 0; i < 4; ++i) part[slice][g * 2 + t][i] = d[i];
            }
        }
    }
    if constexpr (Split) {
        __syncthreads();
        if (warp || t >= 2) return;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum = __fadd_rn(sum, part[j][g * 2 + t][i]);
            d[i] = sum;
        }
    }
    if (t < 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r + (i >> 1) * 8;
            if (row < M) logits[row * 384 + e0 + 2 * t + (i & 1)] = d[i];
        }
    }
}

static inline bool router_staged_ok(int E) {
    return E > 0 && E <= 384 && (E % 8) == 0;
}

inline void launch_router_gemm_small(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                     float* logits, int M, int E, cudaStream_t s,
                                     bool force_split = false) {
    const bool staged = router_staged_ok(E);
    if (!force_split && M <= 8 && E <= 384) {
        if (M <= 4)
            w22route::router_gemv_exact_staged_w22<4, 256><<<dim3(E), 256, 0, s>>>(x, w, logits, M, E);
        else
            router_mma_exact_epc_kernel<4, 8><<<dim3((E + 3) / 4, (M + 15) / 16), 256, 0, s>>>(
                x, w, logits, M, E);
        return;
    }
    if (force_split && M <= 16 && staged) {
        router_mma_staged_split8<<<dim3(E / 8, (M + 15) / 16), 256, 0, s>>>(x, w, logits, M, E);
        return;
    }
    if (M <= 4) {
        router_gemv_small<4><<<dim3((E + 7) / 8), 256, 0, s>>>(x, w, logits, M, E);
    } else if (M <= 16) {
        if (staged)
            router_mma_staged_split8<<<dim3(E / 8, (M + 15) / 16), 256, 0, s>>>(x, w, logits, M, E);
        else
            router_mma_split<8><<<dim3((E + 7) / 8, (M + 15) / 16), 256, 0, s>>>(x, w, logits, M, E);
    } else if (M <= 32 && staged) {
        router_mma_staged_multi<2, 3><<<dim3(E / 8, 1), 32, 0, s>>>(x, w, logits, M, E);
    } else if (M <= 48 && staged) {
        router_mma_staged_multi<3, 3><<<dim3(E / 8, 1), 32, 0, s>>>(x, w, logits, M, E);
    } else if (M <= MAX_VERIFY_ROWS) {
        router_mma<1><<<dim3((E + 7) / 8, (M + 15) / 16), 32, 0, s>>>(x,w,logits,M,E);
    } else {
        router_mma<4><<<dim3((E + 127) / 128, (M + 15) / 16), 128, 0, s>>>(x,w,logits,M,E);
    }
}

// Eagerly-warmable cuBLAS handle for router GEMMs (M >= 24 with
// DSV41_W52_ROUTER_CUBLAS=1 or prefill M > 64). Must be created and warmed
// outside CUDA stream capture so a freshly booted server receiving a B>=6
// short-prompt burst never invokes cublasCreate() inside cudaStreamBeginCapture.
static cublasHandle_t router_cublas_handle() {
    static cublasHandle_t h = nullptr;
    static std::once_flag once;
    std::call_once(once, []() {
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
    });
    return h;
}

static void warmup_router_cublas(void* scratch_bf16, size_t scratch_bytes,
                                 float* logits_f32, int work_rows) {
    cublasHandle_t h = router_cublas_handle();
    if (!h || !scratch_bf16 || !logits_f32) return;
    static std::once_flag warmed;
    std::call_once(warmed, [&]() {
        const float alpha = 1.f, beta = 0.f;
        cublasSetStream(h, nullptr);
        const size_t full_w_bytes = size_t(384) * HIDDEN_DIM * sizeof(__nv_bfloat16);
        if (work_rows >= 24 && scratch_bytes >= full_w_bytes) {
            cudaMemset(scratch_bf16, 0, full_w_bytes);
            (void)cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 384, 24, HIDDEN_DIM, &alpha,
                               scratch_bf16, CUDA_R_16BF, HIDDEN_DIM,
                               scratch_bf16, CUDA_R_16BF, HIDDEN_DIM,
                               &beta, logits_f32, CUDA_R_32F, 384,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        } else if (work_rows >= 16 && scratch_bytes >= size_t(16) * 32 * sizeof(__nv_bfloat16)) {
            cudaMemset(scratch_bf16, 0, size_t(16) * 32 * sizeof(__nv_bfloat16));
            (void)cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 32, &alpha,
                               scratch_bf16, CUDA_R_16BF, 32,
                               scratch_bf16, CUDA_R_16BF, 32,
                               &beta, logits_f32, CUDA_R_32F, 16,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        cudaDeviceSynchronize();
    });
}

// Prefill-width router GEMM (M > 64) and wide batch decode (M >= 24):
// BF16 x BF16 -> FP32 via cuBLAS.
// The router_mma<4> path reaches only ~13 TF/s on 4096 rows; cuBLAS tensor
// cores bring route_sp to ~0.1 ms/layer. Decode widths keep the D1 kernels.
inline cudaError_t launch_router_gemm_large(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                            float* logits, int M, int E, cudaStream_t s) {
    cublasHandle_t h = router_cublas_handle();
    static std::mutex lock;
    if (!h) return cudaErrorUnknown;
    const float alpha = 1.f, beta = 0.f;
    cublasStatus_t st;
    {
        std::lock_guard<std::mutex> guard(lock);
        if (cublasSetStream(h, s) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, E, M, HIDDEN_DIM, &alpha,
                          w, CUDA_R_16BF, HIDDEN_DIM, x, CUDA_R_16BF, HIDDEN_DIM,
                          &beta, logits, CUDA_R_32F, E,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    return st == CUBLAS_STATUS_SUCCESS ? cudaGetLastError() : cudaErrorUnknown;
}

struct RouteRow {
    int32_t ids[MAX_TOPK_CAP];
    float weights[MAX_TOPK_CAP];
};
static_assert(sizeof(RouteRow) == 48);

template<int Rows = 4>
__global__ void router_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    int32_t* __restrict__ counts,
    int M, int E, int K, RouteRow* routes = nullptr, bool precise = false
) {
    __shared__ float s_score[Rows][MAX_EXPERTS_CAP];
    __shared__ float s_key[Rows][MAX_EXPERTS_CAP];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * Rows + wid;
    if (row >= M) return;
    float* score = s_score[wid];
    float* key = s_key[wid];
    for (int e = lane; e < E; e += 32) {
        float z = logits[(int64_t)row * E + e];
        float sp = (z > 20.0f) ? z : (precise ? __nv_log1pf(__nv_expf(z)) : log1pf(expf(z)));
        float sc = precise ? __fsqrt_rn(sp) : sqrtf(sp);
        score[e] = sc;
        key[e] = sc + bias[e];
    }
    __syncwarp();
    float chosen_score[MAX_TOPK_CAP];
    int chosen_idx[MAX_TOPK_CAP];
    #pragma unroll
    for (int k = 0; k < MAX_TOPK_CAP; ++k) {
        chosen_score[k] = 0.0f;
        chosen_idx[k] = 0;
    }
    #pragma unroll
    for (int k = 0; k < MAX_TOPK_CAP; ++k) {
        if (k >= K) break;
        float best = -INFINITY;
        int best_e = 0;
        for (int e = lane; e < E; e += 32) {
            float kv = key[e];
            bool better = (kv > best) || (kv == best && e < best_e);
            if (kv > -INFINITY && better) {
                best = kv;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, off);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if ((ov > best) || (ov == best && oe < best_e)) {
                best = ov;
                best_e = oe;
            }
        }
        chosen_idx[k] = best_e;
        chosen_score[k] = score[best_e];
        if (lane == 0) key[best_e] = -INFINITY;
        __syncwarp();
    }
    if (lane == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < MAX_TOPK_CAP; ++k) {
            if (k < K) sum += chosen_score[k];
        }
        if (precise && K==6)
            sum = ((chosen_score[0]+chosen_score[4])+chosen_score[2])
                + ((chosen_score[1]+chosen_score[5])+chosen_score[3]);
        float inv = ROUTED_SCALE_FACTOR / (sum + 1e-20f);
        #pragma unroll
        for (int k = 0; k < MAX_TOPK_CAP; ++k) {
            if (k < K) {
                int e = chosen_idx[k];
                // Keep the score normalizer in selection order. Only change
                // where each normalized (expert, weight) pair is stored.
                int q = 0;
                #pragma unroll
                for (int j = 0; j < MAX_TOPK_CAP; ++j)
                    q += j < K && chosen_idx[j] < e;
                const float w = precise ? __fmul_rn(__fdiv_rn(chosen_score[k],sum+1e-20f),ROUTED_SCALE_FACTOR)
                                        : chosen_score[k] * inv;
                if (routes) {
                    routes[row].ids[q] = e;
                    routes[row].weights[q] = w;
                } else {
                    topk_idx[row * K + q] = e;
                    topk_w[row * K + q] = w;
                }
                if (counts) atomicAdd(&counts[e], 1);
            }
        }
    }
}

// TP4 builds both device lists with one packed scan. The largest
// possible counts (1920, 1152) fit in disjoint halves of an int.
constexpr int W2_TILE_BASE = MAX_CHUNKS_CAP / 2;
static_assert(W2_TILE_BASE >= MAX_EXPERTS_CAP + 32768 * MAX_TOPK_CAP / 64);
template<bool Dual = false>
__global__ void bucket_prefix_kernel(
    int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursor,
    TileDesc* __restrict__ tile_list,
    int32_t* __restrict__ total_chunks,
    int32_t* __restrict__ task_counters,
    int E, int tile_m
) {
    __shared__ int32_t s_wcnt[16];
    __shared__ int32_t s_wchk[16];
    __shared__ int32_t s_base_c[16];
    __shared__ int32_t s_base_k[16];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int c = (tid < E) ? counts[tid] : 0;
    if (tid < MAX_EXPERTS_CAP) counts[tid] = 0;
    if (tid < 1 + W2_MAX_SLICES) task_counters[tid] = 0;
    int nch = (c > 0) ? (c + tile_m - 1) / tile_m : 0;
    if constexpr (Dual) nch += ((c + 127) / 128) << 16;
    int vc = c;
    int vk = nch;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int uc = __shfl_up_sync(0xffffffffu, vc, off);
        int uk = __shfl_up_sync(0xffffffffu, vk, off);
        if (lane >= off) { vc += uc; vk += uk; }
    }
    if (lane == 31) {
        s_wcnt[wid] = vc;
        s_wchk[wid] = vk;
    }
    __syncthreads();
    if (wid == 0) {
        int oc = (lane < 16) ? s_wcnt[lane] : 0;
        int ok = (lane < 16) ? s_wchk[lane] : 0;
        int pc = oc;
        int pk = ok;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int uc = __shfl_up_sync(0xffffffffu, pc, off);
            int uk = __shfl_up_sync(0xffffffffu, pk, off);
            if (lane >= off) { pc += uc; pk += uk; }
        }
        if (lane < 16) {
            s_base_c[lane] = pc - oc;
            s_base_k[lane] = pk - ok;
        }
        if (lane == 15) {
            offsets[E] = pc;
            total_chunks[0] = pk & 65535;
            if constexpr (Dual) total_chunks[1] = pk >> 16;
        }
    }
    __syncthreads();
    if (tid < E) {
        int exc = s_base_c[wid] + (vc - c);
        int exk = s_base_k[wid] + (vk - nch);
        offsets[tid] = exc;
        cursor[tid] = exc;
        int p = exc;
        int rem = c;
        if constexpr (Dual) {
            int b = W2_TILE_BASE + (exk >> 16);
            for (int a = 0; a < c; a += 128)
                tile_list[b++] = {tid, exc + a, min(128,c-a)};
        }
        int tc = exk & 65535;
        while (rem > 0) {
            int take = rem < tile_m ? rem : tile_m;
            tile_list[tc].e = tid;
            tile_list[tc].pair_start = p;
            tile_list[tc].count = take;
            ++tc;
            p += take;
            rem -= take;
        }
    }
}

// The q-th smallest expert in each row belongs to wave q. Every wave
// covers every row exactly once, so the stream, rather than races between
// CTAs, sequences the FP32 additions. Store each expert's input sorted by
// wave within the ordinary W13 bucket. W13 can still use the full 64 rows.
constexpr int WAVE_STRIDE = MAX_EXPERTS_CAP + 32768 / 64;
static_assert(WAVE_STRIDE * MAX_TOPK_CAP <= MAX_CHUNKS_CAP);
struct W2Waves {
    int count[MAX_TOPK_CAP][MAX_EXPERTS_CAP];
    int cursor[MAX_TOPK_CAP][MAX_EXPERTS_CAP];
    int size[MAX_TOPK_CAP];
    int next[MAX_TOPK_CAP][W2_MAX_SLICES];
};

__global__ void count_waves(int32_t* ids, float* weights, const RouteRow* routes,
                            W2Waves* waves, int32_t* counts, int n, int K) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const int q = p % K;
    const int e = routes ? routes[p / K].ids[q] : ids[p];
    if (routes) {
        ids[p] = e;
        weights[p] = routes[p / K].weights[q];
        atomicAdd(counts + e, 1);
    }
    atomicAdd(&waves->count[q][e], 1);
}

// EP keeps complete local experts. Partition within each expert by
// contiguous token stripes for W2. Every stripe/column pair is owned by
// a single CTA visiting the locally owned experts in ascending ID order.
__global__ void count_ep_stripes(int32_t* ids, float* weights, const RouteRow* routes,
                                 W2Waves* stripes, int32_t* counts, int M, int K,
                                 int first, int local, int bands, bool by_order) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * K) return;
    const int row = p / K, q = p % K;
    const int e = (routes ? routes[row].ids[q] : ids[p]) - first;
    if (e < 0 || e >= local) {
        ids[p] = -1;
        return;
    }
    if (routes) weights[p] = routes[row].weights[q];
    const int band = by_order ? q : row * bands / M;
    ids[p] = (band << 16) | e;
    atomicAdd(&counts[e], 1);
    atomicAdd(&stripes->count[band][e], 1);
}

template<bool EP = false>
__global__ void bucket_scatter_kernel(
    const int32_t* __restrict__ topk_idx, const float* __restrict__ topk_w,
    const int32_t* __restrict__ offsets, int32_t* __restrict__ sorted_pair,
    int32_t* __restrict__ sorted_row, float* __restrict__ sorted_w,
    int num_pairs, int K, W2Waves* waves
) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_pairs) return;
    const int id = topk_idx[p];
    if constexpr (EP) if (id < 0) return;
    const int q = EP ? id >> 16 : p % K;
    const int e = EP ? id & 65535 : id;
    int pos = offsets[e] + atomicAdd(&waves->cursor[q][e], 1);
    for (int i = 0; i < q; ++i) pos += waves->count[i][e];
    sorted_pair[pos] = p;
    sorted_row[pos] = p / K;
    sorted_w[pos] = topk_w[p];
}

// Replace the W13 descriptors only after W13 has consumed them. One CTA
// per wave. Number of tiles <= E + floor(M/64), including all short tails.
__global__ void w2_wave_tiles(W2Waves* waves, const int32_t* offsets, TileDesc* tiles, int E) {
    __shared__ int start[MAX_EXPERTS_CAP];
    const int e = threadIdx.x, q = blockIdx.x;
    const int n = waves->count[q][e];
    start[e] = (n + 63) / 64;
    __syncthreads();
    if (e == 0) {
        int total = 0;
        for (int i = 0; i < E; ++i) {
            int c = start[i];
            start[i] = total;
            total += c;
        }
        waves->size[q] = total;
    }
    __syncthreads();
    if (!n) return;
    int p = offsets[e];
    for (int i = 0; i < q; ++i) p += waves->count[i][e];
    int t = q * WAVE_STRIDE + start[e];
    for (int j = 0; j < n; j += 64)
        tiles[t++] = {e, p + j, min(64, n - j)};
}

// Fused top-k, prefix scan and bucket scatter. Each warp handles at most four rows.
template <int ROW_CAP = 16, bool PoolMtp = false, bool SlotPool = false>
__global__ __launch_bounds__(512)
void router_topk_bucket_small_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    TileDesc* __restrict__ tile_list,
    int32_t* __restrict__ total_chunks,
    int32_t* __restrict__ task_counters,
    int32_t* __restrict__ sorted_pair,
    int32_t* __restrict__ sorted_row,
    float* __restrict__ sorted_w,
    int M, int E, int K, int tile_m,
    int slot_pool_rows = 0
) {
    constexpr int E_CAP = SlotPool ? DSPARK_ROUTED_EXPERTS : MAX_EXPERTS_CAP;
    constexpr int E_Q   = SlotPool ? (DSPARK_ROUTED_EXPERTS / 32) : 12;
    __shared__ int32_t s_counts[MAX_EXPERTS_CAP];
    __shared__ int32_t s_cursor[MAX_EXPERTS_CAP];
    __shared__ int32_t s_pair_e[ROW_CAP * MAX_TOPK_CAP];
    __shared__ float   s_pair_w[ROW_CAP * MAX_TOPK_CAP];
    __shared__ int32_t s_wcnt[16];
    __shared__ int32_t s_wchk[16];
    __shared__ int32_t s_base_c[16];
    __shared__ int32_t s_base_k[16];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..15
    const int lane = tid & 31;

    // Pool selection logits in a fixed order. Keep each row's own
    // unpooled scores for the normalized weights on the selected experts.
    __shared__ float pooled[PoolMtp ? MAX_EXPERTS_CAP : 1];
    __shared__ float slot_pooled[SlotPool ? (16 * DSPARK_ROUTED_EXPERTS) : 1];
    if constexpr (PoolMtp) {
        if (tid < E) {
            float sum = 0.f;
            for (int i=0; i<M; ++i) sum = __fadd_rn(sum, logits[i*E+tid]);
            const float z = sum / M;
            pooled[tid] = sqrtf(z > 20.f ? z : log1pf(expf(z)));
        }
    }
    if constexpr (SlotPool) {
        // Wave 73-r43: per-slot pooled MTP routing across slot_pool_rows consecutive
        // draft rows per slot (M = n_slots * slot_pool_rows, E = 128, n_slots <= 16).
        const int n_slots = M / slot_pool_rows;
        const int total_se = n_slots * DSPARK_ROUTED_EXPERTS;
        for (int idx = tid; idx < total_se; idx += 512) {
            const int sl = idx >> 7;
            const int e  = idx & 127;
            const int r0 = sl * slot_pool_rows;
            float sum = 0.f;
            for (int k = 0; k < slot_pool_rows; ++k) {
                sum = __fadd_rn(sum, logits[(int64_t)(r0 + k) * DSPARK_ROUTED_EXPERTS + e]);
            }
            const float z = sum / float(slot_pool_rows);
            slot_pooled[idx] = sqrtf(z > 20.f ? z : log1pf(expf(z)));
        }
    }
    if (tid < MAX_EXPERTS_CAP) s_counts[tid] = 0;
    if (tid < 2) task_counters[tid] = 0;
    __syncthreads();

    // Process consecutive groups of 16 rows with one expert union.
    #pragma unroll 1
    for (int row = wid; row < M && row < ROW_CAP; row += 16) {
        // The previous iteration may still be reading the shared scores.
        if constexpr (ROW_CAP > 16) __syncwarp();
        unsigned keys[E_Q];
        __shared__ float scores[16][E_CAP];
        const int sl_base = SlotPool ? ((row / slot_pool_rows) * DSPARK_ROUTED_EXPERTS) : 0;
        #pragma unroll
        for (int q = 0; q < E_Q; ++q) {
            const int e = q * 32 + lane;
            float sc = 0.f;
            unsigned key = 0;
            if (e < E) {
                const float z = logits[(int64_t)row * E + e];
                const float sp = (z > 20.0f) ? z : log1pf(expf(z));
                sc = sqrtf(sp);
                const float sel = SlotPool ? slot_pooled[sl_base + e]
                                           : (PoolMtp ? pooled[e] : sc);
                const float v = sel + bias[e];
                // Ordered bits let REDUX select a score in one warp operation.
                // Collapse signed zeros and exclude NaN / -infinity like v > -INF.
                const unsigned u = v == 0.f ? 0u : __float_as_uint(v);
                const unsigned ordered = (u & 0x80000000u) ? ~u : u ^ 0x80000000u;
                key = v > -INFINITY ? ordered : 0u;
            }
            keys[q] = key;
            scores[wid][e] = sc;
        }

        __syncwarp();
        int my_idx = 0;
        float my_sc = 0.f;
        #pragma unroll
        for (int k = 0; k < MAX_TOPK_CAP; ++k) {
            if (k < K) {
                unsigned best = 0u;
                #pragma unroll
                for (int q = 0; q < E_Q; ++q) best = max(best, keys[q]);
                best = __reduce_max_sync(0xffffffffu, best);
                // Resolve every tie by the lowest expert ID, across all lanes.
                int idx = E_CAP;
                #pragma unroll
                for (int q = E_Q - 1; q >= 0; --q) {
                    if (keys[q] == best) idx = q * 32 + lane;
                }
                const int best_e = __reduce_min_sync(0xffffffffu, idx);
                #pragma unroll
                for (int q = 0; q < E_Q; ++q) {
                    if (q * 32 + lane == best_e) {
                        keys[q] = 0u;
                    }
                }
                if (lane == k) {
                    my_idx = best_e;
                    my_sc = best ? scores[wid][best_e] : 0.f;
                }
            }
        }

        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < MAX_TOPK_CAP; ++k) {
            if (k < K) sum += __shfl_sync(0xffffffffu, my_sc, k);
        }
        int ordinal = 0;
        #pragma unroll
        for (int j = 0; j < MAX_TOPK_CAP; ++j) {
            int e = __shfl_sync(0xffffffffu, my_idx, j);
            ordinal += j < K && e < my_idx;
        }
        if (lane < K) {
            const int pid = row * K + ordinal;
            s_pair_e[pid] = my_idx;
            s_pair_w[pid] = my_sc * (ROUTED_SCALE_FACTOR / (sum + 1e-20f));
            atomicAdd(&s_counts[my_idx], 1);
        }
    }
    __syncthreads();

    const int c = (tid < E) ? s_counts[tid] : 0;
    const int nch = (c > 0) ? (c + tile_m - 1) / tile_m : 0;
    int vc = c;
    int vk = nch;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int uc = __shfl_up_sync(0xffffffffu, vc, off);
        const int uk = __shfl_up_sync(0xffffffffu, vk, off);
        if (lane >= off) { vc += uc; vk += uk; }
    }
    if (lane == 31) {
        s_wcnt[wid] = vc;
        s_wchk[wid] = vk;
    }
    __syncthreads();

    if (wid == 0) {
        const int oc = (lane < 16) ? s_wcnt[lane] : 0;
        const int ok = (lane < 16) ? s_wchk[lane] : 0;
        int pc = oc;
        int pk = ok;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int uc = __shfl_up_sync(0xffffffffu, pc, off);
            const int uk = __shfl_up_sync(0xffffffffu, pk, off);
            if (lane >= off) { pc += uc; pk += uk; }
        }
        if (lane < 16) {
            s_base_c[lane] = pc - oc;
            s_base_k[lane] = pk - ok;
        }
        if (lane == 15) {
            total_chunks[0] = pk;
        }
    }
    __syncthreads();

    if (tid < E) {
        const int exc = s_base_c[wid] + (vc - c);
        const int exk = s_base_k[wid] + (vk - nch);
        s_cursor[tid] = exc;
        int p = exc;
        int rem = c;
        int tc = exk;
        while (rem > 0) {
            const int take = rem < tile_m ? rem : tile_m;
            tile_list[tc].e = tid;
            tile_list[tc].pair_start = p;
            tile_list[tc].count = take;
            ++tc;
            p += take;
            rem -= take;
        }
    }
    __syncthreads();

    const int num_pairs = M * K;
    if (tid < num_pairs) {
        const int e = s_pair_e[tid];
        const int pos = atomicAdd(&s_cursor[e], 1);
        sorted_pair[pos] = tid;
        sorted_row[pos] = tid / K;
        sorted_w[pos] = s_pair_w[tid];
    }
}

// The official FP4 and FP8 Linear outputs are BF16. Cast to FP32
// again *before* clipping and SiLU, as in Expert.forward. The W2
// projection stays FP32 here because this rank owns only I / TP.
__device__ __forceinline__ float gate_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// An SP rank consumes row 4*j+rank of the shared expert. Read from
// the completed allgather buffer, never the reusable communication
// staging area. The private quantization buffers are idle on this path.
__global__ void ep_shared_input(const uint4* q, const uint4* scale,
                                uint4* local_q, uint4* local_scale, int n, int rank) {
    constexpr int H = HIDDEN_DIM / 16, S = H / 32;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * H) local_q[i] = q[i + (3 * (i / H) + rank) * H];
    if (i < n * S) local_scale[i] = scale[i + (3 * (i / S) + rank) * S];
}

// Preserve the existing ReduceScatter addressing. Only owned rows of
// the optional BF16 side output are valid when shared_sp is requested.
__global__ void ep_shared_result(const uint4* local, uint4* shared, int n, int rank) {
    constexpr int H = HIDDEN_DIM / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * H) shared[i + (3 * (i / H) + rank) * H] = local[i];
}

// Fused shared-expert SwiGLU + BF16 grid round + block-32 E4M3(UE8M0) activation quantization.
__global__ void shared_swiglu_quant_fp8_kernel(
    const float* __restrict__ gate_up,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int M, int inter_tp, bool precise=false
) {
    const int nb = inter_tp >> 5;
    const int total_groups = M * nb;
    const int wg = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const int row = wg / nb;
    const int blk = wg - row * nb;
    const int col = blk * 32 + lane;
    const float* rptr = gate_up + (size_t)row * (2 * inter_tp);
    const float g = fminf(gate_bf16(rptr[col]), SWIGLU_LIMIT);
    const float u = fminf(fmaxf(gate_bf16(rptr[inter_tp + col]), -SWIGLU_LIMIT), SWIGLU_LIMIT);
    const float y = (precise ? __fdiv_rn(g,1.0f+__nv_expf(-g)) : (g / (1.0f + expf(-g)))) * u;
    const float val = __bfloat162float(__float2bfloat16_rn(y));
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const uint8_t sc = quant_scale_u8(amax);
    const float inv_s = 1.0f / ue8m0_to_float(sc);
    const float qv = fminf(fmaxf(val * inv_s, -448.0f), 448.0f);
    out_fp8[(size_t)row * inter_tp + col] = f32_to_e4m3(qv);
    if (lane == 0) out_scale[(size_t)row * nb + blk] = sc;
}

// Wave 73 (r23): Strict 0-BIT BF16-in SwiGLU + direct cuBLASLt 128x4 (512B) scale layout.
// Since shared_swiglu_quant_fp8_kernel already rounds FP32 gate_up via gate_bf16(),
// emitting BF16 directly from shared_w13_full halves gate_up DRAM traffic (-1.59 GB/21L)
// and writing native LT scales directly eliminates launch_pack before shared_w2_full.
__global__ void shared_swiglu_quant_fp8_bf16_lt_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_lt_scale,
    int M, int inter_tp, bool precise=false
) {
    const int nb = inter_tp >> 5;
    const int nk4 = nb >> 2;
    const int total_groups = M * nb;
    const int wg = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const int row = wg / nb;
    const int blk = wg - row * nb;
    const int col = blk * 32 + lane;
    const __nv_bfloat16* rptr = gate_up + (size_t)row * (2 * inter_tp);
    const float g = fminf(__bfloat162float(rptr[col]), SWIGLU_LIMIT);
    const float u = fminf(fmaxf(__bfloat162float(rptr[inter_tp + col]), -SWIGLU_LIMIT), SWIGLU_LIMIT);
    const float y = (precise ? __fdiv_rn(g, 1.0f + __nv_expf(-g)) : (g / (1.0f + expf(-g)))) * u;
    const float val = __bfloat162float(__float2bfloat16_rn(y));
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const uint8_t sc = quant_scale_u8(amax);
    const float inv_s = 1.0f / ue8m0_to_float(sc);
    const float qv = fminf(fmaxf(val * inv_s, -448.0f), 448.0f);
    out_fp8[(size_t)row * inter_tp + col] = f32_to_e4m3(qv);
    if (lane == 0) {
        const size_t lt_off = ((size_t)(row >> 7) * (size_t)nk4 + (size_t)(blk >> 2)) * 512u
                            + (size_t)(row & 31) * 16u
                            + (size_t)((row >> 5) & 3) * 4u
                            + (size_t)(blk & 3);
        out_lt_scale[lt_off] = sc;
    }
}

// Nearby prefill tiles can reuse W1/W3 when an expert has more than 64 rows.
// Streaming loads retain the original policy for the split-K decode path.
template <bool PREFETCH>
__device__ __forceinline__ uint4 load_w13(const uint4* p) {
    if constexpr (!PREFETCH) return __ldcs(p);
    return __ldg(p);
}

// K-major routed layout. W1/W3 and TP3 W2 have 256 inputs per block.
// TP4 W2 has 192 inputs. Keep one aligned scale word in either case.
// Check the common high nibble on all three matrices before any rewrite.
constexpr unsigned SCALE_BASE = 0x70707070u;
__global__ void check_scale_bytes(const unsigned* p, int n, int* unsupported) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (p[i] & 0xf0f0f0f0u) != SCALE_BASE) atomicExch(unsupported, 1);
}

template <int Rows, int Chunks, int Vectors>
__global__ void reorder_routed(const uint4* weights, const uint8_t* scales,
                               uint4* packed_weights, unsigned* packed_scales) {
    static_assert(Vectors == 8 || Vectors == 6);
    const int src = blockIdx.x * blockDim.x + threadIdx.x;
    const int input = src / Vectors;
    const int k = input % Chunks;
    const int row = (input / Chunks) % Rows;
    const int e = input / (Rows * Chunks);
    const int block = (e * Chunks + k) * Rows + row;
    if constexpr(Rows==MOE_INTER_DIM || (Rows==HIDDEN_DIM && Chunks==9)) {
        static_assert(Vectors==8);
        // Each input vector holds eight 16-bit halves for a K32 block.
        auto data=weights[src];
        int base=(block&~7)*8+32*((src&7)>>2)+4*(row&7);
        #pragma unroll
        for(int i=0;i<4;++i) {
            unsigned a=i<2?data.x:data.y,b=i<2?data.z:data.w;
            unsigned v=__byte_perm(a,b,(i&1)?0x7632:0x5410);
            reinterpret_cast<unsigned*>(packed_weights)[4*(base+i)+(src&3)]=v;
        }
    } else packed_weights[block * Vectors + src % Vectors] = weights[src];
    if (src % Vectors == 0) {
        uint2 s;
        if constexpr (Vectors == 8) {
            s = reinterpret_cast<const uint2*>(scales)[input];
        } else {
            // Row stride is 18 bytes. Never read across a six-byte block.
            const uint16_t* p = reinterpret_cast<const uint16_t*>(scales) + input * 3;
            s = make_uint2(unsigned(p[0]) | (unsigned(p[1]) << 16), p[2]);
        }
        packed_scales[block] = (s.x & 0x0f0f0f0fu) | ((s.y & 0x0f0f0f0fu) << 4);
    }
}

__device__ __forceinline__ uint2 unpack_scales(const uint8_t* src) {
    const unsigned x = *reinterpret_cast<const unsigned*>(src);
    return make_uint2((x & 0x0f0f0f0fu) | SCALE_BASE, ((x >> 4) & 0x0f0f0f0fu) | SCALE_BASE);
}

// Optional three-mode UE8M0 encoding, one native-size arena per expert.
// Bits 31:30 select inline one-bit deltas, two-bit deltas, or full bytes.
// Most W2 rows fit in one word, including base and 18 or 24 deltas.
// W13 uses K-major low bit planes. Only exceptional rows load a tail.
// The loader verifies every active byte before mutating any matrix.
constexpr unsigned MODE_SHIFT = 30;
constexpr unsigned BASE_SHIFT = 22;
constexpr unsigned OFFSET_MASK = (1u << BASE_SHIFT) - 1;

__host__ __device__ inline unsigned spread_scale_bits(unsigned bits) {
    return ((bits & 15u) * 0x00204081u) & 0x01010101u;
}

template<int ROWS, int N>
__host__ __device__ inline uint2 read_scale3(const uint8_t* z, int row, int chunk) {
    static_assert(N == 160 || N == 72 || N == 24 || N == 18);
    constexpr int K = N == 18 ? 6 : 8;
    const unsigned head = reinterpret_cast<const unsigned*>(z)[row];
    const unsigned mode = head >> MODE_SHIFT;
    const uint8_t* tail = z + (mode ? head & OFFSET_MASK : 0u);
    unsigned base = (head >> BASE_SHIFT) & 255;
    unsigned low, high = 0;
    if (mode == 2) {
        // Escapes use eight bytes per chunk even for K=6.
        return reinterpret_cast<const uint2*>(tail)[chunk];
    }
    if constexpr (N >= 72) {
        low = z[ROWS * 4 + chunk * ROWS + row];
        if (mode) high = tail[chunk];
    } else {
        unsigned bits = head;
        if (mode) {
            const uint2 data = *reinterpret_cast<const uint2*>(tail);
            bits = data.x;
            high = data.y >> (chunk * K);
        } else base = 96 + ((head >> 24) & 63);
        low = bits >> (chunk * K);
    }
    const unsigned b = base * 0x01010101u;
    return make_uint2(b + spread_scale_bits(low) + 2 * spread_scale_bits(high),
                      b + spread_scale_bits(low >> 4) + 2 * spread_scale_bits(high >> 4));
}

template<bool Packed, int Rows, int Width, int Stride>
__device__ __forceinline__ int routed_offset(int row, int chunk) {
    return Packed ? (row + chunk * Rows) * Width : row * Stride + chunk * Width;
}

template<int Rows, bool Packed, bool Scale3>
__device__ __forceinline__ uint2 routed_w13_scales(const uint8_t* base, int row, int chunk) {
    if constexpr (Scale3) return read_scale3<Rows,160>(base,row,chunk);
    if constexpr (Packed) return unpack_scales(base + (row + chunk * Rows) * 4);
    return *reinterpret_cast<const uint2*>(base + row * 160 + chunk * 8);
}

// Encode into scratch first. All tail allocations are relative to this
// expert, 8-byte aligned, and checked against the original scale arena.
template<int ROWS, int N>
__global__ void encode_scale3(const uint8_t* src, uint8_t* dst, unsigned* next, int* invalid) {
    constexpr int cap = ROWS * N;
    constexpr int fixed = ROWS * (4 + (N >= 72 ? N/8 : 0));
    static_assert(cap <= OFFSET_MASK && fixed % 8 == 0);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int e = i / ROWS, r = i - e * ROWS;
    const uint8_t* row = src + i * N;
    uint8_t* z = dst + e * cap;
    unsigned lo = 255, hi = 0;
    #pragma unroll 4
    for (int j = 0; j < N; ++j) {
        lo = min(lo, unsigned(row[j]));
        hi = max(hi, unsigned(row[j]));
    }
    const bool inline_base = N >= 72 || (lo >= 96 && lo < 160);
    const int mode = hi - lo <= 1 && inline_base ? 0 : hi - lo <= 3 ? 1 : 2;
    unsigned off = 0;
    if (mode) {
        const unsigned bytes = mode == 2 ? (N >= 72 ? N : 24)
                                         : (N >= 72 ? (N/8 + 7) & ~7 : 8);
        off = fixed + atomicAdd(next + e, bytes);
        if (off + bytes > cap) {
            atomicExch(invalid, 1);
            return;
        }
    }
    unsigned head = (unsigned(mode) << MODE_SHIFT) | (lo << BASE_SHIFT) | off;
    if (mode == 2) {
        constexpr int K = N == 18 ? 6 : 8;
        for (int k = 0; k < N / K; ++k) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) z[off + 8*k + j] = j < K ? row[k*K + j] : lo;
        }
    } else if constexpr (N >= 72) {
        #pragma unroll 1
        for (int k = 0; k < N/8; ++k) {
            unsigned a = 0, b = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned v = row[8*k + j] - lo;
                a |= (v & 1u) << j;
                b |= (v >> 1) << j;
            }
            z[(k+4)*ROWS + r] = a;
            if (mode) z[off + k] = b;
        }
    } else {
        unsigned a = 0, b = 0;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const unsigned v = row[j] - lo;
            a |= (v & 1u) << j;
            b |= (v >> 1) << j;
        }
        if (mode) *reinterpret_cast<uint2*>(z + off) = make_uint2(a,b);
        else head = ((lo - 96) << 24) | a;
    }
    reinterpret_cast<unsigned*>(z)[r] = head;
}

template<int ROWS, int N>
__global__ void verify_scale3(const uint8_t* src, const uint8_t* dst, int* invalid) {
    constexpr int K = N == 18 ? 6 : 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int e = i / ROWS, row = i - e * ROWS;
    for (int j = 0; j < N / K; ++j) {
        const uint2 scale = read_scale3<ROWS,N>(dst + e*ROWS*N, row, j);
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const unsigned word = k >= 4 ? scale.y : scale.x;
            if (uint8_t(word >> (8*(k&3))) != src[i*N + j*K + k]) atomicExch(invalid, 1);
        }
    }
}

// Prefill reuses each quantized activation row across W13 output columns
// and routed experts. Prefer retaining those reads as the weights stream by.
template <bool RETAIN>
__device__ __forceinline__ uint4 load_w13_activation(const uint4* ptr) {
    if constexpr (!RETAIN) return __ldg(ptr);
    uint4 x;
    asm volatile("{ .reg .b64 p; createpolicy.fractional.L2::evict_last.b64 p, 1.0; "
                 "ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], p; }"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(ptr));
    return x;
}

template <bool FAST>
__device__ __forceinline__ uint32_t expand_w13(uint32_t x) {
    if constexpr (!FAST) return cvt_e2m1x4_to_e4m3x4(x);
    const uint32_t mag = __byte_perm(0x3c383000u, 0x4c484440u, x & 0x7777u);
    const uint32_t signs = __byte_perm(0x80008000u, 0x80008000u, x >> 3);
    return mag | signs;
}

// Match the official FP4 GEMM's independent K32 dot products and
// explicit FP32 accumulator. Scaling by UE8M0 is a power-of-two shift.
template<bool FULL>
__device__ __forceinline__ void moe_mma_block(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint8_t s0, uint8_t s1, uint8_t sb
) {
    if constexpr (FULL) {
        float x0=0, x1=0, x2=0, x3=0;
        sm12x_mma_m16n8k32_fp8_ue8m0(x0,x1,x2,x3,a0,a1,a2,a3,b0,b1,s0,s1,sb);
        d0 = __fadd_rn(d0,x0);
        d1 = __fadd_rn(d1,x1);
        d2 = __fadd_rn(d2,x2);
        d3 = __fadd_rn(d3,x3);
    } else sm12x_mma_m16n8k32_fp8_ue8m0(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1,s0,s1,sb);
}

// A packed gate/up 256-column chunk contains eight K32 blocks. Distribute
// each group of eight output rows as two contiguous strips of 32 uint4s.
// A warp can now read its MMA fragments directly into registers. Activations
// still use shared memory since every warp in a block reuses them.
template<int Rows, bool Codec, bool Down=false>
__global__ __launch_bounds__(256,2)
void ep_warp(const uint8_t* __restrict__ x,const uint8_t* __restrict__ xs,
                 const TileDesc* tiles,const int32_t* total,
                 const int32_t* sorted,const float* route,
                 const uint8_t* w1,const uint8_t* s1,const uint8_t* w3,const uint8_t* s3,
                 uint8_t* mid,uint8_t* ms,bool precise,
                 float* partial=nullptr,bool ordinal=false) {
    constexpr int I=Down?HIDDEN_DIM:MOE_INTER_DIM,K=Down?MOE_INTER_DIM:HIDDEN_DIM,G=Rows/16;
    constexpr int chunks=K/256;
    if constexpr(Down && Rows==64) {
        tiles+=blockIdx.y*WAVE_STRIDE;
        total+=blockIdx.y;
    }
    constexpr int Size=Rows*272;
    extern __shared__ uint8_t mem[];
    auto* acts=mem;
    auto* scales=mem+Size;
    const int t=threadIdx.x,lane=t&31,warp=t>>5,quad=lane>>2,j=lane&3;
    for(int task=blockIdx.x;task<(*total)*(I/64);task+=Down && Rows==64 && !ordinal?I/64:gridDim.x) {
        int tile=task/(I/64),n=(task%(I/64))*64;
        auto td=tiles[tile];
        const int e=td.e,begin=td.pair_start,num=td.count;
        const int col=n+8*warp+quad;
        const size_t off=size_t(e)*I*(Codec?K/32:K/64);
        const auto *a1=s1+off,*a3=s3+off;
        float gate[G][4]={},up[G][4]={};
        int source[G];
        #pragma unroll
        for(int r=0;r<G;++r) {
            int i=r*16+(t>>4);
            source[r]=i<num ? (Down?begin+i:sorted[begin+i]) : 0;
        }
        const int tok=t<num ? (Down?begin+t:sorted[begin+t]) : 0;
        #pragma unroll 1
        for(int c=0;c<chunks;++c) {
            int b=((e*chunks+c)*I+n+8*warp)*8+lane;
            auto m1=reinterpret_cast<const uint4*>(w1)+b;
            auto m3=reinterpret_cast<const uint4*>(w3)+b;
            const uint4 g0=m1[0],g1=m1[32],u0=m3[0],u1=m3[32];
            uint2 ag=Codec ? read_scale3<I,K/32>(a1,col,c) : unpack_scales(a1+4*(c*I+col));
            uint2 au=Codec ? read_scale3<I,K/32>(a3,col,c) : unpack_scales(a3+4*(c*I+col));
            uint4 act[G];
            #pragma unroll
            for(int r=0;r<G;++r)
                if(r*16+(t>>4)<num)
                    act[r]=*reinterpret_cast<const uint4*>(x+source[r]*K+256*c+16*(t&15));
            uint2 sc;
            if(t<num) sc=reinterpret_cast<const uint2*>(xs)[tok*chunks+c];
            __syncthreads();
            #pragma unroll
            for(int r=0;r<G;++r) {
                int i=r*16+(t>>4);
                if(i<num) *reinterpret_cast<uint4*>(acts+i*272+16*(t&15))=act[r];
            }
            if(t<num) reinterpret_cast<uint2*>(scales)[t]=sc;
            __syncthreads();
            #pragma unroll
            for(int k=0;k<8;++k){
                uint4 v=k<4?g0:g1, w=k<4?u0:u1;
                unsigned f=(k&3)==0?v.x:(k&3)==1?v.y:(k&3)==2?v.z:v.w;
                unsigned h=(k&3)==0?w.x:(k&3)==1?w.y:(k&3)==2?w.z:w.w;
                unsigned bg0=expand_w13<true>(f&65535),bg1=expand_w13<true>(f>>16);
                unsigned bu0=expand_w13<true>(h&65535),bu1=expand_w13<true>(h>>16);
                uint8_t sg=(k<4?ag.x:ag.y)>>(8*(k&3)),su=(k<4?au.x:au.y)>>(8*(k&3));
                #pragma unroll
                for(int r=0;r<G;++r) {
                    if(r && r*16>=num) break;
                    unsigned a0,a1v,a2,a3v;
                    unsigned addr=__cvta_generic_to_shared(acts+(16*r+(lane&15))*272+32*k+16*(lane>>4));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        :"=r"(a0),"=r"(a1v),"=r"(a2),"=r"(a3v):"r"(addr));
                    uint8_t sa=scales[8*(16*r+quad+8*(j&1))+k];
                    moe_mma_block<true>(gate[r][0],gate[r][1],gate[r][2],gate[r][3],
                        a0,a1v,a2,a3v,bg0,bg1,sa,sa,sg);
                    if constexpr(!Down) moe_mma_block<true>(up[r][0],up[r][1],up[r][2],up[r][3],
                        a0,a1v,a2,a3v,bu0,bu1,sa,sa,su);
                }
            }
        }
        if constexpr(Down) {
            #pragma unroll
            for(int r=0;r<G;++r) {
                #pragma unroll
                for(int half=0;half<2;++half) {
                    int row=r*16+8*half+quad;
                    if(row<num) {
                        int dest=sorted[begin+row];
                        float2* o=reinterpret_cast<float2*>(partial+size_t(dest)*I+n+8*warp+2*j);
                        float2 v=make_float2(gate_bf16(gate[r][2*half]),gate_bf16(gate[r][2*half+1]));
                        if constexpr(Rows==64) {
                            auto prev=*o;
                            v.x=__fadd_rn(prev.x,v.x);v.y=__fadd_rn(prev.y,v.y);
                        }
                        *o=v;
                    }
                }
            }
            __syncthreads();
        } else {
        __syncthreads();
        float* output=reinterpret_cast<float*>(mem);
        #pragma unroll
        for(int r=0;r<G;++r) {
            #pragma unroll
            for(int t2=0;t2<2;++t2) {
                int row=16*r+8*t2+quad;
                if(row<num){
                    float weight=route[begin+row];
                    #pragma unroll
                    for(int z=0;z<2;++z) {
                        float g=fminf(gate_bf16(gate[r][2*t2+z]),SWIGLU_LIMIT);
                        float u=fminf(fmaxf(gate_bf16(up[r][2*t2+z]),-SWIGLU_LIMIT),SWIGLU_LIMIT);
                        float silu=precise?__fdiv_rn(g,1.f+__nv_expf(-g)):g/(1.f+expf(-g));
                        output[64*row+8*warp+2*j+z]=gate_bf16(silu*u*weight);
                    }
                }
            }
        }
        __syncthreads();
        for(int idx=warp;idx<2*num;idx+=8) {
            float y=output[32*idx+lane],maxv=fabsf(y);
            #pragma unroll
            for(int off=16;off;off/=2)maxv=fmaxf(maxv,__shfl_xor_sync(0xffffffff,maxv,off));
            uint8_t scale=quant_scale_u8(maxv);
            int pos=(begin+idx/2)*I+n+32*(idx&1);
            mid[pos+lane]=f32_to_e4m3(y/ue8m0_to_float(scale));
            if(!lane)ms[pos/32]=scale;
        }
        __syncthreads();
    }
    }
}

template <int TILE_M, int SPLITK, int INTER_TP = 768, bool PREFETCH = false, bool PACKED = false,
          bool RETAIN_X = false, bool SCALE3 = false>
__global__ void moe_stage1_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const TileDesc* __restrict__ tile_list,
    const int32_t* __restrict__ total_chunks,
    const int32_t* __restrict__ sorted_row,
    const float* __restrict__ sorted_w,
    const uint8_t* __restrict__ w1_weight,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_weight,
    const uint8_t* __restrict__ w3_scale,
    uint8_t* __restrict__ inter_fp8,
    uint8_t* __restrict__ inter_scale,
    float* __restrict__ gate_part,
    float* __restrict__ up_part,
    int num_pairs,
    int32_t* __restrict__ task_counter, bool precise=false
) {
    constexpr int MT = TILE_M / 16;
    constexpr int KC = 128;
    constexpr int SA_S = 2 * KC + 16;
    constexpr int SB_S = KC + 16;
    constexpr int KBL = KC / 16;
    constexpr int KCH = 2560 / KC;
    constexpr int KCH_PART = KCH / SPLITK;
    constexpr int A_BYTES = TILE_M * SA_S;
    constexpr int B_BYTES = 128 * SB_S;
    extern __shared__ uint8_t smem[];
    uint8_t* s_A = smem;
    uint8_t* s_B = s_A + A_BYTES;
    uint8_t* s_As = s_B + B_BYTES;
    uint8_t* s_Bs = s_As + TILE_M * KBL;
    int32_t* s_row = reinterpret_cast<int32_t*>(s_Bs + 128 * KBL);
    float* s_w = reinterpret_cast<float*>(s_row + TILE_M);
    __shared__ int s_task;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int t4 = lane & 3;

    constexpr int S1_TILES = INTER_TP / BN_TILE;
    constexpr int SCALE_N = INTER_TP / 32;
    while (true) {
        __syncthreads();
        if (tid == 0) s_task = atomicAdd(task_counter, 1);
        __syncthreads();
        int total = (*total_chunks) * S1_TILES * SPLITK;
        int task = s_task;
        if (task >= total) break;

        int chunk = task / (S1_TILES * SPLITK);
        int rem = task - chunk * (S1_TILES * SPLITK);
        int nt = rem / SPLITK;
        int sk = rem - nt * SPLITK;
        TileDesc td = tile_list[chunk];
        int e = td.e;
        int pstart = td.pair_start;
        int cnt = td.count;

        for (int i = tid; i < cnt; i += blockDim.x) {
            int pi = pstart + i;
            s_row[i] = sorted_row[pi];
            if (SPLITK == 1) s_w[i] = sorted_w[pi];
        }
        __syncthreads();

        float accg[MT][4];
        float accu[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                accg[mt][r] = 0.0f;
                accu[mt][r] = 0.0f;
            }
        }

        const uint8_t* w1w_e = w1_weight + (int64_t)e * INTER_TP * 2560;
        const uint8_t* w3w_e = w3_weight + (int64_t)e * INTER_TP * 2560;
        const uint8_t* w1s_e = w1_scale + (int64_t)e * INTER_TP * (PACKED && !SCALE3 ? 80 : 160);
        const uint8_t* w3s_e = w3_scale + (int64_t)e * INTER_TP * (PACKED && !SCALE3 ? 80 : 160);

        {
            const int kc0 = sk * KCH_PART;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int r = idx >> 3;
                const int seg = idx & 7;
                const int mat = r >> 6;
                const int row = r & 63;
                const int grow = nt * BN_TILE + row;
                const uint8_t* base = (mat == 0) ? w1w_e : w3w_e;
                const uint4 v = load_w13<PREFETCH>(reinterpret_cast<const uint4*>(
                    base + routed_offset<PACKED,INTER_TP,KC,2560>(grow,kc0) + seg * 16));
                *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = v;
            }
            if (tid < 128) {
                const int mat = tid >> 6;
                const int row = tid & 63;
                const int grow = nt * BN_TILE + row;
                *reinterpret_cast<uint2*>(s_Bs + tid * KBL) = routed_w13_scales<INTER_TP,PACKED,SCALE3>(
                        mat == 0 ? w1s_e : w3s_e, grow, kc0);
            }
            #pragma unroll
            for (int it = 0; it < MT; ++it) {
                const int idx = it * 256 + tid;
                const int r = idx >> 4;
                if (r < cnt) {
                    const int seg = idx & 15;
                    const int tok = s_row[r];
                    const uint4 v = load_w13_activation<RETAIN_X>(reinterpret_cast<const uint4*>(
                        x_fp8 + (int64_t)tok * 5120 + kc0 * (2 * KC) + seg * 16));
                    *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = v;
                }
            }
            if (tid < cnt) {
                const int tok = s_row[tid];
                *reinterpret_cast<uint2*>(s_As + tid * KBL) =
                    *reinterpret_cast<const uint2*>(x_scale + (int64_t)tok * 160 + kc0 * KBL);
            }
            __syncthreads();
        }

        for (int lkc = 0; lkc < KCH_PART; ++lkc) {
            uint4 pf_b[4];
            uint2 pf_bs = make_uint2(0, 0);
            uint4 pf_a[PREFETCH ? MT : 1] = {};
            uint2 pf_as = make_uint2(0, 0);
            if (lkc + 1 < KCH_PART) {
                const int nkc = sk * KCH_PART + lkc + 1;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 256 + tid;
                    const int r = idx >> 3;
                    const int seg = idx & 7;
                    const int mat = r >> 6;
                    const int row = r & 63;
                    const int grow = nt * BN_TILE + row;
                    const uint8_t* base = (mat == 0) ? w1w_e : w3w_e;
                    pf_b[it] = load_w13<PREFETCH>(reinterpret_cast<const uint4*>(
                        base + routed_offset<PACKED,INTER_TP,KC,2560>(grow,nkc) + seg * 16));
                }
                if (tid < 128) {
                    const int mat = tid >> 6;
                    const int row = tid & 63;
                    const int grow = nt * BN_TILE + row;
                    pf_bs = routed_w13_scales<INTER_TP,PACKED,SCALE3>(
                        mat == 0 ? w1s_e : w3s_e, grow, nkc);
                }
                if constexpr (PREFETCH || TILE_M == 16) {
                    // Stage the next activation tile alongside both weight streams.
                    // In prefill each thread owns one 16-byte segment per 16 rows.
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int r = mt * 16 + (tid >> 4);
                        if (r < cnt) {
                            const int tok = s_row[r];
                            pf_a[mt] = load_w13_activation<RETAIN_X>(reinterpret_cast<const uint4*>(
                                x_fp8 + (int64_t)tok * HIDDEN_DIM + nkc * (2 * KC) + (tid & 15) * 16));
                        }
                    }
                    if (tid < cnt) {
                        pf_as = *reinterpret_cast<const uint2*>(
                            x_scale + (int64_t)s_row[tid] * (HIDDEN_DIM / 32) + nkc * KBL);
                    }
                }
            }

            if constexpr (RETAIN_X) {
                // Keep the shared queue and register prefetch intact. Only specialize
                // the unrolled MMA work for the active 16-row groups of this tile.
                auto multiply = [&](auto groups) {
                    constexpr int ACTIVE = decltype(groups)::value;
                    #pragma unroll
                    for (int kb = 0; kb < KBL; ++kb) {
                        const int kbyte = kb * 16;
                        const int col_local = wid * 8 + gid;
                        const int rg = col_local;
                        const int ru = 64 + col_local;
                        const uint16_t g_lo = *reinterpret_cast<const uint16_t*>(s_B + rg * SB_S + kbyte + t4 * 2);
                        const uint16_t g_hi = *reinterpret_cast<const uint16_t*>(s_B + rg * SB_S + kbyte + 8 + t4 * 2);
                        const uint32_t bg0 = expand_w13<true>(g_lo);
                        const uint32_t bg1 = expand_w13<true>(g_hi);
                        const uint16_t u_lo = *reinterpret_cast<const uint16_t*>(s_B + ru * SB_S + kbyte + t4 * 2);
                        const uint16_t u_hi = *reinterpret_cast<const uint16_t*>(s_B + ru * SB_S + kbyte + 8 + t4 * 2);
                        const uint32_t bu0 = expand_w13<true>(u_lo);
                        const uint32_t bu1 = expand_w13<true>(u_hi);
                        const uint8_t sbg = s_Bs[rg * KBL + kb];
                        const uint8_t sbu = s_Bs[ru * KBL + kb];
                        #pragma unroll
                        for (int mt = 0; mt < ACTIVE; ++mt) {
                            const int r0 = mt * 16 + gid;
                            const int r1 = r0 + 8;
                            uint32_t a0, a1, a2, a3;
                            // Four 8x16-byte quadrants map to the existing MMA fragments.
                            static_assert(SA_S % 16 == 0 && KBL == 8);
                            const int row = mt * 16 + (lane & 15);
                            const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(
                                s_A + row * SA_S + kb * 32 + (lane & 16)));
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
                            const uint8_t sa_lane = s_As[((t4 & 1) ? r1 : r0) * KBL + kb];
                            moe_mma_block<INTER_TP == MOE_INTER_DIM>(
                                accg[mt][0], accg[mt][1], accg[mt][2], accg[mt][3],
                                a0, a1, a2, a3, bg0, bg1, sa_lane, sa_lane, sbg);
                            moe_mma_block<INTER_TP == MOE_INTER_DIM>(
                                accu[mt][0], accu[mt][1], accu[mt][2], accu[mt][3],
                                a0, a1, a2, a3, bu0, bu1, sa_lane, sa_lane, sbu);
                        }
                    }
                };
                if (cnt <= 16) multiply(std::integral_constant<int, 1>{});
                else if (cnt <= 32) multiply(std::integral_constant<int, 2>{});
                else if (cnt <= 48) multiply(std::integral_constant<int, 3>{});
                else multiply(std::integral_constant<int, 4>{});
            } else {
                #pragma unroll
                for (int kb = 0; kb < KBL; ++kb) {
                    const int kbyte = kb * 16;
                    const int col_local = wid * 8 + gid;
                    const int rg = col_local;
                    const int ru = 64 + col_local;
                    const uint16_t g_lo = *reinterpret_cast<const uint16_t*>(s_B + rg * SB_S + kbyte + t4 * 2);
                    const uint16_t g_hi = *reinterpret_cast<const uint16_t*>(s_B + rg * SB_S + kbyte + 8 + t4 * 2);
                    const uint32_t bg0 = expand_w13<RETAIN_X>(g_lo);
                    const uint32_t bg1 = expand_w13<RETAIN_X>(g_hi);
                    const uint16_t u_lo = *reinterpret_cast<const uint16_t*>(s_B + ru * SB_S + kbyte + t4 * 2);
                    const uint16_t u_hi = *reinterpret_cast<const uint16_t*>(s_B + ru * SB_S + kbyte + 8 + t4 * 2);
                    const uint32_t bu0 = expand_w13<RETAIN_X>(u_lo);
                    const uint32_t bu1 = expand_w13<RETAIN_X>(u_hi);
                    const uint8_t sbg = s_Bs[rg * KBL + kb];
                    const uint8_t sbu = s_Bs[ru * KBL + kb];
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        if constexpr (MT > 1) {
                            if (mt * 16 >= cnt) break;
                        }
                        const int r0 = mt * 16 + gid;
                        const int r1 = r0 + 8;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + t4 * 4);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + t4 * 4);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + 16 + t4 * 4);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + 16 + t4 * 4);
                        const uint8_t sa0 = s_As[r0 * KBL + kb];
                        const uint8_t sa8 = s_As[r1 * KBL + kb];
                        const uint8_t sa_lane = (t4 & 1) ? sa8 : sa0;
                        moe_mma_block<INTER_TP == MOE_INTER_DIM>(
                            accg[mt][0], accg[mt][1], accg[mt][2], accg[mt][3],
                            a0, a1, a2, a3, bg0, bg1, sa_lane, sa_lane, sbg);
                        moe_mma_block<INTER_TP == MOE_INTER_DIM>(
                            accu[mt][0], accu[mt][1], accu[mt][2], accu[mt][3],
                            a0, a1, a2, a3, bu0, bu1, sa_lane, sa_lane, sbu);
                    }
                }
            }
            __syncthreads();

            if (lkc + 1 < KCH_PART) {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 256 + tid;
                    const int r = idx >> 3;
                    const int seg = idx & 7;
                    *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = pf_b[it];
                }
                if (tid < 128) {
                    *reinterpret_cast<uint2*>(s_Bs + tid * KBL) = pf_bs;
                }
                if constexpr (PREFETCH || TILE_M == 16) {
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int r = mt * 16 + (tid >> 4);
                        *reinterpret_cast<uint4*>(s_A + r * SA_S + (tid & 15) * 16) = pf_a[mt];
                    }
                    if (tid < cnt) {
                        *reinterpret_cast<uint2*>(s_As + tid * KBL) = pf_as;
                    }
                } else {
                    const int nkc = sk * KCH_PART + lkc + 1;
                    #pragma unroll
                    for (int it = 0; it < MT; ++it) {
                        const int idx = it * 256 + tid;
                        const int r = idx >> 4;
                        if (r < cnt) {
                            const int seg = idx & 15;
                            const int tok = s_row[r];
                            const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                                x_fp8 + (int64_t)tok * 5120 + nkc * (2 * KC) + seg * 16));
                            *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = v;
                        }
                    }
                    if (tid < cnt) {
                        const int tok = s_row[tid];
                        *reinterpret_cast<uint2*>(s_As + tid * KBL) =
                            *reinterpret_cast<const uint2*>(x_scale + (int64_t)tok * 160 + nkc * KBL);
                    }
                }
                __syncthreads();
            }
        }

        if constexpr (SPLITK == 1) {
            float* s_Y = reinterpret_cast<float*>(smem);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if constexpr (MT > 1) {
                    if (mt * 16 >= cnt) break;
                }
                int r0 = mt * 16 + gid;
                int r1 = r0 + 8;
                int col0 = wid * 8 + 2 * t4;
                int cols[2] = {col0, col0 + 1};
                int rows[2] = {r0, r1};
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    int row = rows[ri];
                    if (row < cnt) {
                        float w = s_w[row];
                        #pragma unroll
                        for (int ci = 0; ci < 2; ++ci) {
                            int reg = ri * 2 + ci;
                            float g = fminf(gate_bf16(accg[mt][reg]), SWIGLU_LIMIT);
                            float u = fminf(fmaxf(gate_bf16(accu[mt][reg]), -SWIGLU_LIMIT), SWIGLU_LIMIT);
                            float y = (precise ? __fdiv_rn(g,1.0f+__nv_expf(-g)) : (g / (1.0f + expf(-g)))) * u * w;
                            __nv_bfloat16 yb = __float2bfloat16_rn(y);
                            s_Y[row * BN_TILE + cols[ci]] = __bfloat162float(yb);
                        }
                    }
                }
            }
            __syncthreads();
            for (int idx = wid; idx < cnt * 2; idx += 8) {
                int row = idx >> 1;
                int b = idx & 1;
                float y = s_Y[row * BN_TILE + b * 32 + lane];
                float amax = fabsf(y);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                }
                uint8_t sc = quant_scale_u8(amax);
                float sf = ue8m0_to_float(sc);
                uint8_t qb = f32_to_e4m3(y / sf);
                int64_t pair = (int64_t)(pstart + row);
                inter_fp8[pair * INTER_TP + nt * BN_TILE + b * 32 + lane] = qb;
                if (lane == 0) inter_scale[pair * SCALE_N + nt * 2 + b] = sc;
            }
        } else {
            int64_t split_stride = (int64_t)num_pairs * INTER_TP;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if constexpr (MT > 1) {
                    if (mt * 16 >= cnt) break;
                }
                int r0 = mt * 16 + gid;
                int r1 = r0 + 8;
                int col0 = wid * 8 + 2 * t4;
                int gcol = nt * BN_TILE + col0;
                if (r0 < cnt) {
                    int64_t off = (int64_t)sk * split_stride + (int64_t)(pstart + r0) * INTER_TP + gcol;
                    *reinterpret_cast<float2*>(gate_part + off) = make_float2(accg[mt][0], accg[mt][1]);
                    *reinterpret_cast<float2*>(up_part + off)   = make_float2(accu[mt][0], accu[mt][1]);
                }
                if (r1 < cnt) {
                    int64_t off = (int64_t)sk * split_stride + (int64_t)(pstart + r1) * INTER_TP + gcol;
                    *reinterpret_cast<float2*>(gate_part + off) = make_float2(accg[mt][2], accg[mt][3]);
                    *reinterpret_cast<float2*>(up_part + off)   = make_float2(accu[mt][2], accu[mt][3]);
                }
            }
        }
    }
}

template <int KBL>
struct PfScaleChunk;
template <>
struct PfScaleChunk<8> { uint2 v; };
template <>
struct PfScaleChunk<6> { uint16_t v0, v1, v2; };

template <int KBL>
__device__ __forceinline__ PfScaleChunk<KBL> load_scale_chunk(const uint8_t* p);
template <>
__device__ __forceinline__ PfScaleChunk<8> load_scale_chunk<8>(const uint8_t* p) {
    PfScaleChunk<8> r;
    r.v = *reinterpret_cast<const uint2*>(p);
    return r;
}
template <>
__device__ __forceinline__ PfScaleChunk<6> load_scale_chunk<6>(const uint8_t* p) {
    PfScaleChunk<6> r;
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    r.v0 = p16[0]; r.v1 = p16[1]; r.v2 = p16[2];
    return r;
}

template <int KBL>
__device__ __forceinline__ void store_scale_chunk(uint8_t* dst, const PfScaleChunk<KBL>& c);
template <>
__device__ __forceinline__ void store_scale_chunk<8>(uint8_t* dst, const PfScaleChunk<8>& c) {
    *reinterpret_cast<uint2*>(dst) = c.v;
}
template <>
__device__ __forceinline__ void store_scale_chunk<6>(uint8_t* dst, const PfScaleChunk<6>& c) {
    uint16_t* d16 = reinterpret_cast<uint16_t*>(dst);
    d16[0] = c.v0; d16[1] = c.v1; d16[2] = c.v2;
}

// TP4 uses only the first six reconstructed scales. Two high nibbles of
// the packed word are padding. Use the same six-byte stores as plain W2.
template <int KBL>
__device__ __forceinline__ PfScaleChunk<KBL> unpack_w2_scales(const uint8_t* p) {
    static_assert(KBL == 8 || KBL == 6);
    const uint2 s = unpack_scales(p);
    if constexpr (KBL == 8) return {s};
    else return {uint16_t(s.x), uint16_t(s.x >> 16), uint16_t(s.y)};
}

template<int KBL, int Blocks>
__device__ __forceinline__ PfScaleChunk<KBL> w2_scale3_chunk(const uint8_t* z, int row, int chunk) {
    const uint2 s = read_scale3<HIDDEN_DIM,Blocks>(z,row,chunk);
    if constexpr (KBL == 8) return {s};
    else return {uint16_t(s.x), uint16_t(s.x >> 16), uint16_t(s.y)};
}

template <int TILE_M, int INTER_TP = 768, bool PACKED = false, bool SCALE3 = false>
__global__ void moe_stage2_kernel(
    const uint8_t* __restrict__ inter_fp8,
    const uint8_t* __restrict__ inter_scale,
    const TileDesc* __restrict__ tile_list,
    const int32_t* __restrict__ total_chunks,
    const int32_t* __restrict__ sorted_pair,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ pair_out,
    int32_t* __restrict__ task_counter
) {
    constexpr int MT = TILE_M / 16;
    constexpr int PACKED_K2 = INTER_TP / 2;       // 384 (TP=3) or 288 (TP=4)
    constexpr int SCALE_K2  = INTER_TP / 32;      // 24  (TP=3) or 18  (TP=4)
    constexpr int KC = (INTER_TP == 576) ? 96 : 128;
    constexpr int SA_S = 2 * KC + 16;
    constexpr int SB_S = KC + 16;
    constexpr int KBL = KC / 16;                  // 8 (TP=3) or 6 (TP=4)
    constexpr int KCH = PACKED_K2 / KC;           // 3
    constexpr int B_U4_ROW = KC / 16;             // 8 or 6
    constexpr int B_U4_TOT = 64 * B_U4_ROW;       // 512 or 384
    constexpr int A_U4_ROW = (2 * KC) / 16;       // 16 or 12
    constexpr int A_BYTES = TILE_M * SA_S;
    constexpr int B_BYTES = 64 * SB_S;
    constexpr int SC_BYTES_ALIGNED = ((TILE_M * KBL + 64 * KBL + 15) & ~15);
    extern __shared__ uint8_t smem[];
    uint8_t* s_A = smem;
    uint8_t* s_B = s_A + A_BYTES;
    uint8_t* s_As = s_B + B_BYTES;
    uint8_t* s_Bs = s_As + TILE_M * KBL;
    int32_t* s_pair = reinterpret_cast<int32_t*>(s_As + SC_BYTES_ALIGNED);
    __shared__ int s_task;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int t4 = lane & 3;

    while (true) {
        __syncthreads();
        if (tid == 0) s_task = atomicAdd(task_counter, 1);
        __syncthreads();
        int total = (*total_chunks) * S2_N_TILES;
        int task = s_task;
        if (task >= total) break;

        int chunk = task / S2_N_TILES;
        int nt = task - chunk * S2_N_TILES;
        TileDesc td = tile_list[chunk];
        int e = td.e;
        int pstart = td.pair_start;
        int cnt = td.count;

        for (int i = tid; i < cnt; i += blockDim.x) {
            s_pair[i] = sorted_pair[pstart + i];
        }
        __syncthreads();

        float acc[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[mt][r] = 0.0f;
        }

        const uint8_t* w2w_e = w2_weight + (int64_t)e * 5120 * PACKED_K2;
        const uint8_t* w2s_e = PACKED && !SCALE3 && KBL == 6
            ? w2_scale + (int64_t)e * 5120 * KCH * 4
            : w2_scale + (int64_t)e * 5120 * SCALE_K2 / (PACKED && !SCALE3 ? 2 : 1);

        {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = it * 256 + tid;
                if (idx < B_U4_TOT) {
                    const int r = idx / B_U4_ROW;
                    const int seg = idx - r * B_U4_ROW;
                    const int grow = nt * BN_TILE + r;
                    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(
                        w2w_e + (PACKED ? (grow + 0 * 5120) * KC : grow * PACKED_K2 + 0 * KC) + seg * 16));
                    *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = v;
                }
            }
            if (tid < 64) {
                const int grow = nt * BN_TILE + tid;
                if constexpr (SCALE3)
                    store_scale_chunk<KBL>(s_Bs + tid * KBL, w2_scale3_chunk<KBL,SCALE_K2>(w2s_e, grow, 0));
                else if constexpr (PACKED)
                    store_scale_chunk<KBL>(s_Bs + tid * KBL, unpack_w2_scales<KBL>(w2s_e + grow * 4));
                else
                    store_scale_chunk<KBL>(s_Bs + tid * KBL,
                        load_scale_chunk<KBL>(w2s_e + (int64_t)grow * SCALE_K2));
            }
            #pragma unroll
            for (int it = 0; it < MT; ++it) {
                const int idx = it * 256 + tid;
                const int r = idx / A_U4_ROW;
                if (r < cnt) {
                    const int seg = idx - r * A_U4_ROW;
                    const int pi = pstart + r;
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_fp8 + (int64_t)pi * INTER_TP + seg * 16));
                    *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = v;
                }
            }
            if (tid < cnt) {
                const int pi = pstart + tid;
                store_scale_chunk<KBL>(s_As + tid * KBL,
                    load_scale_chunk<KBL>(inter_scale + (int64_t)pi * SCALE_K2));
            }
            __syncthreads();
        }

        for (int kc = 0; kc < KCH; ++kc) {
            uint4 pf_b[2] = {make_uint4(0,0,0,0), make_uint4(0,0,0,0)};
            PfScaleChunk<KBL> pf_bs{};
            uint4 pf_a  = make_uint4(0, 0, 0, 0);
            PfScaleChunk<KBL> pf_as{};
            if (kc + 1 < KCH) {
                const int nkc = kc + 1;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = it * 256 + tid;
                    if (idx < B_U4_TOT) {
                        const int r = idx / B_U4_ROW;
                        const int seg = idx - r * B_U4_ROW;
                        const int grow = nt * BN_TILE + r;
                        pf_b[it] = __ldcs(reinterpret_cast<const uint4*>(
                            w2w_e + (PACKED ? (grow + nkc * 5120) * KC : grow * PACKED_K2 + nkc * KC) + seg * 16));
                    }
                }
                if (tid < 64) {
                    const int grow = nt * BN_TILE + tid;
                    if constexpr (SCALE3) pf_bs = w2_scale3_chunk<KBL,SCALE_K2>(w2s_e, grow, nkc);
                    else if constexpr (PACKED) pf_bs = unpack_w2_scales<KBL>(w2s_e + (grow + nkc * 5120) * 4);
                    else pf_bs = load_scale_chunk<KBL>(w2s_e + (int64_t)grow * SCALE_K2 + nkc * KBL);
                }
                if constexpr (TILE_M == 16) {
                    const int r = tid / A_U4_ROW;
                    if (r < cnt) {
                        const int seg = tid - r * A_U4_ROW;
                        const int pi = pstart + r;
                        pf_a = __ldg(reinterpret_cast<const uint4*>(
                            inter_fp8 + (int64_t)pi * INTER_TP + nkc * (2 * KC) + seg * 16));
                    }
                    if (tid < cnt) {
                        const int pi = pstart + tid;
                        pf_as = load_scale_chunk<KBL>(inter_scale + (int64_t)pi * SCALE_K2 + nkc * KBL);
                    }
                }
            }

            #pragma unroll
            for (int kb = 0; kb < KBL; ++kb) {
                const int kbyte = kb * 16;
                const int col_local = wid * 8 + gid;
                const uint16_t w_lo = *reinterpret_cast<const uint16_t*>(s_B + col_local * SB_S + kbyte + t4 * 2);
                const uint16_t w_hi = *reinterpret_cast<const uint16_t*>(s_B + col_local * SB_S + kbyte + 8 + t4 * 2);
                const uint32_t b0 = cvt_e2m1x4_to_e4m3x4(w_lo);
                const uint32_t b1 = cvt_e2m1x4_to_e4m3x4(w_hi);
                const uint8_t sb = s_Bs[col_local * KBL + kb];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if constexpr (MT > 1) {
                        if (mt * 16 >= cnt) break;
                    }
                    const int r0 = mt * 16 + gid;
                    const int r1 = r0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + t4 * 4);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + t4 * 4);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + 16 + t4 * 4);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + 16 + t4 * 4);
                    const uint8_t sa0 = s_As[r0 * KBL + kb];
                    const uint8_t sa8 = s_As[r1 * KBL + kb];
                    const uint8_t sa_lane = (t4 & 1) ? sa8 : sa0;
                    moe_mma_block<INTER_TP == MOE_INTER_DIM>(
                        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a0, a1, a2, a3, b0, b1, sa_lane, sa_lane, sb);
                }
            }
            __syncthreads();

            if (kc + 1 < KCH) {
                const int nkc = kc + 1;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = it * 256 + tid;
                    if (idx < B_U4_TOT) {
                        const int r = idx / B_U4_ROW;
                        const int seg = idx - r * B_U4_ROW;
                        *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = pf_b[it];
                    }
                }
                if (tid < 64) {
                    store_scale_chunk<KBL>(s_Bs + tid * KBL, pf_bs);
                }
                if constexpr (TILE_M == 16) {
                    const int r = tid / A_U4_ROW;
                    if (r < cnt) {
                        const int seg = tid - r * A_U4_ROW;
                        *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = pf_a;
                    }
                    if (tid < cnt) {
                        store_scale_chunk<KBL>(s_As + tid * KBL, pf_as);
                    }
                } else {
                    #pragma unroll
                    for (int it = 0; it < MT; ++it) {
                        const int idx = it * 256 + tid;
                        const int r = idx / A_U4_ROW;
                        if (r < cnt) {
                            const int seg = idx - r * A_U4_ROW;
                            const int pi = pstart + r;
                            const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                                inter_fp8 + (int64_t)pi * INTER_TP + nkc * (2 * KC) + seg * 16));
                            *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = v;
                        }
                    }
                    if (tid < cnt) {
                        const int pi = pstart + tid;
                        store_scale_chunk<KBL>(s_As + tid * KBL,
                            load_scale_chunk<KBL>(inter_scale + (int64_t)pi * SCALE_K2 + nkc * KBL));
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if constexpr (MT > 1) {
                if (mt * 16 >= cnt) break;
            }
            int r0 = mt * 16 + gid;
            int r1 = r0 + 8;
            int col0 = wid * 8 + 2 * t4;
            int glob_n0 = nt * BN_TILE + col0;
            if (r0 < cnt) {
                float* dst = pair_out + (int64_t)s_pair[r0] * HIDDEN_DIM + glob_n0;
                if constexpr (INTER_TP == MOE_INTER_DIM)
                    *reinterpret_cast<float2*>(dst) = make_float2(gate_bf16(acc[mt][0]),gate_bf16(acc[mt][1]));
                else *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][0], acc[mt][1]);
            }
            if (r1 < cnt) {
                float* dst = pair_out + (int64_t)s_pair[r1] * HIDDEN_DIM + glob_n0;
                if constexpr (INTER_TP == MOE_INTER_DIM)
                    *reinterpret_cast<float2*>(dst) = make_float2(gate_bf16(acc[mt][2]),gate_bf16(acc[mt][3]));
                else *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][2], acc[mt][3]);
            }
        }
    }
}

// Narrow verification only. One W2 tile per unique local expert, even
// when several rows select that expert at different positions. A skipped
// pair has no value in scratch; the negative ID masks its load.
__global__ void collect_ep_narrow(const int32_t* ids, const float4* pair,
                                  float4* dst, int K) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr int stride=HIDDEN_DIM/4;
    const int row=i/stride;
    float4 acc={};
    #pragma unroll
    for(int q=0;q<MAX_TOPK_CAP;++q) {
        if(q<K && ids[row*K+q]>=0) {
            float4 v=pair[(row*K+q)*stride+i%stride];
            acc.x=__fadd_rn(acc.x,v.x);
            acc.y=__fadd_rn(acc.y,v.y);
            acc.z=__fadd_rn(acc.z,v.z);
            acc.w=__fadd_rn(acc.w,v.w);
        }
    }
    dst[i]=acc;
}

// Prefill Stage-1 kernel: TILE_M=128, BN1=32 (2x4 2D warp tiling: 2 M-warps x 4 N-warps, 46.6 KB smem -> 2 CTAs/SM!),
// cutting duplicate MXFP4 w1/w3 weight reloads by >2x on 1K..4K+ prefill with register-prefetched weights.
__global__ __launch_bounds__(256, 2)
[[maybe_unused]] void moe_stage1_prefill128_b32_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const TileDesc* __restrict__ tile_list,
    const int32_t* __restrict__ total_chunks,
    const int32_t* __restrict__ sorted_row,
    const float* __restrict__ sorted_w,
    const uint8_t* __restrict__ w1_weight,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_weight,
    const uint8_t* __restrict__ w3_scale,
    uint8_t* __restrict__ inter_fp8,
    uint8_t* __restrict__ inter_scale,
    int32_t* __restrict__ task_counter
) {
    constexpr int TILE_M = 128;
    constexpr int BN1 = 32;
    constexpr int S1_B32_NTILES = 768 / BN1; // 24
    constexpr int KC = 128;
    constexpr int SA_S = 2 * KC + 16; // 272
    constexpr int SB_S = KC + 16;     // 144
    constexpr int KBL = KC / 16;      // 8
    constexpr int KCH = 2560 / KC;    // 20
    constexpr int A_BYTES = TILE_M * SA_S; // 34,816
    constexpr int B_BYTES = 64 * SB_S;     //  9,216 (32 gate + 32 up)
    extern __shared__ uint8_t smem[];
    uint8_t* s_A = smem;
    uint8_t* s_B = s_A + A_BYTES;
    uint8_t* s_As = s_B + B_BYTES;
    uint8_t* s_Bs = s_As + TILE_M * KBL;
    int32_t* s_row = reinterpret_cast<int32_t*>(s_Bs + 64 * KBL);
    float* s_w = reinterpret_cast<float*>(s_row + TILE_M);
    __shared__ int s_task;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;  // 0..7
    const int wm  = wid >> 2;  // 0..1 (rows 0..63 vs 64..127)
    const int wn  = wid & 3;   // 0..3 (cols 0..7, 8..15, 16..23, 24..31)
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    while (true) {
        __syncthreads();
        if (tid == 0) s_task = atomicAdd(task_counter, 1);
        __syncthreads();
        const int total = (*total_chunks) * S1_B32_NTILES;
        const int task = s_task;
        if (task >= total) break;

        const int chunk = task / S1_B32_NTILES;
        const int nt = task - chunk * S1_B32_NTILES;
        const TileDesc td = tile_list[chunk];
        const int e = td.e;
        const int pstart = td.pair_start;
        const int cnt = td.count;

        if (tid < cnt) {
            const int pi = pstart + tid;
            s_row[tid] = sorted_row[pi];
            s_w[tid] = sorted_w[pi];
        }
        __syncthreads();

        float accg[4][4];
        float accu[4][4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                accg[mt][r] = 0.0f;
                accu[mt][r] = 0.0f;
            }
        }

        const uint8_t* w1w_e = w1_weight + (int64_t)e * 768 * 2560;
        const uint8_t* w3w_e = w3_weight + (int64_t)e * 768 * 2560;
        const uint8_t* w1s_e = w1_scale + (int64_t)e * 768 * 160;
        const uint8_t* w3s_e = w3_scale + (int64_t)e * 768 * 160;
        const int u4_cnt = cnt << 4;

        {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = it * 256 + tid;
                const int r = idx >> 3;      // 0..63
                const int seg = idx & 7;
                const int mat = r >> 5;      // 0..1
                const int row = r & 31;      // 0..31
                const int grow = nt * BN1 + row;
                const uint8_t* base = (mat == 0) ? w1w_e : w3w_e;
                *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) =
                    __ldcs(reinterpret_cast<const uint4*>(base + (int64_t)grow * 2560 + seg * 16));
            }
            if (tid < 64) {
                const int mat = tid >> 5;
                const int row = tid & 31;
                const int grow = nt * BN1 + row;
                const uint8_t* sp = ((mat == 0) ? w1s_e : w3s_e) + (int64_t)grow * 160;
                *reinterpret_cast<uint2*>(s_Bs + tid * KBL) = *reinterpret_cast<const uint2*>(sp);
            }
            for (int idx = tid; idx < u4_cnt; idx += 256) {
                const int r = idx >> 4;
                const int seg = idx & 15;
                const int tok = s_row[r];
                *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) =
                    __ldg(reinterpret_cast<const uint4*>(x_fp8 + (int64_t)tok * 5120 + seg * 16));
            }
            if (tid < cnt) {
                const int tok = s_row[tid];
                *reinterpret_cast<uint2*>(s_As + tid * KBL) =
                    *reinterpret_cast<const uint2*>(x_scale + (int64_t)tok * 160);
            }
            __syncthreads();
        }

        for (int kc = 0; kc < KCH; ++kc) {
            uint4 pf_b[2];
            uint2 pf_bs = make_uint2(0, 0);
            if (kc + 1 < KCH) {
                const int nkc = kc + 1;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = it * 256 + tid;
                    const int r = idx >> 3;
                    const int seg = idx & 7;
                    const int mat = r >> 5;
                    const int row = r & 31;
                    const int grow = nt * BN1 + row;
                    const uint8_t* base = (mat == 0) ? w1w_e : w3w_e;
                    pf_b[it] = __ldcs(reinterpret_cast<const uint4*>(
                        base + (int64_t)grow * 2560 + nkc * KC + seg * 16));
                }
                if (tid < 64) {
                    const int mat = tid >> 5;
                    const int row = tid & 31;
                    const int grow = nt * BN1 + row;
                    const uint8_t* sp = ((mat == 0) ? w1s_e : w3s_e) + (int64_t)grow * 160 + nkc * KBL;
                    pf_bs = *reinterpret_cast<const uint2*>(sp);
                }
            }

            #pragma unroll
            for (int kb = 0; kb < KBL; ++kb) {
                const int kbyte = kb * 16;
                const int col_local = wn * 8 + gid; // 0..31
                const int rg = col_local;
                const int ru = 32 + col_local;
                const uint16_t g_lo = *reinterpret_cast<const uint16_t*>(s_B + rg * SB_S + kbyte + t4 * 2);
                const uint16_t g_hi = *reinterpret_cast<const uint16_t*>(s_B + rg * SB_S + kbyte + 8 + t4 * 2);
                const uint32_t bg0 = cvt_e2m1x4_to_e4m3x4(g_lo);
                const uint32_t bg1 = cvt_e2m1x4_to_e4m3x4(g_hi);
                const uint16_t u_lo = *reinterpret_cast<const uint16_t*>(s_B + ru * SB_S + kbyte + t4 * 2);
                const uint16_t u_hi = *reinterpret_cast<const uint16_t*>(s_B + ru * SB_S + kbyte + 8 + t4 * 2);
                const uint32_t bu0 = cvt_e2m1x4_to_e4m3x4(u_lo);
                const uint32_t bu1 = cvt_e2m1x4_to_e4m3x4(u_hi);
                const uint8_t sbg = s_Bs[rg * KBL + kb];
                const uint8_t sbu = s_Bs[ru * KBL + kb];
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int m_base = wm * 64 + mt * 16;
                    if (m_base >= cnt) break;
                    const int r0 = m_base + gid;
                    const int r1 = r0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + t4 * 4);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + t4 * 4);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + 16 + t4 * 4);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + 16 + t4 * 4);
                    const uint8_t sa0 = s_As[r0 * KBL + kb];
                    const uint8_t sa8 = s_As[r1 * KBL + kb];
                    const uint8_t sa_lane = (t4 & 1) ? sa8 : sa0;
                    sm12x_mma_m16n8k32_fp8_ue8m0(
                        accg[mt][0], accg[mt][1], accg[mt][2], accg[mt][3],
                        a0, a1, a2, a3, bg0, bg1, sa_lane, sa_lane, sbg);
                    sm12x_mma_m16n8k32_fp8_ue8m0(
                        accu[mt][0], accu[mt][1], accu[mt][2], accu[mt][3],
                        a0, a1, a2, a3, bu0, bu1, sa_lane, sa_lane, sbu);
                }
            }
            __syncthreads();

            if (kc + 1 < KCH) {
                const int nkc = kc + 1;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = it * 256 + tid;
                    const int r = idx >> 3;
                    const int seg = idx & 7;
                    *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = pf_b[it];
                }
                if (tid < 64) {
                    *reinterpret_cast<uint2*>(s_Bs + tid * KBL) = pf_bs;
                }
                for (int idx = tid; idx < u4_cnt; idx += 256) {
                    const int r = idx >> 4;
                    const int seg = idx & 15;
                    const int tok = s_row[r];
                    *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) =
                        __ldg(reinterpret_cast<const uint4*>(
                            x_fp8 + (int64_t)tok * 5120 + nkc * (2 * KC) + seg * 16));
                }
                if (tid < cnt) {
                    const int tok = s_row[tid];
                    *reinterpret_cast<uint2*>(s_As + tid * KBL) =
                        *reinterpret_cast<const uint2*>(x_scale + (int64_t)tok * 160 + nkc * KBL);
                }
                __syncthreads();
            }
        }

        float* s_Y = reinterpret_cast<float*>(smem);
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int m_base = wm * 64 + mt * 16;
            if (m_base >= cnt) break;
            const int r0 = m_base + gid;
            const int r1 = r0 + 8;
            const int col0 = wn * 8 + 2 * t4;
            const int rows[2] = {r0, r1};
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int row = rows[ri];
                if (row < cnt) {
                    const float w = s_w[row];
                    #pragma unroll
                    for (int ci = 0; ci < 2; ++ci) {
                        const int reg = ri * 2 + ci;
                        const float g = fminf(gate_bf16(accg[mt][reg]), SWIGLU_LIMIT);
                        const float u = fminf(fmaxf(gate_bf16(accu[mt][reg]), -SWIGLU_LIMIT), SWIGLU_LIMIT);
                        const float y = (g / (1.0f + expf(-g))) * u * w;
                        s_Y[row * BN1 + col0 + ci] = __bfloat162float(__float2bfloat16_rn(y));
                    }
                }
            }
        }
        __syncthreads();

        for (int row = wid; row < cnt; row += 8) {
            const float y = s_Y[row * BN1 + lane];
            float amax = fabsf(y);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const uint8_t sc = quant_scale_u8(amax);
            const uint8_t qb = f32_to_e4m3(y / ue8m0_to_float(sc));
            const int64_t pair = (int64_t)(pstart + row);
            inter_fp8[pair * 768 + nt * BN1 + lane] = qb;
            if (lane == 0) inter_scale[pair * 24 + nt] = sc;
        }
    }
}

// Four adjacent UE8M0 scales share one register. The MMA reads
// byte_id directly, with the original lane selectors and K order.
__device__ __forceinline__ void w2_mma_scales(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb, int byte_id
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,%16}, %17, {%18,%19};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sa), "h"((uint16_t)byte_id), "h"((uint16_t)0),
          "r"(sb), "h"((uint16_t)byte_id), "h"((uint16_t)0)
    );
}

#include "tp4_fast_moe.cuh"

// W2 retains a full 64-column weight tile while processing an expert.
// Small-L2 prefill caps the work per CTA to bound the slowest expert's tail.
template <int INTER_TP = 768, int SLAB = W2_SLAB, bool PACKED = false, bool WAVE = false, bool SINGLE_TILE = false, bool SCALE3 = false>
__global__ __launch_bounds__(256, SINGLE_TILE ? 3 : 2)
void moe_stage2_prefill_expert_kernel(
    const uint8_t* __restrict__ inter_fp8,
    const uint8_t* __restrict__ inter_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_pair,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ pair_out,
    int E, int column_base, const TileDesc* tiles, const int32_t* num_tiles,
    int32_t* __restrict__ task_counter,
    float* __restrict__ output = nullptr, int wave = 0, int K = MAX_TOPK_CAP,
    bool by_order = false, __nv_bfloat162* __restrict__ output_bf16 = nullptr
) {
    constexpr bool EP = INTER_TP == MOE_INTER_DIM;
    static_assert(!EP || (SINGLE_TILE && WAVE && SLAB == HIDDEN_DIM));
    constexpr int TILE_M = 64;
    constexpr int MT = 4;
    constexpr int PACKED_K2 = INTER_TP / 2;       // 384 or 288
    constexpr int SCALE_K2  = INTER_TP / 32;      // 24 or 18
    constexpr int KC = (INTER_TP == 576) ? 96 : 128;
    constexpr int SA_S = 2 * KC + 16;
    constexpr int SB_S = KC + 16;
    constexpr int KBL = KC / 16;                  // 8 or 6
    constexpr int KCH = PACKED_K2 / KC;           // 3
    constexpr int B_U4_ROW = KC / 16;             // 8 or 6
    constexpr int B_U4_TOT = 64 * B_U4_ROW;       // 512 or 384
    constexpr int A_U4_ROW = (2 * KC) / 16;       // 16 or 12
    // Single-tile workers consume each K block once. The other paths
    // retain all three blocks for subsequent row tiles of the expert.
    constexpr int B_ALL_BYTES = (SINGLE_TILE ? 1 : KCH) * 64 * SB_S;
    constexpr int A_BYTES = TILE_M * SA_S;
    // Packed TP4 W2 has six scales per stage. Keep the 18-byte raw stride,
    // but pad only shared rows to make the two word selectors in-bounds.
    constexpr int SC_STAGE = SINGLE_TILE ? 8 : KBL;
    constexpr int SC_ROW = KCH * SC_STAGE;
    constexpr int SC_ALL_ALIGNED = ((64 * SC_ROW + TILE_M * SC_STAGE + 15) & ~15);
    extern __shared__ uint8_t smem[];
    uint8_t* s_B_all = smem;
    uint8_t* s_A = s_B_all + B_ALL_BYTES;
    uint8_t* s_Bs_all = s_A + A_BYTES;
    uint8_t* s_As = s_Bs_all + 64 * SC_ROW;
    int32_t* s_pair = reinterpret_cast<int32_t*>(s_Bs_all + SC_ALL_ALIGNED);
    __shared__ int s_task;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    constexpr int tiles_per_slab = SLAB / BN_TILE;
    if constexpr (EP) {
        tiles += int(blockIdx.y) * WAVE_STRIDE;
        num_tiles += blockIdx.y;
    }
    const int total = (!WAVE && SLAB == W2_SLAB ? E : *num_tiles) * tiles_per_slab;
    int own_task = blockIdx.x;
    while (true) {
        int task;
        if constexpr (EP) {
            task = own_task;
            // Ordinal launches are conflict-free across all experts.
            // Stripe launches keep one CTA per output column group.
            own_task += by_order ? int(gridDim.x) : tiles_per_slab;
        } else {
            __syncthreads();
            if (tid == 0) s_task = atomicAdd(task_counter, 1);
            __syncthreads();
            task = s_task;
        }
        if (task >= total) break;
        const int ordinal = task / tiles_per_slab;
        const int idx = !EP && SINGLE_TILE && ((column_base / SLAB) & 1)
            ? total / tiles_per_slab - 1 - ordinal : ordinal;
        const int nt = task - ordinal * tiles_per_slab + column_base / BN_TILE;
        int e, p0, p1;
        if constexpr (!WAVE && SLAB == W2_SLAB) {
            e = idx;
            p0 = offsets[e];
            p1 = offsets[e + 1];
            if (p0 >= p1) continue;
        } else if constexpr (WAVE || SINGLE_TILE) {
            // One 64-row or shorter tile per ticket.
            const TileDesc td = tiles[idx];
            e = td.e;
            p0 = td.pair_start;
            p1 = p0 + td.count;
        } else {
            // The W13 queue is grouped into contiguous 64-row tiles per expert.
            // The first tile of each 256-row run owns all its rows for W2.
            constexpr int limit = 4 * TILE_M;
            const TileDesc td = tiles[idx];
            e = td.e;
            p0 = td.pair_start;
            if ((p0 - offsets[e]) % limit != 0) continue;
            p1 = min(p0 + limit, offsets[e + 1]);
        }

        const uint8_t* w2w_e = w2_weight + (int64_t)e * 5120 * PACKED_K2;
        const uint8_t* w2s_e = PACKED && !SCALE3 && KBL == 6
            ? w2_scale + (int64_t)e * 5120 * KCH * 4
            : w2_scale + (int64_t)e * 5120 * SCALE_K2 / (PACKED && !SCALE3 ? 2 : 1);

        auto stage_b = [&](int kc) {
            uint8_t* s_Bk = s_B_all + (SINGLE_TILE ? 0 : kc) * (64 * SB_S);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = it * 256 + tid;
                if (idx < B_U4_TOT) {
                    const int r = idx / B_U4_ROW;
                    const int seg = idx - r * B_U4_ROW;
                    const int grow = nt * BN_TILE + r;
                    *reinterpret_cast<uint4*>(s_Bk + r * SB_S + seg * 16) =
                        __ldcs(reinterpret_cast<const uint4*>(
                            w2w_e + routed_offset<PACKED,HIDDEN_DIM,KC,PACKED_K2>(grow,kc) + seg * 16));
                }
            }
        };
        if constexpr (!SINGLE_TILE) {
            #pragma unroll
            for (int kc = 0; kc < KCH; ++kc) stage_b(kc);
        }
        // Each lane copies one K chunk of a scale row. The first activation
        // barrier below also publishes the staged weights and scales.
        static_assert(KBL * KCH == SCALE_K2);
        static_assert((TILE_M * A_U4_ROW) % 256 == 0);
        for (int i = tid; i < 64 * KCH; i += 256) {
            const int r = SINGLE_TILE ? i % 64 : i / KCH;
            const int k = SINGLE_TILE ? i / 64 : i % KCH;
            const int kb = k * KBL;
            const int grow = nt * BN_TILE + r;
            if constexpr (SCALE3) {
                static_assert(PACKED && SC_STAGE == 8);
                *reinterpret_cast<uint2*>(s_Bs_all + r * SC_ROW + k * SC_STAGE) =
                    read_scale3<HIDDEN_DIM,SCALE_K2>(w2s_e, grow, k);
            } else if constexpr (PACKED && SC_STAGE == 8) {
                *reinterpret_cast<uint2*>(s_Bs_all + r * SC_ROW + k * SC_STAGE) =
                    unpack_scales(w2s_e + (grow + k * 5120) * 4);
            } else if constexpr (PACKED) {
                store_scale_chunk<KBL>(s_Bs_all + r * SCALE_K2 + kb,
                    unpack_w2_scales<KBL>(w2s_e + (grow + k * 5120) * 4));
            } else store_scale_chunk<KBL>(s_Bs_all + r * SCALE_K2 + kb,
                load_scale_chunk<KBL>(w2s_e + (int64_t)grow * SCALE_K2 + kb));
        }

        for (int pstart = p0; pstart < p1; pstart += (SINGLE_TILE ? p1 - p0 : TILE_M)) {
            const int cnt = (p1 - pstart < TILE_M) ? (p1 - pstart) : TILE_M;
            if (tid < cnt) {
                s_pair[tid] = sorted_pair[pstart + tid];
            }

            float acc[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[mt][r] = 0.0f;
            }

            const int u4_cnt = cnt * A_U4_ROW;
            constexpr int k_unroll = SINGLE_TILE ? 1 : KCH;
            #pragma unroll k_unroll
            for (int kc = 0; kc < KCH; ++kc) {
                if constexpr (SINGLE_TILE) stage_b(kc);
                #pragma unroll
                for (int it = 0; it < TILE_M * A_U4_ROW / 256; ++it) {
                    const int idx = it * 256 + tid;
                    if (idx >= u4_cnt) continue;
                    const int r = idx / A_U4_ROW;
                    const int seg = idx - r * A_U4_ROW;
                    const int pi = pstart + r;
                    *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) =
                        __ldg(reinterpret_cast<const uint4*>(
                            inter_fp8 + (int64_t)pi * INTER_TP + kc * (2 * KC) + seg * 16));
                }
                if (tid < cnt) {
                    const int pi = pstart + tid;
                    const auto sc = load_scale_chunk<KBL>(inter_scale + (int64_t)pi * SCALE_K2 + kc * KBL);
                    if constexpr (SC_STAGE != KBL) {
                        *reinterpret_cast<uint2*>(s_As + tid * SC_STAGE) =
                            make_uint2(unsigned(sc.v0) | (unsigned(sc.v1) << 16), sc.v2);
                    } else store_scale_chunk<KBL>(s_As + tid * KBL, sc);
                }
                __syncthreads();

                const uint8_t* s_Bk = s_B_all + (SINGLE_TILE ? 0 : kc) * (64 * SB_S);
                const int col_local = wid * 8 + gid;
                // The last tile of each routed expert can be short. Keep its
                // weights resident and select the MMA count once per K chunk.
                auto multiply = [&](auto groups) {
                    constexpr int ACTIVE = decltype(groups)::value;
                    #pragma unroll
                    for (int kb = 0; kb < KBL; ++kb) {
                        const int kbyte = kb * 16;
                        const uint16_t w_lo = *reinterpret_cast<const uint16_t*>(s_Bk + col_local * SB_S + kbyte + t4 * 2);
                        const uint16_t w_hi = *reinterpret_cast<const uint16_t*>(s_Bk + col_local * SB_S + kbyte + 8 + t4 * 2);
                        const uint32_t b0 = cvt_e2m1x4_to_e4m3x4(w_lo);
                        const uint32_t b1 = cvt_e2m1x4_to_e4m3x4(w_hi);
                        const uint8_t* scale_b = s_Bs_all + col_local * SC_ROW + kc * SC_STAGE;
                        const uint32_t sb = SINGLE_TILE
                            ? *reinterpret_cast<const uint32_t*>(scale_b + (kb & ~3))
                            : scale_b[kb];
                        #pragma unroll
                        for (int mt = 0; mt < ACTIVE; ++mt) {
                            const int r0 = mt * 16 + gid;
                            const int r1 = r0 + 8;
                            uint32_t a0, a1, a2, a3;
                            if constexpr (SINGLE_TILE) {
                                // Two 8-row halves followed by their high 16 bytes.
                                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                                    s_A + (mt * 16 + (lane & 15)) * SA_S + kb * 32 + (lane >> 4) * 16));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");
                            } else {
                                a0 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + t4 * 4);
                                a1 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + t4 * 4);
                                a2 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + 16 + t4 * 4);
                                a3 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + 16 + t4 * 4);
                            }
                            if constexpr (SINGLE_TILE) {
                                static_assert((PACKED || EP) && SC_STAGE == 8 && (KBL == 8 || KBL == 6));
                                const int row = (t4 & 1) ? r1 : r0;
                                const uint32_t sa = *reinterpret_cast<const uint32_t*>(
                                    s_As + row * SC_STAGE + (kb & ~3));
                                if constexpr (EP) {
                                    float x0=0, x1=0, x2=0, x3=0;
                                    w2_mma_scales(x0,x1,x2,x3,a0,a1,a2,a3,b0,b1,sa,sb,kb & 3);
                                    acc[mt][0] = __fadd_rn(acc[mt][0],x0);
                                    acc[mt][1] = __fadd_rn(acc[mt][1],x1);
                                    acc[mt][2] = __fadd_rn(acc[mt][2],x2);
                                    acc[mt][3] = __fadd_rn(acc[mt][3],x3);
                                } else w2_mma_scales(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                                      a0,a1,a2,a3,b0,b1,sa,sb,kb & 3);
                            } else {
                                const uint8_t sa0 = s_As[r0 * KBL + kb];
                                const uint8_t sa8 = s_As[r1 * KBL + kb];
                                const uint8_t sa_lane = (t4 & 1) ? sa8 : sa0;
                                sm12x_mma_m16n8k32_fp8_ue8m0(
                                    acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                    a0, a1, a2, a3, b0, b1, sa_lane, sa_lane, sb);
                            }
                        }
                    }
                };
                if (cnt <= 16) multiply(std::integral_constant<int, 1>{});
                else if (cnt <= 32) multiply(std::integral_constant<int, 2>{});
                else if (cnt <= 48) multiply(std::integral_constant<int, 3>{});
                else multiply(std::integral_constant<int, 4>{});
                __syncthreads();
            }

            const int col0 = wid * 8 + 2 * t4;
            const int glob_n0 = nt * BN_TILE + col0;
            // A wave has exactly one writer per (token, column). First
            // wave overwrites the scratch; the last adds this rank's FP32
            // shared expert exactly once before any transport conversion.
            auto emit = [&](int r, float x, float y) {
                if (r >= cnt) return;
                const int row = s_pair[r];
                auto* dst = reinterpret_cast<float2*>(
                    pair_out + row * SLAB + (glob_n0 - column_base));
                if constexpr (EP) {
                    // Full-I Linear returns BF16. Accumulate its rounded
                    // output in FP32. The CTA barrier after this traversal
                    // publishes these writes before the next tile reads.
                    const float2 prev = *dst;
                    *dst = make_float2(__fadd_rn(prev.x, gate_bf16(x)),
                                       __fadd_rn(prev.y, gate_bf16(y)));
                } else if constexpr (WAVE) {
                    if (wave) {
                        const float2 prev = __ldcg(dst);
                        x = __fadd_rn(prev.x, x);
                        y = __fadd_rn(prev.y, y);
                    }
                    if (wave == K - 1) {
                        auto* out = reinterpret_cast<float2*>(output + row * HIDDEN_DIM + glob_n0);
                        const float2 shared = *out;
                        x = __fadd_rn(x, shared.x);
                        y = __fadd_rn(y, shared.y);
                        if (output_bf16)
                            output_bf16[(row * HIDDEN_DIM + glob_n0) / 2] = __floats2bfloat162_rn(x, y);
                        else
                            *out = make_float2(x, y);
                    } else {
                        asm volatile("{ .reg .b64 p; createpolicy.fractional.L2::evict_last.b64 p, 1.0; "
                                     "st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, p; }"
                                     :: "l"(dst), "f"(x), "f"(y) : "memory");
                    }
                } else *dst = make_float2(x, y);
            };
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r0 = mt * 16 + gid;
                if (mt * 16 >= cnt) break;
                emit(r0, acc[mt][0], acc[mt][1]);
                emit(r0 + 8, acc[mt][2], acc[mt][3]);
            }
            __syncthreads();
        }
    }
}

// Narrow verify uses a fixed-capacity buffer (at most 64 rows). Its
// sorted pair IDs already encode ascending expert ordinals. The default
// shared-first mode is retained for the historical primitive tests.
template <int WIDTH = 0, bool DIRECT = false, bool SHARED_LAST = false>
__global__ void reduce_w2_slots(const float4* __restrict__ pairs,
                                float4* __restrict__ out, int rows, int K,
                                int columns, int column_base, __nv_bfloat162* tx = nullptr) {
    if constexpr (WIDTH > 0) {
        columns = WIDTH;
        K = MAX_TOPK_CAP;
    }
    const int vecs = columns / 4;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * vecs) return;
    const int row = i / vecs;
    const int col = i % vecs;
    const int dst = row * (HIDDEN_DIM / 4) + column_base / 4 + col;
    float4 sum = SHARED_LAST ? make_float4(0,0,0,0) : out[dst];
    #pragma unroll
    for (int k = 0; k < MAX_TOPK_CAP; ++k) {
        if (k >= K) break;
        const float4 v = pairs[(row * K + k) * vecs + col];
        sum.x = __fadd_rn(sum.x, v.x);
        sum.y = __fadd_rn(sum.y, v.y);
        sum.z = __fadd_rn(sum.z, v.z);
        sum.w = __fadd_rn(sum.w, v.w);
    }
    if constexpr (SHARED_LAST) {
        const float4 v = out[dst];
        sum.x = __fadd_rn(sum.x, v.x);
        sum.y = __fadd_rn(sum.y, v.y);
        sum.z = __fadd_rn(sum.z, v.z);
        sum.w = __fadd_rn(sum.w, v.w);
    }
    if constexpr (DIRECT) {
        // Preserve the FP32 sum and the single conversion in stage_tx_f32_to_bf16.
        tx[2 * dst] = __floats2bfloat162_rn(sum.x, sum.y);
        tx[2 * dst + 1] = __floats2bfloat162_rn(sum.z, sum.w);
    } else {
        out[dst] = sum;
    }
}

size_t smem_stage1(int tile_m) {
    if (tile_m == 128) {
        return (size_t)128 * 272 + 64 * 144 + 128 * 8 + 64 * 8 + 128 * 4 + 128 * 4; // 46,592 B
    }
    int kc = 128;
    int kbl = kc / 16;
    size_t A = (size_t)tile_m * (2 * kc + 16);
    size_t B = 128 * (kc + 16);
    size_t As = (size_t)tile_m * kbl;
    size_t Bs = 128 * kbl;
    size_t rows = (size_t)tile_m * 4;
    size_t w = (size_t)tile_m * 4;
    size_t y = (size_t)tile_m * BN_TILE * 4;
    size_t total = A + B + As + Bs + rows + w;
    return total > y ? total : y;
}

size_t smem_stage2(int tile_m, int inter_tp, bool single_tile = false) {
    int kc = (inter_tp == 576) ? 96 : 128;
    int scale_k2 = inter_tp / 32;
    int kbl = kc / 16;
    if (tile_m > 16) {
        size_t sc_all = single_tile ? 64 * (24 + 8) : ((64 * scale_k2 + 64 * kbl + 15) & ~15);
        const size_t blocks = single_tile ? 1 : 3;
        return blocks * 64 * (kc + 16) + 64 * (2 * kc + 16) + sc_all + 64 * 4;
    }
    size_t A = (size_t)tile_m * (2 * kc + 16);
    size_t B = 64 * (kc + 16);
    size_t sc = ((tile_m * kbl + 64 * kbl + 15) & ~15);
    size_t rows = (size_t)tile_m * 4;
    return A + B + sc + rows;
}

} // namespace

// Startup only, while the loader owns the mutable slab and before graph capture.
// Use 16 experts of temporary storage. A range miss leaves the whole layer intact.
template <int ITP>
static cudaError_t pack_routed_layers(ResidentModelWeights& model, cudaStream_t s,
                                      int layer_begin = 0, int layer_end = 0x7fffffff) {
    static_assert(ITP == 768 || ITP == 576 || ITP == MOE_INTER_DIM);
    constexpr int batch = 16, wbytes = ITP * (HIDDEN_DIM / 2), sbytes = wbytes / 16;
    constexpr int w2_chunks = ITP == MOE_INTER_DIM ? 9 : 3;
    constexpr int w2_scale_bytes = HIDDEN_DIM * w2_chunks * 4;
    constexpr int expert_cap = ITP == MOE_INTER_DIM ? MAX_EXPERTS_CAP / 4 : MAX_EXPERTS_CAP;
    static_assert(sbytes / 2 <= w2_scale_bytes && w2_scale_bytes <= sbytes);
    static_assert(batch * wbytes % (16 * 256) == 0 && batch * sbytes % (4 * 256) == 0);
    const char* hot_ov = std::getenv("DSV41_MTP_OVERLAY_HOT");
    const bool hot_mtp = (hot_ov && hot_ov[0]) && (layer_begin >= NUM_LAYERS);
    if (v2pc::load_mode() && !hot_mtp) {
        int packed = 0;
        for (int li = 0; li < TOTAL_LAYERS; ++li) {
            if (li < layer_begin || li >= layer_end) continue;
            auto& r = model.layers[li].moe.routed;
            int n = r.num_experts;
            if (n <= 0 || n > expert_cap || r.k_major || n % batch ||
                r.inter_dim != ITP || r.hidden_dim != HIDDEN_DIM) continue;
            char nm[64];
            std::snprintf(nm, sizeof(nm), "pack.scale3.L%02d", li);
            uint8_t f = 0;
            if (!v2pc::restore_host_region(nm, &f, 1)) continue;
            r.scale3 = (f != 0);
            r.k_major = true;
            ++packed;
        }
        fprintf(stderr, "[dsv41] FASTBOOT restored %d packed layer scale modes\n", packed);
        return cudaSuccess;
    }
    uint8_t* tmp = nullptr;
    const char* flag = std::getenv("DSV41_SCALE3");
    const bool try_codec = flag && flag[0] == '1' && !flag[1];
    constexpr size_t scratch = batch * (wbytes + w2_scale_bytes);
    constexpr size_t capacity = size_t(expert_cap) * (3u * sbytes + sizeof(unsigned));
    auto err = cudaMalloc(&tmp, scratch + (try_codec ? capacity : 0));
    if (err != cudaSuccess) return err;
    auto run = [&]() -> cudaError_t {
        int packed = 0, coded = 0;
        for (int li = 0; li < TOTAL_LAYERS; ++li) {
            if (li < layer_begin || li >= layer_end) continue;
            auto& layer = model.layers[li];
            auto& r = layer.moe.routed;
            int n = r.num_experts;
            if (n <= 0 || n > expert_cap || r.k_major || n % batch || r.inter_dim != ITP || r.hidden_dim != HIDDEN_DIM) continue;
            auto invalid = reinterpret_cast<int*>(tmp);
            auto ce = cudaMemsetAsync(invalid, 0, sizeof(int), s);
            if (ce != cudaSuccess) return ce;
            const uint8_t* weights[] = {r.w1_weight, r.w3_weight, r.w2_weight};
            const uint8_t* scales[] = {r.w1_scale, r.w3_scale, r.w2_scale};
            auto* encoded = tmp + scratch;
            bool use_codec = false;
            if (try_codec) {
                const size_t bytes = size_t(n) * sbytes;
                auto* next = reinterpret_cast<unsigned*>(encoded + 3 * bytes);
                // Zero-fill the escape padding and counters. A pathological
                // scale distribution may overrun an expert's *budget*. Such
                // a layer is left untouched until the fallback is chosen.
                ce = cudaMemsetAsync(encoded, 0, 3 * bytes + n * sizeof(unsigned), s);
                if (ce != cudaSuccess) return ce;
                auto process = [&](auto width, auto len, int m, bool verify) {
                    constexpr int rows = decltype(width)::value;
                    constexpr int count = decltype(len)::value;
                    static_assert(rows * count == sbytes && (batch * rows) % 256 == 0);
                    const int grid = n * rows / 256;
                    auto* z = encoded + m * bytes;
                    if (verify) verify_scale3<rows,count><<<grid,256,0,s>>>(scales[m],z,invalid);
                    else encode_scale3<rows,count><<<grid,256,0,s>>>(scales[m],z,next,invalid);
                    return cudaGetLastError();
                };
                for (int verify = 0; verify < 2; ++verify) {
                    for (int m = 0; m < 3; ++m) {
                        if (!verify && m) {
                            ce = cudaMemsetAsync(next, 0, n * sizeof(unsigned), s);
                            if (ce != cudaSuccess) return ce;
                        }
                        ce = m == 2
                            ? process(std::integral_constant<int,HIDDEN_DIM>{},
                                      std::integral_constant<int,ITP / 32>{}, m, verify)
                            : process(std::integral_constant<int,ITP>{},
                                      std::integral_constant<int,160>{}, m, verify);
                        if (ce != cudaSuccess) return ce;
                    }
                    int failed = 0;
                    ce = cudaMemcpyAsync(&failed, invalid, sizeof(int), cudaMemcpyDeviceToHost, s);
                    if (ce != cudaSuccess) return ce;
                    ce = cudaStreamSynchronize(s);
                    if (ce != cudaSuccess) return ce;
                    if (failed && verify) return cudaErrorInvalidValue;
                    if (failed) break;
                    if (verify) use_codec = true;
                }
            }
            if (!use_codec) {
                ce = cudaMemsetAsync(invalid, 0, sizeof(int), s);
                if (ce != cudaSuccess) return ce;
                for (const auto* z : scales) {
                    int count = n * sbytes / 4;
                    check_scale_bytes<<<count / 256, 256, 0, s>>>(
                        reinterpret_cast<const unsigned*>(z), count, invalid);
                    ce = cudaGetLastError();
                    if (ce != cudaSuccess) return ce;
                }
                int skip = 0;
                ce = cudaMemcpyAsync(&skip, invalid, sizeof(int), cudaMemcpyDeviceToHost, s);
                if (ce != cudaSuccess) return ce;
                ce = cudaStreamSynchronize(s);
                if (ce != cudaSuccess) return ce;
                if (skip) continue;
            }
            for (int m = 0; m < 3; ++m) {
                const int out_scales = m == 2 ? w2_scale_bytes : sbytes / 2;
                for (int e = 0; e < n; e += batch) {
                    auto w = const_cast<uint8_t*>(weights[m]) + e * wbytes;
                    auto z = const_cast<uint8_t*>(scales[m]);
                    auto reorder = [&](auto rows) {
                        constexpr int R = decltype(rows)::value;
                        constexpr int vectors = (R == HIDDEN_DIM && ITP == 576) ? 6 : 8;
                        constexpr int chunks = wbytes / R / (vectors * 16);
                        static_assert(chunks == (R == HIDDEN_DIM ? w2_chunks : 20));
                        reorder_routed<R, chunks, vectors><<<batch * wbytes / 16 / 256, 256, 0, s>>>(
                            reinterpret_cast<const uint4*>(w), z + e * sbytes,
                            reinterpret_cast<uint4*>(tmp),
                            reinterpret_cast<unsigned*>(tmp + batch * wbytes));
                    };
                    if (m == 2) reorder(std::integral_constant<int, HIDDEN_DIM>{});
                    else reorder(std::integral_constant<int, ITP>{});
                    ce = cudaGetLastError();
                    if (ce != cudaSuccess) return ce;
                    ce = cudaMemcpyAsync(w, tmp, batch * wbytes, cudaMemcpyDeviceToDevice, s);
                    if (ce != cudaSuccess) return ce;
                    if (use_codec) continue;
                    ce = cudaMemcpyAsync(z + e * out_scales, tmp + batch * wbytes,
                                         batch * out_scales, cudaMemcpyDeviceToDevice, s);
                    if (ce != cudaSuccess) return ce;
                }
            }
            if (use_codec) {
                for (int m = 0; m < 3; ++m) {
                    const size_t bytes = size_t(n) * sbytes;
                    ce = cudaMemcpyAsync(const_cast<uint8_t*>(scales[m]), encoded + m*bytes,
                                         bytes, cudaMemcpyDeviceToDevice, s);
                    if (ce != cudaSuccess) return ce;
                }
                ++coded;
            }
            r.scale3 = use_codec;
            r.k_major = true;
            ++packed;
            if (v2pc::record_mode()) {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "pack.scale3.L%02d", li);
                uint8_t f = use_codec ? 1 : 0;
                v2pc::record_host_copy_region(nm, &f, 1);
            }
        }
        if (try_codec) fprintf(stderr, "[dsv41] verified three-mode scales on %d of %d packed layers\n", coded, packed);
        fprintf(stderr, "[dsv41] packed %d routed layers in TP%d K-major order\n", packed, model.tp_size);
        return cudaStreamSynchronize(s);
    };
    err = run();
    auto cleanup = cudaFree(tmp);
    return err == cudaSuccess ? cleanup : err;
}

cudaError_t pack_tp3_routed(ResidentModelWeights& model, cudaStream_t s) {
    if (model.tp_size == 3) return pack_routed_layers<768>(model, s);
    if (model.tp_size == 4) {
        auto e = pack_routed_layers<576>(model, s);
        if (e != cudaSuccess) return e;
        for (const auto& layer : model.layers)
            if (layer.moe.routed.inter_dim == MOE_INTER_DIM)
                return pack_routed_layers<MOE_INTER_DIM>(model, s);
    }
    return cudaSuccess;
}

cudaError_t pack_tp3_routed_mtp(ResidentModelWeights& model, cudaStream_t s) {
    const int begin = NUM_LAYERS;
    const int end = TOTAL_LAYERS;
    if (end <= begin) return cudaSuccess;
    if (model.tp_size == 3) return pack_routed_layers<768>(model, s, begin, end);
    if (model.tp_size == 4) {
        auto e = pack_routed_layers<576>(model, s, begin, end);
        if (e != cudaSuccess) return e;
        for (int l = begin; l < end; ++l)
            if (model.layers[l].moe.routed.inter_dim == MOE_INTER_DIM)
                return pack_routed_layers<MOE_INTER_DIM>(model, s, l, l + 1);
    }
    return cudaSuccess;
}

static inline bool w70_par192_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W70_PAR192");
        if (e && *e) return std::atoi(e) != 0;
        const char* e67 = std::getenv("DSV41_W67_TOPK_PAR");
        if (e67 && *e67) return std::atoi(e67) != 0;
        return true;
    }();
    return on;
}

// Wave 70 (backport of Day-4 router_topk_plan_par192_w67): parallel <<<M, 192>>>
// 1-barrier 6-warp top-6 + last-CTA capture-safe Plan builder (M = 1..16, E = 384, K = 6).
// 0 route diffs, 0 plan diffs vs router_topk_and_plan_w66; STACK:0, LOCAL:0.
template <typename RouteOut>
__global__ __launch_bounds__(192)
void router_topk_plan_par192_w67(
        const float* __restrict__ logits,
        const float* __restrict__ bias,
        RouteOut* __restrict__ routes,
        v2_decode_moe::Plan* __restrict__ plan,
        int M, float routed_scale, int plan_w,
        int32_t* __restrict__ d_done) {
    constexpr int EC = 384;
    constexpr int NW = 6;
    constexpr int MaxPairsSmall = 16 * 6;
    constexpr int Classes = v2_decode_moe::MaxTileRows + 2;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float w_ky[NW][6];
    __shared__ float w_sc[NW][6];
    __shared__ int   w_e[NW][6];
    __shared__ int   s_last;

    if (m < M) {
        const int64_t row_off = (int64_t)m * EC;
        const int e0 = warp * 64 + lane;
        const int e1 = e0 + 32;
        const float z0 = logits[row_off + e0];
        const float z1 = logits[row_off + e1];
        const float sp0 = (z0 > 20.0f) ? z0 : log1pf(expf(z0));
        const float sp1 = (z1 > 20.0f) ? z1 : log1pf(expf(z1));
        const float sc0 = sqrtf(sp0);
        const float sc1 = sqrtf(sp1);
        float ky0 = sc0 + bias[e0];
        float ky1 = sc1 + bias[e1];

        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            float best = -INFINITY;
            int best_e = 0;
            if (ky0 > -INFINITY && (ky0 > best || (ky0 == best && e0 < best_e))) {
                best = ky0; best_e = e0;
            }
            if (ky1 > -INFINITY && (ky1 > best || (ky1 == best && e1 < best_e))) {
                best = ky1; best_e = e1;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, off);
                const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
            }
            float my_sc = 0.0f;
            if (e0 == best_e) { my_sc = sc0; ky0 = -INFINITY; }
            else if (e1 == best_e) { my_sc = sc1; ky1 = -INFINITY; }
            const float win_sc = __shfl_sync(0xffffffffu, my_sc, best_e & 31);
            if (lane == 0) {
                w_ky[warp][k] = best;
                w_sc[warp][k] = win_sc;
                w_e[warp][k] = best_e;
            }
        }
    }
    __syncthreads();

    if (m < M && warp == 0) {
        const int w0 = lane / 6, k0 = lane - w0 * 6;
        float k_a = w_ky[w0][k0];
        const float s_a = w_sc[w0][k0];
        const int e_a = w_e[w0][k0];
        float k_b = -INFINITY;
        float s_b = 0.0f;
        int e_b = EC;
        if (lane < 4) {
            const int idx = 32 + lane;
            const int w1 = idx / 6, k1 = idx - w1 * 6;
            k_b = w_ky[w1][k1];
            s_b = w_sc[w1][k1];
            e_b = w_e[w1][k1];
        }
        int ci[6];
        float cs[6];
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            float best = -INFINITY;
            int best_e = 0;
            if (k_a > -INFINITY && (k_a > best || (k_a == best && e_a < best_e))) {
                best = k_a; best_e = e_a;
            }
            if (k_b > -INFINITY && (k_b > best || (k_b == best && e_b < best_e))) {
                best = k_b; best_e = e_b;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, off);
                const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
            }
            float my_sc = 0.0f;
            int my_hit = 0;
            if (k_a > -INFINITY && e_a == best_e) { my_sc = s_a; k_a = -INFINITY; my_hit = 1; }
            else if (k_b > -INFINITY && e_b == best_e) { my_sc = s_b; k_b = -INFINITY; my_hit = 1; }
            const unsigned hmask = __ballot_sync(0xffffffffu, my_hit != 0);
            const int win_lane = hmask ? (__ffs(hmask) - 1) : 0;
            const float win_sc = __shfl_sync(0xffffffffu, my_sc, win_lane);
            ci[k] = best_e;
            cs[k] = win_sc;
        }
        if (lane == 0) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 6; ++k) sum += cs[k];
            const float inv = routed_scale / (sum + 1e-20f);
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int e = ci[k];
                int q = 0;
                #pragma unroll
                for (int j = 0; j < 6; ++j) q += (ci[j] < e);
                routes[m].ids[q] = e;
                routes[m].weights[q] = cs[k] * inv;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(d_done, 1);
        s_last = (prev == M - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    __shared__ int counts[EC];
    __shared__ int cursor[EC];
    __shared__ int warp_base_c[NW], warp_base_t[NW];
    __shared__ v2_decode_moe::Group sg[MaxPairsSmall];
    __shared__ int key_of[MaxPairsSmall];
    __shared__ int so[MaxPairsSmall];
    __shared__ int class_base[Classes];
    __shared__ int class_count[Classes];
    __shared__ int s_tiles, s_active;

    if (tid == 0) {
        *d_done = 0;
        s_tiles = 0;
        s_active = 0;
    }
    counts[tid] = 0;
    counts[tid + 192] = 0;
    if (tid < Classes) class_count[tid] = 0;
    __syncthreads();

    const int pairs = M * 6;
    if (tid < pairs) {
        const int t = tid / 6, j = tid - t * 6;
        const int e = __ldcg(&routes[t].ids[j]);
        if (e >= 0 && e < EC) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    const int e_lo = 2 * tid;
    const int e_hi = e_lo + 1;
    const int c0 = counts[e_lo];
    const int c1 = counts[e_hi];
    const int tc0 = v2_decode_plan_detail::tile_count_for(c0, plan_w);
    const int tc1 = v2_decode_plan_detail::tile_count_for(c1, plan_w);
    int ic = c0 + c1;
    int it = tc0 + tc1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int pc = __shfl_up_sync(0xffffffffu, ic, off);
        const int pt = __shfl_up_sync(0xffffffffu, it, off);
        if (lane >= off) { ic += pc; it += pt; }
    }
    if (lane == 31) { warp_base_c[warp] = ic; warp_base_t[warp] = it; }
    const unsigned nz0 = __ballot_sync(0xffffffffu, c0 > 0);
    const unsigned nz1 = __ballot_sync(0xffffffffu, c1 > 0);
    if (lane == 0 && (nz0 || nz1)) atomicAdd(&s_active, __popc(nz0) + __popc(nz1));
    __syncthreads();

    if (warp == 0) {
        int wc = lane < NW ? warp_base_c[lane] : 0;
        int wt = lane < NW ? warp_base_t[lane] : 0;
        const int vc = wc, vt = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int pc = __shfl_up_sync(0xffffffffu, wc, off);
            const int pt = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) { wc += pc; wt += pt; }
        }
        if (lane < NW) { warp_base_c[lane] = wc - vc; warp_base_t[lane] = wt - vt; }
        if (lane == NW - 1) s_tiles = wt;
    }
    __syncthreads();

    const int ps0 = warp_base_c[warp] + (ic - (c0 + c1));
    const int ts0 = warp_base_t[warp] + (it - (tc0 + tc1));
    cursor[e_lo] = ps0;
    cursor[e_hi] = ps0 + c0;
    {
        int at = ts0, off = ps0, rem = c0;
        while (rem > 0) {
            const int rw = v2_decode_plan_detail::split_rows(rem, plan_w);
            sg[at++] = {e_lo, off, rw, 0};
            off += rw; rem -= rw;
        }
        at = ts0 + tc0; off = ps0 + c0; rem = c1;
        while (rem > 0) {
            const int rw = v2_decode_plan_detail::split_rows(rem, plan_w);
            sg[at++] = {e_hi, off, rw, 0};
            off += rw; rem -= rw;
        }
    }
    __syncthreads();

    if (tid < pairs) {
        const int t = tid / 6, j = tid - t * 6;
        const int e = __ldcg(&routes[t].ids[j]);
        if (e >= 0 && e < EC) {
            const int slot = atomicAdd(&cursor[e], 1);
            plan->token[slot] = t;
            plan->route[slot] = __ldcg(&routes[t].weights[j]);
        }
    }
    const int tiles = s_tiles;
    if (tid < tiles) {
        const bool split = (tid && sg[tid].expert == sg[tid - 1].expert) ||
                           (tid + 1 < tiles && sg[tid].expert == sg[tid + 1].expert);
        const int key = split ? (v2_decode_moe::MaxTileRows + 1) : sg[tid].count;
        key_of[tid] = key;
        atomicAdd(&class_count[key], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int cum = 0;
        for (int k = Classes - 1; k >= 1; --k) { class_base[k] = cum; cum += class_count[k]; }
        plan->active = s_active;
        plan->tile_count = tiles;
        plan->max_tile_rows = plan_w;
    }
    __syncthreads();
    if (tid < tiles) {
        const int key = key_of[tid];
        int rank = 0;
        for (int j = 0; j < tid; ++j) rank += (key_of[j] == key);
        so[class_base[key] + rank] = tid;
        plan->groups[tid] = sg[tid];
    }
    __syncthreads();
    if (tid < tiles) plan->order[tid] = so[tid];
}

// Wave 70: Fused parallel <<<M, 192>>> Router TopK + HybridPlan builder for TC MoE
// (M = 1..64, E = 384, K = 6, t_tc in 2..8). Eliminates separate router_topk + 1-CTA
// k_build_hybrid_plan on Spark B=4/8; 0-ULP exact, STACK:0, LOCAL:0.
template <typename RouteOut>
__global__ __launch_bounds__(192)
void router_topk_hybrid_plan_par192_w70(
        const float* __restrict__ logits,
        const float* __restrict__ bias,
        RouteOut* __restrict__ routes,
        v2_decode_moe_tc::HybridPlan* __restrict__ hp,
        int M, int t_tc, float routed_scale,
        int32_t* __restrict__ d_done) {
    constexpr int EC = 384;
    constexpr int NW = 6;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float w_ky[NW][6];
    __shared__ float w_sc[NW][6];
    __shared__ int   w_e[NW][6];
    __shared__ int   s_last;

    if (m < M) {
        const int64_t row_off = (int64_t)m * EC;
        const int e0 = warp * 64 + lane;
        const int e1 = e0 + 32;
        const float z0 = logits[row_off + e0];
        const float z1 = logits[row_off + e1];
        const float sp0 = (z0 > 20.0f) ? z0 : log1pf(expf(z0));
        const float sp1 = (z1 > 20.0f) ? z1 : log1pf(expf(z1));
        const float sc0 = sqrtf(sp0);
        const float sc1 = sqrtf(sp1);
        float ky0 = sc0 + bias[e0];
        float ky1 = sc1 + bias[e1];

        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            float best = -INFINITY;
            int best_e = 0;
            if (ky0 > -INFINITY && (ky0 > best || (ky0 == best && e0 < best_e))) {
                best = ky0; best_e = e0;
            }
            if (ky1 > -INFINITY && (ky1 > best || (ky1 == best && e1 < best_e))) {
                best = ky1; best_e = e1;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, off);
                const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
            }
            float my_sc = 0.0f;
            if (e0 == best_e) { my_sc = sc0; ky0 = -INFINITY; }
            else if (e1 == best_e) { my_sc = sc1; ky1 = -INFINITY; }
            const float win_sc = __shfl_sync(0xffffffffu, my_sc, best_e & 31);
            if (lane == 0) {
                w_ky[warp][k] = best;
                w_sc[warp][k] = win_sc;
                w_e[warp][k] = best_e;
            }
        }
    }
    __syncthreads();

    if (m < M && warp == 0) {
        const int w0 = lane / 6, k0 = lane - w0 * 6;
        float k_a = w_ky[w0][k0];
        const float s_a = w_sc[w0][k0];
        const int e_a = w_e[w0][k0];
        float k_b = -INFINITY;
        float s_b = 0.0f;
        int e_b = EC;
        if (lane < 4) {
            const int idx = 32 + lane;
            const int w1 = idx / 6, k1 = idx - w1 * 6;
            k_b = w_ky[w1][k1];
            s_b = w_sc[w1][k1];
            e_b = w_e[w1][k1];
        }
        int ci[6];
        float cs[6];
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            float best = -INFINITY;
            int best_e = 0;
            if (k_a > -INFINITY && (k_a > best || (k_a == best && e_a < best_e))) {
                best = k_a; best_e = e_a;
            }
            if (k_b > -INFINITY && (k_b > best || (k_b == best && e_b < best_e))) {
                best = k_b; best_e = e_b;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, off);
                const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
            }
            float my_sc = 0.0f;
            int my_hit = 0;
            if (k_a > -INFINITY && e_a == best_e) { my_sc = s_a; k_a = -INFINITY; my_hit = 1; }
            else if (k_b > -INFINITY && e_b == best_e) { my_sc = s_b; k_b = -INFINITY; my_hit = 1; }
            const unsigned hmask = __ballot_sync(0xffffffffu, my_hit != 0);
            const int win_lane = hmask ? (__ffs(hmask) - 1) : 0;
            const float win_sc = __shfl_sync(0xffffffffu, my_sc, win_lane);
            ci[k] = best_e;
            cs[k] = win_sc;
        }
        if (lane == 0) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 6; ++k) sum += cs[k];
            const float inv = routed_scale / (sum + 1e-20f);
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int e = ci[k];
                int q = 0;
                #pragma unroll
                for (int j = 0; j < 6; ++j) q += (ci[j] < e);
                routes[m].ids[q] = e;
                routes[m].weights[q] = cs[k] * inv;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(d_done, 1);
        s_last = (prev == M - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    __shared__ int counts[EC];
    __shared__ int cursor[EC];
    __shared__ int wpos[NW], whot[NW], wcold[NW];
    __shared__ int s_hot, s_cold;

    if (tid == 0) {
        *d_done = 0;
        s_hot = 0;
        s_cold = 0;
    }
    counts[tid] = 0;
    counts[tid + 192] = 0;
    __syncthreads();

    const int pairs = M * 6;
    for (int p = tid; p < pairs; p += 192) {
        const int t = p / 6, j = p - t * 6;
        const int e = __ldcg(&routes[t].ids[j]);
        if (e >= 0 && e < EC) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    const int e_lo = 2 * tid;
    const int e_hi = e_lo + 1;
    const int c0 = counts[e_lo], c1 = counts[e_hi];
    const int vh0 = (c0 >= t_tc) ? 1 : 0, vh1 = (c1 >= t_tc) ? 1 : 0;
    const int vc0 = (c0 > 0 && c0 < t_tc) ? 1 : 0, vc1 = (c1 > 0 && c1 < t_tc) ? 1 : 0;
    int sp = c0 + c1, sh = vh0 + vh1, sc = vc0 + vc1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int ap = __shfl_up_sync(0xffffffffu, sp, off);
        const int ah = __shfl_up_sync(0xffffffffu, sh, off);
        const int ac = __shfl_up_sync(0xffffffffu, sc, off);
        if (lane >= off) { sp += ap; sh += ah; sc += ac; }
    }
    if (lane == 31) { wpos[warp] = sp; whot[warp] = sh; wcold[warp] = sc; }
    __syncthreads();
    if (warp == 0) {
        int wp = lane < NW ? wpos[lane] : 0;
        int wh = lane < NW ? whot[lane] : 0;
        int wc = lane < NW ? wcold[lane] : 0;
        const int op = wp, oh = wh, oc = wc;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int ap = __shfl_up_sync(0xffffffffu, wp, off);
            const int ah = __shfl_up_sync(0xffffffffu, wh, off);
            const int ac = __shfl_up_sync(0xffffffffu, wc, off);
            if (lane >= off) { wp += ap; wh += ah; wc += ac; }
        }
        if (lane < NW) { wpos[lane] = wp - op; whot[lane] = wh - oh; wcold[lane] = wc - oc; }
        if (lane == NW - 1) { s_hot = wh; s_cold = wc; }
    }
    __syncthreads();

    const int pe0 = wpos[warp] + (sp - (c0 + c1));
    const int he0 = whot[warp] + (sh - (vh0 + vh1));
    const int ce0 = wcold[warp] + (sc - (vc0 + vc1));
    cursor[e_lo] = pe0;
    cursor[e_hi] = pe0 + c0;
    auto emit_exp = [&](int e, int c, int pe, int he, int ce) {
        if (c > 0) {
            if (c >= t_tc) {
                hp->hot_expert[he] = e;
                hp->hot_begin[he] = pe;
                hp->hot_count_rows[he] = c;
            } else {
                hp->cold.groups[ce].expert = e;
                hp->cold.groups[ce].begin = pe;
                hp->cold.groups[ce].count = c;
                hp->cold.groups[ce].reserved = 0;
                hp->cold.order[ce] = ce;
            }
        }
    };
    emit_exp(e_lo, c0, pe0, he0, ce0);
    emit_exp(e_hi, c1, pe0 + c0, he0 + vh0, ce0 + vc0);
    __syncthreads();

    if (tid == 0) {
        hp->active_m = M;
        hp->hot_count = s_hot;
        hp->cold.tile_count = s_cold;
        hp->cold.active = s_cold;
        hp->cold.max_tile_rows = 8;
    }
    for (int p = tid; p < pairs; p += 192) {
        const int t = p / 6, j = p - t * 6;
        const int e = __ldcg(&routes[t].ids[j]);
        if (e >= 0 && e < EC) {
            const int slot = atomicAdd(&cursor[e], 1);
            hp->cold.token[slot] = t;
            hp->cold.route[slot] = __ldcg(&routes[t].weights[j]);
            hp->tok_slot[t * 6 + j] = slot;
            hp->slot_hot[slot] = (counts[e] >= t_tc) ? 1 : 0;
        }
    }
}

struct Mxfp4MoeWorkspace::Impl {
    int max_rows = 0;
    int route_rows = 0;
    int work_rows = 0;
    bool tight = false;
    size_t saved_bytes = 0;
    int tp_size = 3;
    int inter_tp = MOE_INTER_TP;
    int num_sms = 0;
    bool small_l2 = false;
    bool ep = false;
    bool w13_tp4 = false;
    // Dedicated sidecar scratch. Local routing for the next batch may
    // run concurrently with forward_tp3 for the current batch.
    float* d_route_logits = nullptr;
    W2Waves* d_waves = nullptr;
    float* d_logits = nullptr;
    int32_t* d_topk_idx = nullptr;
    float* d_topk_w = nullptr;
    int32_t* d_counts = nullptr;
    int32_t* d_offsets = nullptr;
    int32_t* d_cursor = nullptr;
    int32_t* d_sorted_row = nullptr;
    int32_t* d_sorted_pair = nullptr;
    float* d_w2_scratch = nullptr;
    float* d_sorted_w = nullptr;
    TileDesc* d_tile_list = nullptr;
    int32_t* d_total_chunks = nullptr;
    int32_t* d_task_counter = nullptr;
    int32_t* d_w70_tp_done = nullptr;

    uint8_t* d_x_fp8 = nullptr;
    uint8_t* d_x_scale = nullptr;
    uint8_t* d_inter_fp8 = nullptr;
    uint8_t* d_inter_scale = nullptr;

    float* d_shared_gate = nullptr;
    float* d_shared_up = nullptr;
    int decode_max_pairs = 0;

    size_t total_bytes = 0;
};

Mxfp4MoeWorkspace::Mxfp4MoeWorkspace() : impl_(nullptr), bytes_(0) {}

Mxfp4MoeWorkspace::~Mxfp4MoeWorkspace() { shutdown(); }

cudaError_t Mxfp4MoeWorkspace::init(int max_rows, int tp_size, bool v2_tight) {
    if (impl_) shutdown();
    if (max_rows <= 0 || max_rows > 32768 || (tp_size != 3 && tp_size != 4)) return cudaErrorInvalidValue;
    { cudaError_t ce = v2_dec_fp4::ensure_dec_fp4_attrs(); if (ce != cudaSuccess) return ce; }
    Impl* im = new Impl();
    im->max_rows = max_rows;
    im->tight = v2_tight && tp_size == 4;
    const V2RankMap rmap = im->tight ? v2_rank_map_from_env() : v2_rank_map_default();
    int local_cap = std::min(
        max_rows,
        rmap.balanced ? (((max_rows + 3) & ~3) / 4) : v2_rank_map_max_local_rows(rmap, (max_rows + 3) & ~3));
    local_cap = v2_prefill_buf_rows(local_cap);
    im->route_rows = im->tight ? std::min(max_rows, std::max(MAX_VERIFY_ROWS, local_cap)) : max_rows;
    im->work_rows = im->tight ? std::min(max_rows, MAX_VERIFY_ROWS) : max_rows;
    im->tp_size = tp_size;
    if (tp_size == 4) {
        const char* retain = std::getenv("DSV41_W13_TP4");
        im->w13_tp4 = retain && retain[0] == '1' && !retain[1];
    }
    im->inter_tp = tp_moe_inter(tp_size);
    const char* ep = std::getenv("DSV41_EP");
    im->ep = tp_size == 4 && ep && ep[0] == '1' && !ep[1];
    // Include the worst case where all six selected experts belong to
    // this rank. The drafter still uses the ordinary I-parallel width.
    const int inter_tp = im->ep ? MOE_INTER_DIM : im->inter_tp;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    im->num_sms = sms > 0 ? sms : 48;
    int l2_size = 0;
    cudaDeviceGetAttribute(&l2_size, cudaDevAttrL2CacheSize, 0);
    im->small_l2 = l2_size > 0 && l2_size <= 24 * 1024 * 1024;

    const int work_rows = im->work_rows;
    const int route_rows = im->route_rows;
    size_t max_pairs = (size_t)work_rows * MAX_TOPK_CAP;
    size_t bytes = 0;
    auto alloc = [&](void** p, size_t n) -> cudaError_t {
        cudaError_t e = cudaMalloc(p, n);
        if (e == cudaSuccess) bytes += n;
        return e;
    };
    cudaError_t err = cudaSuccess;
#define MOE_ALLOC(ptr, count, type) do { err = alloc((void**)&(ptr), (size_t)(count) * sizeof(type)); if (err != cudaSuccess) goto allocation_failed; } while (0)
    do {
        MOE_ALLOC(im->d_logits, (size_t)work_rows * MAX_EXPERTS_CAP, float);
        MOE_ALLOC(im->d_topk_idx, max_pairs, int32_t);
        MOE_ALLOC(im->d_topk_w, max_pairs, float);
        MOE_ALLOC(im->d_counts, MAX_EXPERTS_CAP, int32_t);
        MOE_ALLOC(im->d_offsets, MAX_EXPERTS_CAP + 1, int32_t);
        MOE_ALLOC(im->d_cursor, MAX_EXPERTS_CAP, int32_t);
        MOE_ALLOC(im->d_sorted_row, max_pairs, int32_t);
        MOE_ALLOC(im->d_sorted_w, max_pairs, float);
        MOE_ALLOC(im->d_tile_list, MAX_CHUNKS_CAP, TileDesc);
        MOE_ALLOC(im->d_total_chunks, 2, int32_t);
        MOE_ALLOC(im->d_task_counter, 1 + W2_MAX_SLICES, int32_t);
        MOE_ALLOC(im->d_w70_tp_done, 1, int32_t);
        MOE_ALLOC(im->d_sorted_pair, max_pairs, int32_t);
        const size_t decode_slots = (size_t)(max_rows < MAX_VERIFY_ROWS ? max_rows : MAX_VERIFY_ROWS) * MAX_TOPK_CAP * HIDDEN_DIM;
        // The shared expert has finished reading d_shared_gate before W2.
        // Even the widest band including counters fits in its 2*576 floats/row.
        static_assert(tp4_moe::queue_scratch_bytes(1,1024) <= 2*576*sizeof(float));
        if (tp_size == 4 && max_rows >= 512) {
            err = tp4_moe::configure<false,false>();
            if (err == cudaSuccess) err = tp4_moe::configure<true,false>();
            if (err == cudaSuccess) err = tp4_moe::configure<true,true>();
            if (err != cudaSuccess) goto allocation_failed;
        }
        const size_t prefill = std::min(size_t(max_rows) * W2_SLAB, size_t(3) << 20);
        MOE_ALLOC(im->d_w2_scratch, std::max(decode_slots, prefill), float);
        MOE_ALLOC(im->d_waves, 1, W2Waves);
        MOE_ALLOC(im->d_route_logits, size_t(route_rows) * MAX_EXPERTS_CAP, float);
        MOE_ALLOC(im->d_x_fp8, (size_t)work_rows * HIDDEN_DIM, uint8_t);
        MOE_ALLOC(im->d_x_scale, (size_t)work_rows * (HIDDEN_DIM / 32), uint8_t);
        MOE_ALLOC(im->d_inter_fp8, max_pairs * inter_tp, uint8_t);
        MOE_ALLOC(im->d_inter_scale, max_pairs * (inter_tp / 32), uint8_t);
        const size_t shared_gate_floats = std::max(
            (size_t)max_rows * 2 * inter_tp,
            (size_t)route_rows * 2 * MOE_INTER_DIM);
        MOE_ALLOC(im->d_shared_gate, shared_gate_floats, float);
        im->d_shared_up = nullptr;
        im->decode_max_pairs = (max_rows < MAX_VERIFY_ROWS ? max_rows : MAX_VERIFY_ROWS) * MAX_TOPK_CAP;
    } while (false);
#undef MOE_ALLOC

    if (err == cudaSuccess) {
        cudaMemset(im->d_counts, 0, MAX_EXPERTS_CAP * sizeof(int32_t));
        cudaMemset(im->d_task_counter, 0, (1 + W2_MAX_SLICES) * sizeof(int32_t));
        cudaMemset(im->d_w70_tp_done, 0, sizeof(int32_t));
        const size_t w2_bytes =
            std::max((size_t)(max_rows < MAX_VERIFY_ROWS ? max_rows : MAX_VERIFY_ROWS) *
                         MAX_TOPK_CAP * HIDDEN_DIM,
                     std::min(size_t(max_rows) * W2_SLAB, size_t(3) << 20)) * sizeof(float);
        warmup_router_cublas(im->d_w2_scratch, w2_bytes, im->d_logits, work_rows);
    }
allocation_failed:
    if (err != cudaSuccess) {
        impl_ = im;
        shutdown();
        return err;
    }
    cudaFuncSetAttribute(moe_stage1_kernel<64, 1, 768>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(moe_stage1_kernel<64, 1, 576>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(moe_stage2_prefill_expert_kernel<768>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(moe_stage2_prefill_expert_kernel<576>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(moe_stage1_kernel<64, 1, 768, true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(moe_stage1_kernel<64, 1, 576, true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    size_t base = sizeof(Impl);
    auto badd = [&](size_t count, size_t esz) { base += count * esz; };
    badd(size_t(max_rows) * MAX_EXPERTS_CAP, 4);
    badd(5 * size_t(max_rows) * MAX_TOPK_CAP, 4);
    badd(MAX_EXPERTS_CAP, 4); badd(MAX_EXPERTS_CAP + 1, 4); badd(MAX_EXPERTS_CAP, 4);
    badd(MAX_CHUNKS_CAP, sizeof(TileDesc)); badd(2, 4); badd(1 + W2_MAX_SLICES, 4);
    const size_t old_slots = (size_t)(max_rows < 64 ? max_rows : 64) * MAX_TOPK_CAP * HIDDEN_DIM;
    const size_t old_prefill = std::min(size_t(max_rows) * W2_SLAB, size_t(3) << 20);
    badd(std::max(old_slots, old_prefill), 4);
    badd(1, sizeof(W2Waves));
    badd(size_t(max_rows) * MAX_EXPERTS_CAP, 4);
    badd(size_t(max_rows) * HIDDEN_DIM, 1);
    badd(size_t(max_rows) * (HIDDEN_DIM / 32), 1);
    badd(size_t(max_rows) * MAX_TOPK_CAP * inter_tp, 1);
    badd(size_t(max_rows) * MAX_TOPK_CAP * (inter_tp / 32), 1);
    badd(size_t(max_rows) * 2 * inter_tp, 4);
    im->saved_bytes = im->tight && base > bytes ? base - bytes : 0;
    saved_ = im->saved_bytes;
    im->total_bytes = bytes;
    impl_ = im;
    bytes_ = bytes;
    if (im->tight) {
        fprintf(stderr, "[dsv41-v2] Mxfp4MoeWorkspace V2 tight: route_rows=%d work_rows=%d "
                "%.1f MiB (saved %.1f MiB)\n", route_rows, work_rows,
                double(bytes) / (1024.0 * 1024.0), double(im->saved_bytes) / (1024.0 * 1024.0));
    }
    return cudaSuccess;
}

void Mxfp4MoeWorkspace::shutdown() {
    if (!impl_) return;
    Impl* im = impl_;
    cudaFree(im->d_route_logits);
    cudaFree(im->d_waves);
    cudaFree(im->d_logits);
    cudaFree(im->d_topk_idx);
    cudaFree(im->d_topk_w);
    cudaFree(im->d_counts);
    cudaFree(im->d_offsets);
    cudaFree(im->d_cursor);
    cudaFree(im->d_sorted_row);
    cudaFree(im->d_sorted_pair);
    cudaFree(im->d_w2_scratch);
    cudaFree(im->d_sorted_w);
    cudaFree(im->d_tile_list);
    cudaFree(im->d_total_chunks);
    cudaFree(im->d_task_counter);
    cudaFree(im->d_w70_tp_done);
    cudaFree(im->d_x_fp8);
    cudaFree(im->d_x_scale);
    cudaFree(im->d_inter_fp8);
    cudaFree(im->d_inter_scale);
    cudaFree(im->d_shared_gate);
    cudaFree(im->d_shared_up);
    delete im;
    impl_ = nullptr;
    bytes_ = 0;
}

cudaError_t Mxfp4MoeWorkspace::route_sp(const __nv_bfloat16* x, const LayerMoeWeights& moe,
                                       void* local_routes, int rows, cudaStream_t s, int m_block,
                                       bool force_mma_split, void* opt_plan, int opt_plan_w) {
    if (!impl_ || rows < 0 || rows > impl_->route_rows) return cudaErrorInvalidValue;
    if (!rows) return cudaSuccess;
    const int E = moe.num_experts, K = moe.topk;
    if (!x || !local_routes || !moe.gate_weight || !moe.gate_bias ||
        E <= 0 || E > MAX_EXPERTS_CAP || K <= 0 || K > MAX_TOPK_CAP || K > E)
        return cudaErrorInvalidValue;
    auto* logits = impl_->d_route_logits;
    // Reproduce the M=1 router's lane-local FMA and warp reduction
    // order. These are independent width-8 row tiles, not split K.
    static const bool scalar_order = [] {
        const char* v = std::getenv("DSV41_W49_ROUTER");
        return v && std::atoi(v) != 0;
    }();
    if (scalar_order && m_block == 0 && rows <= MAX_VERIFY_ROWS && E <= 384 && K <= 6) {
        for (int i = 0; i < rows; i += 8) {
            const int count = std::min(8, rows - i);
            w22route::router_gemv_exact_staged_w22<8,256><<<E,256,0,s>>>(
                x + size_t(i) * HIDDEN_DIM, moe.gate_weight, logits + size_t(i) * E, count, E);
        }
        w22route::router_topk_decode_w22<128><<<rows,128,0,s>>>(
            logits, moe.gate_bias, reinterpret_cast<w22route::W22RouteRow*>(local_routes),
            rows, E, K, false);
        return cudaGetLastError();
    }
    const bool fast52 = w52_router_fast() && E == 384 && rows >= 1 && rows <= 64 && !force_mma_split;
    const bool fast = rows >= 8 && w50_router_fast();
    const bool fast_b1 = rows >= 1 && rows <= 7 && (w51_router_b1() || w50_router_fast());
    if (fast52) {
        static const bool bf16x_all = [] {
            const char* e = std::getenv("DSV41_W66_ROUTER_BF16X_ALL");
            return e && e[0] == '1' && !e[1];
        }();
        // Wave 69-A r5: on GB10 cold DRAM, cuBLAS (0.892-0.904 ms flat M=24..64) beats
        // BF16X-A5 for M>=28 (-0.114..-0.880 ms/40L), while BF16X-A5 wins M=1..24
        // (0.623-0.873 ms, -0.024..-0.139 ms). Setting DSV41_W69_ROUTER_BF16X_MAX_M=24
        // selects the exact globally optimal crossover across M=1..64.
        static const int bf16x_max_m = [] {
            const char* e = std::getenv("DSV41_W69_ROUTER_BF16X_MAX_M");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        const bool use_bf16x = moe.router_bf16x && moe.router_bf16x->valid() &&
            ((bf16x_max_m > 0)
                ? (rows <= bf16x_max_m)
                : (bf16x_all ||
                   (rows >= 4 && rows <= 32 && !(rows >= 24 && w52_router_cublas())) ||
                   (rows >= 49 && !w52_router_cublas())));
        if (use_bf16x) {
            cudaError_t ce = v2_router_bf16x::route_logits(x, *moe.router_bf16x, logits, rows, s);
            if (ce != cudaSuccess) return ce;
        } else if (rows == 1) {
            router_gemv_v8_exact_w51<1, 1, 5><<<E, 32, 0, s>>>(x, moe.gate_weight, logits, rows, E);
        } else if (rows <= 4) {
            router_gemv_v8_exact_w51<4, 4, 2><<<dim3(E / 4), 128, 0, s>>>(x, moe.gate_weight, logits, rows, E);
        } else if (rows >= 24 && w52_router_cublas()) {
            cudaError_t ce = launch_router_gemm_large(x, moe.gate_weight, logits, rows, E, s);
            if (ce != cudaSuccess) return ce;
        } else if (rows <= 16) {
            router_mma_epc8_ro_w52<1, 4><<<dim3(E / 8), 128, 0, s>>>(x, moe.gate_weight, logits, rows, E);
        } else if (rows <= 32) {
            router_mma_epc8_ro_w52<2, 4><<<dim3(E / 8), 128, 0, s>>>(x, moe.gate_weight, logits, rows, E);
        } else if (rows <= 48) {
            router_mma_epc8_ro_w52<3, 4><<<dim3(E / 8), 128, 0, s>>>(x, moe.gate_weight, logits, rows, E);
        } else {
            router_mma_epc8_ro_w52<4, 4><<<dim3(E / 8), 128, 0, s>>>(x, moe.gate_weight, logits, rows, E);
        }
    } else if (fast_b1 && E <= 384) {
        if (!force_mma_split && rows == 1) {
            router_gemv_v8_exact_w51<1, 1, 5><<<E, 32, 0, s>>>(x, moe.gate_weight, logits, rows, E);
        } else if (!force_mma_split && rows <= 4) {
            w22route::router_gemv_exact_staged_w22<4, 256><<<dim3(E), 256, 0, s>>>(x, moe.gate_weight, logits, rows, E);
        } else {
            router_mma_stream_epc4_w51<8><<<dim3((E + 3) / 4, 1), 256, 0, s>>>(
                x, moe.gate_weight, logits, rows, E);
        }
    } else if (fast && E == 384 && rows <= 32) {
        if (rows <= 16) router_mma_four<true><<<96, 128, 0, s>>>(x, moe.gate_weight, logits, rows);
        else router_mma_four<false><<<96, 64, 0, s>>>(x, moe.gate_weight, logits, rows);
    } else if (rows > MAX_VERIFY_ROWS) {
        cudaError_t e = cudaSuccess;
        if (m_block > 0) {
            for (int first = 0; first < rows && e == cudaSuccess; first += m_block) {
                const int cnt = rows - first < m_block ? rows - first : m_block;
                e = launch_router_gemm_large(x + (size_t)first * HIDDEN_DIM, moe.gate_weight,
                                             logits + (size_t)first * E, cnt, E, s);
            }
        } else {
            e = launch_router_gemm_large(x, moe.gate_weight, logits, rows, E, s);
        }
        if (e != cudaSuccess) return e;
    } else {
        // Verify-cut suffix graphs are keyed only by the kept width (cut),
        // while the full graph used the M>=5 router. Force the same M-invariant
        // router so kept rows keep bit-identical routing logits.
        launch_router_gemm_small(x, moe.gate_weight, logits, rows, E, s,
                                 force_mma_split && rows <= 16);
    }
    if (opt_plan != nullptr && opt_plan_w < 0 && rows >= 1 && rows <= 64 &&
        E == 384 && K == 6 && w70_par192_enabled() && impl_->d_w70_tp_done) {
        const int t_tc = -opt_plan_w;
        if (t_tc >= 2 && t_tc <= 8) {
            router_topk_hybrid_plan_par192_w70<<<rows, 192, 0, s>>>(
                logits, moe.gate_bias,
                reinterpret_cast<w22route::W22RouteRow*>(local_routes),
                reinterpret_cast<v2_decode_moe_tc::HybridPlan*>(opt_plan),
                rows, t_tc, ROUTED_SCALE_FACTOR, impl_->d_w70_tp_done);
            return cudaGetLastError();
        }
    }
    if (opt_plan != nullptr && rows >= 1 && rows <= 16 && E == 384 && K == 6 &&
        (opt_plan_w == 4 || opt_plan_w == 8) && w66_fuse_topk_plan_enabled()) {
        if (w70_par192_enabled() && impl_->d_w70_tp_done) {
            router_topk_plan_par192_w67<<<rows, 192, 0, s>>>(
                logits, moe.gate_bias,
                reinterpret_cast<w22route::W22RouteRow*>(local_routes),
                reinterpret_cast<v2_decode_moe::Plan*>(opt_plan),
                rows, ROUTED_SCALE_FACTOR, opt_plan_w, impl_->d_w70_tp_done);
            return cudaGetLastError();
        }
        router_topk_and_plan_w66<16, 16, false><<<1, 512, 0, s>>>(
            logits, moe.gate_bias,
            reinterpret_cast<w22route::W22RouteRow*>(local_routes),
            reinterpret_cast<v2_decode_moe::Plan*>(opt_plan),
            rows, E, K, ROUTED_SCALE_FACTOR, opt_plan_w);
        return cudaGetLastError();
    }
    if (rows <= 8 && E <= w22route::W22_MAX_EXPERTS_CAP &&
        K <= w22route::W22_MAX_TOPK_CAP) {
        w22route::router_topk_decode_w22<128><<<dim3(rows), 128, 0, s>>>(
            logits, moe.gate_bias,
            reinterpret_cast<w22route::W22RouteRow*>(local_routes), rows, E, K, false);
    } else if (fast) {
        router_topk_kernel<1><<<rows, 32, 0, s>>>(
            logits, moe.gate_bias, nullptr, nullptr, nullptr, rows, E, K,
            static_cast<RouteRow*>(local_routes));
    } else {
        router_topk_kernel<<<(rows + 3) / 4, 128, 0, s>>>(
            logits, moe.gate_bias, nullptr, nullptr, nullptr, rows, E, K,
            static_cast<RouteRow*>(local_routes));
    }
    return cudaGetLastError();
}

cudaError_t Mxfp4MoeWorkspace::forward_mtp(const __nv_bfloat16* x, const LayerMoeWeights& moe,
                                          Fp8GemmWorkspace& fp8, float* out, int rows, cudaStream_t s,
                                          bool shared_route, int slot_pool_rows) {
    return forward_tp3(x, moe, fp8, out, rows, s, nullptr, nullptr, 0, 0,
                       nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr, 0,
                       nullptr, shared_route && rows >= 2, nullptr, nullptr, nullptr,
                       slot_pool_rows);
}

// Wave 73-r43: Opt-in per-slot pooled MTP routing in batch draft (0=off [default],
// 3|4|5|6 = pooled top-K experts per slot; preserves exact per-row unpooled weights
// and 0-ULP lossless target verification).
static inline int w73_mtp_slot_pool_k() {
    static const int k = []() {
        const char* v = std::getenv("DSV41_W73_MTP_SLOT_POOL");
        if (!v || !*v) return 0;
        const int n = std::atoi(v);
        return (n >= 1 && n <= MAX_TOPK_CAP) ? n : 0;
    }();
    return k;
}

// Wave 73-r36 (Cut 2): Fast V2-style MTP MoE (E=128, K=3, I=576, M=1..48).
// Reads existing TP4 K-major (+ scale3 or nibble-packed) weights directly with
// zero SMEM-B staging in W13, zero atomic task queue, warp-private W2 staging,
// and direct BF16 fused-shared output (eliminating d_w2_scratch bounce,
// reduce_w2_slots, and k_w73_f32_to_bf16_vec4). Opt-in via DSV41_W73_MTP_V2_MOE
// (0=off [default], 1=M<=16, 2=M<=48). 0 spills, CUDA-Graph capture safe.
static inline int w73_mtp_v2_moe_mode() {
    static const int m = []() {
        const char* v = std::getenv("DSV41_W73_MTP_V2_MOE");
        return (v && *v) ? std::max(0, std::min(2, std::atoi(v))) : 0;
    }();
    return m;
}

__device__ __forceinline__ void w73_mtp_mma_bs(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
        uint32_t sa, uint32_t sb, int byte_id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
        "%14, {%15,%16}, %17, {%18,%19};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sa), "h"((uint16_t)byte_id), "h"((uint16_t)0),
          "r"(sb), "h"((uint16_t)byte_id), "h"((uint16_t)0));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sa; (void)sb; (void)byte_id;
#endif
}

__device__ __forceinline__ void w73_mtp_ld_v8_ef_256(const void* p, uint32_t v[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]),"=r"(v[4]),"=r"(v[5]),"=r"(v[6]),"=r"(v[7]) : "l"(p));
#else
    const uint4 a = __ldcs(reinterpret_cast<const uint4*>(p));
    const uint4 b = __ldcs(reinterpret_cast<const uint4*>(p) + 1);
    v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w;
#endif
}

__device__ __forceinline__ void w73_mtp_ld_v4_256(const void* p, uint4& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
#else
    v = __ldcs(reinterpret_cast<const uint4*>(p));
#endif
}

template <int SK, bool SCALE3>
__global__ __launch_bounds__(SK * 2 * 32, 2)
void mtp_w73_gu_mx_kernel(
        const uint8_t* __restrict__ x_fp8, const uint8_t* __restrict__ x_scale,
        const TileDesc* __restrict__ tile_list, const int32_t* __restrict__ total_chunks,
        const int32_t* __restrict__ sorted_row, const float* __restrict__ sorted_w,
        const uint8_t* __restrict__ w1_w, const uint8_t* __restrict__ w1_s,
        const uint8_t* __restrict__ w3_w, const uint8_t* __restrict__ w3_s,
        uint8_t* __restrict__ inter_fp8, uint8_t* __restrict__ inter_scale) {
    static_assert(20 % SK == 0);
    constexpr int I_TP = 576;
    constexpr int N_BLKS = I_TP / 32; // 18
    constexpr int CH_PER_W = 20 / SK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int is_up = (warp >= SK) ? 1 : 0;
    const int sk = warp - is_up * SK;
    const int g = lane >> 2, t = lane & 3;
    const int ntiles = *total_chunks;
    const int total = ntiles * N_BLKS;
    if (total == 0) return;

    __shared__ float s_part[2][SK][8][32];
    const uint8_t* w_base = is_up ? w3_w : w1_w;
    const uint8_t* s_base = is_up ? w3_s : w1_s;

    for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
        const int tidx = idx / N_BLKS, blk = idx - tidx * N_BLKS;
        const int n0 = blk * 32;
        const TileDesc td = tile_list[tidx];
        const int e = td.e, beg = td.pair_start, cnt = td.count;
        const uint8_t* we = w_base + (size_t)e * I_TP * 2560;
        const uint8_t* se = s_base + (size_t)e * I_TP * (SCALE3 ? 160 : 80);

        const int tok = sorted_row[beg + (g < cnt ? g : 0)];
        const uint8_t* xp = x_fp8 + (size_t)tok * HIDDEN_DIM;
        const uint8_t* xsp = x_scale + (size_t)tok * 160;

        const int s_row0 = n0 + g + (t & 1) * 8;
        const int s_row1 = s_row0 + 16;

        float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
        float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;

        const int ch_beg = sk * CH_PER_W;
        const int sh = (t & 1) << 4;
        for (int ch = ch_beg; ch < ch_beg + CH_PER_W; ++ch) {
            const uint8_t* wc = we + (size_t)ch * I_TP * 128 + (size_t)(n0 + g) * 128 + t * 32;
            const uint2 sb = __ldg(reinterpret_cast<const uint2*>(xsp + ch * 8));

            uint32_t w0[8], w1[8];
            w73_mtp_ld_v8_ef_256(wc, w0);
            w73_mtp_ld_v8_ef_256(wc + 8 * 128, w1);
            const uint2 sa0 = routed_w13_scales<I_TP, true, SCALE3>(se, s_row0, ch);
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int src_lane = (g << 2) | (kb >> 1);
                const uint8_t* xb = xp + ch * 256 + kb * 32 + t * 4;
                const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xb));
                const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xb + 16));
                const uint32_t v00 = __shfl_sync(0xffffffffu, (kb & 1) ? w0[4] : w0[0], src_lane);
                const uint32_t v01 = __shfl_sync(0xffffffffu, (kb & 1) ? w0[5] : w0[1], src_lane);
                const uint32_t v02 = __shfl_sync(0xffffffffu, (kb & 1) ? w0[6] : w0[2], src_lane);
                const uint32_t v03 = __shfl_sync(0xffffffffu, (kb & 1) ? w0[7] : w0[3], src_lane);
                const uint32_t v10 = __shfl_sync(0xffffffffu, (kb & 1) ? w1[4] : w1[0], src_lane);
                const uint32_t v11 = __shfl_sync(0xffffffffu, (kb & 1) ? w1[5] : w1[1], src_lane);
                const uint32_t v12 = __shfl_sync(0xffffffffu, (kb & 1) ? w1[6] : w1[2], src_lane);
                const uint32_t v13 = __shfl_sync(0xffffffffu, (kb & 1) ? w1[7] : w1[3], src_lane);
                w73_mtp_mma_bs(d00, d01, d02, d03,
                               expand_w13<true>(((t & 2) ? v01 : v00) >> sh),
                               expand_w13<true>(((t & 2) ? v11 : v10) >> sh),
                               expand_w13<true>(((t & 2) ? v03 : v02) >> sh),
                               expand_w13<true>(((t & 2) ? v13 : v12) >> sh),
                               b0, b1, (kb < 4) ? sa0.x : sa0.y, (kb < 4) ? sb.x : sb.y, kb & 3);
            }

            w73_mtp_ld_v8_ef_256(wc + 16 * 128, w0);
            w73_mtp_ld_v8_ef_256(wc + 24 * 128, w1);
            const uint2 sa1 = routed_w13_scales<I_TP, true, SCALE3>(se, s_row1, ch);
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int src_lane = (g << 2) | (kb >> 1);
                const uint8_t* xb = xp + ch * 256 + kb * 32 + t * 4;
                const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xb));
                const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xb + 16));
                const uint32_t v00 = __shfl_sync(0xffffffffu, (kb & 1) ? w0[4] : w0[0], src_lane);
                const uint32_t v01 = __shfl_sync(0xffffffffu, (kb & 1) ? w0[5] : w0[1], src_lane);
                const uint32_t v02 = __shfl_sync(0xffffffffu, (kb & 1) ? w0[6] : w0[2], src_lane);
                const uint32_t v03 = __shfl_sync(0xffffffffu, (kb & 1) ? w0[7] : w0[3], src_lane);
                const uint32_t v10 = __shfl_sync(0xffffffffu, (kb & 1) ? w1[4] : w1[0], src_lane);
                const uint32_t v11 = __shfl_sync(0xffffffffu, (kb & 1) ? w1[5] : w1[1], src_lane);
                const uint32_t v12 = __shfl_sync(0xffffffffu, (kb & 1) ? w1[6] : w1[2], src_lane);
                const uint32_t v13 = __shfl_sync(0xffffffffu, (kb & 1) ? w1[7] : w1[3], src_lane);
                w73_mtp_mma_bs(d10, d11, d12, d13,
                               expand_w13<true>(((t & 2) ? v01 : v00) >> sh),
                               expand_w13<true>(((t & 2) ? v11 : v10) >> sh),
                               expand_w13<true>(((t & 2) ? v03 : v02) >> sh),
                               expand_w13<true>(((t & 2) ? v13 : v12) >> sh),
                               b0, b1, (kb < 4) ? sa1.x : sa1.y, (kb < 4) ? sb.x : sb.y, kb & 3);
            }
        }
        if (cnt > 2 * t) {
            s_part[is_up][sk][2*t][g] = d00;    s_part[is_up][sk][2*t][g+8] = d02;
            s_part[is_up][sk][2*t][g+16] = d10; s_part[is_up][sk][2*t][g+24] = d12;
        }
        if (cnt > 2 * t + 1) {
            s_part[is_up][sk][2*t+1][g] = d01;    s_part[is_up][sk][2*t+1][g+8] = d03;
            s_part[is_up][sk][2*t+1][g+16] = d11; s_part[is_up][sk][2*t+1][g+24] = d13;
        }
        __syncthreads();
        if (warp == 0) {
            for (int r = 0; r < cnt; ++r) {
                float gv = 0.f, uv = 0.f;
                #pragma unroll
                for (int s = 0; s < SK; ++s) { gv += s_part[0][s][r][lane]; uv += s_part[1][s][r][lane]; }
                const float gf = fminf(gate_bf16(gv), SWIGLU_LIMIT);
                const float uf = fminf(fmaxf(gate_bf16(uv), -SWIGLU_LIMIT), SWIGLU_LIMIT);
                const float val = gate_bf16((gf / (1.0f + expf(-gf))) * uf * sorted_w[beg + r]);
                float mag = fabsf(val);
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, d));
                const uint8_t sc = quant_scale_u8(mag);
                inter_fp8[(size_t)(beg + r) * I_TP + n0 + lane] = f32_to_e4m3(val / ue8m0_to_float(sc));
                if (!lane) inter_scale[(size_t)(beg + r) * (I_TP / 32) + blk] = sc;
            }
        }
        if (idx + gridDim.x < total) __syncthreads();
    }
}

template <int WPC, int M_MAX, bool SCALE3, bool OutBf16>
__global__ __launch_bounds__(WPC * 32)
void mtp_w73_dn_mx_kernel(
        const uint8_t* __restrict__ inter_fp8, const uint8_t* __restrict__ inter_scale,
        const TileDesc* __restrict__ tile_list, const int32_t* __restrict__ total_chunks,
        const int32_t* __restrict__ sorted_row,
        const uint8_t* __restrict__ w2_w, const uint8_t* __restrict__ w2_s,
        float* __restrict__ shared_f32,
        __nv_bfloat16* __restrict__ out_bf16, int M) {
    constexpr int I_TP = 576;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * 16;
    const int ntiles = *total_chunks;
    const int s_row = n0 + g + (t & 1) * 8;

    __shared__ float s_sum[WPC][M_MAX][16];
    __shared__ uint32_t s_w[WPC][16][24];

    if (lane < 16) {
        #pragma unroll
        for (int r = 0; r < M_MAX; ++r) s_sum[warp][r][lane] = 0.f;
    }
    __syncwarp();

    for (int id = warp; id < ntiles; id += WPC) {
        const TileDesc td = tile_list[id];
        const int e = td.e, beg = td.pair_start, cnt = td.count;
        if (cnt <= 0) continue;
        const uint8_t* we = w2_w + (size_t)e * HIDDEN_DIM * 288;
        const uint8_t* se = w2_s + (size_t)e * HIDDEN_DIM * (SCALE3 ? 18 : 12);
        if ((lane & 7) == 0) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(we + (size_t)(1 * HIDDEN_DIM + n0) * 96 + lane * 32));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(we + (size_t)(2 * HIDDEN_DIM + n0) * 96 + lane * 32));
            if (id + WPC < ntiles) {
                const int en = tile_list[id + WPC].e;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(w2_w + (size_t)en * HIDDEN_DIM * 288 + (size_t)n0 * 96 + lane * 32));
            }
        }
        const int slot = beg + (g < cnt ? g : 0);
        const uint8_t* yp = inter_fp8 + (size_t)slot * I_TP;
        const uint8_t* ysp = inter_scale + (size_t)slot * 18;

        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        #pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            const uint8_t* wsrc_b = we + (size_t)(ch * HIDDEN_DIM + n0) * 96;
            uint32_t* wdst_u = &s_w[warp][0][0];
            uint32_t v8[8];
            uint4 v4;
            w73_mtp_ld_v8_ef_256(wsrc_b + lane * 32, v8);
            w73_mtp_ld_v4_256(wsrc_b + 1024 + lane * 16, v4);
            *reinterpret_cast<uint4*>(wdst_u + lane * 8)     = make_uint4(v8[0], v8[1], v8[2], v8[3]);
            *reinterpret_cast<uint4*>(wdst_u + lane * 8 + 4) = make_uint4(v8[4], v8[5], v8[6], v8[7]);
            reinterpret_cast<uint4*>(wdst_u)[64 + lane] = v4;
            __syncwarp();

            const uint2 sa = SCALE3
                ? read_scale3<HIDDEN_DIM, 18>(se, s_row, ch)
                : unpack_scales(se + (size_t)(s_row + ch * HIDDEN_DIM) * 4);
            const uint16_t* sp16 = reinterpret_cast<const uint16_t*>(ysp + ch * 6);
            const uint32_t sb0 = uint32_t(sp16[0]) | (uint32_t(sp16[1]) << 16);
            const uint32_t sb1 = uint32_t(sp16[2]);

            #pragma unroll
            for (int kb = 0; kb < 6; ++kb) {
                const int uo = kb * 4 + (t >> 1);
                const int sh = (t & 1) << 4;
                const uint32_t a0 = expand_w13<true>(s_w[warp][g][uo] >> sh);
                const uint32_t a1 = expand_w13<true>(s_w[warp][g + 8][uo] >> sh);
                const uint32_t a2 = expand_w13<true>(s_w[warp][g][uo + 2] >> sh);
                const uint32_t a3 = expand_w13<true>(s_w[warp][g + 8][uo + 2] >> sh);
                const uint8_t* yb = yp + ch * 192 + kb * 32 + t * 4;
                const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(yb));
                const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(yb + 16));
                w73_mtp_mma_bs(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                               kb < 4 ? sa.x : sa.y, kb < 4 ? sb0 : sb1, kb & 3);
            }
            __syncwarp();
        }
        if (2 * t < cnt) {
            const int tok = sorted_row[beg + 2 * t];
            s_sum[warp][tok][g] += d0;
            s_sum[warp][tok][g + 8] += d2;
        }
        if (2 * t + 1 < cnt) {
            const int tok = sorted_row[beg + 2 * t + 1];
            s_sum[warp][tok][g] += d1;
            s_sum[warp][tok][g + 8] += d3;
        }
    }
    if constexpr (WPC > 1) __syncthreads();
    if (warp != 0 || lane >= 16) return;
    for (int r = 0; r < M; ++r) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < WPC; ++w) acc += s_sum[w][r][lane];
        const size_t idx = (size_t)r * HIDDEN_DIM + n0 + lane;
        const float tot = __fadd_rn(acc, shared_f32 ? shared_f32[idx] : 0.f);
        if constexpr (OutBf16) out_bf16[idx] = __float2bfloat16_rn(tot);
        else                   shared_f32[idx] = tot;
    }
}

cudaError_t Mxfp4MoeWorkspace::forward_mtp_overlap(const __nv_bfloat16* x, const LayerMoeWeights& moe,
                                                   Fp8GemmWorkspace& fp8, float* out, int rows, cudaStream_t s,
                                                   cudaStream_t shared_stream, cudaEvent_t ev_fork,
                                                   cudaEvent_t ev_done, __nv_bfloat16* out_bf16,
                                                   int slot_pool_rows) {
    return forward_tp3(x, moe, fp8, out, rows, s, nullptr, out_bf16, 0, 0,
                       nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr, 0,
                       nullptr, false, shared_stream, ev_fork, ev_done, slot_pool_rows);
}

cudaError_t Mxfp4MoeWorkspace::forward_tp3(
    const __nv_bfloat16* x_norm,
    const LayerMoeWeights& moe,
    Fp8GemmWorkspace& fp8_ws,
    float* out_partial_f32,
    int M,
    cudaStream_t s,
    Tp3RdmaComm* w2_comm,
    __nv_bfloat16* out_partial_bf16,
    int router_rows, int router_skip,
    const uint8_t* input_fp8, const uint8_t* input_ue8m0, const void* routes,
    __nv_bfloat16* shared_out, bool shared_sp, cudaEvent_t routed_start, cudaEvent_t w2_start, int w2_band,
    const cudaEvent_t* w2_quarter_done, bool pool_mtp,
    cudaStream_t shared_stream, cudaEvent_t ev_shared_fork, cudaEvent_t ev_shared_done,
    int slot_pool_rows
) {
    // A direct verifier selects the narrow kernels. TP4 prefill may emit
    // BF16 for either gathered SP routes or internally routed inputs.
    const bool tp4_prefill = impl_ && impl_->tp_size == 4 && M >= 512 &&
        moe.routed.inter_dim == 576 && moe.num_experts == 384 && moe.topk == 6;
    if (pool_mtp && (M < 2 || M > DSPARK_MAX_DRAFT || routes || !x_norm ||
                     moe.num_experts != DSPARK_ROUTED_EXPERTS || moe.topk != DSPARK_TOPK_EXPERTS ||
                     moe.routed.inter_dim == MOE_INTER_DIM))
        return cudaErrorInvalidValue;
    if (w2_quarter_done && (!tp4_prefill || !out_partial_bf16 || (w2_band && w2_band != 256)))
        return cudaErrorInvalidValue;
    const bool verify_tx = out_partial_bf16 && !routes && !tp4_prefill;
    if (out_partial_bf16 && (w2_comm || (verify_tx && M > MAX_VERIFY_ROWS) ||
        out_partial_bf16 == reinterpret_cast<__nv_bfloat16*>(out_partial_f32)))
        return cudaErrorInvalidValue;
    if (!impl_) return cudaErrorInvalidValue;
    Impl* im = impl_;
    if (M <= 0) return cudaSuccess;
    if (M > im->work_rows || (w2_comm && !w2_comm->can_pipeline_w2(M)))
        return cudaErrorInvalidValue;
    if (!router_rows) router_rows = M;
    if (router_rows < M || router_rows > im->work_rows || router_skip != router_rows - M ||
        (router_skip && (verify_tx || wide_verify_dispatch))) return cudaErrorInvalidValue;
    int E = moe.num_experts;
    const bool ep = moe.routed.inter_dim == MOE_INTER_DIM;
    const int sp_k = w73_mtp_slot_pool_k();
    const bool use_slot_pool = !pool_mtp && sp_k > 0 && slot_pool_rows >= 2 &&
                               !ep && !tp4_prefill && !routes && !checkpoint_prefill &&
                               !wide_verify_dispatch &&
                               E == DSPARK_ROUTED_EXPERTS && moe.topk == DSPARK_TOPK_EXPERTS &&
                               M >= slot_pool_rows && M <= 64 &&
                               (M % slot_pool_rows) == 0 && (M / slot_pool_rows) <= 16;
    // The stock MTP router takes three experts per row. Pooling instead
    // reuses the same six experts across the parallel proposal block (or
    // sp_k pooled experts per batch slot when DSV41_W73_MTP_SLOT_POOL>0).
    const int K = pool_mtp ? TOPK_EXPERTS : (use_slot_pool ? sp_k : moe.topk);
    if (E <= 0 || E > MAX_EXPERTS_CAP || K <= 0 || K > MAX_TOPK_CAP || K > E) return cudaErrorInvalidValue;
    if (shared_sp && (!ep || !input_fp8 || !input_ue8m0 || !routes)) return cudaErrorInvalidValue;
    const int inter_tp = ep ? MOE_INTER_DIM : im->inter_tp;
    if (moe.routed.hidden_dim != HIDDEN_DIM || moe.routed.inter_dim != inter_tp ||
        (moe.routed.scale3 && !moe.routed.k_major) ||
        moe.shared_w13.rows != 2 * inter_tp || moe.shared_w13.cols != HIDDEN_DIM ||
        moe.shared_w2.rows != HIDDEN_DIM || moe.shared_w2.cols != inter_tp)
        return cudaErrorInvalidValue;
    if (ep) {
        const int local = moe.routed.num_experts;
        const int first = moe.routed.first_expert;
        if (!im->ep || !shared_out || w2_comm || out_partial_bf16 ||
            E != 384 || local != 96 || first < 0 || first > E-local || first % local)
            return cudaErrorInvalidValue;
    } else if (moe.routed.num_experts != E || moe.routed.first_expert || shared_out)
        return cudaErrorInvalidValue;
    int num_pairs = M * K;
    if (num_pairs > im->work_rows * MAX_TOPK_CAP) return cudaErrorInvalidValue;

    if ((!input_fp8 != !input_ue8m0) || (!x_norm && (!routes || !input_fp8)) ||
        !out_partial_f32 || (wide_verify_dispatch && M > MAX_VERIFY_ROWS))
        return cudaErrorInvalidValue;
    if (!input_fp8) {
        auto status = fp8_ws.quantize_act(x_norm, im->d_x_fp8, im->d_x_scale, M, HIDDEN_DIM, s);
        if (status != cudaSuccess) return status;
        input_fp8 = im->d_x_fp8;
        input_ue8m0 = im->d_x_scale;
    }
    // The active BF16 rows suffice now that the logit reduction is
    // independent of M. An SP caller supplies the exact same routes.
    if (checkpoint_prefill && ep && !routes) {
        auto* weights=reinterpret_cast<float*>(checkpoint_prefill->scratch);
        auto* activations=weights+E*HIDDEN_DIM;
        checkpoint_math::promote<<<E*HIDDEN_DIM/256,256,0,s>>>(moe.gate_weight,weights,E*HIDDEN_DIM);
        checkpoint_math::promote<<<M*HIDDEN_DIM/256,256,0,s>>>(x_norm,activations,M*HIDDEN_DIM);
        auto status=checkpoint_math::linear(fp8_ws.cublas(),activations,weights,im->d_logits,M,E,HIDDEN_DIM,s);
        if(status!=cudaSuccess) return status;
    } else if (!routes) launch_router_gemm_small(x_norm, moe.gate_weight, im->d_logits, M, E, s);
    static const bool mtp_tile16 = [] {
        const char* e = std::getenv("DSV41_MTP_TILE16");
        return e && e[0] == '1' && !e[1];
    }();
    const int mtp_v2_mode = w73_mtp_v2_moe_mode();
    const int mtp_v2_max_m = (mtp_v2_mode >= 2) ? 48 : ((mtp_v2_mode == 1) ? 16 : 0);
    const bool use_mtp_v2 = mtp_v2_max_m > 0 && !ep && !tp4_prefill && !routes &&
                            !checkpoint_prefill && !wide_verify_dispatch &&
                            E == DSPARK_ROUTED_EXPERTS &&
                            (K == DSPARK_TOPK_EXPERTS || use_slot_pool) &&
                            inter_tp == 576 && moe.routed.k_major &&
                            M >= 1 && M <= mtp_v2_max_m &&
                            num_pairs <= im->decode_max_pairs &&
                            !(reinterpret_cast<uintptr_t>(input_fp8) & 3u) &&
                            !(reinterpret_cast<uintptr_t>(input_ue8m0) & 7u);
    const bool force_mtp_t16 = (mtp_tile16 || use_slot_pool) && !ep && !tp4_prefill &&
                               (K == DSPARK_TOPK_EXPERTS || use_slot_pool) &&
                               num_pairs <= im->decode_max_pairs;
    int tile_m = use_mtp_v2 ? 8 : ((M <= 32 || wide_verify_dispatch || verify_tx || force_mtp_t16) ? 16 : 64);
    // Four 4096-row stripes bound the W2 list and give independent
    // column owners. W13 still sees each full local expert bucket.
    // Few rows leave the stripe worker serial over every active expert.
    // Instead, run the q-th smallest expert of every row in the q-th
    // launch. No row has two contributors in one launch. The stream
    // orders all FP32 writes, including when this rank owns no expert.
    const bool narrow = ep && tile_m==16 && num_pairs<=im->decode_max_pairs;
    const bool by_order = ep && !narrow && M > 1 && M <= 128;
    const int bands = by_order ? K : (M + 4095) / 4096;
    static_assert(96 + 4096 * MAX_TOPK_CAP / 64 <= WAVE_STRIDE);
    if (ep) {
        auto err = cudaMemsetAsync(im->d_waves, 0, sizeof(W2Waves), s);
        if (err != cudaSuccess) return err;
        if (!narrow) err = cudaMemsetAsync(out_partial_f32, 0, size_t(M) * HIDDEN_DIM * sizeof(float), s);
        if (err != cudaSuccess) return err;
        if (!routes) router_topk_kernel<<<(M + 3) / 4, 128, 0, s>>>(
            im->d_logits, moe.gate_bias, im->d_topk_idx, im->d_topk_w, nullptr, M, E, K, nullptr, checkpoint_prefill!=nullptr);
        const int blocks = (num_pairs + 255) / 256;
        const int local = moe.routed.num_experts;
        count_ep_stripes<<<blocks, 256, 0, s>>>(
            im->d_topk_idx, im->d_topk_w, static_cast<const RouteRow*>(routes),
            im->d_waves, im->d_counts, M, K, moe.routed.first_expert, local, bands, by_order);
        bucket_prefix_kernel<<<1, 512, 0, s>>>(
            im->d_counts, im->d_offsets, im->d_cursor, im->d_tile_list, im->d_total_chunks,
            im->d_task_counter, local, tile_m);
        bucket_scatter_kernel<true><<<blocks, 256, 0, s>>>(
            im->d_topk_idx, im->d_topk_w, im->d_offsets, im->d_sorted_pair,
            im->d_sorted_row, im->d_sorted_w, num_pairs, K, im->d_waves);
    } else if (!routes && use_slot_pool) {
        router_topk_bucket_small_kernel<MAX_VERIFY_ROWS, false, true><<<1, 512, 0, s>>>(
            im->d_logits, moe.gate_bias, im->d_tile_list, im->d_total_chunks,
            im->d_task_counter, im->d_sorted_pair, im->d_sorted_row, im->d_sorted_w,
            M, E, K, tile_m, slot_pool_rows);
    } else if (!routes && M <= 16) {
        auto select = pool_mtp ? router_topk_bucket_small_kernel<16,true>
                               : router_topk_bucket_small_kernel<16,false>;
        select<<<1, 512, 0, s>>>(
            im->d_logits, moe.gate_bias, im->d_tile_list, im->d_total_chunks,
            im->d_task_counter, im->d_sorted_pair, im->d_sorted_row, im->d_sorted_w,
            M, E, K, tile_m, 0);
    } else if (!routes && (tile_m == 16 || use_mtp_v2)) {
        router_topk_bucket_small_kernel<MAX_VERIFY_ROWS><<<1, 512, 0, s>>>(
            im->d_logits, moe.gate_bias, im->d_tile_list, im->d_total_chunks,
            im->d_task_counter, im->d_sorted_pair, im->d_sorted_row, im->d_sorted_w,
            M, E, K, tile_m);
    } else {
        if (!routes) router_topk_kernel<<<(M + 3) / 4, 128, 0, s>>>(
            im->d_logits, moe.gate_bias, im->d_topk_idx, im->d_topk_w, im->d_counts, M, E, K);
        const int blocks = (num_pairs + 255) / 256;
        auto status = cudaMemsetAsync(im->d_waves, 0, sizeof(W2Waves), s);
        if (status != cudaSuccess) return status;
        count_waves<<<blocks, 256, 0, s>>>(
            im->d_topk_idx, im->d_topk_w, static_cast<const RouteRow*>(routes),
            im->d_waves, im->d_counts, num_pairs, K);
        auto prefix = [&](auto dual) {
            bucket_prefix_kernel<decltype(dual)::value><<<1,512,0,s>>>(
                im->d_counts, im->d_offsets, im->d_cursor, im->d_tile_list, im->d_total_chunks,
                im->d_task_counter, E, tile_m);
        };
        if (tp4_prefill) prefix(std::true_type{});
        else prefix(std::false_type{});
        bucket_scatter_kernel<<<blocks, 256, 0, s>>>(
            im->d_topk_idx, im->d_topk_w, im->d_offsets, im->d_sorted_pair,
            im->d_sorted_row, im->d_sorted_w, num_pairs, K, im->d_waves);
    }

    const int rank = ep ? moe.routed.first_expert / moe.routed.num_experts : 0;
    const int shared_rows = shared_sp ? (M + 3 - rank) / 4 : M;
    const auto* sh_input = input_fp8;
    const auto* sh_scale = input_ue8m0;
    if (shared_sp && shared_rows) {
        ep_shared_input<<<(shared_rows * (HIDDEN_DIM / 16) + 255) / 256, 256, 0, s>>>(
            reinterpret_cast<const uint4*>(input_fp8), reinterpret_cast<const uint4*>(input_ue8m0),
            reinterpret_cast<uint4*>(im->d_x_fp8), reinterpret_cast<uint4*>(im->d_x_scale),
            shared_rows, rank);
        sh_input = im->d_x_fp8;
        sh_scale = im->d_x_scale;
    }
    auto* sh_fp8 = fp8_ws.act_fp8_buf();
    auto* sh_sc = fp8_ws.act_scale_buf();
    cudaError_t err = cudaSuccess;
    const bool use_mx_shared = !ep && !shared_sp && shared_rows == M &&
        M >= 1 && M <= 16 && !checkpoint_prefill && !wide_verify_dispatch &&
        moe.shared_w13_mx.weight && moe.shared_w13_mx.scale &&
        moe.shared_w2_mx.weight && moe.shared_w2_mx.scale &&
        moe.shared_w13_mx.rows == 2 * inter_tp &&
        moe.shared_w13_mx.cols == HIDDEN_DIM &&
        moe.shared_w2_mx.rows == HIDDEN_DIM &&
        moe.shared_w2_mx.cols == inter_tp;
    const bool use_dec_fp4_shared = !use_mx_shared && shared_rows > 0 && shared_rows <= 48 &&
        !checkpoint_prefill && moe.dec_fp4 && moe.dec_fp4->active &&
        moe.dec_fp4->shared_w13.weight && moe.dec_fp4->shared_w13.scale &&
        moe.dec_fp4->shared_w2.weight && moe.dec_fp4->shared_w2.scale &&
        moe.dec_fp4->shared_w13.layout == 1 && moe.dec_fp4->shared_w2.layout == 1;
    // Wave 20-B / Wave 66: fork the replicated shared expert onto a side stream while the
    // main stream runs routed MoE (W13 + W2). Bit-identical to the serial schedule; extended to M<=64.
    const bool overlap_shared = shared_stream && ev_shared_fork && ev_shared_done &&
        !ep && !shared_sp && !tp4_prefill && !checkpoint_prefill && !wide_verify_dispatch &&
        shared_rows > 0 && shared_rows == M && M <= 64 && !routes;
    auto launch_shared = [&](cudaStream_t sh_s) -> cudaError_t {
        if (shared_rows && use_mx_shared) {
            cudaError_t e = mxfp4_draft::gemm_f32_out(x_norm, moe.shared_w13_mx,
                                                      im->d_shared_gate, shared_rows, sh_s);
            if (e != cudaSuccess) return e;
            return mxfp4_draft::gemm_swiglu_f32_out(im->d_shared_gate, moe.shared_w2_mx,
                                                    out_partial_f32, shared_rows, inter_tp, sh_s);
        }
        if (shared_rows) {
            cudaError_t e = use_dec_fp4_shared
                ? v2_dec_fp4::dec_fp4_gemm_prequant_f32_out(moe.dec_fp4->shared_w13, sh_input, sh_scale,
                                                            im->d_shared_gate, shared_rows, 1, sh_s)
                : fp8_ws.gemm_prequant_f32_out(sh_input, sh_scale, moe.shared_w13,
                                               im->d_shared_gate, shared_rows, sh_s);
            if (e != cudaSuccess) return e;
            const int sh_groups = shared_rows * (inter_tp / 32);
            shared_swiglu_quant_fp8_kernel<<<(sh_groups + 7) / 8, 256, 0, sh_s>>>(
                im->d_shared_gate, sh_fp8, sh_sc, shared_rows, inter_tp, checkpoint_prefill!=nullptr);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            if (use_dec_fp4_shared && M <= 48)
                return v2_dec_fp4::dec_fp4_gemm_prequant_f32_out(moe.dec_fp4->shared_w2, sh_fp8, sh_sc,
                                                                 out_partial_f32, M, 1, sh_s);
            return fp8_ws.gemm_prequant_f32_out(sh_fp8, sh_sc, moe.shared_w2, out_partial_f32, M, sh_s);
        }
        return cudaSuccess;
    };
    if (overlap_shared) {
        err = cudaEventRecord(ev_shared_fork, s);
        if (err != cudaSuccess) return err;
        err = cudaStreamWaitEvent(shared_stream, ev_shared_fork, 0);
        if (err != cudaSuccess) return err;
        err = launch_shared(shared_stream);
        if (err != cudaSuccess) return err;
        err = cudaEventRecord(ev_shared_done, shared_stream);
        if (err != cudaSuccess) return err;
    }
    if (!overlap_shared) {
        if (shared_rows && use_mx_shared) {
            err = mxfp4_draft::gemm_f32_out(x_norm, moe.shared_w13_mx,
                                            im->d_shared_gate, shared_rows, s);
            if (err != cudaSuccess) return err;
            err = mxfp4_draft::gemm_swiglu_f32_out(im->d_shared_gate, moe.shared_w2_mx,
                                                   out_partial_f32, shared_rows, inter_tp, s);
            if (err != cudaSuccess) return err;
        } else if (shared_rows) {
            if (use_dec_fp4_shared)
                err = v2_dec_fp4::dec_fp4_gemm_prequant_f32_out(moe.dec_fp4->shared_w13, sh_input, sh_scale,
                                                                im->d_shared_gate, shared_rows, 1, s);
            else
                err = fp8_ws.gemm_prequant_f32_out(sh_input, sh_scale, moe.shared_w13,
                                                   im->d_shared_gate, shared_rows, s);
            if (err != cudaSuccess) return err;
            const int sh_groups = shared_rows * (inter_tp / 32);
            shared_swiglu_quant_fp8_kernel<<<(sh_groups + 7) / 8, 256, 0, s>>>(
                im->d_shared_gate, sh_fp8, sh_sc, shared_rows, inter_tp, checkpoint_prefill!=nullptr);
        }
    }
    if (ep) {
        // Consume the replicated expert separately after summing all
        // routed ranks. Its W13 scratch can now hold the compact BF16 W2.
        static_assert(2 * MOE_INTER_DIM * sizeof(float) >= HIDDEN_DIM * sizeof(__nv_bfloat16));
        if (shared_rows) {
            auto* dest = shared_sp ? reinterpret_cast<__nv_bfloat16*>(im->d_shared_gate) : shared_out;
            err = fp8_ws.gemm_prequant_bf16_out(sh_fp8, sh_sc, moe.shared_w2, dest, shared_rows, s);
            if (err != cudaSuccess) return err;
            if (shared_sp) {
                ep_shared_result<<<(shared_rows * (HIDDEN_DIM / 8) + 255) / 256, 256, 0, s>>>(
                    reinterpret_cast<const uint4*>(dest), reinterpret_cast<uint4*>(shared_out),
                    shared_rows, rank);
            }
        }
        auto launch_ep = [&](auto layout) {
            constexpr bool packed = decltype(layout)::value != 0;
            constexpr bool codec = decltype(layout)::value == 2;
            auto launch_ep_w13 = [&](auto rows) {
                constexpr int tile = decltype(rows)::value;
                constexpr bool large = tile == 64;
                const int grid = im->num_sms * (large ? 2 : 4);
                if constexpr (packed) {
                    ep_warp<tile,codec><<<grid,256,tile*280,s>>>(
                        input_fp8, input_ue8m0, im->d_tile_list, im->d_total_chunks,
                        im->d_sorted_row, im->d_sorted_w,
                        moe.routed.w1_weight, moe.routed.w1_scale,
                        moe.routed.w3_weight, moe.routed.w3_scale,
                        im->d_inter_fp8, im->d_inter_scale, checkpoint_prefill!=nullptr);
                } else moe_stage1_kernel<tile, 1, MOE_INTER_DIM, large, packed, large, codec>
                    <<<grid, 256, smem_stage1(tile), s>>>(
                        input_fp8, input_ue8m0, im->d_tile_list, im->d_total_chunks,
                        im->d_sorted_row, im->d_sorted_w,
                        moe.routed.w1_weight, moe.routed.w1_scale,
                        moe.routed.w3_weight, moe.routed.w3_scale,
                        im->d_inter_fp8, im->d_inter_scale, nullptr, nullptr,
                        num_pairs, im->d_task_counter, checkpoint_prefill!=nullptr);
            };
            if (tile_m == 16) launch_ep_w13(std::integral_constant<int,16>{});
            else launch_ep_w13(std::integral_constant<int,64>{});
            if (narrow) {
                if constexpr(packed) {
                    ep_warp<16,codec,true><<<im->num_sms*4,256,16*280,s>>>(
                        im->d_inter_fp8,im->d_inter_scale,im->d_tile_list,im->d_total_chunks,
                        im->d_sorted_pair,nullptr,moe.routed.w2_weight,moe.routed.w2_scale,
                        moe.routed.w2_weight,moe.routed.w2_scale,nullptr,nullptr,false,im->d_w2_scratch);
                } else moe_stage2_kernel<16,MOE_INTER_DIM,packed,codec>
                    <<<im->num_sms*4,256,smem_stage2(16,MOE_INTER_DIM),s>>>(
                        im->d_inter_fp8, im->d_inter_scale, im->d_tile_list, im->d_total_chunks,
                        im->d_sorted_pair, moe.routed.w2_weight, moe.routed.w2_scale,
                        im->d_w2_scratch, im->d_task_counter+1);
                collect_ep_narrow<<<M*(HIDDEN_DIM/4)/256,256,0,s>>>(
                    im->d_topk_idx,reinterpret_cast<const float4*>(im->d_w2_scratch),
                    reinterpret_cast<float4*>(out_partial_f32),K);
                return;
            }
            const int local = moe.routed.num_experts;
            w2_wave_tiles<<<bands, MAX_EXPERTS_CAP, 0, s>>>(
                im->d_waves, im->d_offsets, im->d_tile_list, local);
            // K=2304 has nine 256-input stages, each with eight scale bytes.
            constexpr size_t bytes = 64 * (144 + 272 + 72 + 8 + 4);
            const dim3 grid = by_order ? dim3(im->num_sms * 3) : dim3(S2_N_TILES, bands);
            for (int q = 0; q < (by_order ? K : 1); ++q) {
                if constexpr(packed) {
                    ep_warp<64,codec,true><<<grid,256,64*280,s>>>(
                        im->d_inter_fp8,im->d_inter_scale,im->d_tile_list+q*WAVE_STRIDE,im->d_waves->size+q,
                        im->d_sorted_row,nullptr,moe.routed.w2_weight,moe.routed.w2_scale,
                        moe.routed.w2_weight,moe.routed.w2_scale,nullptr,nullptr,false,out_partial_f32,by_order);
                } else moe_stage2_prefill_expert_kernel<MOE_INTER_DIM, HIDDEN_DIM, packed, true, true, codec>
                    <<<grid, 256, bytes, s>>>(
                        im->d_inter_fp8, im->d_inter_scale, im->d_offsets,
                        im->d_sorted_row, moe.routed.w2_weight, moe.routed.w2_scale,
                        out_partial_f32, local, 0, im->d_tile_list + q * WAVE_STRIDE,
                        im->d_waves->size + q, nullptr, nullptr, 0, K, by_order);
            }
        };
        if (moe.routed.scale3) launch_ep(std::integral_constant<int,2>{});
        else if (moe.routed.k_major) launch_ep(std::integral_constant<int,1>{});
        else launch_ep(std::integral_constant<int,0>{});
        return cudaGetLastError();
    }
    if (!use_mx_shared && !overlap_shared) {
        if (use_dec_fp4_shared && M <= 16)
            err = v2_dec_fp4::dec_fp4_gemm_prequant_f32_out(moe.dec_fp4->shared_w2, sh_fp8, sh_sc, out_partial_f32, M, 1, s);
        else
            err = fp8_ws.gemm_prequant_f32_out(sh_fp8, sh_sc, moe.shared_w2, out_partial_f32, M, s);
        if (err != cudaSuccess) return err;
    }

    if (tp4_prefill) {
        if (routed_start && (err = cudaEventRecord(routed_start,s)) != cudaSuccess) return err;
        const auto& r = moe.routed;
        auto launch = [&](auto layout) -> cudaError_t {
            constexpr bool packed = decltype(layout)::value != 0;
            constexpr bool codec = decltype(layout)::value == 2;
            constexpr int smem = 2 * tp4_moe::detail::stage_size<64>;
            const int upper = E + (num_pairs + 63) / 64;
            tp4_moe::detail::w13<64,packed,codec><<<upper*6,192,smem,s>>>(
                input_fp8, input_ue8m0, im->d_tile_list, im->d_total_chunks,
                im->d_sorted_row, im->d_sorted_w, r.w1_weight, r.w1_scale,
                r.w3_weight, r.w3_scale, im->d_inter_fp8, im->d_inter_scale);
            auto status = cudaGetLastError();
            if (status != cudaSuccess) return status;
            if (w2_start && (status = cudaEventRecord(w2_start,s)) != cudaSuccess) return status;
            return tp4_moe::launch_tp4_w2_slotless<packed,codec>(
                im->d_inter_fp8, im->d_inter_scale, r.w2_weight, r.w2_scale,
                im->d_tile_list + W2_TILE_BASE, im->d_total_chunks + 1, M,
                im->d_sorted_pair, out_partial_f32, im->d_shared_gate, out_partial_bf16, s, w2_band, w2_quarter_done);
        };
        err = r.scale3 ? launch(std::integral_constant<int,2>{})
                       : r.k_major ? launch(std::true_type{}) : launch(std::false_type{});
        // A queued band can cross a slab boundary. Release slabs only
        // after their final stores. SP uses its own BF16 reduce-scatter.
        if (w2_comm)
            for (int i=0; i<W2_SLICES && err==cudaSuccess; ++i)
                err = w2_comm->submit_w2(out_partial_f32,M,i,s);
        return err;
    }

    if (use_mtp_v2) {
        const auto& r = moe.routed;
        const int gu_grid = im->num_sms * 4;
        auto run_mtp_v2 = [&](auto sc3_tag) -> cudaError_t {
            constexpr bool SC3 = decltype(sc3_tag)::value;
            mtp_w73_gu_mx_kernel<5, SC3><<<gu_grid, 5 * 2 * 32, 0, s>>>(
                input_fp8, input_ue8m0, im->d_tile_list, im->d_total_chunks,
                im->d_sorted_row, im->d_sorted_w,
                r.w1_weight, r.w1_scale, r.w3_weight, r.w3_scale,
                im->d_inter_fp8, im->d_inter_scale);
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) return ce;
            if (overlap_shared) {
                ce = cudaStreamWaitEvent(s, ev_shared_done, 0);
                if (ce != cudaSuccess) return ce;
            }
            auto run_dn = [&](auto mmax_tag, auto bf_tag) -> cudaError_t {
                constexpr int MM = decltype(mmax_tag)::value;
                constexpr bool BF = decltype(bf_tag)::value;
                mtp_w73_dn_mx_kernel<4, MM, SC3, BF><<<HIDDEN_DIM / 16, 4 * 32, 0, s>>>(
                    im->d_inter_fp8, im->d_inter_scale, im->d_tile_list, im->d_total_chunks,
                    im->d_sorted_row, r.w2_weight, r.w2_scale,
                    out_partial_f32, out_partial_bf16, M);
                return cudaGetLastError();
            };
            if (out_partial_bf16) {
                if (M <= 16)      return run_dn(std::integral_constant<int, 16>{}, std::true_type{});
                else if (M <= 32) return run_dn(std::integral_constant<int, 32>{}, std::true_type{});
                else              return run_dn(std::integral_constant<int, 48>{}, std::true_type{});
            } else {
                if (M <= 16)      return run_dn(std::integral_constant<int, 16>{}, std::false_type{});
                else if (M <= 32) return run_dn(std::integral_constant<int, 32>{}, std::false_type{});
                else              return run_dn(std::integral_constant<int, 48>{}, std::false_type{});
            }
        };
        return r.scale3 ? run_mtp_v2(std::true_type{}) : run_mtp_v2(std::false_type{});
    }

    int max_chunks_upper;
    if (tile_m == 16) {
        max_chunks_upper = (E < num_pairs) ? E : num_pairs;
        if (max_chunks_upper < 1) max_chunks_upper = 1;
    } else {
        max_chunks_upper = E + (num_pairs + tile_m - 1) / tile_m + 2;
    }
    if (max_chunks_upper > MAX_CHUNKS_CAP) max_chunks_upper = MAX_CHUNKS_CAP;

    size_t sm1 = smem_stage1(tile_m);
    size_t sm2 = smem_stage2(tile_m, inter_tp);
    int bps1 = (int)(100 * 1024 / (sm1 + 256));
    int bps2 = (int)(100 * 1024 / (sm2 + 256));
    if (bps1 > 4) bps1 = 4;
    if (bps2 > 6) bps2 = 6;
    if (bps1 < 1) bps1 = 1;
    if (bps2 < 1) bps2 = 1;
    int grid_cap1 = im->num_sms * bps1;
    int grid_cap2 = im->num_sms * bps2;
    const int s1_ntiles = inter_tp / BN_TILE;

    auto gather = [&](int columns, int column_base) {
        reduce_w2_slots<0, false, true><<<(M * (columns / 4) + 255) / 256, 256, 0, s>>>(
            reinterpret_cast<const float4*>(im->d_w2_scratch),
            reinterpret_cast<float4*>(out_partial_f32), M, K, columns, column_base);
    };
    auto launch_for_inter = [&](auto tag, auto layout) -> cudaError_t {
        constexpr bool packed = decltype(layout)::value != 0;
        constexpr bool scale3 = int(decltype(layout)::value) == 2;
        constexpr int ITP = decltype(tag)::value;
        if (tile_m == 16) {
            int s1_tasks_upper = max_chunks_upper * s1_ntiles;
            int grid1 = s1_tasks_upper < grid_cap1 ? s1_tasks_upper : grid_cap1;
            if (grid1 < 1) grid1 = 1;
            if (num_pairs > im->decode_max_pairs) return cudaErrorInvalidValue;
            moe_stage1_kernel<16, 1, ITP, false, packed, false, scale3><<<grid1, 256, sm1, s>>>(
                input_fp8, input_ue8m0, im->d_tile_list, im->d_total_chunks,
                im->d_sorted_row, im->d_sorted_w,
                moe.routed.w1_weight, moe.routed.w1_scale,
                moe.routed.w3_weight, moe.routed.w3_scale,
                im->d_inter_fp8, im->d_inter_scale,
                nullptr, nullptr, num_pairs, im->d_task_counter);
            int s2_tasks_upper = max_chunks_upper * S2_N_TILES;
            int grid2 = s2_tasks_upper < grid_cap2 ? s2_tasks_upper : grid_cap2;
            if (grid2 < 1) grid2 = 1;
            moe_stage2_kernel<16, ITP, packed, scale3><<<grid2, 256, sm2, s>>>(
                im->d_inter_fp8, im->d_inter_scale, im->d_tile_list, im->d_total_chunks,
                im->d_sorted_pair, moe.routed.w2_weight, moe.routed.w2_scale,
                im->d_w2_scratch, im->d_task_counter + 1);
            if (overlap_shared) {
                // Shared expert result in out_partial_f32 must be visible to the
                // gather (SHARED_LAST reads out[dst] and adds the routed slots).
                err = cudaStreamWaitEvent(s, ev_shared_done, 0);
                if (err != cudaSuccess) return err;
            }
            if (out_partial_bf16) {
                reduce_w2_slots<0, true, true><<<(M * (HIDDEN_DIM / 4) + 255) / 256, 256, 0, s>>>(
                    reinterpret_cast<const float4*>(im->d_w2_scratch),
                    reinterpret_cast<float4*>(out_partial_f32), M, K, HIDDEN_DIM, 0,
                    reinterpret_cast<__nv_bfloat162*>(out_partial_bf16));
            } else {
                gather(HIDDEN_DIM, 0);
            }
        } else {
            int s1_tasks_upper = max_chunks_upper * s1_ntiles;
            int grid1 = s1_tasks_upper < grid_cap1 ? s1_tasks_upper : grid_cap1;
            if (grid1 < 1) grid1 = 1;
            auto launch_w13 = [&](auto cached, auto retain) {
                moe_stage1_kernel<64, 1, ITP, decltype(cached)::value, packed,
                                  decltype(retain)::value, scale3><<<grid1, 256, sm1, s>>>(
                    input_fp8, input_ue8m0, im->d_tile_list, im->d_total_chunks,
                    im->d_sorted_row, im->d_sorted_w,
                    moe.routed.w1_weight, moe.routed.w1_scale,
                    moe.routed.w3_weight, moe.routed.w3_scale,
                    im->d_inter_fp8, im->d_inter_scale,
                    nullptr, nullptr, num_pairs, im->d_task_counter);
            };
            const bool retain_x = im->small_l2 && M >= PREFETCH_ROWS && (ITP == 768 || im->w13_tp4);
            if (M < PREFETCH_ROWS) launch_w13(std::false_type{}, std::false_type{});
            else if constexpr (packed) {
                if (retain_x) launch_w13(std::true_type{}, std::true_type{});
                else launch_w13(std::true_type{}, std::false_type{});
            } else launch_w13(std::true_type{}, std::false_type{});

            auto* waves = im->d_waves;
            w2_wave_tiles<<<K, MAX_EXPERTS_CAP, 0, s>>>(waves, im->d_offsets, im->d_tile_list, E);
            if (overlap_shared) {
                err = cudaStreamWaitEvent(s, ev_shared_done, 0);
                if (err != cudaSuccess) return err;
            }
            const int grid = im->num_sms * (packed ? 3 : 2);
            size_t sm = smem_stage2(64, ITP, packed);
            auto launch = [&](auto width) -> cudaError_t {
                constexpr int band = decltype(width)::value;
                static_assert(W2_SLAB % band == 0);
                for (int base = 0; base < HIDDEN_DIM; base += band) {
                    for (int q = 0; q < K; ++q) {
                        moe_stage2_prefill_expert_kernel<ITP, band, packed, true, packed, scale3>
                            <<<grid, 256, sm, s>>>(
                                im->d_inter_fp8, im->d_inter_scale, im->d_offsets,
                                im->d_sorted_row, moe.routed.w2_weight, moe.routed.w2_scale,
                                im->d_w2_scratch, E, base, im->d_tile_list + q * WAVE_STRIDE,
                                waves->size + q, &waves->next[q][base / band], out_partial_f32, q, K,
                                false, reinterpret_cast<__nv_bfloat162*>(out_partial_bf16));
                    }
                    int end = base + band;
                    if (w2_comm && end % W2_SLAB == 0) {
                        cudaError_t posted = cudaGetLastError();
                        if (posted != cudaSuccess) return posted;
                        posted = w2_comm->submit_w2(out_partial_f32, M, end / W2_SLAB - 1, s);
                        if (posted != cudaSuccess) return posted;
                    }
                }
                return cudaGetLastError();
            };
            if (M <= 2457) return launch(std::integral_constant<int, W2_SLAB>{});
            if (M <= 12288) return launch(std::integral_constant<int, 256>{});
            return launch(std::integral_constant<int, 128>{});
        }
        return cudaGetLastError();
    };

    if (inter_tp == 576) {
        if (moe.routed.scale3) return launch_for_inter(std::integral_constant<int, 576>{}, std::integral_constant<int,2>{});
        if (moe.routed.k_major) return launch_for_inter(std::integral_constant<int, 576>{}, std::true_type{});
        return launch_for_inter(std::integral_constant<int, 576>{}, std::false_type{});
    }
    if (moe.routed.scale3) return launch_for_inter(std::integral_constant<int, 768>{}, std::integral_constant<int,2>{});
    if (moe.routed.k_major) return launch_for_inter(std::integral_constant<int, 768>{}, std::true_type{});
    return launch_for_inter(std::integral_constant<int, 768>{}, std::false_type{});
}

cudaError_t Mxfp4MoeWorkspace::v2_shared_fp32(
    const uint8_t* input_fp8, const uint8_t* input_ue8m0,
    const LayerMoeWeights& moe, Fp8GemmWorkspace& fp8_ws,
    float* shared_out, int rows, cudaStream_t s) {
    if (!impl_ || !input_fp8 || !input_ue8m0 || !shared_out || rows <= 0 || rows > impl_->max_rows)
        return cudaErrorInvalidValue;
    Impl* im = impl_;
    const int inter_tp = tp_moe_inter(im->tp_size);
    if (moe.shared_w13.rows != 2 * inter_tp || moe.shared_w13.cols != HIDDEN_DIM ||
        moe.shared_w2.rows != HIDDEN_DIM || moe.shared_w2.cols != inter_tp ||
        moe.shared_w13.ld || moe.shared_w13.ld_scale || moe.shared_w2.ld || moe.shared_w2.ld_scale)
        return cudaErrorInvalidValue;
    const bool use_dec = (rows <= 16 && moe.dec_fp4 && moe.dec_fp4->active &&
                          moe.dec_fp4->shared_w13.weight && moe.dec_fp4->shared_w13.scale &&
                          moe.dec_fp4->shared_w2.weight && moe.dec_fp4->shared_w2.scale &&
                          moe.dec_fp4->shared_w13.layout == 1 && moe.dec_fp4->shared_w2.layout == 1);
    cudaError_t e = use_dec
        ? v2_dec_fp4::dec_fp4_gemm_prequant_f32_out(moe.dec_fp4->shared_w13, input_fp8, input_ue8m0,
                                                    im->d_shared_gate, rows, 1, s)
        : fp8_ws.gemm_prequant_f32_out(input_fp8, input_ue8m0, moe.shared_w13,
                                       im->d_shared_gate, rows, s);
    if (e != cudaSuccess) return e;
    const int groups = rows * (inter_tp / 32);
    shared_swiglu_quant_fp8_kernel<<<(groups + 7) / 8, 256, 0, s>>>(
        im->d_shared_gate, fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(), rows, inter_tp, false);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (use_dec)
        return v2_dec_fp4::dec_fp4_gemm_prequant_f32_out(moe.dec_fp4->shared_w2,
                                                         fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(),
                                                         shared_out, rows, 1, s);
    return fp8_ws.gemm_prequant_f32_out(fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(),
                                        moe.shared_w2, shared_out, rows, s);
}

cudaError_t Mxfp4MoeWorkspace::v2_shared_fp32_rows(
    const uint8_t* input_rows, int pitch, int scale_off,
    const LayerMoeWeights& moe, Fp8GemmWorkspace& fp8_ws,
    float* shared_out, int rows, cudaStream_t s) {
    if (!impl_ || !input_rows || !shared_out || rows <= 0 || rows > impl_->max_rows)
        return cudaErrorInvalidValue;
    Impl* im = impl_;
    const int inter_tp = tp_moe_inter(im->tp_size);
    if (moe.shared_w13.rows != 2 * inter_tp || moe.shared_w13.cols != HIDDEN_DIM ||
        moe.shared_w2.rows != HIDDEN_DIM || moe.shared_w2.cols != inter_tp ||
        moe.shared_w13.ld || moe.shared_w13.ld_scale || moe.shared_w2.ld || moe.shared_w2.ld_scale)
        return cudaErrorInvalidValue;
    cudaError_t e = fp8_ws.gemm_prequant_f32_out_rows(input_rows, pitch, scale_off,
                                                      moe.shared_w13, im->d_shared_gate, rows, s);
    if (e != cudaSuccess) return e;
    const int groups = rows * (inter_tp / 32);
    shared_swiglu_quant_fp8_kernel<<<(groups + 7) / 8, 256, 0, s>>>(
        im->d_shared_gate, fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(), rows, inter_tp, false);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    return fp8_ws.gemm_prequant_f32_out(fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(),
                                        moe.shared_w2, shared_out, rows, s);
}

cudaError_t Mxfp4MoeWorkspace::v2_shared_full_bf16(
    const uint8_t* input_fp8, const uint8_t* input_ue8m0,
    const LayerMoeWeights& moe, Fp8GemmWorkspace& fp8_ws,
    __nv_bfloat16* shared_out, int rows, cudaStream_t s,
    size_t input_row_stride) {
    if (!impl_ || !input_fp8 || !input_ue8m0 || !shared_out || rows <= 0 || rows > impl_->route_rows)
        return cudaErrorInvalidValue;
    Impl* im = impl_;
    const int inter = MOE_INTER_DIM;
    if (moe.shared_w13_full.rows != 2 * inter || moe.shared_w13_full.cols != HIDDEN_DIM ||
        moe.shared_w2_full.rows != HIDDEN_DIM || moe.shared_w2_full.cols != inter ||
        moe.shared_w13_full.ld || moe.shared_w13_full.ld_scale ||
        moe.shared_w2_full.ld || moe.shared_w2_full.ld_scale ||
        !moe.shared_w13_full.weight || !moe.shared_w13_full.scale ||
        !moe.shared_w2_full.weight || !moe.shared_w2_full.scale)
        return cudaErrorInvalidValue;
    // d_shared_gate holds at least max(max_rows * 2 * inter_tp, route_rows * 2 * inter) floats.
    if ((size_t)rows * 2 * inter >
        std::max((size_t)im->max_rows * 2 * im->inter_tp, (size_t)im->route_rows * 2 * inter))
        return cudaErrorInvalidValue;
    // Wave 18: optional MXFP4 replicated shared expert (DSV41_PF_SHARED_FP4=1).
    // Reuses fp8_ws.act_fp8_buf() as the MXFP4 activation scratch and the
    // d_shared_gate buffer as a BF16 gate_up (2x smaller than F32).
    static const bool shared_mx_on = [] {
        const char* e = std::getenv("DSV41_PF_SHARED_FP4");
        return e && e[0] == '1' && !e[1];
    }();
    const bool use_mx = shared_mx_on && moe.shared_w13_full_mx.valid() &&
        moe.shared_w2_full_mx.valid() &&
        moe.shared_w13_full_mx.rows == 2 * inter && moe.shared_w13_full_mx.cols == HIDDEN_DIM &&
        moe.shared_w2_full_mx.rows == HIDDEN_DIM && moe.shared_w2_full_mx.cols == inter;
    if (use_mx) {
        v2_pf_dense::Mxfp4DenseMat w13{const_cast<uint8_t*>(moe.shared_w13_full_mx.weight),
                                       const_cast<uint8_t*>(moe.shared_w13_full_mx.scale),
                                       2 * inter, HIDDEN_DIM};
        v2_pf_dense::Mxfp4DenseMat w2{const_cast<uint8_t*>(moe.shared_w2_full_mx.weight),
                                      const_cast<uint8_t*>(moe.shared_w2_full_mx.scale),
                                      HIDDEN_DIM, inter};
        uint8_t* scratch = fp8_ws.act_fp8_buf();
        __nv_bfloat16* gate_bf = reinterpret_cast<__nv_bfloat16*>(im->d_shared_gate);
        cudaError_t e = v2_pf_dense::launch_quant_fp8_b32_mxfp4(
            input_fp8, input_ue8m0, scratch, scratch + (size_t)rows * (HIDDEN_DIM / 2),
            rows, HIDDEN_DIM, s);
        if (e != cudaSuccess) return e;
        e = v2_pf_dense::pf_dense_mxfp4_gemm(
            scratch, scratch + (size_t)rows * (HIDDEN_DIM / 2),
            HIDDEN_DIM / 2, HIDDEN_DIM / 32, w13, rows, 2 * inter, gate_bf, 2 * inter, s);
        if (e != cudaSuccess) return e;
        e = v2_pf_dense::launch_shared_swiglu_bf16_mxfp4(
            gate_bf, scratch, scratch + (size_t)rows * (inter / 2), rows, inter, s);
        if (e != cudaSuccess) return e;
        e = v2_pf_dense::pf_dense_mxfp4_gemm(
            scratch, scratch + (size_t)rows * (inter / 2),
            inter / 2, inter / 32, w2, rows, HIDDEN_DIM, shared_out, HIDDEN_DIM, s);
        return e;
    }
    // Wave 73 (r32 Cut A / r37 strided fp8_full): Single-launch TMA fused shared_w13_full + SwiGLU + MXFP8 + LT.
    // Deletes 3.17 GB/21L FP32 d_shared_gate DRAM traffic + 63 launches/21L at 0-BIT exactness.
    if (v2_w73_gemm::shared_fused_mode() > 0 && rows >= v2_w73_gemm::min_any_m_rows() &&
        ((rows & 127) == 0 || v2_w73_gemm::pf_any_m_on()) &&
        inter == 2304 && moe.shared_w13_full.lt_scale &&
        fp8_ws.act_fp8_buf() && fp8_ws.act_lt_scale_buf() &&
        v2_w73_gemm::try_shared_w13_swiglu_fp8_lt(
            input_fp8, input_ue8m0, moe.shared_w13_full.weight, moe.shared_w13_full.lt_scale,
            fp8_ws.act_fp8_buf(), fp8_ws.act_lt_scale_buf(), rows, s,
            input_row_stride, input_row_stride)) {
        return fp8_ws.gemm_prequant_lt_bf16_out(fp8_ws.act_fp8_buf(), fp8_ws.act_lt_scale_buf(),
                                                moe.shared_w2_full, shared_out, rows, s);
    }
    if (input_row_stride != 0) return cudaErrorInvalidValue;
    static const bool w73_shared_bf16_lt = [] {
        const char* e = std::getenv("DSV41_W73_SHARED_BF16_LT");
        return e && e[0] != '\0' && std::atoi(e) != 0;
    }();
    if (w73_shared_bf16_lt && rows > 64 && (rows & 127) == 0 && (inter & 127) == 0 &&
        fp8_ws.act_lt_scale_buf() != nullptr) {
        auto* gate_bf = reinterpret_cast<__nv_bfloat16*>(im->d_shared_gate);
        cudaError_t e = fp8_ws.gemm_prequant_bf16_out(input_fp8, input_ue8m0, moe.shared_w13_full,
                                                      gate_bf, rows, s);
        if (e != cudaSuccess) return e;
        const int groups = rows * (inter / 32);
        shared_swiglu_quant_fp8_bf16_lt_kernel<<<(groups + 7) / 8, 256, 0, s>>>(
            gate_bf, fp8_ws.act_fp8_buf(), fp8_ws.act_lt_scale_buf(), rows, inter, false);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        return fp8_ws.gemm_prequant_lt_bf16_out(fp8_ws.act_fp8_buf(), fp8_ws.act_lt_scale_buf(),
                                                moe.shared_w2_full, shared_out, rows, s);
    }
    cudaError_t e = fp8_ws.gemm_prequant_f32_out(input_fp8, input_ue8m0, moe.shared_w13_full,
                                                 im->d_shared_gate, rows, s);
    if (e != cudaSuccess) return e;
    const int groups = rows * (inter / 32);
    shared_swiglu_quant_fp8_kernel<<<(groups + 7) / 8, 256, 0, s>>>(
        im->d_shared_gate, fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(), rows, inter, false);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    return fp8_ws.gemm_prequant_bf16_out(fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(),
                                         moe.shared_w2_full, shared_out, rows, s);
}

cudaError_t Mxfp4MoeWorkspace::v2_shared_full_stage1(
    const uint8_t* input_fp8, const uint8_t* input_ue8m0,
    const LayerMoeWeights& moe, Fp8GemmWorkspace& fp8_ws,
    int rows, cudaStream_t s, bool* out_lt_ready,
    size_t input_row_stride) {
    if (!impl_ || !input_fp8 || !input_ue8m0 || !out_lt_ready || rows <= 0 || rows > impl_->route_rows)
        return cudaErrorInvalidValue;
    Impl* im = impl_;
    const int inter = MOE_INTER_DIM;
    if (moe.shared_w13_full.rows != 2 * inter || moe.shared_w13_full.cols != HIDDEN_DIM ||
        moe.shared_w13_full.ld || moe.shared_w13_full.ld_scale ||
        !moe.shared_w13_full.weight || !moe.shared_w13_full.scale)
        return cudaErrorInvalidValue;
    if ((size_t)rows * 2 * inter >
        std::max((size_t)im->max_rows * 2 * im->inter_tp, (size_t)im->route_rows * 2 * inter))
        return cudaErrorInvalidValue;
    // Wave 73 (r32 Cut A / r37 strided fp8_full): Single-launch TMA fused shared_w13_full + SwiGLU + MXFP8 + LT.
    if (v2_w73_gemm::shared_fused_mode() > 0 && rows >= v2_w73_gemm::min_any_m_rows() &&
        ((rows & 127) == 0 || v2_w73_gemm::pf_any_m_on()) &&
        inter == 2304 && moe.shared_w13_full.lt_scale &&
        fp8_ws.act_fp8_buf() && fp8_ws.act_lt_scale_buf() &&
        v2_w73_gemm::try_shared_w13_swiglu_fp8_lt(
            input_fp8, input_ue8m0, moe.shared_w13_full.weight, moe.shared_w13_full.lt_scale,
            fp8_ws.act_fp8_buf(), fp8_ws.act_lt_scale_buf(), rows, s,
            input_row_stride, input_row_stride)) {
        *out_lt_ready = true;
        return cudaGetLastError();
    }
    if (input_row_stride != 0) return cudaErrorInvalidValue;
    static const bool w73_shared_bf16_lt = [] {
        const char* e = std::getenv("DSV41_W73_SHARED_BF16_LT");
        return e && e[0] != '\0' && std::atoi(e) != 0;
    }();
    if (w73_shared_bf16_lt && rows > 64 && (rows & 127) == 0 && (inter & 127) == 0 &&
        fp8_ws.act_lt_scale_buf() != nullptr) {
        auto* gate_bf = reinterpret_cast<__nv_bfloat16*>(im->d_shared_gate);
        cudaError_t e = fp8_ws.gemm_prequant_bf16_out(input_fp8, input_ue8m0, moe.shared_w13_full,
                                                      gate_bf, rows, s);
        if (e != cudaSuccess) return e;
        const int groups = rows * (inter / 32);
        shared_swiglu_quant_fp8_bf16_lt_kernel<<<(groups + 7) / 8, 256, 0, s>>>(
            gate_bf, fp8_ws.act_fp8_buf(), fp8_ws.act_lt_scale_buf(), rows, inter, false);
        *out_lt_ready = true;
        return cudaGetLastError();
    }
    cudaError_t e = fp8_ws.gemm_prequant_f32_out(input_fp8, input_ue8m0, moe.shared_w13_full,
                                                 im->d_shared_gate, rows, s);
    if (e != cudaSuccess) return e;
    const int groups = rows * (inter / 32);
    shared_swiglu_quant_fp8_kernel<<<(groups + 7) / 8, 256, 0, s>>>(
        im->d_shared_gate, fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(), rows, inter, false);
    *out_lt_ready = false;
    return cudaGetLastError();
}

cudaError_t Mxfp4MoeWorkspace::v2_shared_full_stage2(
    const LayerMoeWeights& moe, Fp8GemmWorkspace& fp8_ws,
    __nv_bfloat16* shared_out, int rows, bool lt_ready, cudaStream_t s) {
    if (!impl_ || !shared_out || rows <= 0 || rows > impl_->route_rows)
        return cudaErrorInvalidValue;
    const int inter = MOE_INTER_DIM;
    if (moe.shared_w2_full.rows != HIDDEN_DIM || moe.shared_w2_full.cols != inter ||
        moe.shared_w2_full.ld || moe.shared_w2_full.ld_scale ||
        !moe.shared_w2_full.weight || !moe.shared_w2_full.scale)
        return cudaErrorInvalidValue;
    if (lt_ready) {
        return fp8_ws.gemm_prequant_lt_bf16_out(fp8_ws.act_fp8_buf(), fp8_ws.act_lt_scale_buf(),
                                                moe.shared_w2_full, shared_out, rows, s);
    }
    return fp8_ws.gemm_prequant_bf16_out(fp8_ws.act_fp8_buf(), fp8_ws.act_scale_buf(),
                                         moe.shared_w2_full, shared_out, rows, s);
}

} // namespace aldrise_dsv41
