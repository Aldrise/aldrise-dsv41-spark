#pragma once
// ============================================================================
// Wave 73 (r21): Warp-Specialized Blackwell (sm_120a/sm_121a) 128x128x128
// 2-Stage TMA + cp.async.bulk Native lt_scale Swizzled MXFP8 GEMM (BF16 out)
//
// Computes D[M, N] (BF16, row-major) = A[M, K] * B[N, K]^T using UE8M0 VEC32
// block scales in native cuBLASLt 128x4 (512B) packed layout.
// 0-ULP bit-exact vs CUDA 13.0 cuBLASLt (m16n8k32.row.col.f32.e4m3.e4m3.ue8m0),
// REG <= 168, STACK:0, persistent grid with L2-friendly GroupM/GroupN swizzle.
// ============================================================================

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>

namespace aldrise_dsv41 {
namespace v2_w73_gemm {
namespace detail {

using u32 = uint32_t;
using u64 = unsigned long long;

__device__ __forceinline__ u32 sm_ptr(const void* p) {
    return u32(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ u32 elect_one_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 p;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }" : "=r"(p));
    return p;
#else
    return (threadIdx.x & 31) == 0;
#endif
}

__device__ __forceinline__ void mb_init(u32 b, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory");
#else
    (void)b; (void)n;
#endif
}

__device__ __forceinline__ void mb_publish() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ void mb_expect(u32 b, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
#else
    (void)b; (void)bytes;
#endif
}

__device__ __forceinline__ void mb_arrive(u32 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory");
#else
    (void)b;
#endif
}

__device__ __forceinline__ void mb_wait(u32 b, int phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"
                 :: "r"(b), "r"(phase) : "memory");
#else
    (void)b; (void)phase;
#endif
}

__device__ __forceinline__ void tma2d(u32 dst, const CUtensorMap& tm, int x, int y, u32 bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2,%3}], [%4];"
                 :: "r"(dst), "l"(&tm), "r"(x), "r"(y), "r"(bar) : "memory");
#else
    (void)dst; (void)tm; (void)x; (void)y; (void)bar;
#endif
}

__device__ __forceinline__ void cp_bulk(u32 dst, const void* src, u32 bytes, u32 bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#else
    (void)dst; (void)src; (void)bytes; (void)bar;
#endif
}

__device__ __forceinline__ uint4 ldm_x4(u32 addr) {
    uint4 a{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
#else
    (void)addr;
#endif
    return a;
}

__device__ __forceinline__ void mma_mxfp8(float (&d)[4], uint4 a, u32 b0, u32 b1,
                                          u32 sa, u32 sb, uint16_t j) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
                 "f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
                   "r"(b0), "r"(b1), "r"(sa), "h"(j), "r"(sb));
#else
    (void)d; (void)a; (void)b0; (void)b1; (void)sa; (void)sb; (void)j;
#endif
}

__device__ __forceinline__ u32 swz128(int row, int chunk) {
    return u32(row * 128 + 16 * (chunk ^ (row & 7)));
}

template <int Group, bool SwizzleN>
__device__ __forceinline__ void decode_tile(int tile_id, int tiles_m, int tiles_n,
                                            int& tm_i, int& tn_i) {
    if constexpr (!SwizzleN) {
        const int group_tiles = Group * tiles_n;
        const int grp = tile_id / group_tiles;
        const int first_m = grp * Group;
        const int gm = min(Group, tiles_m - first_m);
        const int in_grp = tile_id - grp * group_tiles;
        tm_i = first_m + (in_grp % gm);
        tn_i = in_grp / gm;
    } else {
        const int group_tiles = Group * tiles_m;
        const int grp = tile_id / group_tiles;
        const int first_n = grp * Group;
        const int gn = min(Group, tiles_n - first_n);
        const int in_grp = tile_id - grp * group_tiles;
        tn_i = first_n + (in_grp % gn);
        tm_i = in_grp / gn;
    }
}

template <int STAGES, int Group, bool SwizzleN, bool StreamStore>
__global__ __launch_bounds__(288, 1) void mxfp8_ws_lt_128x128x128_kernel(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmB,
    const uint8_t* __restrict__ sfA_lt,
    const uint8_t* __restrict__ sfB_lt,
    __nv_bfloat16* __restrict__ D,
    int M, int N, int K) {
    constexpr int AStage = 128 * 128;
    constexpr int BStage = 128 * 128;
    constexpr int SfStage = 512;
    constexpr int StageStride = AStage + BStage + 2 * SfStage; // 33,792 B
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ u64 full_bar[STAGES], empty_bar[STAGES];

    const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
    const u32 base = sm_ptr(smem);
    const int k_tiles = K >> 7;
    const int tiles_m = M >> 7, tiles_n = N >> 7;
    const int total_tiles = tiles_m * tiles_n;

    if (!t) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mb_init(sm_ptr(&full_bar[s]), 1);
            mb_init(sm_ptr(&empty_bar[s]), 256);
        }
        mb_publish();
    }
    __syncthreads();

    int iter = 0;
    if (warp == 8) {
        if (elect_one_sync()) {
            for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
                int tm_i = 0, tn_i = 0;
                decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
                const int m0 = tm_i << 7, n0 = tn_i << 7;
                const uint8_t* sfa_base = sfA_lt + (size_t)tm_i * (size_t)k_tiles * 512u;
                const uint8_t* sfb_base = sfB_lt + (size_t)tn_i * (size_t)k_tiles * 512u;
#pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = iter + kt;
                    const int s = cur % STAGES;
                    if (cur >= STAGES) mb_wait(sm_ptr(&empty_bar[s]), ((cur - STAGES) / STAGES) & 1);
                    const u32 dst = base + u32(s * StageStride);
                    const u32 fb = sm_ptr(&full_bar[s]);
                    mb_expect(fb, StageStride);
                    tma2d(dst, tmA, kt << 7, m0, fb);
                    tma2d(dst + u32(AStage), tmB, kt << 7, n0, fb);
                    cp_bulk(dst + u32(AStage + BStage), sfa_base + (size_t)kt * 512u, 512u, fb);
                    cp_bulk(dst + u32(AStage + BStage + SfStage), sfb_base + (size_t)kt * 512u, 512u, fb);
                }
                iter += k_tiles;
            }
        }
        return;
    }

    const int wm = warp >> 2, wn = warp & 3;
    const int m_off = wm * 64, n_off = wn * 32;
    const int b_row_in_16 = ((l >> 4) << 3) | (l & 7);
    const unsigned qmask = 15u << (l & 28);
    // Native cuBLASLt 512B (128x4) UE8M0 scale block index for uint32_t lane:
    // idx(r128) = ((r128 & 31) << 2) | (r128 >> 5)
    int sfa_idx[4], sfb_idx[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int r128 = m_off + 16 * r + g + (q & 1) * 8;
        sfa_idx[r] = ((r128 & 31) << 2) | (r128 >> 5);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int c128 = n_off + 8 * c + g;
        sfb_idx[c] = ((c128 & 31) << 2) | (c128 >> 5);
    }

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int tm_i = 0, tn_i = 0;
        decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
        const int m0 = tm_i << 7, n0 = tn_i << 7;

        float acc[4][4][4] = {};

#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int cur = iter + kt;
            const int s = cur % STAGES;
            const int phase = (cur / STAGES) & 1;

            mb_wait(sm_ptr(&full_bar[s]), phase);
            const u32 abuf = base + u32(s * StageStride);
            const u32 bbuf = abuf + u32(AStage);
            const u32* sfa_sm = reinterpret_cast<const u32*>(smem + s * StageStride + AStage + BStage);
            const u32* sfb_sm = sfa_sm + 128;

            u32 sa[4], sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) sa[r] = sfa_sm[sfa_idx[r]];
#pragma unroll
            for (int c = 0; c < 4; ++c) sb[c] = sfb_sm[sfb_idx[c]];

            uint4 a_cur[4], bv0_cur, bv1_cur;
            {
                const int chunk_a = (l >> 4), chunk_b = ((l >> 3) & 1);
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    a_cur[r] = ldm_x4(abuf + swz128(m_off + 16 * r + (l & 15), chunk_a));
                bv0_cur = ldm_x4(bbuf + swz128(n_off + b_row_in_16, chunk_b));
                bv1_cur = ldm_x4(bbuf + swz128(n_off + 16 + b_row_in_16, chunk_b));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 a_nxt[4], bv0_nxt, bv1_nxt;
                if (j < 3) {
                    const int chunk_a = 2 * (j + 1) + (l >> 4);
                    const int chunk_b = 2 * (j + 1) + ((l >> 3) & 1);
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        a_nxt[r] = ldm_x4(abuf + swz128(m_off + 16 * r + (l & 15), chunk_a));
                    bv0_nxt = ldm_x4(bbuf + swz128(n_off + b_row_in_16, chunk_b));
                    bv1_nxt = ldm_x4(bbuf + swz128(n_off + 16 + b_row_in_16, chunk_b));
                    if (j == 2) mb_arrive(sm_ptr(&empty_bar[s]));
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    mma_mxfp8(acc[r][0], a_cur[r], bv0_cur.x, bv0_cur.y, sa[r], sb[0], uint16_t(j));
                    mma_mxfp8(acc[r][1], a_cur[r], bv0_cur.z, bv0_cur.w, sa[r], sb[1], uint16_t(j));
                    mma_mxfp8(acc[r][2], a_cur[r], bv1_cur.x, bv1_cur.y, sa[r], sb[2], uint16_t(j));
                    mma_mxfp8(acc[r][3], a_cur[r], bv1_cur.z, bv1_cur.w, sa[r], sb[3], uint16_t(j));
                }
                if (j < 3) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) a_cur[r] = a_nxt[r];
                    bv0_cur = bv0_nxt; bv1_cur = bv1_nxt;
                }
            }
        }
        iter += k_tiles;

#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row_g = m0 + m_off + 16 * r + 8 * half + g;
                u32 p[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    __nv_bfloat162 vv = __floats2bfloat162_rn(
                        acc[r][c][2 * half + 0], acc[r][c][2 * half + 1]);
                    memcpy(&p[c], &vv, 4);
                }
                {
                    u32 t0 = (q & 2) ? p[0] : p[2], t1 = (q & 2) ? p[1] : p[3];
                    u32 s0 = __shfl_xor_sync(qmask, t0, 2, 4), s1 = __shfl_xor_sync(qmask, t1, 2, 4);
                    if (!(q & 2)) { p[2] = s0; p[3] = s1; } else { p[0] = s0; p[1] = s1; }
                }
                {
                    u32 u0 = (q & 1) ? p[0] : p[1], u1 = (q & 1) ? p[2] : p[3];
                    u32 r0 = __shfl_xor_sync(qmask, u0, 1, 4), r1 = __shfl_xor_sync(qmask, u1, 1, 4);
                    if (!(q & 1)) { p[1] = r0; p[3] = r1; } else { p[0] = r0; p[2] = r1; }
                }
                __nv_bfloat16* dst = D + (size_t)row_g * (size_t)N + n0 + n_off + 8 * q;
                if constexpr (StreamStore) {
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(dst), "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]) : "memory");
                } else {
                    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(dst), "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]) : "memory");
                }
            }
        }
    }
}

struct TmaCacheEntry {
    uintptr_t ptr = 0;
    int rows = 0, cols = 0, promo = -1;
    CUtensorMap tm{};
};

static inline bool get_tma_128(CUtensorMap& out, const uint8_t* ptr, int rows, int cols,
                               CUtensorMapL2promotion promo) {
    constexpr int kCap = 256;
    thread_local TmaCacheEntry cache[kCap];
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const int pr = static_cast<int>(promo);
    const size_t h = ((p >> 7) ^ (size_t(rows) * 2654435761ull) ^ (size_t(cols) * 40503ull) ^ size_t(pr)) & (kCap - 1);
    TmaCacheEntry& e = cache[h];
    if (e.ptr == p && e.rows == rows && e.cols == cols && e.promo == pr) {
        out = e.tm;
        return true;
    }
    cuuint64_t dim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    cuuint64_t stride[1] = {static_cast<cuuint64_t>(cols)};
    cuuint32_t box[2] = {128u, 128u}, elem[2] = {1u, 1u};
    CUresult cr = cuTensorMapEncodeTiled(
        &e.tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(ptr),
        dim, stride, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr != CUDA_SUCCESS) {
        e.ptr = 0;
        return false;
    }
    e.ptr = p; e.rows = rows; e.cols = cols; e.promo = pr;
    out = e.tm;
    return true;
}

struct TmaBoxCacheEntry {
    uintptr_t ptr = 0;
    size_t row_stride = 0;
    int rows = 0, cols = 0, box_c = 0, box_r = 0, swz = -1, promo = -1;
    CUtensorMap tm{};
};

static inline bool get_tma_box_strided(CUtensorMap& out, const uint8_t* ptr, int rows, int cols,
                                       size_t row_stride, int box_cols, int box_rows,
                                       CUtensorMapSwizzle swz, CUtensorMapL2promotion promo) {
    constexpr int kCap = 256;
    thread_local TmaBoxCacheEntry cache[kCap];
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const size_t st = row_stride ? row_stride : static_cast<size_t>(cols);
    const int sw = static_cast<int>(swz), pr = static_cast<int>(promo);
    const size_t h = ((p >> 7) ^ (st * 1099511628211ull) ^ (size_t(rows) * 2654435761ull) ^
                      (size_t(cols) * 40503ull) ^ (size_t(box_cols) * 131u) ^
                      (size_t(box_rows) * 17u) ^ size_t(sw * 7 + pr)) & (kCap - 1);
    TmaBoxCacheEntry& e = cache[h];
    if (e.ptr == p && e.row_stride == st && e.rows == rows && e.cols == cols &&
        e.box_c == box_cols && e.box_r == box_rows && e.swz == sw && e.promo == pr) {
        out = e.tm;
        return true;
    }
    cuuint64_t dim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    cuuint64_t stride[1] = {static_cast<cuuint64_t>(st)};
    cuuint32_t box[2] = {static_cast<cuuint32_t>(box_cols), static_cast<cuuint32_t>(box_rows)};
    cuuint32_t elem[2] = {1u, 1u};
    CUresult cr = cuTensorMapEncodeTiled(
        &e.tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(ptr),
        dim, stride, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz, promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr != CUDA_SUCCESS) {
        e.ptr = 0;
        return false;
    }
    e.ptr = p; e.row_stride = st; e.rows = rows; e.cols = cols; e.box_c = box_cols; e.box_r = box_rows;
    e.swz = sw; e.promo = pr;
    out = e.tm;
    return true;
}

static inline bool get_tma_box(CUtensorMap& out, const uint8_t* ptr, int rows, int cols,
                               int box_cols, int box_rows, CUtensorMapSwizzle swz,
                               CUtensorMapL2promotion promo) {
    return get_tma_box_strided(out, ptr, rows, cols, static_cast<size_t>(cols),
                               box_cols, box_rows, swz, promo);
}

template <int Group, bool SwizzleN, bool StreamStore>
static inline bool launch_ws_inst(const CUtensorMap& tmA, const CUtensorMap& tmB,
                                  const uint8_t* sfA_lt, const uint8_t* sfB_lt,
                                  __nv_bfloat16* D, int M, int N, int K,
                                  int grid, cudaStream_t s) {
    constexpr int kSmem = 2 * (128 * 128 + 128 * 128 + 1024); // 67,584 B
    static const bool optin_ok = []() {
        cudaError_t ce = cudaFuncSetAttribute(
            reinterpret_cast<const void*>(mxfp8_ws_lt_128x128x128_kernel<2, Group, SwizzleN, StreamStore>),
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }();
    if (!optin_ok) return false;
    mxfp8_ws_lt_128x128x128_kernel<2, Group, SwizzleN, StreamStore>
        <<<grid, 288, kSmem, s>>>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K);
    return cudaPeekAtLastError() == cudaSuccess;
}

__device__ __forceinline__ uint8_t ue8m0_ceil_lt(float amax) {
    float s = fmaxf(amax, 1e-30f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(s);
    int e = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return uint8_t(e);
}

__device__ __forceinline__ float ue8m0_inv_lt(uint8_t e) {
    return (e == 0u) ? __uint_as_float(0x7e800000u)
                     : __uint_as_float((254u - uint32_t(e)) << 23);
}

// Wave 73 (r27/r32): Persistent single-launch 8-group wo_a MXFP8->MXFP8+LT kernel
// (G=8, Ng=1024, K=4096). Matches 8-call cuBLASLt VEC32_UE8M0 + interleave at
// 0-BIT exactness, REG:164 STACK:0, eliminating 7 GEMM launches + sd_scratch +
// k_w72_interleave_woa_sd_scales.
// OutMode: 0=cached (mode=1), 1=stream_all (mode=2),
//          2=half1_cs_half0_cached (mode=3: writes upper half M [M/2..M) first with
//            st.global.cs so it never pollutes GB10's 24 MiB L2, then writes lower
//            half M [0..M/2) (16.78 MiB @ M=4096) with cached stores so 100% of wo_b
//            Slice 0 arrives HOT in L2!).
template <int OutMode, bool ExactM128 = true>
__global__ __launch_bounds__(288, 1)
void w73_woa_8g_fp8_128x128_kernel(
        const __grid_constant__ CUtensorMap tmA,
        const __grid_constant__ CUtensorMap tmB,
        const uint8_t* __restrict__ sfA_lt,
        const uint8_t* __restrict__ sfB_lt,
        uint8_t* __restrict__ D_fp8,
        uint8_t* __restrict__ D_lt_sf,
        int M) {
    constexpr int K = 4096, G = 8, tiles_ng = 8, k_tiles = 32;
    constexpr int AStage = 128 * 128, BStage = 128 * 128;
    constexpr int StageStride = AStage + BStage + 1024;
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ u64 full_bar[2], empty_bar[2];
    __shared__ __align__(16) uint8_t s_out_sf[2][512];

    const int t = threadIdx.x, warp = t >> 5, l = t & 31, g_l = l >> 2, q = l & 3;
    const u32 base = sm_ptr(smem);
    const int tiles_m = ExactM128 ? (M >> 7) : ((M + 127) >> 7);
    const int per_g = tiles_m * tiles_ng;
    const int total_tiles = G * per_g;
    const int half_m = ExactM128 ? (tiles_m >> 1) : ((tiles_m + 1) >> 1);
    const bool split_half = ExactM128
        ? ((OutMode == 2) && (tiles_m >= 16) && ((tiles_m & 1) == 0))
        : ((OutMode == 2) && (tiles_m >= 16));

    // Keep grp = 0..7 OUTERMOST in all modes so each group's 4.19 MiB B_g
    // stays 100% L2-resident (1.0x weight reads instead of 2.0x!). In OutMode==2
    // descend tm_i from tiles_m-1..0 using st.global.cs on the upper half M
    // so upper-half writes skip L2 RFO while lower-half rows arrive hot.
    auto decode_woa = [&](int tile_id, int& grp, int& tm_i, int& tn_i) {
        grp = tile_id / per_g;
        const int rem = tile_id - grp * per_g;
        const int tm_raw = rem >> 3;
        tm_i = split_half ? ((tiles_m - 1) - tm_raw) : tm_raw;
        tn_i = rem & 7;
    };

    if (!t) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            mb_init(sm_ptr(&full_bar[s]), 1);
            mb_init(sm_ptr(&empty_bar[s]), 256);
        }
        mb_publish();
    }
    __syncthreads();

    int iter = 0;
    if (warp == 8) {
        if (elect_one_sync()) {
            for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
                int grp, tm_i, tn_i;
                decode_woa(tile_id, grp, tm_i, tn_i);
                const int m0 = tm_i << 7;
                const int n0 = (grp * tiles_ng + tn_i) << 7;
                const int a_col0 = grp * K;
                const uint8_t* sfa_base = sfA_lt + ((size_t)grp * tiles_m + tm_i) * 32u * 512u;
                const uint8_t* sfb_base = sfB_lt + (size_t)(grp * tiles_ng + tn_i) * 32u * 512u;
                #pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = iter + kt;
                    const int s = cur & 1;
                    if (cur >= 2) mb_wait(sm_ptr(&empty_bar[s]), ((cur - 2) >> 1) & 1);
                    const u32 dst = base + u32(s * StageStride);
                    const u32 fb = sm_ptr(&full_bar[s]);
                    mb_expect(fb, StageStride);
                    tma2d(dst, tmA, a_col0 + (kt << 7), m0, fb);
                    tma2d(dst + u32(AStage), tmB, kt << 7, n0, fb);
                    cp_bulk(dst + u32(AStage + BStage), sfa_base + (size_t)kt * 512u, 512u, fb);
                    cp_bulk(dst + u32(AStage + BStage + 512), sfb_base + (size_t)kt * 512u, 512u, fb);
                }
                iter += k_tiles;
            }
        }
        return;
    }

    const int wm = warp >> 2, wn = warp & 3;
    const int m_off = wm * 64, n_off = wn * 32;
    const int b_row_in_16 = ((l >> 4) << 3) | (l & 7);
    const unsigned qmask = 15u << (l & 28);
    int sfa_idx[4], sfb_idx[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int r128 = m_off + 16 * r + g_l + (q & 1) * 8;
        sfa_idx[r] = ((r128 & 31) << 2) | (r128 >> 5);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int c128 = n_off + 8 * c + g_l;
        sfb_idx[c] = ((c128 & 31) << 2) | (c128 >> 5);
    }

    int tile_ord = 0;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x, ++tile_ord) {
        int grp, tm_i, tn_i;
        decode_woa(tile_id, grp, tm_i, tn_i);
        const int m0 = tm_i << 7;
        const int n0_global = (grp * tiles_ng + tn_i) << 7;
        const int sf_slot = tile_ord & 1;
        const bool use_cs = (OutMode == 1) || (split_half && tm_i >= half_m);

        float acc[4][4][4] = {};

        #pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int cur = iter + kt;
            const int s = cur & 1;
            const int phase = (cur >> 1) & 1;

            mb_wait(sm_ptr(&full_bar[s]), phase);
            const u32 abuf = base + u32(s * StageStride);
            const u32 bbuf = abuf + u32(AStage);
            const u32* sfa_sm = reinterpret_cast<const u32*>(smem + s * StageStride + AStage + BStage);
            const u32* sfb_sm = sfa_sm + 128;

            u32 sa[4], sb[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) sa[r] = sfa_sm[sfa_idx[r]];
            #pragma unroll
            for (int c = 0; c < 4; ++c) sb[c] = sfb_sm[sfb_idx[c]];

            uint4 a_cur[4], bv0_cur, bv1_cur;
            {
                const int chunk_a = (l >> 4), chunk_b = ((l >> 3) & 1);
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    a_cur[r] = ldm_x4(abuf + swz128(m_off + 16 * r + (l & 15), chunk_a));
                bv0_cur = ldm_x4(bbuf + swz128(n_off + b_row_in_16, chunk_b));
                bv1_cur = ldm_x4(bbuf + swz128(n_off + 16 + b_row_in_16, chunk_b));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 a_nxt[4], bv0_nxt, bv1_nxt;
                if (j < 3) {
                    const int chunk_a = 2 * (j + 1) + (l >> 4);
                    const int chunk_b = 2 * (j + 1) + ((l >> 3) & 1);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        a_nxt[r] = ldm_x4(abuf + swz128(m_off + 16 * r + (l & 15), chunk_a));
                    bv0_nxt = ldm_x4(bbuf + swz128(n_off + b_row_in_16, chunk_b));
                    bv1_nxt = ldm_x4(bbuf + swz128(n_off + 16 + b_row_in_16, chunk_b));
                    if (j == 2) mb_arrive(sm_ptr(&empty_bar[s]));
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    mma_mxfp8(acc[r][0], a_cur[r], bv0_cur.x, bv0_cur.y, sa[r], sb[0], uint16_t(j));
                    mma_mxfp8(acc[r][1], a_cur[r], bv0_cur.z, bv0_cur.w, sa[r], sb[1], uint16_t(j));
                    mma_mxfp8(acc[r][2], a_cur[r], bv1_cur.x, bv1_cur.y, sa[r], sb[2], uint16_t(j));
                    mma_mxfp8(acc[r][3], a_cur[r], bv1_cur.z, bv1_cur.w, sa[r], sb[3], uint16_t(j));
                }
                if (j < 3) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) a_cur[r] = a_nxt[r];
                    bv0_cur = bv0_nxt; bv1_cur = bv1_nxt;
                }
            }
        }
        iter += k_tiles;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r128 = m_off + 16 * r + 8 * half + g_l;
                const int row_g = m0 + r128;
                if constexpr (!ExactM128) {
                    if (row_g >= M) {
                        if (q == 0) s_out_sf[sf_slot][(r128 & 31) * 16 + (r128 >> 5) * 4 + wn] = 127u;
                        continue;
                    }
                }
                float am = 0.f;
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    am = fmaxf(am, fmaxf(fabsf(acc[r][c][2 * half + 0]), fabsf(acc[r][c][2 * half + 1])));
                am = fmaxf(am, __shfl_xor_sync(qmask, am, 1, 4));
                am = fmaxf(am, __shfl_xor_sync(qmask, am, 2, 4));
                const uint8_t ue = ue8m0_ceil_lt(am);
                const float inv_s = ue8m0_inv_lt(ue);
                if (q == 0) s_out_sf[sf_slot][(r128 & 31) * 16 + (r128 >> 5) * 4 + wn] = ue;
                u32 p0 = __nv_cvt_float2_to_fp8x2(make_float2(acc[r][0][2 * half] * inv_s, acc[r][0][2 * half + 1] * inv_s), __NV_SATFINITE, __NV_E4M3);
                u32 p1 = __nv_cvt_float2_to_fp8x2(make_float2(acc[r][1][2 * half] * inv_s, acc[r][1][2 * half + 1] * inv_s), __NV_SATFINITE, __NV_E4M3);
                u32 p2 = __nv_cvt_float2_to_fp8x2(make_float2(acc[r][2][2 * half] * inv_s, acc[r][2][2 * half + 1] * inv_s), __NV_SATFINITE, __NV_E4M3);
                u32 p3 = __nv_cvt_float2_to_fp8x2(make_float2(acc[r][3][2 * half] * inv_s, acc[r][3][2 * half + 1] * inv_s), __NV_SATFINITE, __NV_E4M3);
                {
                    u32 t0 = (q & 2) ? p0 : p2, t1 = (q & 2) ? p1 : p3;
                    u32 s0 = __shfl_xor_sync(qmask, t0, 2, 4), s1 = __shfl_xor_sync(qmask, t1, 2, 4);
                    if (!(q & 2)) { p2 = s0; p3 = s1; } else { p0 = s0; p1 = s1; }
                }
                {
                    u32 u0 = (q & 1) ? p0 : p1, u1 = (q & 1) ? p2 : p3;
                    u32 r0 = __shfl_xor_sync(qmask, u0, 1, 4), r1 = __shfl_xor_sync(qmask, u1, 1, 4);
                    if (!(q & 1)) { p1 = r0; p3 = r1; } else { p0 = r0; p2 = r1; }
                }
                const u32 lo4 = p0 | (p1 << 16);
                const u32 hi4 = p2 | (p3 << 16);
                uint8_t* dst = D_fp8 + (size_t)row_g * 8192u + n0_global + n_off + 8 * q;
                if (use_cs) {
                    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(lo4), "r"(hi4) : "memory");
                } else {
                    asm volatile("st.global.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(lo4), "r"(hi4) : "memory");
                }
            }
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (t < 32) {
            const size_t dst_tile = (size_t)tm_i * (G * tiles_ng) + (size_t)grp * tiles_ng + tn_i;
            const uint4 v = reinterpret_cast<const uint4*>(s_out_sf[sf_slot])[t];
            uint4* dp = reinterpret_cast<uint4*>(D_lt_sf + dst_tile * 512u) + t;
            if (use_cs) {
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dp), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
            } else {
                *dp = v;
            }
        }
    }
}

template <int OutMode, bool ExactM128 = true>
static inline bool launch_woa_8g_inst(const CUtensorMap& tmA, const CUtensorMap& tmB,
                                      const uint8_t* sfA_lt, const uint8_t* sfB_lt,
                                      uint8_t* D_fp8, uint8_t* D_lt_sf,
                                      int M, int grid, cudaStream_t s) {
    constexpr int kSmem = 2 * (128 * 128 + 128 * 128 + 1024); // 67,584 B
    static const bool optin_ok = []() {
        cudaError_t ce = cudaFuncSetAttribute(
            reinterpret_cast<const void*>(w73_woa_8g_fp8_128x128_kernel<OutMode, ExactM128>),
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }();
    if (!optin_ok) return false;
    w73_woa_8g_fp8_128x128_kernel<OutMode, ExactM128>
        <<<grid, 288, kSmem, s>>>(tmA, tmB, sfA_lt, sfB_lt, D_fp8, D_lt_sf, M);
    return cudaPeekAtLastError() == cudaSuccess;
}

// Wave 73 (r32 Cut A): Persistent zero-spill (REG:165, STACK:0!) fused TMA
// shared_w13_full [4608, 5120] + gate_bf16 SwiGLU (limit=10.0) + MXFP8 + direct
// cuBLASLt 128x4 scale emit. Consumes raw row-major v2.qsc directly via TMA 2D
// box={16,128} (zero launch_pack), deletes 3.17 GB/21L (6.04 GB/40L) FP32
// d_shared_gate DRAM traffic + 63 launches/21L, and matches cuBLASLt FP32 +
// shared_swiglu_quant_fp8_kernel + pack_lt at LITERAL 0-BIT exactness.
// TileOrder=0: GM=16 (10.5 MiB A pinned in GB10's 24 MiB L2 -> 77.6 MB total DRAM!).
// TileOrder=1: GN=4 (M-inner across 4 N64 tiles).
static __device__ __forceinline__ float w73_shw13_swiglu_bf16(float gf, float uf) {
    gf = fminf(__bfloat162float(__float2bfloat16_rn(gf)), 10.0f);
    uf = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(uf)), -10.0f), 10.0f);
    const float y = (gf / (1.0f + expf(-gf))) * uf;
    return __bfloat162float(__float2bfloat16_rn(y));
}

static __device__ __noinline__ void w73_shw13_emit_row_exact(
        uint8_t* __restrict__ D_fp8, uint8_t* __restrict__ D_lt_sf,
        size_t dst_sf_tile, int kb_in_4, int m0, int r128, int n0_inter, int n_off,
        int q, unsigned qmask,
        float g0, float g1, float g2, float g3, float g4, float g5, float g6, float g7,
        float u0, float u1, float u2, float u3, float u4, float u5, float u6, float u7) {
    const float v0 = w73_shw13_swiglu_bf16(g0, u0), v1 = w73_shw13_swiglu_bf16(g1, u1);
    const float v2 = w73_shw13_swiglu_bf16(g2, u2), v3 = w73_shw13_swiglu_bf16(g3, u3);
    const float v4 = w73_shw13_swiglu_bf16(g4, u4), v5 = w73_shw13_swiglu_bf16(g5, u5);
    const float v6 = w73_shw13_swiglu_bf16(g6, u6), v7 = w73_shw13_swiglu_bf16(g7, u7);
    float am = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                     fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    am = fmaxf(am, __shfl_xor_sync(qmask, am, 1, 4));
    am = fmaxf(am, __shfl_xor_sync(qmask, am, 2, 4));
    const uint8_t sc = ue8m0_ceil_lt(fmaxf(am, 1e-4f));
    const float inv_s = 1.0f / __uint_as_float(uint32_t(sc) << 23);
    if (q == 0) {
        D_lt_sf[dst_sf_tile + (size_t)(r128 & 31) * 16u + (size_t)(r128 >> 5) * 4u + kb_in_4] = sc;
    }
    u32 p0 = __nv_cvt_float2_to_fp8x2(make_float2(fminf(fmaxf(v0 * inv_s, -448.f), 448.f),
                                                  fminf(fmaxf(v1 * inv_s, -448.f), 448.f)),
                                      __NV_SATFINITE, __NV_E4M3);
    u32 p1 = __nv_cvt_float2_to_fp8x2(make_float2(fminf(fmaxf(v2 * inv_s, -448.f), 448.f),
                                                  fminf(fmaxf(v3 * inv_s, -448.f), 448.f)),
                                      __NV_SATFINITE, __NV_E4M3);
    u32 p2 = __nv_cvt_float2_to_fp8x2(make_float2(fminf(fmaxf(v4 * inv_s, -448.f), 448.f),
                                                  fminf(fmaxf(v5 * inv_s, -448.f), 448.f)),
                                      __NV_SATFINITE, __NV_E4M3);
    u32 p3 = __nv_cvt_float2_to_fp8x2(make_float2(fminf(fmaxf(v6 * inv_s, -448.f), 448.f),
                                                  fminf(fmaxf(v7 * inv_s, -448.f), 448.f)),
                                      __NV_SATFINITE, __NV_E4M3);
    {
        u32 t0 = (q & 2) ? p0 : p2, t1 = (q & 2) ? p1 : p3;
        u32 s0 = __shfl_xor_sync(qmask, t0, 2, 4), s1 = __shfl_xor_sync(qmask, t1, 2, 4);
        if (!(q & 2)) { p2 = s0; p3 = s1; } else { p0 = s0; p1 = s1; }
    }
    {
        u32 u0s = (q & 1) ? p0 : p1, u1s = (q & 1) ? p2 : p3;
        u32 r0 = __shfl_xor_sync(qmask, u0s, 1, 4), r1 = __shfl_xor_sync(qmask, u1s, 1, 4);
        if (!(q & 1)) { p1 = r0; p3 = r1; } else { p0 = r0; p2 = r1; }
    }
    const u32 lo4 = p0 | (p1 << 16);
    const u32 hi4 = p2 | (p3 << 16);
    uint8_t* dst = D_fp8 + (size_t)(m0 + r128) * 2304u + n0_inter + n_off + 8 * q;
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(lo4), "r"(hi4) : "memory");
}

static __device__ __noinline__ void w73_shw13_emit_row_tail(
        uint8_t* __restrict__ D_fp8, uint8_t* __restrict__ D_lt_sf,
        size_t dst_sf_tile, int kb_in_4, int m0, int r128, int M, int n0_inter, int n_off,
        int q, unsigned qmask,
        float g0, float g1, float g2, float g3, float g4, float g5, float g6, float g7,
        float u0, float u1, float u2, float u3, float u4, float u5, float u6, float u7) {
    if (m0 + r128 >= M) {
        if (q == 0) {
            D_lt_sf[dst_sf_tile + (size_t)(r128 & 31) * 16u + (size_t)(r128 >> 5) * 4u + kb_in_4] = 127u;
        }
        return;
    }
    w73_shw13_emit_row_exact(D_fp8, D_lt_sf, dst_sf_tile, kb_in_4, m0, r128, n0_inter, n_off,
                             q, qmask, g0, g1, g2, g3, g4, g5, g6, g7,
                             u0, u1, u2, u3, u4, u5, u6, u7);
}

template <int TileOrder, bool Persistent = false, bool ExactM128 = true>
__global__ __launch_bounds__(288, 1)
void w73_shared_w13_swiglu_fp8_lt_kernel(
        const __grid_constant__ CUtensorMap tmA,
        const __grid_constant__ CUtensorMap tmB,
        const __grid_constant__ CUtensorMap tmSfA,
        const uint8_t* __restrict__ sfB_lt,
        uint8_t* __restrict__ D_fp8,
        uint8_t* __restrict__ D_lt_sf,
        int M) {
    constexpr int N_INTER = 2304, k_tiles = 40;
    constexpr int tiles_n64 = N_INTER / 64;   // 36
    constexpr int tiles_n128 = N_INTER / 128; // 18
    constexpr int AStage = 128 * 128;
    constexpr int BStage = 64 * 128;
    constexpr int SfBStage = 512;
    constexpr int StageStride = AStage + 2 * BStage + 2 * SfBStage; // 33,792 B
    constexpr int SfAGrpBytes = 128 * 16; // 2,048 B
    constexpr int SfABaseOff = 2 * StageStride; // 67,584 B
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ u64 full_bar[2], empty_bar[2];

    const int t = threadIdx.x, warp = t >> 5, l = t & 31, g_l = l >> 2, q = l & 3;
    const u32 base = sm_ptr(smem);
    const int tiles_m = ExactM128 ? (M >> 7) : ((M + 127) >> 7);
    const int total_tiles = tiles_m * tiles_n64;
    if constexpr (!Persistent) {
        if (blockIdx.x >= total_tiles) return;
    }

    if (!t) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            mb_init(sm_ptr(&full_bar[s]), 1);
            mb_init(sm_ptr(&empty_bar[s]), 256);
        }
        mb_publish();
    }
    __syncthreads();

    auto decode = [&](int tile_id, int& tm_i, int& tn64) {
        if constexpr (TileOrder == 0) {
            constexpr int GM = 16;
            const int per_g = GM * tiles_n64;
            const int grp = tile_id / per_g;
            const int m0_t = grp * GM;
            const int gm = min(GM, tiles_m - m0_t);
            const int in = tile_id - grp * per_g;
            tm_i = m0_t + (in % gm);
            tn64 = in / gm;
        } else {
            constexpr int GN = 4;
            const int per_g = GN * tiles_m;
            const int grp = tile_id / per_g;
            const int n0_t = grp * GN;
            const int gn = min(GN, tiles_n64 - n0_t);
            const int in = tile_id - grp * per_g;
            tn64 = n0_t + (in % gn);
            tm_i = in / gn;
        }
    };

    const int tile_end = Persistent ? total_tiles : (blockIdx.x + 1);
    const int tile_step = Persistent ? gridDim.x : total_tiles;

    int iter = 0;
    if (warp == 8) {
        if (elect_one_sync()) {
            for (int tile_id = blockIdx.x; tile_id < tile_end; tile_id += tile_step) {
                int tm_i, tn64;
                decode(tile_id, tm_i, tn64);
                const int m0 = tm_i << 7;
                const int n0_g = tn64 << 6;
                const int n0_u = N_INTER + n0_g;
                const int tn128 = tn64 >> 1;
                const uint8_t* sfbg_base = sfB_lt + (size_t)tn128 * k_tiles * 512u;
                const uint8_t* sfbu_base = sfB_lt + (size_t)(tiles_n128 + tn128) * k_tiles * 512u;
                #pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = iter + kt;
                    const int s = cur & 1;
                    if (cur >= 2) mb_wait(sm_ptr(&empty_bar[s]), ((cur - 2) >> 1) & 1);
                    const u32 dst = base + u32(s * StageStride);
                    const u32 fb = sm_ptr(&full_bar[s]);
                    const bool load_sfa = ((kt & 3) == 0);
                    mb_expect(fb, StageStride + (load_sfa ? SfAGrpBytes : 0));
                    tma2d(dst, tmA, kt << 7, m0, fb);
                    tma2d(dst + u32(AStage), tmB, kt << 7, n0_g, fb);
                    tma2d(dst + u32(AStage + BStage), tmB, kt << 7, n0_u, fb);
                    cp_bulk(dst + u32(AStage + 2 * BStage), sfbg_base + (size_t)kt * 512u, 512u, fb);
                    cp_bulk(dst + u32(AStage + 2 * BStage + SfBStage), sfbu_base + (size_t)kt * 512u, 512u, fb);
                    if (load_sfa) {
                        const int gs = (cur >> 2) & 1;
                        tma2d(base + u32(SfABaseOff + gs * SfAGrpBytes), tmSfA, (kt >> 2) * 16, m0, fb);
                    }
                }
                iter += k_tiles;
            }
        }
        return;
    }

    const int wm = warp >> 1, wn = warp & 1;
    const int m_off = wm * 32, n_off = wn * 32;
    const int b_row_in_16 = ((l >> 4) << 3) | (l & 7);
    const unsigned qmask = 15u << (l & 28);
    const int r128_0 = m_off + g_l + (q & 1) * 8;
    const int r128_1 = r128_0 + 16;

    for (int tile_id = blockIdx.x; tile_id < tile_end; tile_id += tile_step) {
        int tm_i, tn64;
        decode(tile_id, tm_i, tn64);
        const int m0 = tm_i << 7;
        const int n0_inter = tn64 << 6;
        const int tn128 = tn64 >> 1;
        const int half64 = tn64 & 1;
        const int c128_base = half64 * 64 + n_off + g_l;

        float acc_g[2][4][4] = {};
        float acc_u[2][4][4] = {};

        #pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int cur = iter + kt;
            const int s = cur & 1;
            const int phase = (cur >> 1) & 1;
            const int gs = (cur >> 2) & 1;

            mb_wait(sm_ptr(&full_bar[s]), phase);
            const u32 abuf = base + u32(s * StageStride);
            const u32 bg_buf = abuf + u32(AStage);
            const u32 bu_buf = bg_buf + u32(BStage);
            const u32* sfbg_sm = reinterpret_cast<const u32*>(smem + s * StageStride + AStage + 2 * BStage);
            const u32* sfbu_sm = sfbg_sm + 128;
            const u32* sfa_sm  = reinterpret_cast<const u32*>(smem + SfABaseOff + gs * SfAGrpBytes);

            const int k_sub = kt & 3;
            const u32 sa0 = sfa_sm[r128_0 * 4 + k_sub];
            const u32 sa1 = sfa_sm[r128_1 * 4 + k_sub];
            const int c_i0 = ((c128_base & 31) << 2) | (c128_base >> 5);
            const int c_i1 = (((c128_base + 8) & 31) << 2) | ((c128_base + 8) >> 5);
            const int c_i2 = (((c128_base + 16) & 31) << 2) | ((c128_base + 16) >> 5);
            const int c_i3 = (((c128_base + 24) & 31) << 2) | ((c128_base + 24) >> 5);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int chunk_a = 2 * j + (l >> 4);
                const int chunk_b = 2 * j + ((l >> 3) & 1);
                const uint4 a0 = ldm_x4(abuf + swz128(m_off + (l & 15), chunk_a));
                const uint4 a1 = ldm_x4(abuf + swz128(m_off + 16 + (l & 15), chunk_a));
                {
                    const uint4 b0 = ldm_x4(bg_buf + swz128(n_off + b_row_in_16, chunk_b));
                    const uint4 b1 = ldm_x4(bg_buf + swz128(n_off + 16 + b_row_in_16, chunk_b));
                    const u32 sg0 = sfbg_sm[c_i0], sg1 = sfbg_sm[c_i1], sg2 = sfbg_sm[c_i2], sg3 = sfbg_sm[c_i3];
                    mma_mxfp8(acc_g[0][0], a0, b0.x, b0.y, sa0, sg0, uint16_t(j));
                    mma_mxfp8(acc_g[0][1], a0, b0.z, b0.w, sa0, sg1, uint16_t(j));
                    mma_mxfp8(acc_g[0][2], a0, b1.x, b1.y, sa0, sg2, uint16_t(j));
                    mma_mxfp8(acc_g[0][3], a0, b1.z, b1.w, sa0, sg3, uint16_t(j));
                    mma_mxfp8(acc_g[1][0], a1, b0.x, b0.y, sa1, sg0, uint16_t(j));
                    mma_mxfp8(acc_g[1][1], a1, b0.z, b0.w, sa1, sg1, uint16_t(j));
                    mma_mxfp8(acc_g[1][2], a1, b1.x, b1.y, sa1, sg2, uint16_t(j));
                    mma_mxfp8(acc_g[1][3], a1, b1.z, b1.w, sa1, sg3, uint16_t(j));
                }
                {
                    const uint4 u0 = ldm_x4(bu_buf + swz128(n_off + b_row_in_16, chunk_b));
                    const uint4 u1 = ldm_x4(bu_buf + swz128(n_off + 16 + b_row_in_16, chunk_b));
                    const u32 su0 = sfbu_sm[c_i0], su1 = sfbu_sm[c_i1], su2 = sfbu_sm[c_i2], su3 = sfbu_sm[c_i3];
                    if (j == 3) mb_arrive(sm_ptr(&empty_bar[s]));
                    mma_mxfp8(acc_u[0][0], a0, u0.x, u0.y, sa0, su0, uint16_t(j));
                    mma_mxfp8(acc_u[0][1], a0, u0.z, u0.w, sa0, su1, uint16_t(j));
                    mma_mxfp8(acc_u[0][2], a0, u1.x, u1.y, sa0, su2, uint16_t(j));
                    mma_mxfp8(acc_u[0][3], a0, u1.z, u1.w, sa0, su3, uint16_t(j));
                    mma_mxfp8(acc_u[1][0], a1, u0.x, u0.y, sa1, su0, uint16_t(j));
                    mma_mxfp8(acc_u[1][1], a1, u0.z, u0.w, sa1, su1, uint16_t(j));
                    mma_mxfp8(acc_u[1][2], a1, u1.x, u1.y, sa1, su2, uint16_t(j));
                    mma_mxfp8(acc_u[1][3], a1, u1.z, u1.w, sa1, su3, uint16_t(j));
                }
            }
        }
        iter += k_tiles;

        const size_t dst_sf_tile = ((size_t)tm_i * tiles_n128 + tn128) * 512u;
        const int kb_in_4 = half64 * 2 + wn;
        if constexpr (ExactM128) {
            w73_shw13_emit_row_exact(D_fp8, D_lt_sf, dst_sf_tile, kb_in_4, m0, m_off + g_l, n0_inter, n_off, q, qmask,
                                     acc_g[0][0][0], acc_g[0][0][1], acc_g[0][1][0], acc_g[0][1][1],
                                     acc_g[0][2][0], acc_g[0][2][1], acc_g[0][3][0], acc_g[0][3][1],
                                     acc_u[0][0][0], acc_u[0][0][1], acc_u[0][1][0], acc_u[0][1][1],
                                     acc_u[0][2][0], acc_u[0][2][1], acc_u[0][3][0], acc_u[0][3][1]);
            w73_shw13_emit_row_exact(D_fp8, D_lt_sf, dst_sf_tile, kb_in_4, m0, m_off + 8 + g_l, n0_inter, n_off, q, qmask,
                                     acc_g[0][0][2], acc_g[0][0][3], acc_g[0][1][2], acc_g[0][1][3],
                                     acc_g[0][2][2], acc_g[0][2][3], acc_g[0][3][2], acc_g[0][3][3],
                                     acc_u[0][0][2], acc_u[0][0][3], acc_u[0][1][2], acc_u[0][1][3],
                                     acc_u[0][2][2], acc_u[0][2][3], acc_u[0][3][2], acc_u[0][3][3]);
            w73_shw13_emit_row_exact(D_fp8, D_lt_sf, dst_sf_tile, kb_in_4, m0, m_off + 16 + g_l, n0_inter, n_off, q, qmask,
                                     acc_g[1][0][0], acc_g[1][0][1], acc_g[1][1][0], acc_g[1][1][1],
                                     acc_g[1][2][0], acc_g[1][2][1], acc_g[1][3][0], acc_g[1][3][1],
                                     acc_u[1][0][0], acc_u[1][0][1], acc_u[1][1][0], acc_u[1][1][1],
                                     acc_u[1][2][0], acc_u[1][2][1], acc_u[1][3][0], acc_u[1][3][1]);
            w73_shw13_emit_row_exact(D_fp8, D_lt_sf, dst_sf_tile, kb_in_4, m0, m_off + 24 + g_l, n0_inter, n_off, q, qmask,
                                     acc_g[1][0][2], acc_g[1][0][3], acc_g[1][1][2], acc_g[1][1][3],
                                     acc_g[1][2][2], acc_g[1][2][3], acc_g[1][3][2], acc_g[1][3][3],
                                     acc_u[1][0][2], acc_u[1][0][3], acc_u[1][1][2], acc_u[1][1][3],
                                     acc_u[1][2][2], acc_u[1][2][3], acc_u[1][3][2], acc_u[1][3][3]);
        } else {
            w73_shw13_emit_row_tail(D_fp8, D_lt_sf, dst_sf_tile, kb_in_4, m0, m_off + g_l, M, n0_inter, n_off, q, qmask,
                                    acc_g[0][0][0], acc_g[0][0][1], acc_g[0][1][0], acc_g[0][1][1],
                                    acc_g[0][2][0], acc_g[0][2][1], acc_g[0][3][0], acc_g[0][3][1],
                                    acc_u[0][0][0], acc_u[0][0][1], acc_u[0][1][0], acc_u[0][1][1],
                                    acc_u[0][2][0], acc_u[0][2][1], acc_u[0][3][0], acc_u[0][3][1]);
            w73_shw13_emit_row_tail(D_fp8, D_lt_sf, dst_sf_tile, kb_in_4, m0, m_off + 8 + g_l, M, n0_inter, n_off, q, qmask,
                                    acc_g[0][0][2], acc_g[0][0][3], acc_g[0][1][2], acc_g[0][1][3],
                                    acc_g[0][2][2], acc_g[0][2][3], acc_g[0][3][2], acc_g[0][3][3],
                                    acc_u[0][0][2], acc_u[0][0][3], acc_u[0][1][2], acc_u[0][1][3],
                                    acc_u[0][2][2], acc_u[0][2][3], acc_u[0][3][2], acc_u[0][3][3]);
            w73_shw13_emit_row_tail(D_fp8, D_lt_sf, dst_sf_tile, kb_in_4, m0, m_off + 16 + g_l, M, n0_inter, n_off, q, qmask,
                                    acc_g[1][0][0], acc_g[1][0][1], acc_g[1][1][0], acc_g[1][1][1],
                                    acc_g[1][2][0], acc_g[1][2][1], acc_g[1][3][0], acc_g[1][3][1],
                                    acc_u[1][0][0], acc_u[1][0][1], acc_u[1][1][0], acc_u[1][1][1],
                                    acc_u[1][2][0], acc_u[1][2][1], acc_u[1][3][0], acc_u[1][3][1]);
            w73_shw13_emit_row_tail(D_fp8, D_lt_sf, dst_sf_tile, kb_in_4, m0, m_off + 24 + g_l, M, n0_inter, n_off, q, qmask,
                                    acc_g[1][0][2], acc_g[1][0][3], acc_g[1][1][2], acc_g[1][1][3],
                                    acc_g[1][2][2], acc_g[1][2][3], acc_g[1][3][2], acc_g[1][3][3],
                                    acc_u[1][0][2], acc_u[1][0][3], acc_u[1][1][2], acc_u[1][1][3],
                                    acc_u[1][2][2], acc_u[1][2][3], acc_u[1][3][2], acc_u[1][3][3]);
        }
    }
}

template <int TileOrder, bool Persistent = false, bool ExactM128 = true>
static inline bool launch_shared_w13_inst(const CUtensorMap& tmA, const CUtensorMap& tmB,
                                          const CUtensorMap& tmSfA, const uint8_t* sfB_lt,
                                          uint8_t* D_fp8, uint8_t* D_lt_sf,
                                          int M, int grid, cudaStream_t s) {
    constexpr int kSmem = 2 * (128 * 128 + 2 * 64 * 128 + 2 * 512) + 2 * 2048; // 71,680 B
    static const bool optin_ok = []() {
        cudaError_t ce = cudaFuncSetAttribute(
            reinterpret_cast<const void*>(w73_shared_w13_swiglu_fp8_lt_kernel<TileOrder, Persistent, ExactM128>),
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }();
    if (!optin_ok) return false;
    w73_shared_w13_swiglu_fp8_lt_kernel<TileOrder, Persistent, ExactM128>
        <<<grid, 288, kSmem, s>>>(tmA, tmB, tmSfA, sfB_lt, D_fp8, D_lt_sf, M);
    return cudaPeekAtLastError() == cudaSuccess;
}

static inline int device_sm_count() {
    static const int nsm = []() {
        int dev = 0, cnt = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        if (cudaDeviceGetAttribute(&cnt, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj < 12)
            return 0;
        return cnt;
    }();
    return nsm;
}

} // namespace detail

static inline int ws_gemm_mode() {
    static const int mode = []() {
        const char* v = std::getenv("DSV41_W73_WS_GEMM");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    return mode;
}

static inline int woa_custom_mode() {
    static const int mode = []() {
        const char* v = std::getenv("DSV41_W73_WOA_CUSTOM");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    return mode;
}

static inline int shared_fused_mode() {
    static const int mode = []() {
        const char* v = std::getenv("DSV41_W73_SHARED_FUSED");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    return mode;
}

static inline bool pf_any_m_on() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W73_PF_ANY_M");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}

static inline bool tail_opt_on() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W73_TAIL_OPT");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}

static inline int min_any_m_rows() {
    return (tail_opt_on() && pf_any_m_on()) ? 96 : 128;
}

// Compute fused shared_w13_full [4608, 5120] + SwiGLU (bf16-grid, limit=10.0) +
// MXFP8 + direct cuBLASLt 128x4 scale emit from raw row-major input_ue8m0.
static inline bool try_shared_w13_swiglu_fp8_lt(
    const uint8_t* A_fp8, const uint8_t* sfA_raw,
    const uint8_t* B_wt, const uint8_t* sfB_lt,
    uint8_t* D_fp8, uint8_t* D_lt_sf,
    int M, cudaStream_t s,
    size_t a_row_stride = 0, size_t sfa_row_stride = 0) {
    const int mode = shared_fused_mode();
    if (mode <= 0) return false;
    if (M < min_any_m_rows() || ((M & 127) != 0 && !pf_any_m_on())) return false;
    if (!A_fp8 || !sfA_raw || !B_wt || !sfB_lt || !D_fp8 || !D_lt_sf) return false;
    const size_t stA = a_row_stride ? a_row_stride : 5120u;
    const size_t stS = sfa_row_stride ? sfa_row_stride : 160u;
    if (stA < 5120u || stS < 160u || ((stA | stS) & 15u) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(A_fp8) | reinterpret_cast<uintptr_t>(sfA_raw) |
          reinterpret_cast<uintptr_t>(B_wt) | reinterpret_cast<uintptr_t>(sfB_lt) |
          reinterpret_cast<uintptr_t>(D_fp8) | reinterpret_cast<uintptr_t>(D_lt_sf)) & 15u) != 0)
        return false;

    const int nsm = detail::device_sm_count();
    if (nsm <= 0) return false;

    CUtensorMap tmA{}, tmB{}, tmSfA{};
    if (!detail::get_tma_box_strided(tmA, A_fp8, M, 5120, stA, 128, 128,
                                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE) ||
        !detail::get_tma_box(tmB, B_wt, 4608, 5120, 128, 64,
                             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE) ||
        !detail::get_tma_box_strided(tmSfA, sfA_raw, M, 160, stS, 16, 128,
                                     CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE))
        return false;

    const int total_tiles = ((M + 127) >> 7) * 36;
    const bool exact128 = ((M & 127) == 0);
    // Mode 1: non-persistent GM=16 (1 CTA/tile ~70us, yields immediately to high-priority fp8_ag/gather_band on s!)
    // Mode 2: non-persistent GN=4
    // Mode 3: persistent GM=16 capped at nsm/2 (24 SMs on GB10, leaving 24 SMs always free for gather_band/mHC!)
    // Mode 4: persistent GM=16 full nsm (48 SMs on GB10)
    if (mode == 2) {
        return exact128
            ? detail::launch_shared_w13_inst<1, false, true>(tmA, tmB, tmSfA, sfB_lt, D_fp8, D_lt_sf, M, total_tiles, s)
            : detail::launch_shared_w13_inst<1, false, false>(tmA, tmB, tmSfA, sfB_lt, D_fp8, D_lt_sf, M, total_tiles, s);
    }
    if (mode == 3) {
        const int half_grid = std::min(std::max(nsm / 2, 1), total_tiles);
        return exact128
            ? detail::launch_shared_w13_inst<0, true, true>(tmA, tmB, tmSfA, sfB_lt, D_fp8, D_lt_sf, M, half_grid, s)
            : detail::launch_shared_w13_inst<0, true, false>(tmA, tmB, tmSfA, sfB_lt, D_fp8, D_lt_sf, M, half_grid, s);
    }
    if (mode >= 4) {
        const int full_grid = std::min(nsm, total_tiles);
        return exact128
            ? detail::launch_shared_w13_inst<0, true, true>(tmA, tmB, tmSfA, sfB_lt, D_fp8, D_lt_sf, M, full_grid, s)
            : detail::launch_shared_w13_inst<0, true, false>(tmA, tmB, tmSfA, sfB_lt, D_fp8, D_lt_sf, M, full_grid, s);
    }
    return exact128
        ? detail::launch_shared_w13_inst<0, false, true>(tmA, tmB, tmSfA, sfB_lt, D_fp8, D_lt_sf, M, total_tiles, s)
        : detail::launch_shared_w13_inst<0, false, false>(tmA, tmB, tmSfA, sfB_lt, D_fp8, D_lt_sf, M, total_tiles, s);
}

// Compute 8-group wo_a MXFP8->MXFP8+interleaved-LT in a single persistent launch:
//   D_fp8[M, 8192] + D_lt_sf (interleaved cuBLASLt 128x4 layout for [M, 8192]).
// Returns true if handled on stream s, false to fall back to cuBLASLt 8-loop.
static inline bool try_woa_8g_fp8_out(
    const uint8_t* A_fp8, const uint8_t* sfA_lt,
    const uint8_t* B_wt, const uint8_t* sfB_lt,
    uint8_t* D_fp8, uint8_t* D_lt_sf,
    int M, cudaStream_t s) {
    const int mode = woa_custom_mode();
    if (mode <= 0) return false;
    if (M < min_any_m_rows() || ((M & 127) != 0 && !pf_any_m_on())) return false;
    if (!A_fp8 || !sfA_lt || !B_wt || !sfB_lt || !D_fp8 || !D_lt_sf) return false;
    if (((reinterpret_cast<uintptr_t>(A_fp8) | reinterpret_cast<uintptr_t>(B_wt) |
          reinterpret_cast<uintptr_t>(sfA_lt) | reinterpret_cast<uintptr_t>(sfB_lt) |
          reinterpret_cast<uintptr_t>(D_fp8) | reinterpret_cast<uintptr_t>(D_lt_sf)) & 15u) != 0)
        return false;

    const int nsm = detail::device_sm_count();
    if (nsm <= 0) return false;

    static const int env_promo = []() {
        const char* v = std::getenv("DSV41_W73_WOA_L2_PROMO");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    const CUtensorMapL2promotion promo =
        (env_promo == 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B :
        (env_promo == 2) ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B :
                           CU_TENSOR_MAP_L2_PROMOTION_NONE;

    CUtensorMap tmA{}, tmB{};
    if (!detail::get_tma_128(tmA, A_fp8, M, 32768, promo) ||
        !detail::get_tma_128(tmB, B_wt, 8192, 4096, promo))
        return false;

    const int total_tiles = 8 * ((M + 127) >> 7) * 8;
    const int grid = std::min(nsm, total_tiles);
    const bool exact128 = ((M & 127) == 0);
    if (mode >= 3) {
        return exact128
            ? detail::launch_woa_8g_inst<2, true>(tmA, tmB, sfA_lt, sfB_lt, D_fp8, D_lt_sf, M, grid, s)
            : detail::launch_woa_8g_inst<2, false>(tmA, tmB, sfA_lt, sfB_lt, D_fp8, D_lt_sf, M, grid, s);
    }
    if (mode == 2) {
        return exact128
            ? detail::launch_woa_8g_inst<1, true>(tmA, tmB, sfA_lt, sfB_lt, D_fp8, D_lt_sf, M, grid, s)
            : detail::launch_woa_8g_inst<1, false>(tmA, tmB, sfA_lt, sfB_lt, D_fp8, D_lt_sf, M, grid, s);
    }
    return exact128
        ? detail::launch_woa_8g_inst<0, true>(tmA, tmB, sfA_lt, sfB_lt, D_fp8, D_lt_sf, M, grid, s)
        : detail::launch_woa_8g_inst<0, false>(tmA, tmB, sfA_lt, sfB_lt, D_fp8, D_lt_sf, M, grid, s);
}

// Compute D[M, N] (BF16) = A_act[M, K] * B_wt[N, K]^T with native cuBLASLt UE8M0 scales.
// Returns true if handled on stream s, false to fall back to cuBLASLt.
static inline bool try_mxfp8_bf16_out(
    const uint8_t* A_act, const uint8_t* sfA_lt,
    const uint8_t* B_wt, const uint8_t* sfB_lt,
    __nv_bfloat16* D, int M, int N, int K, cudaStream_t s,
    int mode_override = -1, int group_override = 0, int promo_override = -1,
    int stream_store_override = -1) {
    const int mode = (mode_override >= 0) ? mode_override : ws_gemm_mode();
    if (mode <= 0) return false;
    if (M < 1024 || (M & 127) != 0 || (N & 127) != 0 || (K & 127) != 0 || K < 128)
        return false;
    if (!A_act || !sfA_lt || !B_wt || !sfB_lt || !D) return false;
    if (((reinterpret_cast<uintptr_t>(A_act) | reinterpret_cast<uintptr_t>(B_wt) |
          reinterpret_cast<uintptr_t>(sfA_lt) | reinterpret_cast<uintptr_t>(sfB_lt) |
          reinterpret_cast<uintptr_t>(D)) & 15u) != 0)
        return false;

    // Mode gating:
    //   1: wq_b only (N >= 16384)
    //   2: wq_b + wo_b (N >= 16384 || (N == 5120 && K == 8192))
    //   3: ALL eligible BF16-out dense MXFP8 GEMMs (M >= 1024)
    //   4: wq_b + wo_b + wqkv_a + idx_wq_b (N >= 1792)
    //   5: wo_b only (N == 5120 && K == 8192)
    if (mode == 1) {
        if (N < 16384) return false;
    } else if (mode == 2) {
        if (!(N >= 16384 || (N == 5120 && K == 8192))) return false;
    } else if (mode == 4) {
        if (N < 1792) return false;
    } else if (mode == 5) {
        if (!(N == 5120 && K == 8192)) return false;
    }

    const int nsm = detail::device_sm_count();
    if (nsm <= 0) return false;

    static const int env_group = []() {
        const char* v = std::getenv("DSV41_W73_WS_GROUP");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    static const int env_promo = []() {
        const char* v = std::getenv("DSV41_W73_WS_L2_PROMO");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    static const int env_cs = []() {
        const char* v = std::getenv("DSV41_W73_WS_STREAM_STORE");
        return (v && *v) ? std::atoi(v) : -1;
    }();

    const int pr_sel = (promo_override >= 0) ? promo_override : env_promo;
    const CUtensorMapL2promotion promo =
        (pr_sel == 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B :
        (pr_sel == 2) ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B :
                        CU_TENSOR_MAP_L2_PROMOTION_NONE;

    CUtensorMap tmA{}, tmB{};
    if (!detail::get_tma_128(tmA, A_act, M, K, promo) ||
        !detail::get_tma_128(tmB, B_wt, N, K, promo))
        return false;

    const int tiles_m = M >> 7, tiles_n = N >> 7;
    const int grid = std::min(nsm, tiles_m * tiles_n);
    const bool swizzle_n = (M > N);
    const int grp_sel = (group_override > 0) ? group_override : env_group;
    // Wave 73 (r27): wq_b (N>=16384, M=4096) uses grp=32 so A (5.24 MiB) stays
    // 100% pinned in GB10's 24 MiB L2 and B (41.9 MiB) is read 1x instead of 2x!
    const int grp = (grp_sel > 0) ? grp_sel
                  : (N >= 16384 ? 32 : (swizzle_n ? 16 : (M <= 2048 ? 16 : 8)));
    const int cs_sel = (stream_store_override >= 0) ? stream_store_override : env_cs;
    const bool stream_store = (cs_sel >= 0) ? (cs_sel != 0) : ((size_t)M * (size_t)N * 2ull >= (64ull << 20));

    if (swizzle_n) {
        if (stream_store) {
            return (grp >= 16)
                ? detail::launch_ws_inst<16, true, true>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K, grid, s)
                : detail::launch_ws_inst<8, true, true>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K, grid, s);
        } else {
            return (grp >= 16)
                ? detail::launch_ws_inst<16, true, false>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K, grid, s)
                : detail::launch_ws_inst<8, true, false>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K, grid, s);
        }
    } else {
        if (stream_store) {
            if (grp >= 32)
                return detail::launch_ws_inst<32, false, true>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K, grid, s);
            if (grp >= 16)
                return detail::launch_ws_inst<16, false, true>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K, grid, s);
            return detail::launch_ws_inst<8, false, true>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K, grid, s);
        } else {
            if (grp >= 32)
                return detail::launch_ws_inst<32, false, false>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K, grid, s);
            if (grp >= 16)
                return detail::launch_ws_inst<16, false, false>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K, grid, s);
            return detail::launch_ws_inst<8, false, false>(tmA, tmB, sfA_lt, sfB_lt, D, M, N, K, grid, s);
        }
    }
}

} // namespace v2_w73_gemm
} // namespace aldrise_dsv41
