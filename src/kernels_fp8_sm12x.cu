#include "dsv41_aldrise.cuh"
#include "tp4_fast_dense.cuh"
#include "v2_fp8x.cuh"
#include "v2_fp8h.cuh"
#include "v2_w73_mxfp8_gemm.cuh"
#include <map>
#include <memory>
#include <string>
#include <cstdlib>
#include <math_constants.h>
#include <tuple>
#include <type_traits>
#include <cmath>
#include <algorithm>
#include <mutex>
namespace aldrise_dsv41 {
// Set only while dispatching a pack of prompts whose individual local
// panels all use the <=48-row native accumulation order.
thread_local bool w49_short_pack = false;
__global__ void pack_lt_scales_kernel(const uint8_t* __restrict__ raw, uint8_t* __restrict__ dst,
        int rows, int cols, int row_block, int raw_pitch, int raw_col_off, int raw_rows) {
    int ng = (cols + 31) / 32, nk4 = (ng + 3) / 4, mtiles = (rows + 127) / 128;
    size_t total = (size_t)mtiles * nk4 * 512, i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int g4 = (int)(i & 3); size_t t = i >> 2;
    int b = (int)(t & 3); t >>= 2; int r = (int)(t & 31); t >>= 5;
    int k = (int)(t % nk4); size_t blk = t / nk4;
    int row = (int)(blk * 128 + b * 32 + r), group = k * 4 + g4;
    uint8_t v = 127;
    if (group < ng && row < rows) {
        int rr = row / row_block;
        if (rr < raw_rows) v = raw[(size_t)rr * raw_pitch + raw_col_off + group];
    }
    dst[i] = v; }
static cudaError_t launch_pack(const uint8_t* raw, uint8_t* dst, int rows, int cols,
        int row_block, int raw_pitch, int raw_col_off, int raw_rows, cudaStream_t s) {
    size_t bytes = Fp8GemmWorkspace::lt_packed_scale_bytes(rows, cols);
    pack_lt_scales_kernel<<<(int)((bytes + 255) / 256), 256, 0, s>>>(
        raw, dst, rows, cols, row_block, raw_pitch, raw_col_off, raw_rows);
    return cudaGetLastError(); }
__device__ __forceinline__ void warp_qscale(float val, uint8_t& ue, float& inv_s) {
    float m = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    ue = float_to_ue8m0_ceil(fmaxf(m, 1e-4f), 1.0f / 448.0f);
    inv_s = 1.0f / ue8m0_to_float(ue); }
__global__ void quantize_act_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ xf,
        uint8_t* __restrict__ xs, int M, int K) {
    int ng = (K + 31) / 32; long long total = (long long)M * ng;
    long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total) return;
    int lane = threadIdx.x & 31, row = (int)(wg / ng), kb = (int)(wg % ng), col = kb * 32 + lane;
    float val = col < K ? __bfloat162float(x[(size_t)row * K + col]) : 0.f;
    uint8_t ue; float inv_s; warp_qscale(val, ue, inv_s);
    if (col < K) {
        float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
        xf[(size_t)row * K + col] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    }
    if (lane == 0) xs[(size_t)row * ng + kb] = ue; }
// One eight-lane group encodes exactly one block of 32 contiguous
// elements. Quantization and rounding are unchanged from quantize_act_kernel.
__global__ void quantize_aligned_kernel(const __nv_bfloat16* __restrict__ x,
        uint8_t* __restrict__ xf, uint8_t* __restrict__ xs, unsigned count) {
    const unsigned base = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    const unsigned active = __ballot_sync(0xffffffffu, base < count);
    if (base >= count) return;
    float val[4], mag = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        val[j] = __bfloat162float(x[base + j]);
        mag = fmaxf(mag, fabsf(val[j]));
    }
    #pragma unroll
    for (int j = 4; j; j >>= 1)
        mag = fmaxf(mag, __shfl_xor_sync(active, mag, j, 8));
    uint8_t ue = float_to_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
    float inv_s = 1.f / ue8m0_to_float(ue);
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
        float2 v = make_float2(fminf(fmaxf(val[j] * inv_s, -448.f), 448.f),
                               fminf(fmaxf(val[j+1] * inv_s, -448.f), 448.f));
        *reinterpret_cast<uint16_t*>(xf + base + j) =
            __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
    }
    if ((base & 31) == 0) xs[base >> 5] = ue;
}
// Wave 72-r11: fused BF16 -> FP8 + direct cuBLASLt 128x4 swizzled UE8M0 scale emit
// (0-ULP identical to quantize_aligned_kernel + pack_lt_scales_kernel). Eliminates
// launch_pack on every M%128==0, K%128==0 prefill GEMM and uses vectorized uint2/uint32 I/O.
template <bool EvictFirst>
__global__ void quantize_aligned_lt_kernel(const __nv_bfloat16* __restrict__ x,
        uint8_t* __restrict__ xf, uint8_t* __restrict__ xs, uint8_t* __restrict__ x_lt,
        unsigned count, unsigned count_pad, int M_fp8_end, int ng, int nk4) {
    const unsigned base = 4u * (blockIdx.x * blockDim.x + threadIdx.x);
    if (base >= count_pad) return;
    if (base >= count) {
        const unsigned blk = base >> 5;
        const int row = int(blk / unsigned(ng));
        if (row < M_fp8_end) {
            *reinterpret_cast<uint32_t*>(xf + base) = 0u;
            if ((base & 31u) == 0u) xs[blk] = 127u;
        }
        if ((base & 31u) == 0u) {
            const int kb = int(blk - unsigned(row) * unsigned(ng));
            const size_t lt_off = ((size_t)(row >> 7) * (size_t)nk4 + (size_t)(kb >> 2)) * 512u
                                + (size_t)(row & 31) * 16u
                                + (size_t)((row >> 5) & 3) * 4u
                                + (size_t)(kb & 3);
            x_lt[lt_off] = 127u;
        }
        return;
    }
    const unsigned active = __ballot_sync(0xffffffffu, true);
    uint2 raw2;
    if constexpr (EvictFirst) {
        unsigned long long pol;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(raw2.x), "=r"(raw2.y) : "l"(x + base), "l"(pol));
    } else {
        raw2 = *reinterpret_cast<const uint2*>(x + base);
    }
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw2.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw2.y);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    float mag = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    #pragma unroll
    for (int j = 4; j; j >>= 1)
        mag = fmaxf(mag, __shfl_xor_sync(active, mag, j, 8));
    const uint8_t ue = float_to_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
    const float inv_s = 1.f / ue8m0_to_float(ue);
    const uint16_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(f0.x * inv_s, -448.f), 448.f),
                    fminf(fmaxf(f0.y * inv_s, -448.f), 448.f)),
        __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(f1.x * inv_s, -448.f), 448.f),
                    fminf(fmaxf(f1.y * inv_s, -448.f), 448.f)),
        __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(xf + base) = uint32_t(p0) | (uint32_t(p1) << 16);
    if ((base & 31u) == 0u) {
        const unsigned blk = base >> 5;
        xs[blk] = ue;
        const int row = int(blk / unsigned(ng));
        const int kb  = int(blk - unsigned(row) * unsigned(ng));
        const size_t lt_off = ((size_t)(row >> 7) * (size_t)nk4 + (size_t)(kb >> 2)) * 512u
                            + (size_t)(row & 31) * 16u
                            + (size_t)((row >> 5) & 3) * 4u
                            + (size_t)(kb & 3);
        x_lt[lt_off] = ue;
    }
}
__global__ void k_w72_interleave_woa_sd_scales(const uint4* __restrict__ src_g_major,
                                               uint4* __restrict__ dst_lt,
                                               int mtiles, int g_local, int nk4_g) {
    const int tile = blockIdx.x;
    const int nk4_tot = g_local * nk4_g;
    const int mt = tile / nk4_tot;
    const int k4_all = tile - mt * nk4_tot;
    const int g = k4_all / nk4_g;
    const int k4_loc = k4_all - g * nk4_g;
    const int lane = threadIdx.x;
    const size_t src_tile = ((size_t)g * (size_t)mtiles + (size_t)mt) * (size_t)nk4_g + (size_t)k4_loc;
    dst_lt[(size_t)tile * 32u + lane] = src_g_major[src_tile * 32u + lane];
}
__global__ void quantize_inplace_kernel(__nv_bfloat16* __restrict__ x, int M, int K) {
    int ng = (K + 31) / 32; long long total = (long long)M * ng;
    long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total) return;
    int lane = threadIdx.x & 31, row = (int)(wg / ng), kb = (int)(wg % ng), col = kb * 32 + lane;
    float val = col < K ? __bfloat162float(x[(size_t)row * K + col]) : 0.f;
    uint8_t ue; float inv_s; warp_qscale(val, ue, inv_s);
    if (col < K) {
        float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
        __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        __half hv = __half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
        x[(size_t)row * K + col] = __float2bfloat16(__half2float(hv) * ue8m0_to_float(ue));
    } }
__device__ __forceinline__ void store_out(float* p, float v) { *p = v; }
__device__ __forceinline__ void store_out(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
template <typename OutT, bool STAGE_B, bool DECODE32 = false>
__global__ void fp8_mma_kernel(const uint8_t* __restrict__ A, int lda, const uint8_t* __restrict__ sA,
        int ldsa, int sa_g, int a_g, const uint8_t* __restrict__ B, int ldb,
        const uint8_t* __restrict__ sB, int ldsb, int sb_g, int b_g,
        OutT* __restrict__ C, int ldc, int c_g, int M, int N, int K,
        int split_k = 1, size_t split_stride = 0,
        const DeviceStepState* __restrict__ skip_step = nullptr, int skip_max_sp = -1) {
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    // Dispatch K slices together so consecutive CTAs read neighboring
    // spans from the same weight rows. The split boundaries and sum order stay fixed.
    const int batch = DECODE32 ? blockIdx.x : blockIdx.z;
    const int tile = DECODE32 ? blockIdx.z : blockIdx.x;
    int gz = batch / split_k;
    int sk = batch - gz * split_k;
    int k_blocks_total = K >> 5;
    int k_blocks_per_sk = k_blocks_total / split_k;
    int k_begin = (sk * k_blocks_per_sk) << 5;
    int k_end = (sk == split_k - 1) ? K : ((sk + 1) * k_blocks_per_sk) << 5;
    A += (size_t)gz * a_g; sA += (size_t)gz * sa_g; B += (size_t)gz * b_g;
    sB += (size_t)gz * sb_g; C += (size_t)sk * split_stride + (size_t)gz * c_g;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid = lane & 3;
    constexpr int tile_n = DECODE32 ? 32 : 64;
    int n0 = tile * tile_n + warp * 8, m0 = blockIdx.y * 16;
    int col_b = n0 + group, row0 = m0 + group, row1 = row0 + 8;
    bool nv = DECODE32 || n0 < N, r0v = row0 < M, r1v = row1 < M;
    __shared__ __align__(16) uint32_t sA_tile[2][16 * 20];
    __shared__ __align__(16) uint32_t sB_tile[STAGE_B ? 2 : 1][STAGE_B ? tile_n * 20 : 1];
    __shared__ float sA_s[2][16][2];
    int lrA = threadIdx.x >> (DECODE32 ? 3 : 4), cw = threadIdx.x & (DECODE32 ? 7 : 15);
    int lrB = threadIdx.x >> 2, ckB = threadIdx.x & 3;
    int srow = threadIdx.x >> 1, ssub = threadIdx.x & 1;
    int growA = m0 + lrA, growB = tile * tile_n + lrB, sr = m0 + srow;
    int lr_w = warp * 8 + group;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    auto stage_a = [&](int slot, uint2 x) {
        if constexpr (DECODE32)
            *reinterpret_cast<uint2*>(&sA_tile[slot][lrA * 20 + 2 * cw]) = x;
        else
            sA_tile[slot][lrA * 20 + cw] = x.x;
    };
    auto load_a = [&](int off) {
        if (growA >= M) return make_uint2(0, 0);
        const auto* q = A + (size_t)growA * lda + off;
        if constexpr (DECODE32) return __ldg(reinterpret_cast<const uint2*>(q + cw * 8));
        else return make_uint2(__ldg(reinterpret_cast<const unsigned*>(q + cw * 4)), 0);
    };
    int k = k_begin;
    if (k + 64 <= k_end) {
        stage_a(0, load_a(k));
        if constexpr (STAGE_B) {
            uint4 bv = make_uint4(0, 0, 0, 0);
            if (DECODE32 || growB < N) bv = __ldcs((const uint4*)(B + (size_t)growB * ldb + k + ckB * 16));
            *(uint4*)&sB_tile[0][lrB * 20 + ckB * 4] = bv;
        }
        if (threadIdx.x < 32) {
            int kb = (k >> 5) + ssub;
            sA_s[0][srow][ssub] = (sr < M) ? ue8m0_to_float(__ldg(sA + (size_t)sr * ldsa + kb)) : 0.f;
        }
        __syncthreads();
    }
    int buf = 0;
    for (; k + 64 <= k_end; k += 64) {
        uint32_t b0 = 0, b1 = 0, b0n = 0, b1n = 0;
        uint4 bv_next = make_uint4(0, 0, 0, 0);
        if constexpr (!STAGE_B) {
            if (col_b < N) {
                const uint8_t* bp = B + (size_t)col_b * ldb + k + tid * 4;
                b0 = __ldg((const uint32_t*)(bp));
                b1 = __ldg((const uint32_t*)(bp + 16));
                b0n = __ldg((const uint32_t*)(bp + 32));
                b1n = __ldg((const uint32_t*)(bp + 48));
            }
        }
        int k2 = k + 64;
        bool has_next = (k2 + 64 <= k_end);
        uint2 av_next = {};
        uint8_t sn_raw = 127;
        bool sn_ok = false;
        if (has_next) {
            if constexpr (STAGE_B) {
                if (DECODE32 || growB < N) bv_next = __ldcs((const uint4*)(B + (size_t)growB * ldb + k2 + ckB * 16));
            }
            av_next = load_a(k2);
            if (threadIdx.x < 32 && sr < M) {
                sn_raw = __ldg(sA + (size_t)sr * ldsa + (k2 >> 5) + ssub);
                sn_ok = true;
            }
        }
        int kb = k >> 5;
        float sb = nv ? ue8m0_to_float(sB[(size_t)(n0 >> 5) * ldsb + kb]) : 0.f;
        float sbn = nv ? ue8m0_to_float(sB[(size_t)(n0 >> 5) * ldsb + kb + 1]) : 0.f;
        float sa00 = sA_s[buf][group][0], sa10 = sA_s[buf][group + 8][0];
        float sa01 = sA_s[buf][group][1], sa11 = sA_s[buf][group + 8][1];
        uint32_t a0 = sA_tile[buf][group * 20 + tid];
        uint32_t a1 = sA_tile[buf][(group + 8) * 20 + tid];
        uint32_t a2 = sA_tile[buf][group * 20 + 4 + tid];
        uint32_t a3 = sA_tile[buf][(group + 8) * 20 + 4 + tid];
        uint32_t a0n = sA_tile[buf][group * 20 + 8 + tid];
        uint32_t a1n = sA_tile[buf][(group + 8) * 20 + 8 + tid];
        uint32_t a2n = sA_tile[buf][group * 20 + 12 + tid];
        uint32_t a3n = sA_tile[buf][(group + 8) * 20 + 12 + tid];
        if constexpr (STAGE_B) {
            b0 = sB_tile[buf][lr_w * 20 + tid];
            b1 = sB_tile[buf][lr_w * 20 + 4 + tid];
            b0n = sB_tile[buf][lr_w * 20 + 8 + tid];
            b1n = sB_tile[buf][lr_w * 20 + 12 + tid];
        }
        float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
        acc0 = fmaf(t0, sa00 * sb, acc0); acc1 = fmaf(t1, sa00 * sb, acc1);
        acc2 = fmaf(t2, sa10 * sb, acc2); acc3 = fmaf(t3, sa10 * sb, acc3);
        t0 = 0.f; t1 = 0.f; t2 = 0.f; t3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
            : "r"(a0n), "r"(a1n), "r"(a2n), "r"(a3n), "r"(b0n), "r"(b1n));
#endif
        acc0 = fmaf(t0, sa01 * sbn, acc0); acc1 = fmaf(t1, sa01 * sbn, acc1);
        acc2 = fmaf(t2, sa11 * sbn, acc2); acc3 = fmaf(t3, sa11 * sbn, acc3);
        if (has_next) {
            if constexpr (STAGE_B)
                *(uint4*)&sB_tile[buf ^ 1][lrB * 20 + ckB * 4] = bv_next;
            stage_a(buf ^ 1, av_next);
            if (threadIdx.x < 32)
                sA_s[buf ^ 1][srow][ssub] = sn_ok ? ue8m0_to_float(sn_raw) : 0.f;
        }
        __syncthreads();
        buf ^= 1;
    }
    if (k < k_end) {
        uint32_t av = (growA < M && cw < 8)
            ? __ldg((const uint32_t*)(A + (size_t)growA * lda + k + cw * 4)) : 0u;
        sA_tile[buf][lrA * 20 + cw] = av;
        if constexpr (STAGE_B) {
            uint4 bv = make_uint4(0, 0, 0, 0);
            if (growB < N && ckB < 2)
                bv = __ldcs((const uint4*)(B + (size_t)growB * ldb + k + ckB * 16));
            *(uint4*)&sB_tile[buf][lrB * 20 + ckB * 4] = bv;
        }
        if (threadIdx.x < 32)
            sA_s[buf][srow][ssub] = (ssub == 0 && sr < M)
                ? ue8m0_to_float(sA[(size_t)sr * ldsa + (k >> 5)]) : 0.f;
        __syncthreads();
        uint32_t b0 = 0, b1 = 0;
        if constexpr (STAGE_B) {
            b0 = sB_tile[buf][lr_w * 20 + tid];
            b1 = sB_tile[buf][lr_w * 20 + 4 + tid];
        } else if (col_b < N) {
            const uint8_t* bp = B + (size_t)col_b * ldb + k + tid * 4;
            b0 = __ldg((const uint32_t*)(bp));
            b1 = __ldg((const uint32_t*)(bp + 16));
        }
        float sb = nv ? ue8m0_to_float(sB[(size_t)(n0 >> 5) * ldsb + (k >> 5)]) : 0.f;
        float sa0 = sA_s[buf][group][0], sa1 = sA_s[buf][group + 8][0];
        uint32_t a0 = sA_tile[buf][group * 20 + tid];
        uint32_t a1 = sA_tile[buf][(group + 8) * 20 + tid];
        uint32_t a2 = sA_tile[buf][group * 20 + 4 + tid];
        uint32_t a3 = sA_tile[buf][(group + 8) * 20 + 4 + tid];
        float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
        acc0 = fmaf(t0, sa0 * sb, acc0); acc1 = fmaf(t1, sa0 * sb, acc1);
        acc2 = fmaf(t2, sa1 * sb, acc2); acc3 = fmaf(t3, sa1 * sb, acc3);
    }
    int c0 = n0 + tid * 2, c1 = c0 + 1;
    if (r0v && c0 < N) store_out(C + (size_t)row0 * ldc + c0, acc0);
    if (r0v && c1 < N) store_out(C + (size_t)row0 * ldc + c1, acc1);
    if (r1v && c0 < N) store_out(C + (size_t)row1 * ldc + c0, acc2);
    if (r1v && c1 < N) store_out(C + (size_t)row1 * ldc + c1, acc3); }
template <typename OutT>
static void launch_fp8_mma(dim3 g, const uint8_t* A, int lda, const uint8_t* sA,
        int ldsa, int sa_g, int a_g, const uint8_t* B, int ldb,
        const uint8_t* sB, int ldsb, int sb_g, int b_g,
        OutT* C, int ldc, int c_g, int M, int N, int K,
        int split_k, size_t split_stride, bool staged, cudaStream_t s,
        const DeviceStepState* skip_step = nullptr, int skip_max_sp = -1) {
    // Four warps share 32 output columns. Keep the original geometry
    // for unsplit, unaligned and large projections.
    if (staged && split_k > 1 && (M <= 16 || wide_verify_dispatch) && N % 64 == 0 && g.x <= 32767 &&
        (reinterpret_cast<uintptr_t>(A) & 7) == 0) {
        const dim3 blocks(g.z, g.y, 2 * g.x);
        fp8_mma_kernel<OutT, true, true><<<blocks, 128, 0, s>>>(A, lda, sA, ldsa, sa_g, a_g, B, ldb,
            sB, ldsb, sb_g, b_g, C, ldc, c_g, M, N, K, split_k, split_stride, skip_step, skip_max_sp);
    } else if (staged)
        fp8_mma_kernel<OutT, true><<<g, 256, 0, s>>>(A, lda, sA, ldsa, sa_g, a_g, B, ldb,
            sB, ldsb, sb_g, b_g, C, ldc, c_g, M, N, K, split_k, split_stride, skip_step, skip_max_sp);
    else
        fp8_mma_kernel<OutT, false><<<g, 256, 0, s>>>(A, lda, sA, ldsa, sa_g, a_g, B, ldb,
            sB, ldsb, sb_g, b_g, C, ldc, c_g, M, N, K, split_k, split_stride, skip_step, skip_max_sp);
}
template <typename OutT>
__global__ void reduce_splitk_kernel(const float* __restrict__ partials, OutT* __restrict__ dst,
        size_t stride, int split_k,
        const DeviceStepState* __restrict__ skip_step = nullptr, int skip_max_sp = -1) {
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    float s = 0.f;
    for (int sk = 0; sk < split_k; ++sk) s += partials[(size_t)sk * stride + i];
    store_out(dst + i, s);
}
__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]); }
__global__ void f32_to_bf16_strided_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
        int M, int N, int ldc) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * (size_t)N;
    if (i >= total) return;
    int r = (int)(i / (size_t)N);
    int c = (int)(i - (size_t)r * (size_t)N);
    dst[(size_t)r * (size_t)ldc + (size_t)c] = __float2bfloat16(src[i]); }
__global__ void top1_kernel(const float* __restrict__ logits, int pitch, int valid,
        Top1Pair* __restrict__ out, int M, int vocab_offset) {
    int row = blockIdx.x; if (row >= M) return;
    int n = valid < pitch ? valid : pitch;
    const float* p = logits + (size_t)row * pitch;
    float best = -3.402823466e+38F; int besti = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = p[i]; if (v > best || (v == best && i < besti)) { best = v; besti = i; } }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o); int oi = __shfl_xor_sync(0xffffffffu, besti, o);
        if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; } }
    __shared__ float sv[8]; __shared__ int si[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sv[warp] = best; si[warp] = besti; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        best = lane < nw ? sv[lane] : -3.402823466e+38F; besti = lane < nw ? si[lane] : 0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, o); int oi = __shfl_xor_sync(0xffffffffu, besti, o);
            if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; } }
        if (lane == 0) { out[row].logit = best; out[row].token_id = vocab_offset + besti; } } }

// ----------------------------------------------------------------------------
// Stock BF16 LM head: FP32-accumulating BF16 MMA kernel for small M (<= 16).
// 8 warps (256 threads), 64 N-rows/block, K tile = 64 bf16, double-buffered
// shared staging of A[16, 64] and B[64, 64]; each warp computes one m16n8 tile.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void bf16_head_mma_kernel(const __nv_bfloat16* __restrict__ A,
                          const __nv_bfloat16* __restrict__ B,
                          float* __restrict__ C,
                          int M, int N, int K) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int nbase = blockIdx.x * 64;
    const int ntiles = K / 64;

    // 72-bf16 (9 uint4) padded row stride removes 8-way shared bank conflicts.
    constexpr int S_ROW_U4 = 9;
    constexpr int S_ROW_BF16 = S_ROW_U4 * 8;
    __shared__ __align__(16) uint4 sA_u4[2][16 * S_ROW_U4];
    __shared__ __align__(16) uint4 sB_u4[2][64 * S_ROW_U4];

    const int a_row = tid >> 3;
    const int a_ck = tid & 7;
    const int b_row0 = tid >> 3;
    const int b_ck0 = tid & 7;
    const int b_row1 = (tid + 256) >> 3;
    const int b_ck1 = (tid + 256) & 7;
    const int sB_row = warp * 8 + group;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    auto load_a = [&](int kt, uint4& v) {
        if (tid < 128) {
            if (a_row < M)
                v = __ldg(reinterpret_cast<const uint4*>(
                    A + (size_t)a_row * K + (size_t)kt * 64 + a_ck * 8));
            else
                v = make_uint4(0, 0, 0, 0);
        }
    };
    auto load_b = [&](int kt, uint4& v0, uint4& v1) {
        int gr0 = nbase + b_row0;
        v0 = (gr0 < N)
            ? __ldcs(reinterpret_cast<const uint4*>(
                  B + (size_t)gr0 * K + (size_t)kt * 64 + b_ck0 * 8))
            : make_uint4(0, 0, 0, 0);
        int gr1 = nbase + b_row1;
        v1 = (gr1 < N)
            ? __ldcs(reinterpret_cast<const uint4*>(
                  B + (size_t)gr1 * K + (size_t)kt * 64 + b_ck1 * 8))
            : make_uint4(0, 0, 0, 0);
    };

    uint4 a_reg = make_uint4(0, 0, 0, 0), b_reg0, b_reg1;
    load_a(0, a_reg);
    load_b(0, b_reg0, b_reg1);
    if (tid < 128) sA_u4[0][a_row * S_ROW_U4 + a_ck] = a_reg;
    sB_u4[0][b_row0 * S_ROW_U4 + b_ck0] = b_reg0;
    sB_u4[0][b_row1 * S_ROW_U4 + b_ck1] = b_reg1;
    __syncthreads();

    int buf = 0;
    for (int kt = 0; kt < ntiles; ++kt) {
        bool has_next = (kt + 1 < ntiles);
        uint4 na = make_uint4(0, 0, 0, 0), nb0, nb1;
        if (has_next) {
            load_a(kt + 1, na);
            load_b(kt + 1, nb0, nb1);
        }
        const __nv_bfloat16* sA = reinterpret_cast<const __nv_bfloat16*>(sA_u4[buf]);
        const __nv_bfloat16* sB = reinterpret_cast<const __nv_bfloat16*>(sB_u4[buf]);
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            int koff = ks + t4 * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff + 8);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff + 8);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff + 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
        }
        if (has_next) {
            if (tid < 128) sA_u4[buf ^ 1][a_row * S_ROW_U4 + a_ck] = na;
            sB_u4[buf ^ 1][b_row0 * S_ROW_U4 + b_ck0] = nb0;
            sB_u4[buf ^ 1][b_row1 * S_ROW_U4 + b_ck1] = nb1;
        }
        __syncthreads();
        buf ^= 1;
    }

    int row0 = group;
    int row1 = group + 8;
    int col0 = nbase + warp * 8 + t4 * 2;
    int col1 = col0 + 1;
    if (row0 < M && col0 < N) C[(size_t)row0 * N + col0] = d0;
    if (row0 < M && col1 < N) C[(size_t)row0 * N + col1] = d1;
    if (row1 < M && col0 < N) C[(size_t)row1 * N + col0] = d2;
    if (row1 < M && col1 < N) C[(size_t)row1 * N + col1] = d3;
}

static cublasHandle_t bf16_head_cublas_handle() {
    static cublasHandle_t h = nullptr;
    static std::once_flag once;
    std::call_once(once, []() {
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
    });
    return h;
}

cudaError_t head_gemm_bf16_f32(const __nv_bfloat16* x, const __nv_bfloat16* head_bf16,
                               int head_rows, float* logits, int M, cudaStream_t s) {
    if (!x || !head_bf16 || !logits || M <= 0 || head_rows <= 0)
        return cudaErrorInvalidValue;
    const int K = HIDDEN_DIM;
    if (M <= 16) {
        if ((K & 63) != 0) return cudaErrorInvalidValue;
        int blocks = (head_rows + 63) / 64;
        bf16_head_mma_kernel<<<blocks, 256, 0, s>>>(
            x, head_bf16, logits, M, head_rows, K);
        return cudaGetLastError();
    }
    cublasHandle_t h = bf16_head_cublas_handle();
    if (!h) return cudaErrorUnknown;
    cublasSetStream(h, s);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        head_rows, M, K,
        &alpha,
        head_bf16, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        logits, CUDA_R_32F, head_rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

// Fused Stock BF16 LM head MMA + CTA-local 64-col Top-1 reduction for M <= 16:
// Eliminates all 86,272 172KB-strided uncoalesced global logit writes (2.76 MB DRAM bounce) and uses __ldcs
// so streaming the 441.7 MB BF16 LM head never evicts L2-resident activations, KV rings, or DSpark Markov head!
template<bool Indexed=false, int MT=1, bool AllowEmpty=false>
__global__ __launch_bounds__(256)
void bf16_head_mma_top1_kernel(const __nv_bfloat16* __restrict__ A,
                               const __nv_bfloat16* __restrict__ B,
                               Top1Pair* __restrict__ partials,
                               int M, int N, int valid, int K,
                               int num_blocks, int vocab_offset,
                               const int* ids=nullptr, const int* count=nullptr) {
    static_assert(MT >= 1 && MT <= 3, "head MT");
    constexpr int ROWS = 16 * MT;
    constexpr int PASSES = (ROWS + 31) / 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int nbase = blockIdx.x * 64;
    const int ntiles = K / 64;
    const int candidates = Indexed ? *count : valid;
    // Wave 57: with a provable global lower bound across TP ranks, count==0
    // means no row in this shard can beat the winning rank -> exit immediately.
    if constexpr (Indexed && AllowEmpty) {
        if (candidates == 0) {
            if (tid < M) partials[tid * num_blocks + blockIdx.x] = Top1Pair{-CUDART_INF_F, vocab_offset};
            return;
        }
    }
    // Fall back to the exhaustive order on an empty or very wide union.
    const bool gather = Indexed && candidates > 0 && candidates < valid / 2;
    const int limit = gather ? candidates : valid;
    if (Indexed && nbase >= limit) {
        if (tid < M) partials[tid * num_blocks + blockIdx.x] = Top1Pair{-CUDART_INF_F, vocab_offset};
        return;
    }
    auto row_id = [&](int i) { return gather && i < limit ? ids[i] : i; };


    constexpr int S_ROW_U4 = 9;
    constexpr int S_ROW_BF16 = S_ROW_U4 * 8;
    __shared__ __align__(16) uint4 sA_u4[2][ROWS * S_ROW_U4];
    __shared__ __align__(16) uint4 sB_u4[2][64 * S_ROW_U4];

    const int a_ck = tid & 7;
    const int b_row0 = tid >> 3;
    const int b_ck0 = tid & 7;
    const int b_row1 = (tid + 256) >> 3;
    const int b_ck1 = (tid + 256) & 7;
    const int sB_row = warp * 8 + group;

    float d0[MT], d1[MT], d2[MT], d3[MT];
#pragma unroll
    for (int q = 0; q < MT; ++q) { d0[q] = d1[q] = d2[q] = d3[q] = 0.f; }

    auto load_a = [&](int kt, uint4 (&v)[PASSES]) {
#pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            const int row = pass * 32 + (tid >> 3);
            if (row < ROWS) {
                if (row < M)
                    v[pass] = __ldg(reinterpret_cast<const uint4*>(
                        A + (size_t)row * K + (size_t)kt * 64 + a_ck * 8));
                else
                    v[pass] = make_uint4(0, 0, 0, 0);
            }
        }
    };
    const int gr0 = row_id(nbase + b_row0);
    const int gr1 = row_id(nbase + b_row1);
    auto load_b = [&](int kt, uint4& v0, uint4& v1) {
        v0 = (gr0 < N)
            ? __ldcs(reinterpret_cast<const uint4*>(
                  B + (size_t)gr0 * K + (size_t)kt * 64 + b_ck0 * 8))
            : make_uint4(0, 0, 0, 0);
        v1 = (gr1 < N)
            ? __ldcs(reinterpret_cast<const uint4*>(
                  B + (size_t)gr1 * K + (size_t)kt * 64 + b_ck1 * 8))
            : make_uint4(0, 0, 0, 0);
    };

    uint4 a_reg[PASSES], b_reg0, b_reg1;
    load_a(0, a_reg);
    load_b(0, b_reg0, b_reg1);
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        const int row = pass * 32 + (tid >> 3);
        if (row < ROWS) sA_u4[0][row * S_ROW_U4 + a_ck] = a_reg[pass];
    }
    sB_u4[0][b_row0 * S_ROW_U4 + b_ck0] = b_reg0;
    sB_u4[0][b_row1 * S_ROW_U4 + b_ck1] = b_reg1;
    __syncthreads();

    int buf = 0;
    for (int kt = 0; kt < ntiles; ++kt) {
        bool has_next = (kt + 1 < ntiles);
        uint4 na[PASSES], nb0, nb1;
        if (has_next) {
            load_a(kt + 1, na);
            load_b(kt + 1, nb0, nb1);
        }
        const __nv_bfloat16* sA = reinterpret_cast<const __nv_bfloat16*>(sA_u4[buf]);
        const __nv_bfloat16* sB = reinterpret_cast<const __nv_bfloat16*>(sB_u4[buf]);
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            int koff = ks + t4 * 2;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff + 8);
#pragma unroll
            for (int q = 0; q < MT; ++q) {
                const __nv_bfloat16* sAq = sA + (q * 16) * S_ROW_BF16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(sAq + group * S_ROW_BF16 + koff);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(sAq + (group + 8) * S_ROW_BF16 + koff);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(sAq + group * S_ROW_BF16 + koff + 8);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(sAq + (group + 8) * S_ROW_BF16 + koff + 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d0[q]), "+f"(d1[q]), "+f"(d2[q]), "+f"(d3[q])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
            }
        }
        if (has_next) {
#pragma unroll
            for (int pass = 0; pass < PASSES; ++pass) {
                const int row = pass * 32 + (tid >> 3);
                if (row < ROWS) sA_u4[buf ^ 1][row * S_ROW_U4 + a_ck] = na[pass];
            }
            sB_u4[buf ^ 1][b_row0 * S_ROW_U4 + b_ck0] = nb0;
            sB_u4[buf ^ 1][b_row1 * S_ROW_U4 + b_ck1] = nb1;
        }
        __syncthreads();
        buf ^= 1;
    }

    const int lim = (limit < N) ? limit : N;
    const int col0 = nbase + warp * 8 + t4 * 2;
    const int col1 = col0 + 1;
    const int id0 = row_id(col0), id1 = row_id(col1);
    __shared__ float s_wval[MT][16][8];
    __shared__ int   s_widx[MT][16][8];

#pragma unroll
    for (int q = 0; q < MT; ++q) {
        {
            float bv = (col0 < lim) ? d0[q] : -3.402823466e+38F;
            int   bi = (col0 < lim) ? id0 : 0;
            if (col1 < lim && (d1[q] > bv || (d1[q] == bv && id1 < bi))) { bv = d1[q]; bi = id1; }
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (t4 == 0) { s_wval[q][group][warp] = bv; s_widx[q][group][warp] = bi; }
        }
        {
            float bv = (col0 < lim) ? d2[q] : -3.402823466e+38F;
            int   bi = (col0 < lim) ? id0 : 0;
            if (col1 < lim && (d3[q] > bv || (d3[q] == bv && id1 < bi))) { bv = d3[q]; bi = id1; }
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (t4 == 0) { s_wval[q][group + 8][warp] = bv; s_widx[q][group + 8][warp] = bi; }
        }
    }
    __syncthreads();

    for (int base = 0; base < ROWS; base += 32) {
        const int r = base + (tid >> 3);
        if (r >= ROWS) continue;
        const int q = r >> 4, r16 = r & 15;
        const int w = tid & 7;
        float bv = (r < M) ? s_wval[q][r16][w] : -3.402823466e+38F;
        int   bi = (r < M) ? s_widx[q][r16][w] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (r < M && w == 0) {
            partials[(size_t)r * num_blocks + blockIdx.x] = Top1Pair{bv, vocab_offset + bi};
        }
    }
}

__global__ __launch_bounds__(256)
void top1_reduce_blocks_kernel(const Top1Pair* __restrict__ partials, int num_blocks,
                               Top1Pair* __restrict__ out, int M, int vocab_offset) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const Top1Pair* p = partials + (size_t)row * num_blocks;
    float best = -3.402823466e+38F;
    int   besti = vocab_offset;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        Top1Pair cur = p[i];
        if (cur.logit > best || (cur.logit == best && cur.token_id < besti)) {
            best = cur.logit;
            besti = cur.token_id;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int   oi = __shfl_xor_sync(0xffffffffu, besti, o);
        if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sv[warp] = best; si[warp] = besti; }
    __syncthreads();
    if (warp == 0) {
        best  = (lane < 8) ? sv[lane] : -3.402823466e+38F;
        besti = (lane < 8) ? si[lane] : vocab_offset;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, o);
            int   oi = __shfl_xor_sync(0xffffffffu, besti, o);
            if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
        }
        if (lane == 0) { out[row].logit = best; out[row].token_id = besti; }
    }
}

cudaError_t indexed_top1_bf16(const __nv_bfloat16* x, const __nv_bfloat16* head,
                              int n, int valid, int offset, int m, const int* ids, const int* count,
                              Top1Pair* partials, Top1Pair* out, cudaStream_t s, bool allow_empty) {
    const int blocks = (n + 63) / 64;
    auto launch = [&](auto ae) -> cudaError_t {
        constexpr bool AE = decltype(ae)::value;
        if (m <= 16) {
            bf16_head_mma_top1_kernel<true, 1, AE><<<blocks, 256, 0, s>>>(
                x, head, partials, m, n, valid, HIDDEN_DIM, blocks, offset, ids, count);
        } else if (m <= 32) {
            bf16_head_mma_top1_kernel<true, 2, AE><<<blocks, 256, 0, s>>>(
                x, head, partials, m, n, valid, HIDDEN_DIM, blocks, offset, ids, count);
        } else if (m <= 48) {
            bf16_head_mma_top1_kernel<true, 3, AE><<<blocks, 256, 0, s>>>(
                x, head, partials, m, n, valid, HIDDEN_DIM, blocks, offset, ids, count);
        } else {
            return cudaErrorInvalidValue;
        }
        top1_reduce_blocks_kernel<<<m, 256, 0, s>>>(partials, blocks, out, m, offset);
        return cudaGetLastError();
    };
    return allow_empty ? launch(std::true_type{}) : launch(std::false_type{});
}

cudaError_t head_top1_bf16(const __nv_bfloat16* x, const __nv_bfloat16* head_bf16,
                           int head_rows, float* logits, Top1Pair* out,
                           int M, int vocab_offset, int valid, cudaStream_t s) {
    if (!out || !x || !head_bf16 || !logits || M <= 0 || head_rows <= 0)
        return cudaErrorInvalidValue;
    if (M <= 16 && (HIDDEN_DIM & 63) == 0) {
        const int blocks = (head_rows + 63) / 64;
        Top1Pair* partials = reinterpret_cast<Top1Pair*>(logits);
        bf16_head_mma_top1_kernel<<<blocks, 256, 0, s>>>(
            x, head_bf16, partials, M, head_rows, valid, HIDDEN_DIM, blocks, vocab_offset);
        top1_reduce_blocks_kernel<<<M, 256, 0, s>>>(
            partials, blocks, out, M, vocab_offset);
        return cudaGetLastError();
    }
    cudaError_t e = head_gemm_bf16_f32(x, head_bf16, head_rows, logits, M, s);
    if (e != cudaSuccess) return e;
    top1_kernel<<<M, 256, 0, s>>>(logits, head_rows, valid, out, M, vocab_offset);
    return cudaGetLastError();
}

#ifndef ALDRISE_BF16_HEAD_ONLY
struct LtKey {
    int N, K, M, ldB, ldC, out_dtype; uintptr_t sfa, sfb; int ldA = 0; uintptr_t sfd = 0;
    int batch = 1; int64_t strA = 0, strB = 0, strC = 0;
    bool operator<(const LtKey& o) const {
        return std::tie(N,K,M,ldB,ldC,out_dtype,sfa,sfb,ldA,sfd,batch,strA,strB,strC) <
               std::tie(o.N,o.K,o.M,o.ldB,o.ldC,o.out_dtype,o.sfa,o.sfb,o.ldA,o.sfd,o.batch,o.strA,o.strB,o.strC);
    }
};
struct LtEntry {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t ldA = nullptr, ldB = nullptr, ldC = nullptr, ldD = nullptr;
    cublasLtMatmulHeuristicResult_t heur{}; bool valid = false;
    size_t workspace_bytes = tp4::MiB;
};
struct ShapeHeurKey {
    int N, K, M, ldB, ldC, out_dtype, ldA, batch;
    int64_t strA, strB, strC;
    bool operator<(const ShapeHeurKey& o) const {
        return std::tie(N,K,M,ldB,ldC,out_dtype,ldA,batch,strA,strB,strC) <
               std::tie(o.N,o.K,o.M,o.ldB,o.ldC,o.out_dtype,o.ldA,o.batch,o.strA,o.strB,o.strC);
    }
};
struct WsState {
    cublasHandle_t cublas = nullptr; cublasLtHandle_t lt = nullptr;
    uint8_t *d_act_fp8 = nullptr, *d_act_scale = nullptr, *d_act_lt_scale = nullptr, *d_w_lt_scale = nullptr;
    float* d_f32_out = nullptr; void* lt_ws = nullptr;
    tp4::CublasLtAlgoCache tuned;
    std::map<ShapeHeurKey, cublasLtMatmulHeuristicResult_t> shape_heur_cache;
    bool woa_batch_verified = false;
    bool woa_batch_fp8_ok = false;
    bool woa_batch_bf16_ok = false;
    size_t lt_ws_bytes = tp4::CublasLtAlgoCache::workspace_bytes;
    size_t act_fp8_bytes = 0, act_scale_bytes = 0, act_lt_bytes = 0;
    size_t w_lt_bytes = 0, f32_out_bytes = 0;
    bool invariant_lt = false;
    bool fast_prefill_lt = true;
    int max_rows = 0, max_rows_pad = 0, max_k = 0, max_n = 0;
    std::map<LtKey, LtEntry> cache;
    void clear_cache() {
        tuned.clear();
        shape_heur_cache.clear();
        woa_batch_verified = false;
        woa_batch_fp8_ok = false;
        woa_batch_bf16_ok = false;
        for (auto& kv : cache) {
            LtEntry& e = kv.second;
            if (e.desc) cublasLtMatmulDescDestroy(e.desc);
            if (e.ldA) cublasLtMatrixLayoutDestroy(e.ldA);
            if (e.ldB) cublasLtMatrixLayoutDestroy(e.ldB);
            if (e.ldC) cublasLtMatrixLayoutDestroy(e.ldC);
            if (e.ldD && e.ldD != e.ldC) cublasLtMatrixLayoutDestroy(e.ldD);
        }
        cache.clear(); }
};
struct Fp8GemmWorkspace::Impl : WsState {};
static LtEntry* get_lt_entry(WsState* im, const LtKey& key, cudaError_t& err) {
    err = cudaSuccess;
    auto it = im->cache.find(key);
    if (it != im->cache.end() && it->second.valid) return &it->second;
    // P4: prefill panels (M >= 256) use the unrestricted cuBLASLt search even
    // when DSV41_INVARIANT_FP8=1 keeps the decode / warm-tail path invariant.
    const bool fast = im->fast_prefill_lt && key.M >= 256;
    const bool tuned_inv = fast ? false : im->invariant_lt;
    LtEntry e; int smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cudaDataType_t ct = (key.out_dtype == 2) ? CUDA_R_16BF : (key.out_dtype ? CUDA_R_16BF : CUDA_R_32F);
    cudaDataType_t dt = (key.out_dtype == 2) ? CUDA_R_8F_E4M3 : ct;
    const uint8_t *sfa = (const uint8_t*)key.sfa, *sfb = (const uint8_t*)key.sfb;
    bool ok = cublasLtMatmulDescCreate(&e.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
    if (ok) {
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == 0;
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == 0;
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == 0;
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == 0;
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sfa, sizeof(sfa)) == 0;
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sfb, sizeof(sfb)) == 0;
        if (key.out_dtype == 2) {
            void* sfd = reinterpret_cast<void*>(key.sfd);
            ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, &smode, sizeof(smode)) == 0;
            ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &sfd, sizeof(sfd)) == 0;
        }
        ok &= cublasLtMatrixLayoutCreate(&e.ldA, CUDA_R_8F_E4M3, key.K, key.N, key.ldA ? key.ldA : key.K) == 0;
        ok &= cublasLtMatrixLayoutCreate(&e.ldB, CUDA_R_8F_E4M3, key.K, key.M, key.ldB) == 0;
        ok &= cublasLtMatrixLayoutCreate(&e.ldC, ct, key.N, key.M, key.ldC) == 0;
        if (key.out_dtype == 2)
            ok &= cublasLtMatrixLayoutCreate(&e.ldD, dt, key.N, key.M, key.ldC) == 0;
        else
            e.ldD = e.ldC;
        if (ok && key.batch > 1) {
            int bc = key.batch;
            ok &= cublasLtMatrixLayoutSetAttribute(e.ldA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == 0;
            ok &= cublasLtMatrixLayoutSetAttribute(e.ldA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &key.strA, sizeof(key.strA)) == 0;
            ok &= cublasLtMatrixLayoutSetAttribute(e.ldB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == 0;
            ok &= cublasLtMatrixLayoutSetAttribute(e.ldB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &key.strB, sizeof(key.strB)) == 0;
            ok &= cublasLtMatrixLayoutSetAttribute(e.ldC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == 0;
            ok &= cublasLtMatrixLayoutSetAttribute(e.ldC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &key.strC, sizeof(key.strC)) == 0;
            if (e.ldD != e.ldC) {
                ok &= cublasLtMatrixLayoutSetAttribute(e.ldD, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == 0;
                ok &= cublasLtMatrixLayoutSetAttribute(e.ldD, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &key.strC, sizeof(key.strC)) == 0;
            }
        }
    }
    // Wave 69-A r6: prewarm_tp4 only tunes m in {1024,2048,4096,8192,16384}.
    // For M<=512 (e.g. RC4 J=140, RC8 J=280), tuned.find() fell back to bucket(m)=1024,
    // forcing a large-tile algo that was 6-12x slower (wq_b 28.0 vs 12.2 ms!).
    // Skip tuned.find below DSV41_W69_LT_TUNED_MIN_M (default 513) so stock cuBLASLt heuristics run.
    static const int lt_tuned_min_m = [] {
        const char* v = std::getenv("DSV41_W69_LT_TUNED_MIN_M");
        return (v && *v) ? std::atoi(v) : 513;
    }();
    if (ok && key.batch == 1 && key.M > MAX_VERIFY_ROWS && key.M >= lt_tuned_min_m && im->tuned.size()) {
        // A new layer changes scale addresses, not the validated layout.
        // Resolve the winner once per descriptor, with no request-time tuning.
        try {
            if (im->tuned.find(im->lt,{e.desc,e.ldA,e.ldB,e.ldC,nullptr,nullptr,nullptr,1.f,e.ldD},e.heur,tuned_inv)) {
                e.workspace_bytes = im->lt_ws_bytes;
                e.valid = true;
                return &im->cache.emplace(key,e).first->second;
            }
        } catch (cublasStatus_t) {
            // An unsupported descriptor can still use the stock heuristic.
        }
    }
    if (ok) {
        // An unsupported bucket or a new prefill layout may still use the
        // full workspace. Never change the decode/verification heuristic.
        if (key.M > MAX_VERIFY_ROWS && (im->tuned.size() || key.batch > 1)) e.workspace_bytes = im->lt_ws_bytes;
        const ShapeHeurKey skey{key.N, key.K, key.M, key.ldB, key.ldC, key.out_dtype,
                                key.ldA ? key.ldA : key.K, key.batch, key.strA, key.strB, key.strC};
        auto sit = im->shape_heur_cache.find(skey);
        if (sit != im->shape_heur_cache.end() &&
            sit->second.state == CUBLAS_STATUS_SUCCESS &&
            sit->second.workspaceSize <= e.workspace_bytes) {
            e.heur = sit->second;
            e.valid = true;
            return &im->cache.emplace(key, e).first->second;
        }
        try {
            const bool invariant = !fast && im->invariant_lt && key.N <= im->max_n;
            const tp4::Call call{e.desc,e.ldA,e.ldB,e.ldC,nullptr,nullptr,nullptr,1.f,e.ldD};
            tp4::Result list[16]{};
            const int count = tp4::heuristics(im->lt,call,e.workspace_bytes,list,(invariant||fast) ? 16 : 1);
            ok = false;
            for (int i=0; i<count; ++i) {
                if (list[i].state || list[i].workspaceSize > e.workspace_bytes ||
                    (invariant && !tp4::single_k(list[i]))) continue;
                e.heur = list[i];
                ok = true;
                break;
            }
            if (ok) im->shape_heur_cache[skey] = e.heur;
        } catch (cublasStatus_t) {
            ok = false;
        }
        e.valid = ok;
    }
    if (!ok) {
        if (e.desc) cublasLtMatmulDescDestroy(e.desc); if (e.ldA) cublasLtMatrixLayoutDestroy(e.ldA);
        if (e.ldB) cublasLtMatrixLayoutDestroy(e.ldB);
        if (e.ldD && e.ldD != e.ldC) cublasLtMatrixLayoutDestroy(e.ldD);
        if (e.ldC) cublasLtMatrixLayoutDestroy(e.ldC);
        err = cudaErrorUnknown; return nullptr; }
    return &im->cache.emplace(key, e).first->second; }
static cudaError_t run_lt(WsState* im, int N, int K, int M, int ldB, int ldC, int out_dtype,
        const uint8_t* A, const uint8_t* sfa, const uint8_t* B, const uint8_t* sfb,
        void* C, cudaStream_t s, int ldA = 0, uint8_t* sfd = nullptr,
        int batch = 1, int64_t strA = 0, int64_t strB = 0, int64_t strC = 0) {
    // Wave 73 (r21): opt-in warp-specialized TMA 128x128x128 MXFP8 GEMM (BF16 out, 0-ULP).
    // Note: run_lt passes A=weight[N,K] (sfa), B=act[M,K] (sfb), C=out[M,N].
    if (batch == 1 && out_dtype == 1 && (ldA == 0 || ldA == K) && ldB == K && ldC == N &&
        v2_w73_gemm::ws_gemm_mode() > 0 &&
        v2_w73_gemm::try_mxfp8_bf16_out(
            B, sfb, A, sfa, reinterpret_cast<__nv_bfloat16*>(C), M, N, K, s)) {
        return cudaSuccess;
    }
    cudaError_t err;
    LtEntry* e = get_lt_entry(im, LtKey{N,K,M,ldB,ldC,out_dtype,(uintptr_t)sfa,(uintptr_t)sfb,
                                        ldA,(uintptr_t)sfd,batch,strA,strB,strC}, err);
    if (!e) return err;
    float alpha = 1.f, beta = 0.f;
    const void* cptr = (out_dtype == 2) ? nullptr : C;
    cublasStatus_t st = cublasLtMatmul(im->lt, e->desc, &alpha, A, e->ldA, B, e->ldB, &beta,
                                       cptr, e->ldC, C, e->ldD, &e->heur.algo, im->lt_ws,
                                       e->workspace_bytes, s);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}
Fp8GemmWorkspace::Fp8GemmWorkspace() : impl_(new Impl()) {}
Fp8GemmWorkspace::~Fp8GemmWorkspace() { shutdown(); delete impl_; }
size_t Fp8GemmWorkspace::lt_packed_scale_bytes(int rows, int cols) {
    int ng = (cols + 31) / 32;
    return (size_t)((rows + 127) / 128) * (size_t)((ng + 3) / 4) * 512;
}
cudaError_t Fp8GemmWorkspace::pack_weight_scales_for_lt(const uint8_t* raw, uint8_t* dst,
        int rows, int cols, cudaStream_t s, int raw_pitch) {
    if (!raw || !dst || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    const int pitch = raw_pitch > 0 ? raw_pitch : (cols + 31) / 32;
    return launch_pack(raw, dst, rows, cols, 32, pitch, 0, (rows + 31) / 32, s);
}
cudaError_t Fp8GemmWorkspace::init(int max_rows, int max_k, int max_n) {
    if (!impl_) return cudaErrorInvalidValue;
    shutdown(); Impl* im = impl_;
    const char *flag = std::getenv("DSV41_INVARIANT_FP8");
    im->invariant_lt = flag && flag[0] == '1' && !flag[1];
    const char *fastf = std::getenv("DSV41_V2_FAST_PREFILL_LT");
    im->fast_prefill_lt = !(fastf && fastf[0] == '0' && !fastf[1]);
    im->max_rows = max_rows; im->max_rows_pad = (max_rows + 31) & ~31; im->max_k = max_k; im->max_n = max_n;
    if (cublasCreate(&im->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasLtCreate(&im->lt) != CUBLAS_STATUS_SUCCESS) { shutdown(); return cudaErrorUnknown; }
    auto alloc = [&](void** p, size_t bytes) {
        if (!bytes || cudaMalloc(p, bytes) == cudaSuccess) { bytes_ += bytes; return true; }
        return false; };
    im->act_fp8_bytes = (size_t)im->max_rows_pad * max_k;
    im->act_scale_bytes = (size_t)im->max_rows_pad * ((max_k + 31) / 32);
    im->act_lt_bytes = lt_packed_scale_bytes(im->max_rows_pad, max_k);
    im->w_lt_bytes = lt_packed_scale_bytes(std::max(max_n, 65536), std::max(max_k, 16384));
    im->f32_out_bytes = (size_t)im->max_rows_pad * max_n * sizeof(float);
    if (!alloc((void**)&im->lt_ws, im->lt_ws_bytes) || !alloc((void**)&im->d_act_fp8, im->act_fp8_bytes) ||
        !alloc((void**)&im->d_act_scale, im->act_scale_bytes) || !alloc((void**)&im->d_act_lt_scale, im->act_lt_bytes) ||
        !alloc((void**)&im->d_w_lt_scale, im->w_lt_bytes) || !alloc((void**)&im->d_f32_out, im->f32_out_bytes)) {
        shutdown(); return cudaErrorMemoryAllocation; }
    {
        float one = 1.0f, zero = 0.0f;
        cublasGemmEx(im->cublas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 32, &one,
                     im->d_act_fp8, CUDA_R_16BF, 32, im->d_act_fp8, CUDA_R_16BF, 32,
                     &zero, im->d_f32_out, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (cublasHandle_t hh = bf16_head_cublas_handle()) {
            cublasSetStream(hh, nullptr);
            cublasGemmEx(hh, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 32, &one,
                         im->d_act_fp8, CUDA_R_16BF, 32, im->d_act_fp8, CUDA_R_16BF, 32,
                         &zero, im->d_f32_out, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        cudaDeviceSynchronize();
    }
    return cudaSuccess; }
// Exercise nonzero signed E4M3 values and varying power-of-two scales.
// The output and input workspaces are idle until prewarm returns.
static __global__ void fill_tuning_data(uint8_t* dst, size_t n, unsigned seed, bool scales) {
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
        unsigned v = unsigned(i) ^ seed;
        v ^= v>>16; v *= 0x7feb352du; v ^= v>>15; v *= 0x846ca68bu; v ^= v>>16;
        dst[i] = scales ? 117+(v&7) : (v&0x80) | (8 + v%112);
    }
}
static __global__ void count_u8_diffs_kernel(const uint8_t* __restrict__ a,
                                             const uint8_t* __restrict__ b,
                                             size_t n, unsigned* __restrict__ out) {
    unsigned diff = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        if (a[i] != b[i]) ++diff;
    }
    for (int o = 16; o > 0; o >>= 1) diff += __shfl_down_sync(0xffffffffu, diff, o);
    if ((threadIdx.x & 31) == 0 && diff) atomicAdd(out, diff);
}

cudaError_t Fp8GemmWorkspace::prewarm_tp4(cudaStream_t s, const Fp8GemmWorkspace* source) {
    auto* im = impl_;
    if (!im || !im->lt) return cudaErrorInvalidValue;
    if (source) {
        if (!source->impl_ || im->invariant_lt != source->impl_->invariant_lt)
            return cudaErrorInvalidValue;
        im->tuned = source->impl_->tuned;
        im->shape_heur_cache = source->impl_->shape_heur_cache;
        im->woa_batch_verified = source->impl_->woa_batch_verified;
        im->woa_batch_fp8_ok = source->impl_->woa_batch_fp8_ok;
        im->woa_batch_bf16_ok = source->impl_->woa_batch_bf16_ok;
        return cudaSuccess;
    }
    if (im->max_rows < 1024) return cudaSuccess;
    struct Shape { int n,k,groups,bf16; };
    constexpr Shape shapes[] = {
        {1792,5120,1,1}, {8192,1280,1,1}, {1024,4096,2,1}, {5120,2048,1,1},
        {1152,5120,1,0}, {5120,576,1,0}, {4096,1280,1,1},
        {4608,5120,1,0}, {5120,2304,1,1}
    };
    double worst = 1.;
    std::string sidecar_path;
    uint64_t sidecar_sig = 0;
    bool loaded_sidecar = false;
    bool tuned_any = false;
    {
        const char* pdir = std::getenv("DSV41_PACKED_CACHE_DIR");
        const char* dis = std::getenv("DSV41_LT_CACHE");
        const bool want_cache = pdir && pdir[0] && !(dis && dis[0] == '0' && !dis[1]);
        if (want_cache) {
            int dev = 0, maj = 0, min = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
            const size_t ltver = cublasLtGetVersion();
            const uint64_t fbits = (im->invariant_lt ? 1ull : 0ull) | (im->fast_prefill_lt ? 2ull : 0ull);
            sidecar_sig = (uint64_t(maj) << 48) ^ (uint64_t(min) << 40) ^
                          (uint64_t(ltver) << 8) ^ fbits ^ 0x414c44524c5432ull;
            char fname[512];
            snprintf(fname, sizeof(fname), "%s/lt_tuned_v1_%016llx.bin",
                     pdir, static_cast<unsigned long long>(sidecar_sig));
            sidecar_path = fname;
            loaded_sidecar = im->tuned.load_file(sidecar_path.c_str(), sidecar_sig);
        }
    }
    try {
        std::unique_ptr<tp4::detail::Buffer> weights;
        auto ensure_tune_data = [&]() {
            if (weights) return;
            constexpr size_t wbytes = 32768*1280;
            weights.reset(new tp4::detail::Buffer(wbytes));
            auto* w = static_cast<uint8_t*>(weights->p);
            fill_tuning_data<<<512,256,0,s>>>(w,wbytes,777,false);
            fill_tuning_data<<<512,256,0,s>>>(im->d_act_fp8,im->act_fp8_bytes,351,false);
            fill_tuning_data<<<512,256,0,s>>>(im->d_w_lt_scale,im->w_lt_bytes,285,true);
            fill_tuning_data<<<512,256,0,s>>>(im->d_act_lt_scale,im->act_lt_bytes,913,true);
            tp4::detail::check(cudaGetLastError());
        };
        auto resolve_shape = [&](int n, int k, int m, int g, int bf16) -> cudaError_t {
            if (k*g > im->max_k || n*g > im->max_n) return cudaSuccess;
            cudaError_t err;
            const uintptr_t sfd = (bf16 == 2) ? uintptr_t(im->d_act_scale) : 0;
            auto* e = get_lt_entry(im, {n,k,m,k*g,n*g,bf16,uintptr_t(im->d_w_lt_scale),
                                         uintptr_t(im->d_act_lt_scale),0,sfd}, err);
            if (!e) return err;
            const bool inv = im->invariant_lt && !im->fast_prefill_lt;
            tp4::Call chk_call{e->desc,e->ldA,e->ldB,e->ldC,nullptr,im->d_act_fp8,im->d_f32_out,1.f,e->ldD};
            tp4::CublasLtAlgoCache::Winner best{};
            if (!loaded_sidecar || !im->tuned.find_exact_checked(im->lt, chk_call, inv, best)) {
                ensure_tune_data();
                tp4::Call call{e->desc,e->ldA,e->ldB,e->ldC,weights->p,im->d_act_fp8,im->d_f32_out,1.f,e->ldD};
                best = im->tuned.get(im->lt, call, im->lt_ws, im->lt_ws_bytes, s, inv);
                tuned_any = true;
            }
            e->heur = best.algo;
            e->workspace_bytes = im->lt_ws_bytes;
            worst = std::min(worst, best.validation.cosine);
            return cudaSuccess;
        };
        // SP4's wire projection sees a quarter of the panel. Include
        // 1024 and 2048 in addition to the three full panel sizes.
        for (int m : {1024,2048,4096,8192,16384}) {
            if (m > im->max_rows) continue;
            for (auto [n,k,g,bf16] : shapes) {
                cudaError_t r = resolve_shape(n, k, m, g, bf16);
                if (r != cudaSuccess) return r;
            }
        }
        // D2 prefill: full-head SP-64 projections (64 heads, 8 o-groups).
        // Local cyclic rows are at most max_rows/4; bucket 8192 covers 6145..12288 (24K/32K chunks).
        constexpr Shape v2_shapes[] = {
            {32768,1280,1,1},  // wq_b_full  [64*512, 1280]
            {1024,4096,8,1},   // wo_a_full  8 groups of [1024, 4096] BF16 out
            {1024,4096,8,2},   // wo_a_full  8 groups of [1024, 4096] MXFP8 out
            {5120,8192,1,1},   // wo_b_full  [5120, 8192]
        };
        for (int m : {1024,2048,4096,8192}) {
            if (m > im->max_rows) continue;
            for (auto [n,k,g,bf16] : v2_shapes) {
                cudaError_t r = resolve_shape(n, k, m, g, bf16);
                if (r != cudaSuccess) return r;
            }
        }
        if (tuned_any && !sidecar_path.empty()) {
            (void)im->tuned.save_file(sidecar_path.c_str(), sidecar_sig);
        }
        // Wave 73 (r23): Boot self-verification + shape-cache pre-population for DSV41_W73_WOA_BATCH8=1.
        // Verifies 0-BIT identity (diff_y==0 && diff_sf==0) vs the exact g=0..7 loop across all
        // batched heuristic candidates on live CUDA 13.0 silicon, picks the fastest 0-BIT winner,
        // and caches by shape so 32K/long_32k suffer 0 ms runtime heuristic stalls and 0 NLL drift.
        static const bool w73_woa_batch8_pre = [] {
            const char* v = std::getenv("DSV41_W73_WOA_BATCH8");
            return v && *v && std::atoi(v) != 0;
        }();
        if (w73_woa_batch8_pre && im->max_rows >= 1024 && im->max_k >= 32768 && im->max_n >= 8192) {
            constexpr int Ng = 1024, K = 4096, B = 8, Ktot = K * B, Ntot = Ng * B;
            ensure_tune_data();
            fill_tuning_data<<<512, 256, 0, s>>>(im->d_act_scale, im->act_scale_bytes, 913, true);
            tp4::detail::check(cudaGetLastError());
            auto verify_woa_dt = [&](int dt) -> bool {
                bool all_ok = true;
                const int m_list_fp8[]  = {4096, 2048, 1024, 512, 256, 128};
                const int m_list_bf16[] = {4096, 2048, 1024, 512, 256, 128, 384, 320, 96};
                const int* m_list = (dt == 2) ? m_list_fp8 : m_list_bf16;
                const int m_cnt = (dt == 2) ? 6 : 9;
                for (int mi = 0; mi < m_cnt; ++mi) {
                    const int mv = m_list[mi];
                    if (mv > im->max_rows) continue;
                    const size_t szY = (size_t)mv * (size_t)Ntot * (dt == 2 ? 1u : 2u);
                    const size_t gbytes = lt_packed_scale_bytes(mv, K);
                    const size_t sd_g = lt_packed_scale_bytes(mv, Ng);
                    const size_t szSfY = (size_t)B * sd_g;
                    const size_t aY = (szY + 4095u) & ~4095ull;
                    const size_t aS = (szSfY + 4095u) & ~4095ull;
                    const size_t need = 2 * aY + 2 * aS + 256u;
                    if (need > im->f32_out_bytes || (size_t)B * gbytes > im->act_scale_bytes) {
                        all_ok = false; break;
                    }
                    uint8_t* base = reinterpret_cast<uint8_t*>(im->d_f32_out);
                    uint8_t* ref_y = base;
                    uint8_t* bat_y = ref_y + aY;
                    uint8_t* ref_sf = bat_y + aY;
                    uint8_t* bat_sf = ref_sf + aS;
                    unsigned* d_diff = reinterpret_cast<unsigned*>(bat_sf + aS);
                    const uint8_t* dW = static_cast<const uint8_t*>(weights->p);
                    const uint8_t* dSfW = im->d_w_lt_scale;
                    const uint8_t* dX = im->d_act_fp8;
                    const uint8_t* dSfX = im->d_act_scale;
                    const size_t wsoff_g = lt_packed_scale_bytes(Ng, K);
                    // Time live tuned 8-call loop at mv == 4096 so we only enable batch=8 when strictly faster.
                    auto run_ref_tuned = [&]() -> cudaError_t {
                        for (int g = 0; g < B; ++g) {
                            void* yp = (dt == 2)
                                ? static_cast<void*>(ref_y + (size_t)g * Ng)
                                : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(ref_y) + (size_t)g * Ng);
                            uint8_t* sfd = (dt == 2) ? (ref_sf + (size_t)g * sd_g) : nullptr;
                            cudaError_t ce = run_lt(im, Ng, K, mv, Ktot, Ntot, dt,
                                                    dW + (size_t)g * Ng * K, dSfW + (size_t)g * wsoff_g,
                                                    dX + (size_t)g * K, dSfX + (size_t)g * gbytes,
                                                    yp, s, K, sfd);
                            if (ce != cudaSuccess) return ce;
                        }
                        return cudaSuccess;
                    };
                    tp4::detail::Event e0, e1;
                    float loop_ms = 0.f;
                    if (mv == 4096) {
                        if (run_ref_tuned() != cudaSuccess) { all_ok = false; break; }
                        tp4::detail::check(cudaEventRecord(e0.e, s));
                        for (int it = 0; it < 3; ++it) (void)run_ref_tuned();
                        tp4::detail::check(cudaEventRecord(e1.e, s));
                        tp4::detail::check(cudaEventSynchronize(e1.e));
                        tp4::detail::check(cudaEventElapsedTime(&loop_ms, e0.e, e1.e));
                        loop_ms /= 3.f;
                    }
                    // Build batch=1 heuristic reference (same un-splitK algo family as batch=8) for exact 0-BIT
                    // verification of batch=8 scale & matrix strides (avoids false rejection vs im->tuned splitK).
                    cublasLtMatmulDesc_t desc1 = nullptr, desc = nullptr;
                    cublasLtMatrixLayout_t lA1 = nullptr, lB1 = nullptr, lC1 = nullptr, lD1 = nullptr;
                    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr, lD = nullptr;
                    auto cleanup = [&]() {
                        if (desc1) cublasLtMatmulDescDestroy(desc1);
                        if (lA1) cublasLtMatrixLayoutDestroy(lA1);
                        if (lB1) cublasLtMatrixLayoutDestroy(lB1);
                        if (lD1 && lD1 != lC1) cublasLtMatrixLayoutDestroy(lD1);
                        if (lC1) cublasLtMatrixLayoutDestroy(lC1);
                        if (desc) cublasLtMatmulDescDestroy(desc);
                        if (lA) cublasLtMatrixLayoutDestroy(lA);
                        if (lB) cublasLtMatrixLayoutDestroy(lB);
                        if (lD && lD != lC) cublasLtMatrixLayoutDestroy(lD);
                        if (lC) cublasLtMatrixLayoutDestroy(lC);
                    };
                    int smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
                    cudaDataType_t dtD = (dt == 2) ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
                    bool dok = (cublasLtMatmulDescCreate(&desc1, CUBLAS_COMPUTE_32F, CUDA_R_32F) == 0) &&
                               (cublasLtMatmulDescCreate(&desc,  CUBLAS_COMPUTE_32F, CUDA_R_32F) == 0);
                    if (dok) {
                        dok &= cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == 0;
                        dok &= cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == 0;
                        dok &= cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == 0;
                        dok &= cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == 0;
                        dok &= cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSfW, sizeof(dSfW)) == 0;
                        dok &= cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSfX, sizeof(dSfX)) == 0;
                        if (dt == 2) {
                            void* sfd1 = ref_sf;
                            dok &= cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, &smode, sizeof(smode)) == 0;
                            dok &= cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &sfd1, sizeof(sfd1)) == 0;
                        }
                        dok &= cublasLtMatrixLayoutCreate(&lA1, CUDA_R_8F_E4M3, K, Ng, K) == 0;
                        dok &= cublasLtMatrixLayoutCreate(&lB1, CUDA_R_8F_E4M3, K, mv, Ktot) == 0;
                        dok &= cublasLtMatrixLayoutCreate(&lC1, CUDA_R_16BF, Ng, mv, Ntot) == 0;
                        if (dt == 2) dok &= cublasLtMatrixLayoutCreate(&lD1, dtD, Ng, mv, Ntot) == 0;
                        else lD1 = lC1;

                        dok &= cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == 0;
                        dok &= cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == 0;
                        dok &= cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == 0;
                        dok &= cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == 0;
                        dok &= cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSfW, sizeof(dSfW)) == 0;
                        dok &= cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSfX, sizeof(dSfX)) == 0;
                        if (dt == 2) {
                            void* sfd = bat_sf;
                            dok &= cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, &smode, sizeof(smode)) == 0;
                            dok &= cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &sfd, sizeof(sfd)) == 0;
                        }
                        int bc = B; int64_t sA = (int64_t)Ng * K, sB = (int64_t)K, sC = (int64_t)Ng;
                        dok &= cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, Ng, K) == 0;
                        dok &= cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, mv, Ktot) == 0;
                        dok &= cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, Ng, mv, Ntot) == 0;
                        if (dt == 2) dok &= cublasLtMatrixLayoutCreate(&lD, dtD, Ng, mv, Ntot) == 0;
                        else lD = lC;
                        dok &= cublasLtMatrixLayoutSetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == 0;
                        dok &= cublasLtMatrixLayoutSetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA, sizeof(sA)) == 0;
                        dok &= cublasLtMatrixLayoutSetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == 0;
                        dok &= cublasLtMatrixLayoutSetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB, sizeof(sB)) == 0;
                        dok &= cublasLtMatrixLayoutSetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == 0;
                        dok &= cublasLtMatrixLayoutSetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, sizeof(sC)) == 0;
                        if (lD != lC) {
                            dok &= cublasLtMatrixLayoutSetAttribute(lD, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == 0;
                            dok &= cublasLtMatrixLayoutSetAttribute(lD, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, sizeof(sC)) == 0;
                        }
                    }
                    if (!dok) { cleanup(); all_ok = false; break; }
                    tp4::Result list1[16]{}, list[16]{};
                    int cnt1 = 0, cnt = 0;
                    try {
                        cnt1 = tp4::heuristics(im->lt, {desc1, lA1, lB1, lC1, nullptr, nullptr, nullptr, 1.f, lD1},
                                               im->lt_ws_bytes, list1, 16);
                        cnt = tp4::heuristics(im->lt, {desc, lA, lB, lC, nullptr, nullptr, nullptr, 1.f, lD},
                                              im->lt_ws_bytes, list, 16);
                    } catch (cublasStatus_t) { cnt1 = 0; cnt = 0; }
                    int ref1_idx = -1;
                    for (int i = 0; i < cnt1; ++i) {
                        if (!list1[i].state && list1[i].workspaceSize <= im->lt_ws_bytes) { ref1_idx = i; break; }
                    }
                    if (ref1_idx < 0 || cnt <= 0) { cleanup(); all_ok = false; break; }
                    float alpha = 1.f, beta = 0.f;
                    tp4::detail::check(cudaMemsetAsync(ref_y, 0, szY, s));
                    if (dt == 2) tp4::detail::check(cudaMemsetAsync(ref_sf, 0, szSfY, s));
                    bool ref1_ok = true;
                    for (int g = 0; g < B; ++g) {
                        const uint8_t* sw = dSfW + (size_t)g * wsoff_g;
                        const uint8_t* sx = dSfX + (size_t)g * gbytes;
                        void* sfd1 = ref_sf + (size_t)g * sd_g;
                        cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof(sw));
                        cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx, sizeof(sx));
                        if (dt == 2) cublasLtMatmulDescSetAttribute(desc1, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &sfd1, sizeof(sfd1));
                        void* yp = (dt == 2)
                            ? static_cast<void*>(ref_y + (size_t)g * Ng)
                            : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(ref_y) + (size_t)g * Ng);
                        const void* cp1 = (dt == 2) ? nullptr : static_cast<const void*>(yp);
                        if (cublasLtMatmul(im->lt, desc1, &alpha, dW + (size_t)g * Ng * K, lA1,
                                           dX + (size_t)g * K, lB1, &beta, cp1, lC1, yp, lD1,
                                           &list1[ref1_idx].algo, im->lt_ws, im->lt_ws_bytes, s) != CUBLAS_STATUS_SUCCESS) {
                            ref1_ok = false; break;
                        }
                    }
                    if (!ref1_ok) { cleanup(); all_ok = false; break; }
                    int exact_cnt = 0, best_idx = -1, best_id = -1, best_sk = 0;
                    float best_ms = 1e9f;
                    unsigned min_dy = ~0u, min_dsf = ~0u;
                    const void* cptr = (dt == 2) ? nullptr : static_cast<const void*>(bat_y);
                    for (int i = 0; i < cnt; ++i) {
                        if (list[i].state || list[i].workspaceSize > im->lt_ws_bytes) continue;
                        tp4::detail::check(cudaMemsetAsync(bat_y, 0, szY, s));
                        if (dt == 2) tp4::detail::check(cudaMemsetAsync(bat_sf, 0, szSfY, s));
                        tp4::detail::check(cudaMemsetAsync(d_diff, 0, 2 * sizeof(unsigned), s));
                        cublasStatus_t st = cublasLtMatmul(im->lt, desc, &alpha, dW, lA, dX, lB, &beta,
                                                           cptr, lC, bat_y, lD, &list[i].algo,
                                                           im->lt_ws, im->lt_ws_bytes, s);
                        if (st != CUBLAS_STATUS_SUCCESS) continue;
                        count_u8_diffs_kernel<<<256, 256, 0, s>>>(ref_y, bat_y, szY, d_diff);
                        if (dt == 2) count_u8_diffs_kernel<<<128, 256, 0, s>>>(ref_sf, bat_sf, szSfY, d_diff + 1);
                        unsigned hdiff[2]{0, 0};
                        tp4::detail::check(cudaMemcpyAsync(hdiff, d_diff, sizeof(hdiff), cudaMemcpyDeviceToHost, s));
                        tp4::detail::check(cudaStreamSynchronize(s));
                        if (hdiff[0] < min_dy || (hdiff[0] == min_dy && hdiff[1] < min_dsf)) {
                            min_dy = hdiff[0]; min_dsf = hdiff[1];
                        }
                        if (hdiff[0] == 0 && hdiff[1] == 0) {
                            ++exact_cnt;
                            float ms = 0.f;
                            if (mv == 4096) {
                                tp4::detail::check(cudaEventRecord(e0.e, s));
                                for (int it = 0; it < 3; ++it)
                                    cublasLtMatmul(im->lt, desc, &alpha, dW, lA, dX, lB, &beta,
                                                   cptr, lC, bat_y, lD, &list[i].algo,
                                                   im->lt_ws, im->lt_ws_bytes, s);
                                tp4::detail::check(cudaEventRecord(e1.e, s));
                                tp4::detail::check(cudaEventSynchronize(e1.e));
                                tp4::detail::check(cudaEventElapsedTime(&ms, e0.e, e1.e));
                                ms /= 3.f;
                            }
                            if (best_idx < 0 || ms < best_ms) {
                                best_idx = i; best_ms = ms;
                                size_t sz = 0;
                                cublasLtMatmulAlgoConfigGetAttribute(&list[i].algo, CUBLASLT_ALGO_CONFIG_ID, &best_id, sizeof(best_id), &sz);
                                cublasLtMatmulAlgoConfigGetAttribute(&list[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &best_sk, sizeof(best_sk), &sz);
                            }
                        }
                    }
                    cleanup();
                    if (mv == 4096) {
                        fprintf(stderr, "[dsv41] W73_WOA_BATCH8 verify M=%d dt=%d: %d/%d 0-bit algos vs b1_h0 "
                                "(best id=%d sk=%d %.3fms vs tuned_loop %.3fms, min_dy=%u min_dsf=%u)\n",
                                mv, dt, exact_cnt, cnt, best_id, best_sk,
                                best_idx >= 0 ? best_ms : -1.f, loop_ms, min_dy, min_dsf);
                    }
                    if (best_idx < 0 || (mv == 4096 && loop_ms > 0.f && best_ms >= loop_ms)) {
                        all_ok = false; break;
                    }
                    ShapeHeurKey skey{Ng, K, mv, Ktot, Ntot, dt, K, B,
                                      (int64_t)Ng * K, (int64_t)K, (int64_t)Ng};
                    im->shape_heur_cache[skey] = list[best_idx];
                }
                return all_ok;
            };
            im->woa_batch_fp8_ok = verify_woa_dt(2);
            im->woa_batch_bf16_ok = verify_woa_dt(1);
            im->woa_batch_verified = true;
            // Clear temporary scratch entries created with weights->p (keep shape_heur_cache!).
            for (auto& kv : im->cache) {
                LtEntry& e = kv.second;
                if (e.desc) cublasLtMatmulDescDestroy(e.desc);
                if (e.ldA) cublasLtMatrixLayoutDestroy(e.ldA);
                if (e.ldB) cublasLtMatrixLayoutDestroy(e.ldB);
                if (e.ldD && e.ldD != e.ldC) cublasLtMatrixLayoutDestroy(e.ldD);
                if (e.ldC) cublasLtMatrixLayoutDestroy(e.ldC);
            }
            im->cache.clear();
        }
    } catch (cublasStatus_t e) {
        if (e != CUBLAS_STATUS_NOT_SUPPORTED && e != CUBLAS_STATUS_ALLOC_FAILED)
            return cudaErrorUnknown;
        fprintf(stderr,"[dsv41] TP4 tuning stopped (Lt status %d), using stock fallback on misses\n",int(e));
    }
    fprintf(stderr,"[dsv41] TP4 Lt prewarm %zu layouts (%s), 0-ULP repeats, minimum cosine %.11f\n",
            im->tuned.size(), (loaded_sidecar && !tuned_any) ? "cached" : "tuned", worst);
    return cudaSuccess;
}
void Fp8GemmWorkspace::shutdown() {
    if (!impl_) return; Impl* im = impl_;
    im->clear_cache();
    if (im->lt) { cublasLtDestroy(im->lt); im->lt = nullptr; }
    if (im->cublas) { cublasDestroy(im->cublas); im->cublas = nullptr; }
    auto fr = [](void** p) { if (*p) { cudaFree(*p); *p = nullptr; } };
    fr((void**)&im->lt_ws); fr((void**)&im->d_act_fp8); fr((void**)&im->d_act_scale);
    fr((void**)&im->d_act_lt_scale); fr((void**)&im->d_w_lt_scale); fr((void**)&im->d_f32_out);
    bytes_ = 0; }
cublasHandle_t Fp8GemmWorkspace::cublas() const { return impl_ ? impl_->cublas : nullptr; }
uint8_t* Fp8GemmWorkspace::act_fp8_buf() const { return impl_ ? impl_->d_act_fp8 : nullptr; }
uint8_t* Fp8GemmWorkspace::act_scale_buf() const { return impl_ ? impl_->d_act_scale : nullptr; }
uint8_t* Fp8GemmWorkspace::act_lt_scale_buf() const { return impl_ ? impl_->d_act_lt_scale : nullptr; }
static cudaError_t launch_quant(const __nv_bfloat16* x, uint8_t* xf, uint8_t* xs,
        int M, int K, cudaStream_t s) {
    if (!x || !xf || !xs || M <= 0 || K <= 0) return cudaErrorInvalidValue;
    long long total = (long long)M * ((K + 31) / 32);
    if ((K & 31) == 0 && total < (1ll << 26) && (reinterpret_cast<uintptr_t>(xf) & 1) == 0)
        quantize_aligned_kernel<<<(int)((total + 31) / 32), 256, 0, s>>>(x, xf, xs, total * 32);
    else
        quantize_act_kernel<<<(int)((total + 7) / 8), 256, 0, s>>>(x, xf, xs, M, K);
    return cudaGetLastError(); }
cudaError_t Fp8GemmWorkspace::quantize_act(const __nv_bfloat16* x, uint8_t* xf, uint8_t* xs,
        int M, int K, cudaStream_t s) { return launch_quant(x, xf, xs, M, K, s); }
cudaError_t Fp8GemmWorkspace::quantize_inplace_fp8_grid(__nv_bfloat16* x, int M, int K, cudaStream_t s) {
    if (!x || M <= 0 || K <= 0) return cudaErrorInvalidValue;
    long long total = (long long)M * ((K + 31) / 32);
    quantize_inplace_kernel<<<(int)((total + 7) / 8), 256, 0, s>>>(x, M, K);
    return cudaGetLastError(); }
static int choose_split_k_48sm(int bn, int bm, int gz, int ng, int M, size_t stride, size_t cap_f32) {
    int base_blocks = bn * bm * gz;
    if (ng < 32 || base_blocks >= 384) return 1;
    int max_sk = ng < 16 ? ng : 16;
    int best_sk = 1, best_sk1 = 1, best_sk2 = 1;
    double best_cost = 1e30, best_cost1 = 1e30, best_cost2 = 1e30;
    for (int sk = 1; sk <= max_sk; ++sk) {
        if (ng % sk) continue;
        if ((size_t)sk * stride > cap_f32) continue;
        int blocks = base_blocks * sk;
        int waves = (blocks + 47) / 48;
        double cost = (double)waves * (double)(ng / sk) + 1.0 * (double)(sk - 1);
        if (blocks < 48) cost += 8.0;
        if (cost < best_cost) { best_cost = cost; best_sk = sk; }
        if (blocks >= 192 && cost < best_cost1) { best_cost1 = cost; best_sk1 = sk; }
        if (blocks >= 96 && cost < best_cost2) { best_cost2 = cost; best_sk2 = sk; }
    }
    if (best_cost1 < 1e29) return best_sk1;
    if (best_cost2 < 1e29) return best_sk2;
    return best_sk;
}
// Decode only. Each CTA owns eight output columns, with one warp per
// original K split. The split boundaries, MMA instructions and FP32 sum
// order match fp8_mma_kernel followed by reduce_splitk_kernel.
// COLS=8 is the original 8-column tile. COLS=4 keeps the same arithmetic
// per column but doubles the CTA count for shapes with few output tiles;
// lanes r>=4 read row 0 (coalesced) and only lanes t<2 store results.
template <typename OutT, int SK, int KT, bool HI, bool MX=false, int COLS=8>
__global__ void fp8_decode_columns(const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint8_t* __restrict__ B, const uint8_t* __restrict__ sB, OutT* __restrict__ C,
        int M, int N, int K, int groups, const DeviceStepState* skip_step, int skip_max_sp,
        int ldb = 0, int ldsb = 0) {
    if (!ldb) ldb = K;
    if (!ldsb) ldsb = K / 32;
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    constexpr int pitch = KT / 4 + 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int col = blockIdx.x * COLS, g = blockIdx.y;
    const int count = K / SK, k0 = warp * count;
    const int lda = K * groups, ldc = N * groups;
    // Inactive MMA rows read row zero, and never store a result.
    const int row = r < M ? r : 0;
    A += size_t(row) * lda + g * K + k0;
    sA += (size_t(row) * lda + g * K + k0) / 32;
    const int brow = (r < COLS) ? r : 0;
    B += size_t(g * N + col + brow) * ldb + k0;
    sB += size_t((g * N + col) / 32) * ldsb + k0 / 32;
    C += g * N + col + t * 2;
    const int high = r + 8 < M ? 8 * lda : 0;
    __shared__ __align__(16) unsigned sm[SK][HI ? 3 : 2][8][pitch];
    using Partial = std::conditional_t<HI, float4, float2>;
    __shared__ Partial partial[SK][32];

    struct Fragment { uint4 lo, hi; };
    auto fetch = [=](const uint8_t* ptr) {
        Fragment v{};
        if constexpr (KT == 64 && !MX) {
            v.lo = __ldcs(reinterpret_cast<const uint4*>(ptr));
        } else {
            // A 64-byte stripe (shared W2, K=576) is covered by two
            // even lanes. Never issue a 32-byte load across its boundary.
            if constexpr (KT == 64) if (t & 1) return v;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
            if constexpr (MX) {
                asm("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                    : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                      "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
            } else {
                asm("ld.global.cs.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                    : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                      "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
            }
#else
            v.lo = __ldcs(reinterpret_cast<const uint4*>(ptr));
            v.hi = __ldcs(reinterpret_cast<const uint4*>(ptr + 16));
#endif
        }
        return v;
    };
    auto stage = [&](int bank, Fragment v) {
        if constexpr (KT == 64 && MX) if (t & 1) return;
        auto* dst = reinterpret_cast<uint4*>(&sm[warp][bank][r][t * (KT / 16)]);
        dst[0] = v.lo;
        if constexpr (KT == 128 || MX) dst[1] = v.hi;
    };
    const int start = t * (KT / 4);
    Fragment w = fetch(B + start), x = fetch(A + start), h;
    if constexpr (HI) h = fetch(A + high + start);
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll 1
    for (int off = 0; off < count; off += KT) {
        __syncwarp();
        stage(0, w);
        stage(1, x);
        if constexpr (HI) stage(2, h);
        if (off + KT < count) {
            w = fetch(B + start + off + KT);
            x = fetch(A + start + off + KT);
            if constexpr (HI) h = fetch(A + high + start + off + KT);
        }
        __syncwarp();
        using Scales = std::conditional_t<KT == 128, unsigned, uint16_t>;
        const auto sw = *reinterpret_cast<const Scales*>(sB + off / 32);
        const auto sx = *reinterpret_cast<const Scales*>(sA + off / 32);
        Scales sh = 0;
        if constexpr (HI) sh = *reinterpret_cast<const Scales*>(sA + (off + high) / 32);
        #pragma unroll
        for (int j = 0; j < KT / 32; ++j) {
            const int i = j * 8 + t;
            const auto* b = &sm[warp][0][r][i];
            const auto* a = &sm[warp][1][r][i];
            unsigned a1 = 0, a3 = 0;
            if constexpr (HI) {
                a1 = sm[warp][2][r][i];
                a3 = sm[warp][2][r][i + 4];
            }
            if constexpr (MX) {
                // Keep the single FP32 carry across successive K32 blocks,
                // exactly as in non-split cuBLASLt VEC32_UE8M0 verification.
                // Selector thread-id-a=0 picks lanes t4=0/1: even t4 supplies
                // SF_A for row gid, odd t4 supplies SF_A for row gid+8.
                const Scales sx_row = (HI && (t & 1)) ? sh : sx;
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                    "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                    "%10, {%11,%11}, %12, {%11,%11};"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a[0]), "r"(a1), "r"(a[4]), "r"(a3), "r"(b[0]), "r"(b[4]),
                      "r"(unsigned(uint8_t(sx_row >> (8*j)))), "h"(uint16_t(0)),
                      "r"(unsigned(uint8_t(sw >> (8*j)))));
            } else {
                float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3)
                    : "r"(a[0]), "r"(a1), "r"(a[4]), "r"(a3), "r"(b[0]), "r"(b[4]));
#endif
                const float wb = ue8m0_to_float(uint8_t(sw >> (j * 8)));
                const float lo = ue8m0_to_float(uint8_t(sx >> (j * 8))) * wb;
                c0 = fmaf(v0, lo, c0);
                c1 = fmaf(v1, lo, c1);
                if constexpr (HI) {
                    const float hi = ue8m0_to_float(uint8_t(sh >> (j * 8))) * wb;
                    c2 = fmaf(v2, hi, c2);
                    c3 = fmaf(v3, hi, c3);
                }
            }
        }
    }
    if constexpr (SK > 1) {
        if constexpr (HI) partial[warp][lane] = make_float4(c0, c1, c2, c3);
        else partial[warp][lane] = make_float2(c0, c1);
        __syncthreads();
        if (warp != 0) return;
        c0 = c1 = c2 = c3 = 0.f;
        #pragma unroll
        for (int sk = 0; sk < SK; ++sk) {
            const auto p = partial[sk][lane];
            c0 += p.x;
            c1 += p.y;
            if constexpr (HI) { c2 += p.z; c3 += p.w; }
        }
    }
    auto put = [](OutT* out, float x0, float x1) {
        if constexpr (std::is_same_v<OutT, float>) *reinterpret_cast<float2*>(out) = make_float2(x0, x1);
        else *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(x0, x1);
    };
    if (t < COLS / 2) {
        if (r < M) put(C + r * ldc, c0, c1);
        if constexpr (HI) if (r + 8 < M) put(C + (r + 8) * ldc, c2, c3);
    }
}

// Wide decode (M=17..48): identical per-row arithmetic to the native MX
// fp8_decode_columns kernel (same m16n8k32 block-scale MMA, same FP32 carry
// across K32 blocks), but each CTA keeps the weight fragment live while
// producing up to three 16-row tiles. This removes the M>16 cuBLASLt cliff
// while preserving the bit-exact invariant-decode contract.
template <typename OutT, int KT, int COLS, int TILES, bool HalfLast = false>
__global__ void fp8_decode_columns_wide(const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint8_t* __restrict__ B, const uint8_t* __restrict__ sB, OutT* __restrict__ C,
        int M, int N, int K, int groups, const DeviceStepState* skip_step, int skip_max_sp,
        int ldb, int ldsb) {
    if (!ldb) ldb = K;
    if (!ldsb) ldsb = K / 32;
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    constexpr int pitch = KT / 4 + 4;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2, t = lane & 3;
    const int col = blockIdx.x * COLS, g = blockIdx.y;
    const int lda = K * groups, ldc = N * groups;
    const int brow = (r < COLS) ? r : 0;
    const uint8_t* Bp = B + size_t(g * N + col + brow) * ldb;
    const uint8_t* sBp = sB + size_t((g * N + col) / 32) * ldsb;
    const uint8_t* Ap[TILES];
    const uint8_t* sAp[TILES];
    int high[TILES];
    bool valid_lo[TILES], valid_hi[TILES];
    #pragma unroll
    for (int q = 0; q < TILES; ++q) {
        const int rq = q * 16 + r;
        valid_lo[q] = rq < M;
        valid_hi[q] = rq + 8 < M;
        const int row = valid_lo[q] ? rq : 0;
        Ap[q] = A + size_t(row) * lda + g * K;
        sAp[q] = sA + (size_t(row) * lda + g * K) / 32;
        high[q] = valid_hi[q] ? 8 * lda : 0;
    }
    // At M=17..24 the last tile has no high half. Its high pointer
    // aliases its low pointer in every lane. Reuse the identical fragment.
    constexpr int Banks = 1 + 2 * TILES - int(HalfLast);
    __shared__ __align__(16) unsigned sm[Banks][8][pitch];

    struct Fragment { uint4 lo, hi; };
    auto fetch = [=](const uint8_t* ptr) {
        Fragment v{};
        if constexpr (KT == 64) if (t & 1) return v;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        asm("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
              "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
#else
        v.lo = __ldcs(reinterpret_cast<const uint4*>(ptr));
        v.hi = __ldcs(reinterpret_cast<const uint4*>(ptr + 16));
#endif
        return v;
    };
    auto stage = [&](int bank, Fragment v) {
        if constexpr (KT == 64) if (t & 1) return;
        auto* dst = reinterpret_cast<uint4*>(&sm[bank][r][t * (KT / 16)]);
        dst[0] = v.lo;
        if constexpr (KT == 128) dst[1] = v.hi;
        else dst[1] = v.hi;
    };
    const int start = t * (KT / 4);
    Fragment w = fetch(Bp + start);
    Fragment xf[TILES], hf[TILES];
    #pragma unroll
    for (int q = 0; q < TILES; ++q) {
        xf[q] = fetch(Ap[q] + start);
        if (!HalfLast || q + 1 < TILES) hf[q] = fetch(Ap[q] + high[q] + start);
    }
    float c0[TILES], c1[TILES], c2[TILES], c3[TILES];
    #pragma unroll
    for (int q = 0; q < TILES; ++q) { c0[q] = c1[q] = c2[q] = c3[q] = 0.f; }
    using Scales = std::conditional_t<KT == 128, unsigned, uint16_t>;
    #pragma unroll 1
    for (int off = 0; off < K; off += KT) {
        stage(0, w);
        #pragma unroll
        for (int q = 0; q < TILES; ++q) {
            stage(1 + 2 * q, xf[q]);
            if (!HalfLast || q + 1 < TILES) stage(2 + 2 * q, hf[q]);
        }
        if (off + KT < K) {
            w = fetch(Bp + start + off + KT);
            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                xf[q] = fetch(Ap[q] + start + off + KT);
                if (!HalfLast || q + 1 < TILES) hf[q] = fetch(Ap[q] + high[q] + start + off + KT);
            }
        }
        __syncwarp();
        const Scales sw = *reinterpret_cast<const Scales*>(sBp + off / 32);
        Scales sx[TILES], sh[TILES];
        #pragma unroll
        for (int q = 0; q < TILES; ++q) {
            sx[q] = *reinterpret_cast<const Scales*>(sAp[q] + off / 32);
            sh[q] = HalfLast && q + 1 == TILES ? sx[q] :
                    *reinterpret_cast<const Scales*>(sAp[q] + (off + high[q]) / 32);
        }
        #pragma unroll
        for (int j = 0; j < KT / 32; ++j) {
            const int i = j * 8 + t;
            const auto* b = &sm[0][r][i];
            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                const auto* a = &sm[1 + 2 * q][r][i];
                const auto* h = &sm[2 + 2 * q - int(HalfLast && q + 1 == TILES)][r][i];
                const Scales sx_row = (t & 1) ? sh[q] : sx[q];
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                    "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                    "%10, {%11,%11}, %12, {%11,%11};"
                    : "+f"(c0[q]), "+f"(c1[q]), "+f"(c2[q]), "+f"(c3[q])
                    : "r"(a[0]), "r"(h[0]), "r"(a[4]), "r"(h[4]), "r"(b[0]), "r"(b[4]),
                      "r"(unsigned(uint8_t(sx_row >> (8 * j)))), "h"(uint16_t(0)),
                      "r"(unsigned(uint8_t(sw >> (8 * j)))));
            }
        }
    }
    auto put = [](OutT* out, float x0, float x1) {
        if constexpr (std::is_same_v<OutT, float>) *reinterpret_cast<float2*>(out) = make_float2(x0, x1);
        else *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(x0, x1);
    };
    OutT* Cbase = C + g * N + col + t * 2;
    if (t < COLS / 2) {
        #pragma unroll
        for (int q = 0; q < TILES; ++q) {
            const int rq = q * 16 + r;
            if (valid_lo[q]) put(Cbase + rq * ldc, c0[q], c1[q]);
            if (valid_hi[q]) put(Cbase + (rq + 8) * ldc, c2[q], c3[q]);
        }
    }
}

static inline int dense_cols_override() {
    static const int v = []() {
        const char* e = std::getenv("DSV41_DENSE_COLS");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return (v == 2 || v == 4 || v == 8) ? v : 0;
}
template <typename OutT, int KT>
static void launch_fp8_columns_wide(const uint8_t* x, const uint8_t* xs, const Fp8Block32Mat& w,
        OutT* y, int M, int groups, cudaStream_t s, const DeviceStepState* step, int skip_max_sp) {
    const int N = w.rows / groups;
    const int ldb = w.ld ? w.ld : w.cols;
    const int ldsb = w.ld_scale ? w.ld_scale : w.cols / 32;
    const bool cols4 = groups == 1 && w.ld == 0 &&
        ((w.cols == 5120 && (N == 1792 || N == 1152)) || (w.cols == 1280 && N == 8192));
    const int ov = dense_cols_override();
    static const bool wqkva_cols4 = []() {
        const char* e = std::getenv("DSV41_WQKVA_WIDE_COLS4");
        return e && std::atoi(e) != 0;
    }();
    // Wave 45: COLS=8 (no duplicated weight-row fetches) is faster for M>16.
    // Wave 50 Lever 2B: DSV41_WQKVA_WIDE_COLS4=1 selects cols=4 specifically for
    // wqkv_a (448 CTAs = 9.33 warps/SM vs 224 CTAs = 4.67 warps/SM) without
    // disturbing wq_b, wo_a, or wo_b.
    (void)cols4;
    const int cols = ov ? ov : ((wqkva_cols4 && groups == 1 && w.ld == 0 && w.cols == 5120 && N == 1792) ? 4 : 8);
    static const bool reuse = [] {
        const char* v = std::getenv("DSV41_W48_DENSE_HALF");
        return v && v[0] == '1' && !v[1];
    }();
    if (reuse && M <= 24 && cols == 8) {
        fp8_decode_columns_wide<OutT, KT, 8, 2, true><<<dim3(N / 8, groups), 32, 0, s>>>(
            x, xs, w.weight, w.scale, y, M, N, w.cols, groups, step, skip_max_sp, ldb, ldsb);
        return;
    }
    auto launch = [&](auto cols_tag) {
        constexpr int C = decltype(cols_tag)::value;
        if (M <= 32)
            fp8_decode_columns_wide<OutT, KT, C, 2><<<dim3(N / C, groups), 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, N, w.cols, groups, step, skip_max_sp, ldb, ldsb);
        else
            fp8_decode_columns_wide<OutT, KT, C, 3><<<dim3(N / C, groups), 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, N, w.cols, groups, step, skip_max_sp, ldb, ldsb);
    };
    if (cols == 2) launch(std::integral_constant<int, 2>{});
    else if (cols == 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
}

template <typename OutT, int SK, int KT>
static void launch_fp8_columns(const uint8_t* x, const uint8_t* xs, const Fp8Block32Mat& w, OutT* y,
        int M, int groups, cudaStream_t s, const DeviceStepState* step, int skip_max_sp) {
    const int N = w.rows / groups;
    dim3 grid(N / 8, groups);
    const int ldb = w.ld ? w.ld : w.cols;
    const int ldsb = w.ld_scale ? w.ld_scale : w.cols / 32;
    if (M <= 8)
        fp8_decode_columns<OutT, SK, KT, false><<<grid, SK * 32, 0, s>>>(
            x, xs, w.weight, w.scale, y, M, N, w.cols, groups, step, skip_max_sp, ldb, ldsb);
    else
        fp8_decode_columns<OutT, SK, KT, true><<<grid, SK * 32, 0, s>>>(
            x, xs, w.weight, w.scale, y, M, N, w.cols, groups, step, skip_max_sp, ldb, ldsb);
}

// Wave 53-A: DSV41_W53_DENSE_FAST=1 enables Blackwell evict_first.v8.u32
// weight streaming + L2::evict_last activation pinning + optimal GB10 SK/WP
// dispatch for M<=8 FP8 dense/shared GEMVs (wqkv_a, wq_b, wo_a, wo_b,
// shared_w13, shared_w2). 0 register spills; exact FP32 accumulation.
static inline bool w53_dense_fast_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W53_DENSE_FAST");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}

template <typename OutT, int SK, int WP, int KT, int COLS, bool MX>
__global__ void fp8_decode_w53_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint8_t* __restrict__ B, const uint8_t* __restrict__ sB,
        OutT* __restrict__ C, int M, int N, int K, int groups,
        const DeviceStepState* skip_step, int skip_max_sp, int ldb, int ldsb) {
    if (!ldb) ldb = K;
    if (!ldsb) ldsb = K / 32;
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    constexpr int pitch = KT / 4 + 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = blockIdx.y;
    const int col_idx = (SK == 1) ? (blockIdx.x * WP + warp) : blockIdx.x;
    const int col = col_idx * COLS;
    if (col >= N) return;
    const int count = (SK == 1) ? K : (K / SK);
    const int k0 = (SK == 1) ? 0 : (warp * count);
    const int lda = K * groups, ldc = N * groups;
    const int row = r < M ? r : 0;
    A += size_t(row) * lda + g * K + k0;
    sA += (size_t(row) * lda + g * K + k0) / 32;
    const int brow = (r < COLS) ? r : 0;
    B += size_t(g * N + col + brow) * ldb + k0;
    sB += size_t((g * N + col) / 32) * ldsb + k0 / 32;
    C += g * N + col + t * 2;
    constexpr int TotalW = (SK == 1) ? WP : SK;
    __shared__ __align__(16) unsigned sm[TotalW][2][8][pitch];
    __shared__ float2 partial[SK > 1 ? SK : 1][32];

    struct Fragment { uint4 lo, hi; };
    auto fetch_w = [&](const uint8_t* ptr) {
        Fragment v{};
        if constexpr (KT == 64) if (t & 1) return v;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
              "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
#else
        v.lo = __ldcs(reinterpret_cast<const uint4*>(ptr));
        v.hi = __ldcs(reinterpret_cast<const uint4*>(ptr + 16));
#endif
        return v;
    };
    auto fetch_a = [&](const uint8_t* ptr) {
        Fragment v{};
        if constexpr (KT == 64) if (t & 1) return v;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
              "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
#else
        v.lo = __ldg(reinterpret_cast<const uint4*>(ptr));
        v.hi = __ldg(reinterpret_cast<const uint4*>(ptr + 16));
#endif
        return v;
    };
    auto stage = [&](int bank, Fragment v) {
        if constexpr (KT == 64) if (t & 1) return;
        auto* dst = reinterpret_cast<uint4*>(&sm[warp][bank][r][t * (KT / 16)]);
        dst[0] = v.lo;
        dst[1] = v.hi;
    };
    const int start = t * (KT / 4);
    Fragment w = fetch_w(B + start);
    Fragment x = fetch_a(A + start);
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll 1
    for (int off = 0; off < count; off += KT) {
        __syncwarp();
        stage(0, w);
        stage(1, x);
        if (off + KT < count) {
            w = fetch_w(B + start + off + KT);
            x = fetch_a(A + start + off + KT);
        }
        __syncwarp();
        using Scales = std::conditional_t<KT == 128, unsigned, uint16_t>;
        const auto sw = *reinterpret_cast<const Scales*>(sB + off / 32);
        const auto sx = *reinterpret_cast<const Scales*>(sA + off / 32);
        #pragma unroll
        for (int j = 0; j < KT / 32; ++j) {
            const int i = j * 8 + t;
            const auto* b = &sm[warp][0][r][i];
            const auto* a = &sm[warp][1][r][i];
            if constexpr (MX) {
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                    "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                    "%10, {%11,%11}, %12, {%11,%11};"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a[0]), "r"(0u), "r"(a[4]), "r"(0u), "r"(b[0]), "r"(b[4]),
                      "r"(unsigned(uint8_t(sx >> (8 * j)))), "h"(uint16_t(0)),
                      "r"(unsigned(uint8_t(sw >> (8 * j)))));
            } else {
                float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3)
                    : "r"(a[0]), "r"(0u), "r"(a[4]), "r"(0u), "r"(b[0]), "r"(b[4]));
#endif
                const float sc = ue8m0_to_float(uint8_t(sx >> (j * 8))) *
                                 ue8m0_to_float(uint8_t(sw >> (j * 8)));
                c0 = fmaf(v0, sc, c0);
                c1 = fmaf(v1, sc, c1);
            }
        }
    }
    if constexpr (SK > 1) {
        partial[warp][lane] = make_float2(c0, c1);
        __syncthreads();
        if (warp != 0) return;
        c0 = c1 = 0.f;
        #pragma unroll
        for (int sk = 0; sk < SK; ++sk) {
            const float2 p = partial[sk][lane];
            c0 += p.x;
            c1 += p.y;
        }
    }
    if (t < COLS / 2 && r < M) {
        if constexpr (std::is_same_v<OutT, float>)
            *reinterpret_cast<float2*>(C + r * ldc) = make_float2(c0, c1);
        else
            *reinterpret_cast<__nv_bfloat162*>(C + r * ldc) = __floats2bfloat162_rn(c0, c1);
    }
}

// Wave 54-A: Extended evict_first.v8.u32 weight streaming + L2::evict_last.v8.u32
// activation pinning kernel for M = 9..64 (eliminates the M>8 W53 cliff and raises
// the M>48 try_mx_decode cap to M=64). COLS=8 avoids duplicate weight fetches;
// ReuseASmem keeps static SMEM < 48 KiB across all SK/TILES configs with 0 spills.
template <typename OutT, int SK, int WP, int KT, int TILES, bool HalfLast, bool MX, bool ReuseASmem>
__global__ void fp8_decode_w54_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint8_t* __restrict__ B, const uint8_t* __restrict__ sB,
        OutT* __restrict__ C, int M, int N, int K, int groups,
        const DeviceStepState* skip_step, int skip_max_sp, int ldb, int ldsb) {
    if (!ldb) ldb = K;
    if (!ldsb) ldsb = K / 32;
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    constexpr int COLS = 8;
    constexpr int pitch = KT / 4 + 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = blockIdx.y;
    const int col_idx = (SK == 1) ? (blockIdx.x * WP + warp) : blockIdx.x;
    const int col = col_idx * COLS;
    if (col >= N) return;
    const int count = (SK == 1) ? K : (K / SK);
    const int k0 = (SK == 1) ? 0 : (warp * count);
    const int lda = K * groups, ldc = N * groups;
    const uint8_t* Bp = B + size_t(g * N + col + r) * ldb + k0;
    const uint8_t* sBp = sB + size_t((g * N + col) / 32) * ldsb + k0 / 32;
    const int Aoff = g * K + k0;

    constexpr int TotalW = (SK == 1) ? WP : SK;
    constexpr int ABanks = ReuseASmem ? 2 : (2 * TILES - int(HalfLast));
    __shared__ __align__(16) unsigned sm[TotalW][1 + ABanks][8][pitch];
    __shared__ float4 partial[SK > 1 ? SK : 1][32];

    struct Fragment { uint4 lo, hi; };
    auto fetch_w = [&](const uint8_t* ptr) {
        Fragment v{};
        if constexpr (KT == 64) if (t & 1) return v;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
              "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
#else
        v.lo = __ldcs(reinterpret_cast<const uint4*>(ptr));
        v.hi = __ldcs(reinterpret_cast<const uint4*>(ptr + 16));
#endif
        return v;
    };
    auto fetch_a = [&](const uint8_t* ptr) {
        Fragment v{};
        if constexpr (KT == 64) if (t & 1) return v;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
              "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
#else
        v.lo = __ldg(reinterpret_cast<const uint4*>(ptr));
        v.hi = __ldg(reinterpret_cast<const uint4*>(ptr + 16));
#endif
        return v;
    };
    auto stage = [&](int bank, Fragment v) {
        if constexpr (KT == 64) if (t & 1) return;
        auto* dst = reinterpret_cast<uint4*>(&sm[warp][bank][r][t * (KT / 16)]);
        dst[0] = v.lo;
        dst[1] = v.hi;
    };
    using Scales = std::conditional_t<KT == 128, unsigned, uint16_t>;
    const int start = t * (KT / 4);
    float c0[TILES], c1[TILES], c2[TILES], c3[TILES];
    #pragma unroll
    for (int q = 0; q < TILES; ++q) { c0[q] = c1[q] = c2[q] = c3[q] = 0.f; }

    auto mma_step = [&](int q, int j, bool has_hi, const unsigned* b,
                        const unsigned* a, unsigned a1, unsigned a3,
                        Scales sw, Scales sx, Scales sh) {
        if constexpr (MX) {
            const Scales sx_row = (has_hi && (t & 1)) ? sh : sx;
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                "%10, {%11,%11}, %12, {%11,%11};"
                : "+f"(c0[q]), "+f"(c1[q]), "+f"(c2[q]), "+f"(c3[q])
                : "r"(a[0]), "r"(a1), "r"(a[4]), "r"(a3), "r"(b[0]), "r"(b[4]),
                  "r"(unsigned(uint8_t(sx_row >> (8 * j)))), "h"(uint16_t(0)),
                  "r"(unsigned(uint8_t(sw >> (8 * j)))));
        } else {
            float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3)
                : "r"(a[0]), "r"(a1), "r"(a[4]), "r"(a3), "r"(b[0]), "r"(b[4]));
#endif
            const float wb = ue8m0_to_float(uint8_t(sw >> (j * 8)));
            const float lo = ue8m0_to_float(uint8_t(sx >> (j * 8))) * wb;
            c0[q] = fmaf(v0, lo, c0[q]);
            c1[q] = fmaf(v1, lo, c1[q]);
            if (has_hi) {
                const float hi = ue8m0_to_float(uint8_t(sh >> (j * 8))) * wb;
                c2[q] = fmaf(v2, hi, c2[q]);
                c3[q] = fmaf(v3, hi, c3[q]);
            }
        }
    };

    Fragment w = fetch_w(Bp + start);
    if constexpr (ReuseASmem) {
        #pragma unroll 1
        for (int off = 0; off < count; off += KT) {
            __syncwarp();
            stage(0, w);
            if (off + KT < count) w = fetch_w(Bp + start + off + KT);
            const Scales sw = *reinterpret_cast<const Scales*>(sBp + off / 32);
            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                const int rq_lo = q * 16 + r;
                const int row_lo = (rq_lo < M) ? rq_lo : 0;
                const bool has_hi = !(HalfLast && q + 1 == TILES);
                const int row_hi = (has_hi && rq_lo + 8 < M) ? (rq_lo + 8) : row_lo;
                Fragment xl = fetch_a(A + size_t(row_lo) * lda + Aoff + off + start);
                Fragment xh{};
                if (has_hi) xh = fetch_a(A + size_t(row_hi) * lda + Aoff + off + start);
                const Scales sx = *reinterpret_cast<const Scales*>(sA + (size_t(row_lo) * lda + Aoff + off) / 32);
                const Scales sh = has_hi
                    ? *reinterpret_cast<const Scales*>(sA + (size_t(row_hi) * lda + Aoff + off) / 32)
                    : sx;
                __syncwarp();
                stage(1, xl);
                if (has_hi) stage(2, xh);
                __syncwarp();
                #pragma unroll
                for (int j = 0; j < KT / 32; ++j) {
                    const int i = j * 8 + t;
                    const auto* b = &sm[warp][0][r][i];
                    const auto* a = &sm[warp][1][r][i];
                    unsigned a1 = has_hi ? sm[warp][2][r][i] : 0u;
                    unsigned a3 = has_hi ? sm[warp][2][r][i + 4] : 0u;
                    mma_step(q, j, has_hi, b, a, a1, a3, sw, sx, sh);
                }
            }
        }
    } else {
        Fragment xf[TILES], hf[TILES];
        #pragma unroll
        for (int q = 0; q < TILES; ++q) {
            const int rq_lo = q * 16 + r;
            const int row_lo = (rq_lo < M) ? rq_lo : 0;
            const bool has_hi = !(HalfLast && q + 1 == TILES);
            const int row_hi = (has_hi && rq_lo + 8 < M) ? (rq_lo + 8) : row_lo;
            xf[q] = fetch_a(A + size_t(row_lo) * lda + Aoff + start);
            if (has_hi) hf[q] = fetch_a(A + size_t(row_hi) * lda + Aoff + start);
        }
        #pragma unroll 1
        for (int off = 0; off < count; off += KT) {
            __syncwarp();
            stage(0, w);
            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                stage(1 + 2 * q, xf[q]);
                if (!HalfLast || q + 1 < TILES) stage(2 + 2 * q, hf[q]);
            }
            if (off + KT < count) {
                w = fetch_w(Bp + start + off + KT);
                #pragma unroll
                for (int q = 0; q < TILES; ++q) {
                    const int rq_lo = q * 16 + r;
                    const int row_lo = (rq_lo < M) ? rq_lo : 0;
                    const bool has_hi = !(HalfLast && q + 1 == TILES);
                    const int row_hi = (has_hi && rq_lo + 8 < M) ? (rq_lo + 8) : row_lo;
                    xf[q] = fetch_a(A + size_t(row_lo) * lda + Aoff + off + KT + start);
                    if (has_hi) hf[q] = fetch_a(A + size_t(row_hi) * lda + Aoff + off + KT + start);
                }
            }
            __syncwarp();
            const Scales sw = *reinterpret_cast<const Scales*>(sBp + off / 32);
            Scales sx[TILES], sh[TILES];
            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                const int rq_lo = q * 16 + r;
                const int row_lo = (rq_lo < M) ? rq_lo : 0;
                const bool has_hi = !(HalfLast && q + 1 == TILES);
                const int row_hi = (has_hi && rq_lo + 8 < M) ? (rq_lo + 8) : row_lo;
                sx[q] = *reinterpret_cast<const Scales*>(sA + (size_t(row_lo) * lda + Aoff + off) / 32);
                sh[q] = has_hi
                    ? *reinterpret_cast<const Scales*>(sA + (size_t(row_hi) * lda + Aoff + off) / 32)
                    : sx[q];
            }
            #pragma unroll
            for (int j = 0; j < KT / 32; ++j) {
                const int i = j * 8 + t;
                const auto* b = &sm[warp][0][r][i];
                #pragma unroll
                for (int q = 0; q < TILES; ++q) {
                    const bool has_hi = !(HalfLast && q + 1 == TILES);
                    const auto* a = &sm[warp][1 + 2 * q][r][i];
                    unsigned a1 = has_hi ? sm[warp][2 + 2 * q][r][i] : 0u;
                    unsigned a3 = has_hi ? sm[warp][2 + 2 * q][r][i + 4] : 0u;
                    mma_step(q, j, has_hi, b, a, a1, a3, sw, sx[q], sh[q]);
                }
            }
        }
    }
    OutT* Cbase = C + g * N + col + t * 2;
    #pragma unroll
    for (int q = 0; q < TILES; ++q) {
        const bool has_hi = !(HalfLast && q + 1 == TILES);
        float r0 = c0[q], r1 = c1[q], r2 = c2[q], r3 = c3[q];
        if constexpr (SK > 1) {
            if (q > 0) __syncthreads();
            partial[warp][lane] = make_float4(r0, r1, r2, r3);
            __syncthreads();
            if (warp == 0) {
                r0 = r1 = r2 = r3 = 0.f;
                #pragma unroll
                for (int sk = 0; sk < SK; ++sk) {
                    const float4 p = partial[sk][lane];
                    r0 += p.x; r1 += p.y; r2 += p.z; r3 += p.w;
                }
            }
        }
        if ((SK == 1 || warp == 0) && t < COLS / 2) {
            const int rq = q * 16 + r;
            if (rq < M) {
                if constexpr (std::is_same_v<OutT, float>)
                    *reinterpret_cast<float2*>(Cbase + rq * ldc) = make_float2(r0, r1);
                else
                    *reinterpret_cast<__nv_bfloat162*>(Cbase + rq * ldc) = __floats2bfloat162_rn(r0, r1);
            }
            if (has_hi && rq + 8 < M) {
                if constexpr (std::is_same_v<OutT, float>)
                    *reinterpret_cast<float2*>(Cbase + (rq + 8) * ldc) = make_float2(r2, r3);
                else
                    *reinterpret_cast<__nv_bfloat162*>(Cbase + (rq + 8) * ldc) = __floats2bfloat162_rn(r2, r3);
            }
        }
    }
}

// Wave 67-A (Blackwell SM12x backport): shared_w2 (N=5120, K=576) MXFP8 reg MMA
// with SK=5 & 2B-aligned uint16_t scale loads (REG:40/46 STACK:0 LOCAL:0, cos=1.000000000000).
static inline bool w66_shw2_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W66_SHW2");
        if (e && *e) return std::atoi(e) != 0;
        return true;
    }();
    return on;
}

template <typename OutT, int SK = 5, bool M16 = false>
__global__ void fp8_shw2_reg_w66(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint8_t* __restrict__ B, const uint8_t* __restrict__ sB,
        OutT* __restrict__ C, int M, int N, int K,
        const DeviceStepState* skip_step, int skip_max_sp, int ldb, int ldsb) {
    if (!ldb) ldb = K;
    if (!ldsb) ldsb = K / 32;
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = lane >> 2, t = lane & 3;
    const int col = blockIdx.x * 8;
    if (col >= N) return;
    const int row0 = (r < M) ? r : 0;
    const int row1 = (M16 && r + 8 < M) ? (r + 8) : 0;
    const uint8_t* Ap0 = A + size_t(row0) * K;
    const uint8_t* sAp0 = sA + size_t(row0) * (K / 32);
    const uint8_t* Ap1 = M16 ? (A + size_t(row1) * K) : nullptr;
    const uint8_t* sAp1 = M16 ? (sA + size_t(row1) * (K / 32)) : nullptr;
    const uint8_t* Bp = B + size_t(col + r) * ldb;
    const uint8_t* sBp = sB + size_t(col / 32) * ldsb;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    auto tr4 = [&](unsigned x[4]) {
        const bool odd = (t & 1) != 0;
        const unsigned s1 = __shfl_xor_sync(~0u, odd ? x[0] : x[1], 1);
        const unsigned s3 = __shfl_xor_sync(~0u, odd ? x[2] : x[3], 1);
        if (odd) { x[0]=s1; x[2]=s3; } else { x[1]=s1; x[3]=s3; }
        const bool hi = (t & 2) != 0;
        const unsigned q2 = __shfl_xor_sync(~0u, hi ? x[0] : x[2], 2);
        const unsigned q3 = __shfl_xor_sync(~0u, hi ? x[1] : x[3], 2);
        if (hi) { x[0]=q2; x[1]=q3; } else { x[2]=q2; x[3]=q3; }
    };
    const int s = warp;
    uint32_t w0=0,w1=0,w2=0,w3=0,w4=0,w5=0,w6=0,w7=0;
    uint32_t a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    uint32_t b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;
    unsigned swc = 0, sxc0 = 0, sxc1 = 0;
    if (s < 4) {
        const int off = s * 128 + t * 32;
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(w0),"=r"(w1),"=r"(w2),"=r"(w3),"=r"(w4),"=r"(w5),"=r"(w6),"=r"(w7) : "l"(Bp + off));
        asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3),"=r"(a4),"=r"(a5),"=r"(a6),"=r"(a7) : "l"(Ap0 + off));
        if constexpr (M16) {
            asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=r"(b0),"=r"(b1),"=r"(b2),"=r"(b3),"=r"(b4),"=r"(b5),"=r"(b6),"=r"(b7) : "l"(Ap1 + off));
            sxc1 = unsigned(__ldg(reinterpret_cast<const uint16_t*>(sAp1 + s * 4))) |
                   (unsigned(__ldg(reinterpret_cast<const uint16_t*>(sAp1 + s * 4 + 2))) << 16);
        }
        swc = unsigned(__ldg(reinterpret_cast<const uint16_t*>(sBp + s * 4))) |
              (unsigned(__ldg(reinterpret_cast<const uint16_t*>(sBp + s * 4 + 2))) << 16);
        sxc0 = unsigned(__ldg(reinterpret_cast<const uint16_t*>(sAp0 + s * 4))) |
               (unsigned(__ldg(reinterpret_cast<const uint16_t*>(sAp0 + s * 4 + 2))) << 16);
    } else {
        if (t < 2) {
            const int off = 512 + t * 32;
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=r"(w0),"=r"(w1),"=r"(w2),"=r"(w3),"=r"(w4),"=r"(w5),"=r"(w6),"=r"(w7) : "l"(Bp + off));
            asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3),"=r"(a4),"=r"(a5),"=r"(a6),"=r"(a7) : "l"(Ap0 + off));
            if constexpr (M16) {
                asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                    : "=r"(b0),"=r"(b1),"=r"(b2),"=r"(b3),"=r"(b4),"=r"(b5),"=r"(b6),"=r"(b7) : "l"(Ap1 + off));
            }
        }
        swc = unsigned(__ldg(reinterpret_cast<const uint16_t*>(sBp + 16)));
        sxc0 = unsigned(__ldg(reinterpret_cast<const uint16_t*>(sAp0 + 16)));
        if constexpr (M16) sxc1 = unsigned(__ldg(reinterpret_cast<const uint16_t*>(sAp1 + 16)));
    }
    unsigned bl[4]={w0,w1,w2,w3}, bh[4]={w4,w5,w6,w7}, al[4]={a0,a1,a2,a3}, ah[4]={a4,a5,a6,a7};
    tr4(bl); tr4(bh); tr4(al); tr4(ah);
    unsigned a1l[4]={b0,b1,b2,b3}, a1h[4]={b4,b5,b6,b7};
    if constexpr (M16) { tr4(a1l); tr4(a1h); }
    const int nj = (s < 4) ? 4 : 2;
    for (int j = 0; j < nj; ++j) {
        const unsigned sx_row = (M16 && (t & 1)) ? sxc1 : sxc0;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
            "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%11},%12,{%11,%11};"
            : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
            : "r"(al[j]),"r"(M16 ? a1l[j] : 0u),"r"(ah[j]),"r"(M16 ? a1h[j] : 0u),"r"(bl[j]),"r"(bh[j]),
              "r"(unsigned(uint8_t(sx_row >> (8 * j)))),"h"(uint16_t(0)),"r"(unsigned(uint8_t(swc >> (8 * j)))));
    }
    if constexpr (!M16) {
        __shared__ float2 part[SK][32];
        part[warp][lane] = make_float2(c0, c1);
        __syncthreads();
        if (warp != 0) return;
        c0 = c1 = 0.f;
        #pragma unroll
        for (int k = 0; k < SK; ++k) { c0 += part[k][lane].x; c1 += part[k][lane].y; }
        if (t < 4 && r < M) {
            OutT* out = C + col + t * 2 + r * N;
            if constexpr (std::is_same_v<OutT, float>) *reinterpret_cast<float2*>(out) = make_float2(c0, c1);
            else *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(c0, c1);
        }
    } else {
        __shared__ float4 part[SK][32];
        part[warp][lane] = make_float4(c0, c1, c2, c3);
        __syncthreads();
        if (warp != 0) return;
        c0 = c1 = c2 = c3 = 0.f;
        #pragma unroll
        for (int k = 0; k < SK; ++k) {
            const float4 p = part[k][lane];
            c0 += p.x; c1 += p.y; c2 += p.z; c3 += p.w;
        }
        if (t < 4 && r < M) {
            OutT* out = C + col + t * 2 + r * N;
            if constexpr (std::is_same_v<OutT, float>) *reinterpret_cast<float2*>(out) = make_float2(c0, c1);
            else *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(c0, c1);
        }
        if (t < 4 && r + 8 < M) {
            OutT* out = C + col + t * 2 + (r + 8) * N;
            if constexpr (std::is_same_v<OutT, float>) *reinterpret_cast<float2*>(out) = make_float2(c2, c3);
            else *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(c2, c3);
        }
    }
}

// Wave 70: backport W68_ENG_WKV (engram.wkv TP=4 shard n=6400, k=6144, g=1)
// SK3_N16_H1 for M<=8 and M16_SK6_N8 zero-SMEM register MMA for M=9..16.
static inline bool w70_eng_wkv_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W70_ENG_WKV");
        if (e && *e) return std::atoi(e) != 0;
        const char* e68 = std::getenv("DSV41_W68_ENG_WKV");
        if (e68 && *e68) return std::atoi(e68) != 0;
        return true;
    }();
    return on;
}

// Wave 66/70: zero-SMEM register-shuffle MXFP8 GEMV for M=9..16 (engram.wkv SK6_N8).
template <typename OutT, int SK, int NSTEPS, int W_HINT>
__global__ void fp8_w55_m16_reg_w70(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint8_t* __restrict__ B, const uint8_t* __restrict__ sB,
        OutT* __restrict__ C, int M, int N, int K, int groups,
        const DeviceStepState* skip_step, int skip_max_sp, int ldb, int ldsb) {
    if (!ldb) ldb = K;
    if (!ldsb) ldsb = K / 32;
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    constexpr int KT = 128, COLS = 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = blockIdx.y, col = blockIdx.x * COLS;
    if (col >= N) return;
    const int count = NSTEPS * KT, k0 = warp * count;
    const int lda = K * groups, ldc = N * groups;
    const int row0 = r < M ? r : 0;
    const int row1 = (r + 8) < M ? (r + 8) : 0;
    const uint8_t* Ap0 = A + size_t(row0) * lda + g * K + k0;
    const uint8_t* sAp0 = sA + (size_t(row0) * lda + g * K + k0) / 32;
    const uint8_t* Ap1 = A + size_t(row1) * lda + g * K + k0;
    const uint8_t* sAp1 = sA + (size_t(row1) * lda + g * K + k0) / 32;
    const uint8_t* Bp = B + size_t(g * N + col + r) * ldb + k0;
    const uint8_t* sBp = sB + size_t((g * N + col) / 32) * ldsb + k0 / 32;
    struct Frag { uint4 lo, hi; };
    auto fetch_w = [](const uint8_t* ptr) -> Frag {
        Frag v;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        if constexpr (W_HINT == 1)
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=r"(v.lo.x),"=r"(v.lo.y),"=r"(v.lo.z),"=r"(v.lo.w),"=r"(v.hi.x),"=r"(v.hi.y),"=r"(v.hi.z),"=r"(v.hi.w) : "l"(ptr));
        else
            asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=r"(v.lo.x),"=r"(v.lo.y),"=r"(v.lo.z),"=r"(v.lo.w),"=r"(v.hi.x),"=r"(v.hi.y),"=r"(v.hi.z),"=r"(v.hi.w) : "l"(ptr));
#else
        v.lo = __ldcs(reinterpret_cast<const uint4*>(ptr));
        v.hi = __ldcs(reinterpret_cast<const uint4*>(ptr + 16));
#endif
        return v;
    };
    auto fetch_a = [](const uint8_t* ptr) -> Frag {
        Frag v;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(v.lo.x),"=r"(v.lo.y),"=r"(v.lo.z),"=r"(v.lo.w),"=r"(v.hi.x),"=r"(v.hi.y),"=r"(v.hi.z),"=r"(v.hi.w) : "l"(ptr));
#else
        v.lo = __ldg(reinterpret_cast<const uint4*>(ptr));
        v.hi = __ldg(reinterpret_cast<const uint4*>(ptr + 16));
#endif
        return v;
    };
    auto tr4 = [&](unsigned x[4]) {
        const bool odd = (t & 1) != 0;
        const unsigned s1 = __shfl_xor_sync(~0u, odd ? x[0] : x[1], 1);
        const unsigned s3 = __shfl_xor_sync(~0u, odd ? x[2] : x[3], 1);
        if (odd) { x[0]=s1; x[2]=s3; } else { x[1]=s1; x[3]=s3; }
        const bool hi = (t & 2) != 0;
        const unsigned q2 = __shfl_xor_sync(~0u, hi ? x[0] : x[2], 2);
        const unsigned q3 = __shfl_xor_sync(~0u, hi ? x[1] : x[3], 2);
        if (hi) { x[0]=q2; x[1]=q3; } else { x[2]=q2; x[3]=q3; }
    };
    const int start = t * 32;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll
    for (int s = 0; s < NSTEPS; ++s) {
        const int off = s * KT + start;
        const Frag wc = fetch_w(Bp + off);
        const Frag x0 = fetch_a(Ap0 + off);
        const Frag x1 = fetch_a(Ap1 + off);
        const unsigned swc = __ldg(reinterpret_cast<const unsigned*>(sBp + s * 4));
        const unsigned sx0 = __ldg(reinterpret_cast<const unsigned*>(sAp0 + s * 4));
        const unsigned sx1 = __ldg(reinterpret_cast<const unsigned*>(sAp1 + s * 4));
        unsigned bl[4]={wc.lo.x,wc.lo.y,wc.lo.z,wc.lo.w}, bh[4]={wc.hi.x,wc.hi.y,wc.hi.z,wc.hi.w};
        unsigned a0l[4]={x0.lo.x,x0.lo.y,x0.lo.z,x0.lo.w}, a0h[4]={x0.hi.x,x0.hi.y,x0.hi.z,x0.hi.w};
        unsigned a1l[4]={x1.lo.x,x1.lo.y,x1.lo.z,x1.lo.w}, a1h[4]={x1.hi.x,x1.hi.y,x1.hi.z,x1.hi.w};
        tr4(bl); tr4(bh); tr4(a0l); tr4(a0h); tr4(a1l); tr4(a1h);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned sxa = (t & 1) ? unsigned(uint8_t(sx1 >> (8 * j))) : unsigned(uint8_t(sx0 >> (8 * j)));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                "%10, {%11,%11}, %12, {%11,%11};"
                : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
                : "r"(a0l[j]),"r"(a1l[j]),"r"(a0h[j]),"r"(a1h[j]),"r"(bl[j]),"r"(bh[j]),
                  "r"(sxa),"h"(uint16_t(0)),"r"(unsigned(uint8_t(swc >> (8 * j)))));
#endif
        }
    }
    __shared__ float4 part[SK > 1 ? SK : 1][32];
    if constexpr (SK > 1) {
        part[warp][lane] = make_float4(c0, c1, c2, c3);
        __syncthreads();
        if (warp != 0) return;
        c0 = c1 = c2 = c3 = 0.f;
        #pragma unroll
        for (int k = 0; k < SK; ++k) { float4 p = part[k][lane]; c0 += p.x; c1 += p.y; c2 += p.z; c3 += p.w; }
    }
    if (t < 4) {
        OutT* base = C + g * N + col + t * 2;
        if (r < M) {
            if constexpr (std::is_same_v<OutT, float>) *reinterpret_cast<float2*>(base + r * ldc) = make_float2(c0, c1);
            else *reinterpret_cast<__nv_bfloat162*>(base + r * ldc) = __floats2bfloat162_rn(c0, c1);
        }
        if (r + 8 < M) {
            if constexpr (std::is_same_v<OutT, float>) *reinterpret_cast<float2*>(base + (r + 8) * ldc) = make_float2(c2, c3);
            else *reinterpret_cast<__nv_bfloat162*>(base + (r + 8) * ldc) = __floats2bfloat162_rn(c2, c3);
        }
    }
}

template <typename OutT, bool MX>
static bool try_fp8_w54(const uint8_t* x, const uint8_t* xs, const Fp8Block32Mat& w, OutT* y,
        int M, int groups, cudaStream_t s, const DeviceStepState* step, int skip_max_sp,
        int n, int k, int ldb, int ldsb) {
    auto dispatch = [&](auto ttag, auto htag) {
        constexpr int T = decltype(ttag)::value;
        constexpr bool H = decltype(htag)::value;
        constexpr bool RE2 = (T >= 3);
        if (groups == 1) {
            if (k == 5120 && MX && (n == 4096 || n == 8192 || n == 12288 || n == 16384 || n == 24576 || n == 32768)) {
                if constexpr (T == 4)
                    fp8_decode_w54_kernel<OutT, 4, 1, 128, T, H, MX, true><<<dim3(n / 8, 1), 4 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                else
                    fp8_decode_w54_kernel<OutT, 4, 1, 128, T, H, MX, RE2><<<dim3(n / 8, 1), 4 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                return true;
            }
            if (k == 5120 && (n == 1792 || n == 1152 || n == 1536)) {
                if (n % 8) return false;
                if constexpr (T == 4)
                    fp8_decode_w54_kernel<OutT, 4, 1, 128, T, H, MX, true><<<dim3(n / 8, 1), 4 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                else
                    fp8_decode_w54_kernel<OutT, 10, 1, 128, T, H, MX, (T >= 2)><<<dim3(n / 8, 1), 10 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                return true;
            }
            if (k == 1280 && (n == 8192 || n == 4096 || n == 12288)) {
                if (n % 8) return false;
                if constexpr (T == 1)
                    fp8_decode_w54_kernel<OutT, 10, 1, 128, T, H, MX, false><<<dim3(n / 8, 1), 10 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                else if constexpr (T == 4)
                    fp8_decode_w54_kernel<OutT, 2, 1, 128, T, H, MX, true><<<dim3(n / 8, 1), 2 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                else
                    fp8_decode_w54_kernel<OutT, 5, 1, 128, T, H, MX, RE2><<<dim3(n / 8, 1), 5 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                return true;
            }
            if (k == 2048 && n == 5120) {
                if constexpr (T == 4)
                    fp8_decode_w54_kernel<OutT, 2, 1, 128, T, H, MX, true><<<dim3(n / 8, 1), 2 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                else
                    fp8_decode_w54_kernel<OutT, 4, 1, 128, T, H, MX, RE2><<<dim3(n / 8, 1), 4 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                return true;
            }
            if (k == 3072 && n == 5120) {
                if constexpr (T == 4)
                    fp8_decode_w54_kernel<OutT, 4, 1, 128, T, H, MX, true><<<dim3(n / 8, 1), 4 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                else
                    fp8_decode_w54_kernel<OutT, 6, 1, 128, T, H, MX, RE2><<<dim3(n / 8, 1), 6 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                return true;
            }
            if (k == 576 && n == 5120) {
                if constexpr (MX && T == 1 && !H) {
                    if (w66_shw2_enabled()) {
                        fp8_shw2_reg_w66<OutT, 5, true><<<dim3(n / 8, 1), 5 * 32, 0, s>>>(
                            x, xs, w.weight, w.scale, y, M, n, k, step, skip_max_sp, ldb, ldsb);
                        return true;
                    }
                }
                fp8_decode_w54_kernel<OutT, 1, 4, 64, T, H, MX, RE2><<<dim3((n / 8 + 3) / 4, 1), 4 * 32, 0, s>>>(
                    x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                return true;
            }
            if (k == 6144 && n == 6400 && w70_eng_wkv_enabled()) {
                if constexpr (MX && T == 1 && !H) {
                    fp8_w55_m16_reg_w70<OutT, 6, 8, 1><<<dim3(n / 8, 1), 6 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                    return true;
                }
                if constexpr (T == 4)
                    fp8_decode_w54_kernel<OutT, 4, 1, 128, T, H, MX, true><<<dim3(n / 8, 1), 4 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                else
                    fp8_decode_w54_kernel<OutT, 6, 1, 128, T, H, MX, (T >= 2)><<<dim3(n / 8, 1), 6 * 32, 0, s>>>(
                        x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
                return true;
            }
            return false;
        }
        if (n == 1024 && k == 4096 && groups >= 2 && groups <= 8) {
            if constexpr (T == 4)
                fp8_decode_w54_kernel<OutT, 4, 1, 128, T, H, MX, true><<<dim3(n / 8, groups), 4 * 32, 0, s>>>(
                    x, xs, w.weight, w.scale, y, M, n, k, groups, step, skip_max_sp, ldb, ldsb);
            else
                fp8_decode_w54_kernel<OutT, 8, 1, 128, T, H, MX, (T >= 2)><<<dim3(n / 8, groups), 8 * 32, 0, s>>>(
                    x, xs, w.weight, w.scale, y, M, n, k, groups, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        return false;
    };
    if (M <= 16)      return dispatch(std::integral_constant<int, 1>{}, std::false_type{});
    else if (M <= 24) return dispatch(std::integral_constant<int, 2>{}, std::true_type{});
    else if (M <= 32) return dispatch(std::integral_constant<int, 2>{}, std::false_type{});
    else if (M <= 40) return dispatch(std::integral_constant<int, 3>{}, std::true_type{});
    else if (M <= 48) return dispatch(std::integral_constant<int, 3>{}, std::false_type{});
    else if (M <= 56) return dispatch(std::integral_constant<int, 4>{}, std::true_type{});
    else              return dispatch(std::integral_constant<int, 4>{}, std::false_type{});
}

// Wave 55-A: zero-A/B-SMEM register-shuffle FP8 decode GEMV (M = 1..8) with
// high Split-K (count = K/SK = 128 or 256 -> 1-2 v8.u32 loads per lane),
// prefetched scales, and L1::no_allocate.L2::256B.L2::evict_first.v8.u32 streaming.
static inline bool w55_attn_kill_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W55_ATTN_KILL");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}

template <typename OutT, int SK, int NSTEPS, int W_HINT, bool MX>
__global__ void fp8_decode_w55_reg_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint8_t* __restrict__ B, const uint8_t* __restrict__ sB,
        OutT* __restrict__ C, int M, int N, int K, int groups,
        const DeviceStepState* skip_step, int skip_max_sp, int ldb, int ldsb) {
    if (!ldb) ldb = K;
    if (!ldsb) ldsb = K / 32;
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    constexpr int KT = 128;
    constexpr int COLS = 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = blockIdx.y;
    const int col = blockIdx.x * COLS;
    if (col >= N) return;
    const int count = NSTEPS * KT;
    const int k0 = warp * count;
    const int lda = K * groups, ldc = N * groups;
    const int row = r < M ? r : 0;
    const uint8_t* Ap = A + size_t(row) * lda + g * K + k0;
    const uint8_t* sAp = sA + (size_t(row) * lda + g * K + k0) / 32;
    const uint8_t* Bp = B + size_t(g * N + col + r) * ldb + k0;
    const uint8_t* sBp = sB + size_t((g * N + col) / 32) * ldsb + k0 / 32;

    struct Frag { uint4 lo, hi; };
    auto fetch_w = [](const uint8_t* ptr) -> Frag {
        Frag v;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        if constexpr (W_HINT == 1) {
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                  "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
        } else {
            asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                  "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
        }
#else
        v.lo = __ldcs(reinterpret_cast<const uint4*>(ptr));
        v.hi = __ldcs(reinterpret_cast<const uint4*>(ptr + 16));
#endif
        return v;
    };
    auto fetch_a = [](const uint8_t* ptr) -> Frag {
        Frag v;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
              "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
#else
        v.lo = __ldg(reinterpret_cast<const uint4*>(ptr));
        v.hi = __ldg(reinterpret_cast<const uint4*>(ptr + 16));
#endif
        return v;
    };

    const int start = t * 32;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;

    auto transpose4x4 = [&](unsigned x[4]) {
        // Transposes M[t][u] -> M[u][t] across the 4 lanes t=0..3 sharing row r.
        const bool odd = (t & 1) != 0;
        const unsigned s1 = __shfl_xor_sync(0xffffffffu, odd ? x[0] : x[1], 1);
        const unsigned s3 = __shfl_xor_sync(0xffffffffu, odd ? x[2] : x[3], 1);
        if (odd) { x[0] = s1; x[2] = s3; }
        else     { x[1] = s1; x[3] = s3; }
        const bool hi = (t & 2) != 0;
        const unsigned q2 = __shfl_xor_sync(0xffffffffu, hi ? x[0] : x[2], 2);
        const unsigned q3 = __shfl_xor_sync(0xffffffffu, hi ? x[1] : x[3], 2);
        if (hi) { x[0] = q2; x[1] = q3; }
        else    { x[2] = q2; x[3] = q3; }
    };

    auto mma_chunk = [&](const Frag& wc, const Frag& xc, unsigned swc, unsigned sxc) {
        unsigned b_lo[4] = {wc.lo.x, wc.lo.y, wc.lo.z, wc.lo.w};
        unsigned b_hi[4] = {wc.hi.x, wc.hi.y, wc.hi.z, wc.hi.w};
        unsigned a_lo[4] = {xc.lo.x, xc.lo.y, xc.lo.z, xc.lo.w};
        unsigned a_hi[4] = {xc.hi.x, xc.hi.y, xc.hi.z, xc.hi.w};
        transpose4x4(b_lo);
        transpose4x4(b_hi);
        transpose4x4(a_lo);
        transpose4x4(a_hi);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned b0 = b_lo[j];
            const unsigned b4 = b_hi[j];
            const unsigned a0 = a_lo[j];
            const unsigned a4 = a_hi[j];
            if constexpr (MX) {
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                    "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                    "%10, {%11,%11}, %12, {%11,%11};"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a0), "r"(0u), "r"(a4), "r"(0u), "r"(b0), "r"(b4),
                      "r"(unsigned(uint8_t(sxc >> (8 * j)))), "h"(uint16_t(0)),
                      "r"(unsigned(uint8_t(swc >> (8 * j)))));
            } else {
                float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3)
                    : "r"(a0), "r"(0u), "r"(a4), "r"(0u), "r"(b0), "r"(b4));
#endif
                const float sc = ue8m0_to_float(uint8_t(sxc >> (j * 8))) *
                                 ue8m0_to_float(uint8_t(swc >> (j * 8)));
                c0 = fmaf(v0, sc, c0);
                c1 = fmaf(v1, sc, c1);
            }
        }
    };

    if constexpr (NSTEPS == 1) {
        const Frag w0 = fetch_w(Bp + start);
        const Frag x0 = fetch_a(Ap + start);
        const unsigned sw0 = __ldg(reinterpret_cast<const unsigned*>(sBp));
        const unsigned sx0 = __ldg(reinterpret_cast<const unsigned*>(sAp));
        mma_chunk(w0, x0, sw0, sx0);
    } else {
        Frag wc = fetch_w(Bp + start);
        Frag xc = fetch_a(Ap + start);
        unsigned swc = __ldg(reinterpret_cast<const unsigned*>(sBp));
        unsigned sxc = __ldg(reinterpret_cast<const unsigned*>(sAp));
        #pragma unroll
        for (int s = 0; s < NSTEPS; ++s) {
            Frag wn{}, xn{};
            unsigned swn = 0, sxn = 0;
            if (s + 1 < NSTEPS) {
                const int noff = (s + 1) * KT;
                wn = fetch_w(Bp + start + noff);
                xn = fetch_a(Ap + start + noff);
                swn = __ldg(reinterpret_cast<const unsigned*>(sBp + (s + 1) * 4));
                sxn = __ldg(reinterpret_cast<const unsigned*>(sAp + (s + 1) * 4));
            }
            mma_chunk(wc, xc, swc, sxc);
            wc = wn; xc = xn; swc = swn; sxc = sxn;
        }
    }

    __shared__ float2 partial[SK > 1 ? SK : 1][32];
    if constexpr (SK > 1) {
        partial[warp][lane] = make_float2(c0, c1);
        __syncthreads();
        if (warp != 0) return;
        c0 = c1 = 0.f;
        #pragma unroll
        for (int sk = 0; sk < SK; ++sk) {
            const float2 p = partial[sk][lane];
            c0 += p.x;
            c1 += p.y;
        }
    }
    if (t < COLS / 2 && r < M) {
        OutT* out = C + g * N + col + t * 2 + r * ldc;
        if constexpr (std::is_same_v<OutT, float>)
            *reinterpret_cast<float2*>(out) = make_float2(c0, c1);
        else
            *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(c0, c1);
    }
}

template <typename OutT, bool MX>
static bool try_fp8_w55(const uint8_t* x, const uint8_t* xs, const Fp8Block32Mat& w, OutT* y,
        int M, int groups, cudaStream_t s, const DeviceStepState* step, int skip_max_sp,
        int n, int k, int ldb, int ldsb) {
    if (!w55_attn_kill_enabled() || M < 1 || M > 8 || (n & 7)) return false;
    if (groups == 1) {
        if (k == 5120 && MX && (n == 4096 || n == 8192 || n == 12288 || n == 16384 || n == 24576 || n == 32768)) {
            fp8_decode_w55_reg_kernel<OutT, 4, 10, 1, MX><<<dim3(n / 8, 1), 4 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if (k == 5120 && (n == 1792 || n == 1152 || n == 1536)) {
            fp8_decode_w55_reg_kernel<OutT, 20, 2, 1, MX><<<dim3(n / 8, 1), 20 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if (k == 1280 && (n == 8192 || n == 4096 || n == 12288)) {
            fp8_decode_w55_reg_kernel<OutT, 10, 1, 0, MX><<<dim3(n / 8, 1), 10 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if (k == 2048 && n == 5120) {
            fp8_decode_w55_reg_kernel<OutT, 16, 1, 1, MX><<<dim3(n / 8, 1), 16 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if (k == 3072 && n == 5120) {
            fp8_decode_w55_reg_kernel<OutT, 12, 2, 1, MX><<<dim3(n / 8, 1), 12 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if (k == 768 && n == 5120) {
            fp8_decode_w55_reg_kernel<OutT, 6, 1, 1, MX><<<dim3(n / 8, 1), 6 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if constexpr (MX) {
            if (k == 576 && n == 5120 && w66_shw2_enabled()) {
                fp8_shw2_reg_w66<OutT, 5, false><<<dim3(n / 8, 1), 5 * 32, 0, s>>>(
                    x, xs, w.weight, w.scale, y, M, n, k, step, skip_max_sp, ldb, ldsb);
                return true;
            }
        }
        if (k == 6144 && n == 6400 && w70_eng_wkv_enabled()) {
            fp8_decode_w55_reg_kernel<OutT, 3, 16, 1, MX><<<dim3(n / 8, 1), 3 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        return false;
    }
    if (n == 1024 && k == 4096 && groups >= 2 && groups <= 8) {
        fp8_decode_w55_reg_kernel<OutT, 16, 2, 1, MX><<<dim3(n / 8, groups), 16 * 32, 0, s>>>(
            x, xs, w.weight, w.scale, y, M, n, k, groups, step, skip_max_sp, ldb, ldsb);
        return true;
    }
    return false;
}

template <typename OutT, bool MX>
static bool try_fp8_w53(const uint8_t* x, const uint8_t* xs, const Fp8Block32Mat& w, OutT* y,
        int M, int groups, cudaStream_t s, const DeviceStepState* step, int skip_max_sp) {
    if (!w53_dense_fast_enabled() || M < 1 || M > 64) return false;
    if (((uintptr_t(x) | uintptr_t(w.weight)) & 31) ||
        ((uintptr_t(xs) | uintptr_t(w.scale)) & 3) ||
        (uintptr_t(y) & (2 * sizeof(OutT) - 1))) return false;
    const int n = w.rows / groups, k = w.cols;
    const int ldb = w.ld ? w.ld : k;
    const int ldsb = w.ld_scale ? w.ld_scale : k / 32;
    if ((ldb & 31) || (ldsb & 1)) return false;
    if (M <= 8 && try_fp8_w55<OutT, MX>(x, xs, w, y, M, groups, s, step, skip_max_sp, n, k, ldb, ldsb))
        return true;
    if (M > 8)
        return try_fp8_w54<OutT, MX>(x, xs, w, y, M, groups, s, step, skip_max_sp, n, k, ldb, ldsb);
    if (groups == 1) {
        if (k == 5120 && MX && (n == 4096 || n == 8192 || n == 12288 || n == 16384 || n == 24576 || n == 32768)) {
            fp8_decode_w55_reg_kernel<OutT, 4, 10, 1, MX><<<dim3(n / 8, 1), 4 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if (k == 5120 && (n == 1792 || n == 1152 || n == 1536)) {
            if (n % 8) return false;
            fp8_decode_w53_kernel<OutT, 10, 1, 128, 8, MX><<<dim3(n / 8, 1), 10 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if (k == 1280 && (n == 8192 || n == 4096 || n == 12288)) {
            if (n % 8) return false;
            fp8_decode_w53_kernel<OutT, 5, 1, 128, 8, MX><<<dim3(n / 8, 1), 5 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if (k == 2048 && n == 5120) {
            fp8_decode_w53_kernel<OutT, 4, 1, 128, 8, MX><<<dim3(n / 8, 1), 4 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if (k == 3072 && n == 5120) {
            fp8_decode_w53_kernel<OutT, 6, 1, 128, 8, MX><<<dim3(n / 8, 1), 6 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        if (k == 576 && n == 5120) {
            fp8_decode_w53_kernel<OutT, 1, 4, 64, 8, MX><<<dim3((n / 8 + 3) / 4, 1), 4 * 32, 0, s>>>(
                x, xs, w.weight, w.scale, y, M, n, k, 1, step, skip_max_sp, ldb, ldsb);
            return true;
        }
        return false;
    }
    if (n == 1024 && k == 4096 && groups >= 2 && groups <= 8) {
        fp8_decode_w53_kernel<OutT, 8, 1, 128, 8, MX><<<dim3(n / 8, groups), 8 * 32, 0, s>>>(
            x, xs, w.weight, w.scale, y, M, n, k, groups, step, skip_max_sp, ldb, ldsb);
        return true;
    }
    return false;
}

// Use only the measured projection shapes. Other dimensions, split counts,
// row counts and non-vector-aligned views retain the general implementation.
template <typename OutT>
static bool try_fp8_columns(const uint8_t* x, const uint8_t* xs, const Fp8Block32Mat& w, OutT* y,
        int M, int groups, int sk, cudaStream_t s, const DeviceStepState* step = nullptr, int skip_max_sp = -1) {
    if (try_fp8_w53<OutT, false>(x, xs, w, y, M, groups, s, step, skip_max_sp)) return true;
    if (M > 16 || ((uintptr_t(x) | uintptr_t(w.weight)) & 31) ||
        ((uintptr_t(xs) | uintptr_t(w.scale)) & 3) || (uintptr_t(y) & (2 * sizeof(OutT) - 1))) return false;
    const int n = w.rows / groups, k = w.cols;
    if (groups == 1) {
        if (sk == 10 && n == 1792 && k == 5120)
            launch_fp8_columns<OutT, 10, 128>(x, xs, w, y, M, groups, s, step, skip_max_sp);
        else if (sk == 1 && ((n == 12288 && k == 1280) || (n == 5120 && k == 768)))
            launch_fp8_columns<OutT, 1, 128>(x, xs, w, y, M, groups, s, step, skip_max_sp);
        else if (sk == 5 && n == 4096 && k == 1280)
            launch_fp8_columns<OutT, 5, 128>(x, xs, w, y, M, groups, s, step, skip_max_sp);
        else if (sk == 3 && n == 5120 && k == 3072)
            launch_fp8_columns<OutT, 3, 128>(x, xs, w, y, M, groups, s, step, skip_max_sp);
        else if (sk == 4 && n == 5120 && k == 2048)
            launch_fp8_columns<OutT, 4, 128>(x, xs, w, y, M, groups, s, step, skip_max_sp);
        else if (sk == 4 && n == 8192 && k == 1280)
            launch_fp8_columns<OutT, 4, 64>(x, xs, w, y, M, groups, s, step, skip_max_sp);
        else if (sk == 8 && n == 1536 && k == 5120)
            launch_fp8_columns<OutT, 8, 128>(x, xs, w, y, M, groups, s, step, skip_max_sp);
        else if (sk == 16 && n == 1152 && k == 5120)
            launch_fp8_columns<OutT, 16, 64>(x, xs, w, y, M, groups, s, step, skip_max_sp);
        else return false;
    } else if (n == 1024 && k == 4096) {
        if (groups == 3 && sk == 4)
            launch_fp8_columns<OutT, 4, 128>(x, xs, w, y, M, groups, s, step, skip_max_sp);
        else if (groups == 2 && sk == 8)
            launch_fp8_columns<OutT, 8, 128>(x, xs, w, y, M, groups, s, step, skip_max_sp);
        else return false;
    } else return false;
    return true;
}

// Only the invariant Lt path uses native MX accumulation. The older K-split
// dispatch has its own reduction order and must keep its original arithmetic.
template<class T>
static bool try_mx_decode(const uint8_t* x, const uint8_t* xs, const Fp8Block32Mat& w, T* y,
                          int m, int groups, cudaStream_t s, const DeviceStepState* step=nullptr,
                          int skip_max_sp=-1) {
    if (try_fp8_w53<T, true>(x, xs, w, y, m, groups, s, step, skip_max_sp)) return true;
    // launch_fp8_columns_wide below instantiates at most TILES=3 (48 rows).
    // Shapes not handled by try_fp8_w53 (e.g. wo_b_full k=8192, wq_b_full
    // n=32768, engram.wkv k=6144) must never exceed 48 rows here; returning
    // false for m=49..64 cleanly falls through to exact cuBLASLt.
    constexpr int mx_cap = 48;
    if (m > mx_cap && w49_short_pack) {
        // Apply the native MX kernel to contiguous, non-overlapping row
        // panels. It never reduces between panels or different sequences.
        for (int r = 0; r < m; r += mx_cap) {
            if (!try_mx_decode(x + size_t(r) * w.cols * groups,
                               xs + size_t(r) * (w.cols / 32) * groups, w,
                               y + size_t(r) * w.rows, std::min(mx_cap, m-r),
                               groups, s, step, skip_max_sp))
                return false;
        }
        return true;
    }
    if (m>mx_cap || ((uintptr_t(x)|uintptr_t(w.weight)) & 31) ||
        ((uintptr_t(xs)|uintptr_t(w.scale)) & 3) || (uintptr_t(y) & (2*sizeof(T)-1))) return false;
    const int k=w.cols, n=w.rows/groups;
    const bool dense = groups==1 && ((k==5120 && (n==1792 || n==1152 || n==1536)) ||
        (k==1280 && (n==8192 || n==12288 || n==4096 || n==32768)) ||
        (k==6144 && (n==25600 || n==6400)) ||
        (n==5120 && (k==2048 || k==3072 || k==576 || k==768 || k==8192)));
    if (!dense && !((groups>=2 && groups<=8) && n==1024 && k==4096)) return false;
    const int ldb = w.ld ? w.ld : k;
    const int ldsb = w.ld_scale ? w.ld_scale : k / 32;
    const bool cols4 = groups == 1 && w.ld == 0 &&
        ((k == 5120 && (n == 1792 || n == 1152)) || (k == 1280 && n == 8192));
    if (m > 16) {
        if (k == 576)
            launch_fp8_columns_wide<T, 64>(x, xs, w, y, m, groups, s, step, skip_max_sp);
        else
            launch_fp8_columns_wide<T, 128>(x, xs, w, y, m, groups, s, step, skip_max_sp);
        return true;
    }
    const int ov = dense_cols_override();
    auto launch_mx = [&](auto cols_tag, auto hi_tag) {
        constexpr int C = decltype(cols_tag)::value;
        constexpr bool HI = decltype(hi_tag)::value;
        if (k == 576)
            fp8_decode_columns<T,1,64,HI,true,C><<<dim3(n/C,groups),32,0,s>>>(
                x,xs,w.weight,w.scale,y,m,n,k,groups,step,skip_max_sp,ldb,ldsb);
        else
            fp8_decode_columns<T,1,128,HI,true,C><<<dim3(n/C,groups),32,0,s>>>(
                x,xs,w.weight,w.scale,y,m,n,k,groups,step,skip_max_sp,ldb,ldsb);
    };
    if (m <= 8) {
        const int cols = ov ? ov : (cols4 ? 4 : 8);
        if (cols == 2) launch_mx(std::integral_constant<int,2>{}, std::false_type{});
        else if (cols == 4) launch_mx(std::integral_constant<int,4>{}, std::false_type{});
        else launch_mx(std::integral_constant<int,8>{}, std::false_type{});
    } else {
        const int cols = ov ? ov : (cols4 ? 4 : 8);
        if (cols == 2) launch_mx(std::integral_constant<int,2>{}, std::true_type{});
        else if (cols == 4) launch_mx(std::integral_constant<int,4>{}, std::true_type{});
        else launch_mx(std::integral_constant<int,8>{}, std::true_type{});
    }
    return true;
}

// Narrow decode tensors and externally supplied panels may have no tail
// padding. Preserve the caller's inactive rows and its device-side skip.
__global__ void trim_lt_result(const uint16_t *src, uint16_t *dst, size_t words,
        const DeviceStepState *step, int skip_max_sp) {
    if (step && step->start_pos <= skip_max_sp) return;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < words) dst[i] = src[i];
}

// ----------------------------------------------------------------------------
// Wave 73-r19 (Cut A): Raw FP8 Multi-Column SMEM-A + ldmatrix.x4 GEMM (BN=32)
// Eliminates L2 activation reload & ALU choke on M=9..64 dense attention GEMMs
// (256-bit evict_first raw weight loads, 0-ULP exact, STACK:0, LOCAL:0).
// ----------------------------------------------------------------------------
template <typename OutT, int WN, int TILES, bool HALF_LAST, bool SINGLE_GRP,
          int MIN_BLK, bool DirectTx = false, bool BandTx = false>
__global__ __launch_bounds__(WN * 32, MIN_BLK)
void fp8_w73_raw_smema_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint8_t* __restrict__ B, const uint8_t* __restrict__ sB,
        OutT* __restrict__ C,
        int M, int Ng, int K, int groups_arg, int ldb, int ldsb,
        int grid_sk, size_t split_stride,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp,
        DecodeDirectTx dtx = {}, DecodeBandTx btx = {}) {
    static_assert(!(DirectTx && BandTx), "DirectTx and BandTx are mutually exclusive");
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 128;
    constexpr int BM = TILES * 16 - (HALF_LAST ? 8 : 0);
    constexpr int NT_THREADS = WN * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = SINGLE_GRP ? 0 : int(blockIdx.y);
    const int groups = SINGLE_GRP ? 1 : groups_arg;
    const int sk = (DirectTx || BandTx) ? 0 : int(blockIdx.z);

    const int col_blk = int(blockIdx.x) * WN + warp;
    const int col = col_blk * 8;
    const bool col_valid = (col < Ng);

    const int n_tiles_k = K >> 7;
    const int kt_begin = (!(DirectTx || BandTx) && grid_sk > 1) ? ((sk * n_tiles_k) / grid_sk) : 0;
    const int kt_end   = (!(DirectTx || BandTx) && grid_sk > 1) ? (((sk + 1) * n_tiles_k) / grid_sk) : n_tiles_k;
    const int n_steps  = kt_end - kt_begin;
    if (n_steps <= 0) return;

    const int lda = SINGLE_GRP ? K : (K * groups);
    const int ldc = SINGLE_GRP ? Ng : (Ng * groups);
    const int ldsa = lda >> 5;
    const int a_gk0 = SINGLE_GRP ? 0 : (g * K);
    const int s_gk0 = a_gk0 >> 5;

    __shared__ __align__(128) uint8_t sA_buf[3][BM * 128];
    __shared__ __align__(16)  uint32_t sAs_buf[3][BM];
    __shared__ uint32_t sh_dtx_seq;

    auto stage_a = [&](int s_step, int buf) {
        const int k_off = a_gk0 + (kt_begin + s_step) * KT;
        const int sk_off = s_gk0 + (kt_begin + s_step) * 4;
        constexpr int TOTAL_CHUNKS = BM * 8;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NT_THREADS) {
            const int row = idx >> 3;
            const int c16 = idx & 7;
            const int row_safe = (row < M) ? row : 0;
            v2_fp8h::detail::smema_cp_async_16(
                v2_fp8h::detail::smema_smem_u32(&sA_buf[buf][v2_fp8h::detail::smema_swz128(row, c16)]),
                A + size_t(row_safe) * lda + k_off + (c16 << 4));
        }
        if (tid < BM) {
            const int row_safe = (tid < M) ? tid : 0;
            sAs_buf[buf][tid] = __ldg(reinterpret_cast<const uint32_t*>(
                sA + size_t(row_safe) * ldsa + sk_off));
        }
    };

    const int b_row = SINGLE_GRP ? (col + r) : (g * Ng + col + r);
    const uint8_t* Bp = B + size_t(b_row) * ldb + kt_begin * KT + t * 32;
    const uint8_t* sBp = sB + size_t((SINGLE_GRP ? col : (g * Ng + col)) >> 5) * ldsb + kt_begin * 4;

    // Wave 73-r21: 1-barrier triple-buffered SMEM-A + pre-barrier transpose4x4
    // (0-ULP exact, 99.4-105.0% STREAM across M=6..48 on Blackwell, STACK:0).
    stage_a(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    v2_fp8h::detail::Frag8 wcur{};
    unsigned swcur = 0u;
    if (col_valid) {
        wcur = v2_fp8h::detail::load_v8_stream_raw(reinterpret_cast<const uint32_t*>(Bp));
        swcur = __ldg(reinterpret_cast<const unsigned*>(sBp));
    }

    float c0[TILES], c1[TILES], c2[TILES], c3[TILES];
    #pragma unroll
    for (int q = 0; q < TILES; ++q) { c0[q] = 0.f; c1[q] = 0.f; c2[q] = 0.f; c3[q] = 0.f; }

    const int ld_row_in16 = lane & 15;
    const int ld_k16_half = (lane >> 4) & 1;

    int buf = 0;
    #pragma unroll 1
    for (int s = 0; s < n_steps; ++s) {
        const int nxt_buf = (buf == 2) ? 0 : (buf + 1);
        v2_fp8h::detail::Frag8 wnxt{};
        unsigned swnxt = 0u;
        if (s + 1 < n_steps) {
            stage_a(s + 1, nxt_buf);
            asm volatile("cp.async.commit_group;" ::: "memory");
            if (col_valid) {
                wnxt = v2_fp8h::detail::load_v8_stream_raw(reinterpret_cast<const uint32_t*>(Bp + (s + 1) * KT));
                swnxt = __ldg(reinterpret_cast<const unsigned*>(sBp + (s + 1) * 4));
            }
        }

        unsigned b0[4] = {wcur.lo.x, wcur.lo.y, wcur.lo.z, wcur.lo.w};
        unsigned b4[4] = {wcur.hi.x, wcur.hi.y, wcur.hi.z, wcur.hi.w};
        if (col_valid) {
            v2_fp8h::detail::transpose4x4(b0, t);
            v2_fp8h::detail::transpose4x4(b4, t);
        }

        if (s + 1 < n_steps) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else                 asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if (col_valid) {
            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
                const int rq = q * 16 + r;
                const int row_sc = (has_hi && (t & 1)) ? (rq + 8) : rq;
                const unsigned sx_row = sAs_buf[buf][row_sc];
                const int sm_r = q * 16 + (has_hi ? ld_row_in16 : (ld_row_in16 & 7));
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c16 = j * 2 + ld_k16_half;
                    uint32_t a0, a1, a2, a3;
                    v2_fp8h::detail::smema_ldmatrix_x4(
                        a0, a1, a2, a3,
                        v2_fp8h::detail::smema_smem_u32(&sA_buf[buf][v2_fp8h::detail::smema_swz128(sm_r, c16)]));
                    v2_fp8h::detail::mma_mxfp8_m16n8k32(
                        c0[q], c1[q], c2[q], c3[q],
                        a0, has_hi ? a1 : 0u, a2, has_hi ? a3 : 0u,
                        b0[j], b4[j],
                        unsigned(uint8_t(sx_row >> (8 * j))),
                        unsigned(uint8_t(swcur >> (8 * j))));
                }
            }
        }
        wcur = wnxt; swcur = swnxt;
        buf = nxt_buf;
    }

    if constexpr (BandTx) {
        static_assert(std::is_same_v<OutT, __nv_bfloat16>, "BandTx requires BF16 output");
        static_assert(SINGLE_GRP, "BandTx requires SINGLE_GRP");
        if (tid == 0) sh_dtx_seq = btx_seq(btx);
        __syncthreads();
        const uint32_t seq = sh_dtx_seq;
        const int band = int(blockIdx.x) / int(btx.ctas_per_band);
        if (col_valid) {
            __nv_bfloat16* tx_band = btx_tx_for_seq(btx, seq) +
                                     size_t(band) * size_t(M) * 1280u;
            const int col_in_band = col - band * 1280 + t * 2;
            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
                const int rq = q * 16 + r;
                if (rq < M)
                    dtx_store_bf16x2_cs(tx_band + size_t(rq) * 1280u + col_in_band, c0[q], c1[q]);
                if (has_hi && (rq + 8 < M))
                    dtx_store_bf16x2_cs(tx_band + size_t(rq + 8) * 1280u + col_in_band, c2[q], c3[q]);
            }
        }
        __syncthreads();
        if (tid == 0) btx_band_arrive(btx, band, seq);
        return;
    }

    if constexpr (DirectTx) {
        static_assert(std::is_same_v<OutT, __nv_bfloat16>, "DirectTx requires BF16 output");
        if (tid == 0) sh_dtx_seq = dtx_next_seq(dtx);
        __syncthreads();
        const uint32_t dtx_seq = sh_dtx_seq;
        if (col_valid) {
            __nv_bfloat16* tx_dst = dtx_tx_for_seq(dtx, dtx_seq);
            __nv_bfloat16* Cbase = tx_dst + size_t(g) * Ng + col + t * 2;
            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
                const int rq = q * 16 + r;
                if (rq < M) dtx_store_bf16x2_cs(Cbase + size_t(rq) * ldc, c0[q], c1[q]);
                if (has_hi && (rq + 8 < M))
                    dtx_store_bf16x2_cs(Cbase + size_t(rq + 8) * ldc, c2[q], c3[q]);
            }
        }
        __syncthreads();
        if (tid == 0) dtx_last_cta_doorbell(dtx, dtx_seq);
        return;
    }

    if (!col_valid) return;
    OutT* Cbase = C + size_t(sk) * split_stride + size_t(g) * Ng + col + t * 2;
    #pragma unroll
    for (int q = 0; q < TILES; ++q) {
        const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
        const int rq = q * 16 + r;
        if (rq < M) v2_fp8h::detail::store_pair(Cbase + size_t(rq) * ldc, c0[q], c1[q]);
        if (has_hi && (rq + 8 < M)) v2_fp8h::detail::store_pair(Cbase + size_t(rq + 8) * ldc, c2[q], c3[q]);
    }
}

// ----------------------------------------------------------------------------
// Wave 73-r30 (Cut 2): 2-Phase Deterministic Stream-K Raw FP8 SMEM-A GEMM
// Eliminates GB10 48-SM wave quantization tails on wqkv_a (56 CTAs -> 1.71x),
// wo_a (64 CTAs -> 1.50x), wo_b (80 CTAs -> 1.33x), and wq_b (128 -> 1.33x)
// by partitioning total_work = n_cta_n * n_tiles_k uniformly across G = k*SMs
// (default 144 CTAs = 3*48 SMs on GB10). Full tiles write directly to C; split
// tiles write <= 2 FP32 [M, 64] partials per CTA (<= 3.5 MiB, L2-resident!)
// reduced in deterministic ascending-K order by a 1-2 us closed-form fixup.
// ----------------------------------------------------------------------------
template <typename OutT, int WN, int TILES, bool HALF_LAST, bool SINGLE_GRP,
          int MIN_BLK, bool ForceFixup = false>
__global__ __launch_bounds__(WN * 32, MIN_BLK)
void fp8_w73_raw_smema_streamk_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint8_t* __restrict__ B, const uint8_t* __restrict__ sB,
        OutT* __restrict__ C, float* __restrict__ fixup_buf,
        int M, int Ng, int K, int groups_arg, int ldb, int ldsb,
        int n_tiles_n_g, int n_tiles_k, int total_work, int G,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 128;
    constexpr int BN = WN * 8;
    constexpr int BM = TILES * 16 - (HALF_LAST ? 8 : 0);
    constexpr int NT_THREADS = WN * 32;
    const int b = int(blockIdx.x);
    if (b >= G) return;

    const int w_beg = int((int64_t(b) * int64_t(total_work)) / int64_t(G));
    const int w_end = int((int64_t(b + 1) * int64_t(total_work)) / int64_t(G));
    if (w_beg >= w_end) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int groups = SINGLE_GRP ? 1 : groups_arg;
    const int lda = SINGLE_GRP ? K : (K * groups);
    const int ldc = SINGLE_GRP ? Ng : (Ng * groups);
    const int ldsa = lda >> 5;
    const int ld_row_in16 = lane & 15;
    const int ld_k16_half = (lane >> 4) & 1;

    __shared__ __align__(128) uint8_t sA_buf[3][BM * 128];
    __shared__ __align__(16)  uint32_t sAs_buf[3][BM];

    int cur_w = w_beg;
    while (cur_w < w_end) {
        const int tile_idx = cur_w / n_tiles_k;
        const int k_lo = cur_w - tile_idx * n_tiles_k;
        const int tile_end_w = (tile_idx + 1) * n_tiles_k;
        const int next_w = (w_end < tile_end_w) ? w_end : tile_end_w;
        const int k_hi = next_w - tile_idx * n_tiles_k;
        const int n_steps = k_hi - k_lo;

        const int g  = SINGLE_GRP ? 0 : (tile_idx / n_tiles_n_g);
        const int tn = SINGLE_GRP ? tile_idx : (tile_idx - g * n_tiles_n_g);
        const int col0 = tn * BN;
        const int col  = col0 + warp * 8;
        const int a_gk0 = SINGLE_GRP ? 0 : (g * K);
        const int s_gk0 = a_gk0 >> 5;

        auto stage_a = [&](int s_step, int buf) {
            const int k_off = a_gk0 + (k_lo + s_step) * KT;
            const int sk_off = s_gk0 + (k_lo + s_step) * 4;
            constexpr int TOTAL_CHUNKS = BM * 8;
            #pragma unroll
            for (int idx = tid; idx < TOTAL_CHUNKS; idx += NT_THREADS) {
                const int row = idx >> 3;
                const int c16 = idx & 7;
                const int row_safe = (row < M) ? row : 0;
                v2_fp8h::detail::smema_cp_async_16(
                    v2_fp8h::detail::smema_smem_u32(&sA_buf[buf][v2_fp8h::detail::smema_swz128(row, c16)]),
                    A + size_t(row_safe) * lda + k_off + (c16 << 4));
            }
            if (tid < BM) {
                const int row_safe = (tid < M) ? tid : 0;
                sAs_buf[buf][tid] = __ldg(reinterpret_cast<const uint32_t*>(
                    sA + size_t(row_safe) * ldsa + sk_off));
            }
        };

        const int b_row = SINGLE_GRP ? (col + r) : (g * Ng + col + r);
        const uint8_t* Bp = B + size_t(b_row) * ldb + k_lo * KT + t * 32;
        const uint8_t* sBp = sB + size_t((SINGLE_GRP ? col : (g * Ng + col)) >> 5) * ldsb + k_lo * 4;

        stage_a(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

        v2_fp8h::detail::Frag8 wcur = v2_fp8h::detail::load_v8_stream_raw(reinterpret_cast<const uint32_t*>(Bp));
        unsigned swcur = __ldg(reinterpret_cast<const unsigned*>(sBp));

        float c0[TILES], c1[TILES], c2[TILES], c3[TILES];
        #pragma unroll
        for (int q = 0; q < TILES; ++q) { c0[q] = 0.f; c1[q] = 0.f; c2[q] = 0.f; c3[q] = 0.f; }

        int buf = 0;
        #pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int nxt_buf = (buf == 2) ? 0 : (buf + 1);
            v2_fp8h::detail::Frag8 wnxt{};
            unsigned swnxt = 0u;
            if (s + 1 < n_steps) {
                stage_a(s + 1, nxt_buf);
                asm volatile("cp.async.commit_group;" ::: "memory");
                wnxt = v2_fp8h::detail::load_v8_stream_raw(reinterpret_cast<const uint32_t*>(Bp + (s + 1) * KT));
                swnxt = __ldg(reinterpret_cast<const unsigned*>(sBp + (s + 1) * 4));
            }

            unsigned b0[4] = {wcur.lo.x, wcur.lo.y, wcur.lo.z, wcur.lo.w};
            unsigned b4[4] = {wcur.hi.x, wcur.hi.y, wcur.hi.z, wcur.hi.w};
            v2_fp8h::detail::transpose4x4(b0, t);
            v2_fp8h::detail::transpose4x4(b4, t);

            if (s + 1 < n_steps) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else                 asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
                const int rq = q * 16 + r;
                const int row_sc = (has_hi && (t & 1)) ? (rq + 8) : rq;
                const unsigned sx_row = sAs_buf[buf][row_sc];
                const int sm_r = q * 16 + (has_hi ? ld_row_in16 : (ld_row_in16 & 7));
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c16 = j * 2 + ld_k16_half;
                    uint32_t a0, a1, a2, a3;
                    v2_fp8h::detail::smema_ldmatrix_x4(
                        a0, a1, a2, a3,
                        v2_fp8h::detail::smema_smem_u32(&sA_buf[buf][v2_fp8h::detail::smema_swz128(sm_r, c16)]));
                    v2_fp8h::detail::mma_mxfp8_m16n8k32(
                        c0[q], c1[q], c2[q], c3[q],
                        a0, has_hi ? a1 : 0u, a2, has_hi ? a3 : 0u,
                        b0[j], b4[j],
                        unsigned(uint8_t(sx_row >> (8 * j))),
                        unsigned(uint8_t(swcur >> (8 * j))));
                }
            }
            wcur = wnxt; swcur = swnxt;
            buf = nxt_buf;
        }

        bool direct_out = false;
        if constexpr (!ForceFixup) {
            if (k_lo == 0 && k_hi == n_tiles_k) {
                direct_out = true;
                OutT* Cbase = C + size_t(g) * Ng + col + t * 2;
                #pragma unroll
                for (int q = 0; q < TILES; ++q) {
                    const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
                    const int rq = q * 16 + r;
                    if (rq < M) v2_fp8h::detail::store_pair(Cbase + size_t(rq) * ldc, c0[q], c1[q]);
                    if (has_hi && (rq + 8 < M))
                        v2_fp8h::detail::store_pair(Cbase + size_t(rq + 8) * ldc, c2[q], c3[q]);
                }
            }
        }
        if (!direct_out) {
            const int slot = 2 * b + ((cur_w == w_beg) ? 0 : 1);
            float* Fbase = fixup_buf + size_t(slot) * size_t(M) * BN + warp * 8 + t * 2;
            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
                const int rq = q * 16 + r;
                if (rq < M)
                    *reinterpret_cast<float2*>(Fbase + size_t(rq) * BN) = make_float2(c0[q], c1[q]);
                if (has_hi && (rq + 8 < M))
                    *reinterpret_cast<float2*>(Fbase + size_t(rq + 8) * BN) = make_float2(c2[q], c3[q]);
            }
        }

        if (next_w < w_end) __syncthreads();
        cur_w = next_w;
    }
}

template <typename OutT, bool SINGLE_GRP>
__global__ void fp8_w73_streamk_fixup_kernel(
        const float* __restrict__ fixup_buf, OutT* __restrict__ C,
        int M, int Ng, int groups_arg, int n_tiles_n_g, int n_tiles_k,
        int total_work, int G,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    const int tile_idx = int(blockIdx.x);
    const int t_beg = tile_idx * n_tiles_k;
    const int t_end = t_beg + n_tiles_k;

    int b_first = int((int64_t(t_beg) * int64_t(G)) / int64_t(total_work));
    while (b_first + 1 < G && int((int64_t(b_first + 1) * int64_t(total_work)) / int64_t(G)) <= t_beg) ++b_first;
    while (b_first > 0 && int((int64_t(b_first) * int64_t(total_work)) / int64_t(G)) > t_beg) --b_first;

    int b_last = int((int64_t(t_end - 1) * int64_t(G)) / int64_t(total_work));
    while (b_last + 1 < G && int((int64_t(b_last + 1) * int64_t(total_work)) / int64_t(G)) <= (t_end - 1)) ++b_last;
    while (b_last > 0 && int((int64_t(b_last) * int64_t(total_work)) / int64_t(G)) > (t_end - 1)) --b_last;

    if (b_first == b_last) return; // Full tile was written directly to C

    const int bw_beg_first = int((int64_t(b_first) * int64_t(total_work)) / int64_t(G));
    const int slot_first = 2 * b_first + ((bw_beg_first < t_beg) ? 1 : 0);

    const int g = SINGLE_GRP ? 0 : (tile_idx / n_tiles_n_g);
    const int tn = SINGLE_GRP ? tile_idx : (tile_idx - g * n_tiles_n_g);
    const int groups = SINGLE_GRP ? 1 : groups_arg;
    const int ldc = SINGLE_GRP ? Ng : (Ng * groups);
    const size_t tile_elems = size_t(M) * 64u;
    const int total_pairs = M * 32;
    OutT* Ctile = C + size_t(g) * Ng + size_t(tn) * 64u;

    for (int idx = int(threadIdx.x); idx < total_pairs; idx += int(blockDim.x)) {
        const int row = idx >> 5;
        const int col2 = (idx & 31) << 1;
        const size_t off = size_t(row) * 64u + size_t(col2);
        float2 acc = *reinterpret_cast<const float2*>(fixup_buf + size_t(slot_first) * tile_elems + off);
        for (int b = b_first + 1; b <= b_last; ++b) {
            const float2 v = *reinterpret_cast<const float2*>(fixup_buf + size_t(2 * b) * tile_elems + off);
            acc.x += v.x;
            acc.y += v.y;
        }
        v2_fp8h::detail::store_pair(Ctile + size_t(row) * ldc + col2, acc.x, acc.y);
    }
}

// 0-ULP Stream-K fixup + BF16-rounded block-32 MXFP8 quant for WOA_FUSE_Q
// (exact bit-for-bit match to fp8h_reduce_splitk_to_fp8_kernel).
template <bool SINGLE_GRP>
__global__ void fp8_w73_streamk_fixup_fp8_kernel(
        const float* __restrict__ fixup_buf,
        uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_scale,
        int M, int Ng, int groups_arg, int n_tiles_n_g, int n_tiles_k,
        int total_work, int G) {
    const int tile_idx = int(blockIdx.x);
    const int t_beg = tile_idx * n_tiles_k;
    const int t_end = t_beg + n_tiles_k;

    int b_first = int((int64_t(t_beg) * int64_t(G)) / int64_t(total_work));
    while (b_first + 1 < G && int((int64_t(b_first + 1) * int64_t(total_work)) / int64_t(G)) <= t_beg) ++b_first;
    while (b_first > 0 && int((int64_t(b_first) * int64_t(total_work)) / int64_t(G)) > t_beg) --b_first;

    int b_last = int((int64_t(t_end - 1) * int64_t(G)) / int64_t(total_work));
    while (b_last + 1 < G && int((int64_t(b_last + 1) * int64_t(total_work)) / int64_t(G)) <= (t_end - 1)) ++b_last;
    while (b_last > 0 && int((int64_t(b_last) * int64_t(total_work)) / int64_t(G)) > (t_end - 1)) --b_last;

    const int bw_beg_first = int((int64_t(b_first) * int64_t(total_work)) / int64_t(G));
    const int slot_first = 2 * b_first + ((bw_beg_first < t_beg) ? 1 : 0);

    const int g = SINGLE_GRP ? 0 : (tile_idx / n_tiles_n_g);
    const int tn = SINGLE_GRP ? tile_idx : (tile_idx - g * n_tiles_n_g);
    const int groups = SINGLE_GRP ? 1 : groups_arg;
    const int totalN = SINGLE_GRP ? Ng : (Ng * groups);
    const int ng = totalN >> 5;
    const int col0 = g * Ng + tn * 64;
    const size_t tile_elems = size_t(M) * 64u;

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int n_warps = int(blockDim.x) >> 5;
    const int total_wb = M * 2; // 2 x 32-col blocks per 64-col tile

    for (int wb = warp; wb < total_wb; wb += n_warps) {
        const int row = wb >> 1;
        const int half = wb & 1;
        const int col_in_tile = (half << 5) + lane;
        const size_t off = size_t(row) * 64u + size_t(col_in_tile);
        float acc = fixup_buf[size_t(slot_first) * tile_elems + off];
        for (int b = b_first + 1; b <= b_last; ++b) {
            acc += fixup_buf[size_t(2 * b) * tile_elems + off];
        }
        const float val = __bfloat162float(__float2bfloat16_rn(acc));
        float m = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float s = fmaxf(fmaxf(m, 1e-4f), 1e-30f) * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(s);
        int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
        if (exp_u < 0) exp_u = 0;
        if (exp_u > 254) exp_u = 254;
        const uint8_t ue = static_cast<uint8_t>(exp_u);
        const float sf = (ue == 0u) ? 5.877471754111438e-39f : __uint_as_float(uint32_t(ue) << 23);
        const float inv_s = 1.0f / sf;
        const float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
        const int col_g = col0 + col_in_tile;
        out_fp8[size_t(row) * size_t(totalN) + size_t(col_g)] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) out_scale[size_t(row) * size_t(ng) + size_t((col0 >> 5) + half)] = ue;
    }
}

static inline int choose_w73_streamk_grid(int mode, int n_cta_n, int n_tiles_k, int M,
                                          size_t f32_cap, bool force_fixup,
                                          bool allow_shallow_k = false) {
    // Shallow K (e.g. wq_b K=1280 -> n_tiles_k=10 with 128 CTAs) is gated on
    // DSV41_W73_STREAMK_EXT bit 0 (eliminates 128-on-48 1.33x tail wave on GB10).
    const int min_kt = (force_fixup || allow_shallow_k) ? 8 : 16;
    if (mode <= 0 || n_cta_n <= 0 || n_tiles_k < min_kt || M < 1 || M > 64)
        return 0;
    const int total_work = n_cta_n * n_tiles_k;
    const size_t per_cta_f32 = size_t(2) * size_t(M) * 64u;
    if (f32_cap < per_cta_f32) return 0;
    // Keep >= 6 K-tiles/CTA so prologue + L2 fixup traffic stay amortized.
    const int max_g_work = std::max(n_cta_n, total_work / 6);
    const int max_g_buf = int(std::min<size_t>(f32_cap / per_cta_f32, size_t(max_g_work)));
    if (max_g_buf < 1) return 0;
    static const int sms = []() {
        int dev = 0, mp = 48;
        if (cudaGetDevice(&dev) == cudaSuccess)
            cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev);
        return (mp > 0) ? mp : 48;
    }();
    int target_g = (mode == 1) ? (3 * sms)
                 : (mode == 2) ? (2 * sms)
                 : (mode == 3) ? (4 * sms)
                 : mode;
    if (target_g < 1) return 0;
    int G = std::min(target_g, max_g_buf);
    if (force_fixup && G < n_cta_n) {
        // ForceFixup requires w_len <= n_tiles_k so each CTA writes at most 2 slots.
        if (n_cta_n <= max_g_buf) G = n_cta_n;
        else return 0;
    }
    return G;
}

template <typename OutT, bool SingleGrp, bool ForceFixup>
static cudaError_t launch_fp8_w73_raw_smema_streamk_shape(
        const uint8_t* x_fp8, const uint8_t* x_scale,
        const Fp8Block32Mat& w, OutT* y, float* fixup_buf,
        int M, int Ng, int K, int groups, int ldb, int ldsb,
        int G, cudaStream_t s, const int32_t* skip_sp, int skip_max_sp) {
    constexpr int WN = 8;
    const int n_tiles_n_g = Ng >> 6;
    const int n_cta_n = n_tiles_n_g * groups;
    const int n_tiles_k = K >> 7;
    const int total_work = n_cta_n * n_tiles_k;
    auto run = [&](auto ttag, auto htag) -> cudaError_t {
        constexpr int T = decltype(ttag)::value;
        constexpr bool H = decltype(htag)::value;
        constexpr int MIN_BLK = (T == 1) ? 4 : ((T <= 3) ? 3 : 2);
        if ((v2_fp8h::w73_dense_smema_streamk_ext() & 4) != 0 && T >= 3) {
            static bool set_carveout = false;
            if (!set_carveout) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(s, &cap) == cudaSuccess &&
                    cap == cudaStreamCaptureStatusNone) {
                    cudaFuncSetAttribute(
                        fp8_w73_raw_smema_streamk_kernel<OutT, WN, T, H, SingleGrp, MIN_BLK, ForceFixup>,
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        cudaSharedmemCarveoutMaxShared);
                    set_carveout = true;
                }
            }
        }
        fp8_w73_raw_smema_streamk_kernel<OutT, WN, T, H, SingleGrp, MIN_BLK, ForceFixup>
            <<<G, WN * 32, 0, s>>>(
                x_fp8, x_scale, w.weight, w.scale, y, fixup_buf,
                M, Ng, K, groups, ldb, ldsb,
                n_tiles_n_g, n_tiles_k, total_work, G, skip_sp, skip_max_sp);
        return cudaGetLastError();
    };
    if (M <= 8)       return run(std::integral_constant<int, 1>{}, std::true_type{});
    else if (M <= 16) return run(std::integral_constant<int, 1>{}, std::false_type{});
    else if (M <= 24) return run(std::integral_constant<int, 2>{}, std::true_type{});
    else if (M <= 32) return run(std::integral_constant<int, 2>{}, std::false_type{});
    else if (M <= 40) return run(std::integral_constant<int, 3>{}, std::true_type{});
    else if (M <= 48) return run(std::integral_constant<int, 3>{}, std::false_type{});
    else if (M <= 56) return run(std::integral_constant<int, 4>{}, std::true_type{});
    else              return run(std::integral_constant<int, 4>{}, std::false_type{});
}

template <typename OutT, bool SingleGrp>
static cudaError_t launch_fp8_w73_raw_smema_shape(
        const uint8_t* x_fp8, const uint8_t* x_scale,
        const Fp8Block32Mat& w, OutT* y, int M, int Ng, int K, int groups,
        int ldb, int ldsb, int gsk, size_t stride, cudaStream_t s,
        const int32_t* skip_sp, int skip_max_sp) {
    constexpr int WN = 8;
    const dim3 grid(Ng / (WN * 8), groups, gsk);
    auto run = [&](auto ttag, auto htag) -> cudaError_t {
        constexpr int T = decltype(ttag)::value;
        constexpr bool H = decltype(htag)::value;
        constexpr int MIN_BLK = (T == 1) ? 4 : ((T <= 3) ? 3 : 2);
        fp8_w73_raw_smema_kernel<OutT, WN, T, H, SingleGrp, MIN_BLK, false>
            <<<grid, WN * 32, 0, s>>>(
                x_fp8, x_scale, w.weight, w.scale, y,
                M, Ng, K, groups, ldb, ldsb, gsk, stride, skip_sp, skip_max_sp);
        return cudaGetLastError();
    };
    if (M <= 8)       return run(std::integral_constant<int, 1>{}, std::true_type{});
    else if (M <= 16) return run(std::integral_constant<int, 1>{}, std::false_type{});
    else if (M <= 24) return run(std::integral_constant<int, 2>{}, std::true_type{});
    else if (M <= 32) return run(std::integral_constant<int, 2>{}, std::false_type{});
    else if (M <= 40) return run(std::integral_constant<int, 3>{}, std::true_type{});
    else if (M <= 48) return run(std::integral_constant<int, 3>{}, std::false_type{});
    else if (M <= 56) return run(std::integral_constant<int, 4>{}, std::true_type{});
    else              return run(std::integral_constant<int, 4>{}, std::false_type{});
}

template <typename OutT>
static bool try_fp8_w73_raw_smema(
        WsState* im, const uint8_t* x_fp8, const uint8_t* x_scale,
        const Fp8Block32Mat& w, OutT* y, int M, int groups, cudaStream_t s,
        const DeviceStepState* skip_step = nullptr, int skip_max_sp = -1) {
    if (!im || !x_fp8 || !x_scale || !y || !w.weight || !w.scale) return false;
    if (M < 1 || M > 64 || groups <= 0 || (w.rows % groups) != 0) return false;
    const int Ng = w.rows / groups;
    const int K  = w.cols;
    if ((K & 127) != 0 || (Ng & 63) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_fp8) & 31u) != 0 ||
        (reinterpret_cast<uintptr_t>(w.weight) & 31u) != 0 ||
        (reinterpret_cast<uintptr_t>(x_scale) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w.scale) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & (2 * sizeof(OutT) - 1)) != 0)
        return false;
    const int ldb = w.ld ? w.ld : K;
    const int ldsb = w.ld_scale ? w.ld_scale : (K / 32);
    if ((ldb & 31) != 0 || (ldsb & 3) != 0) return false;
    const int32_t* skip_sp = skip_step ? &skip_step->start_pos : nullptr;
    const size_t stride = size_t(M) * size_t(w.rows);
    const size_t f32_cap = im->f32_out_bytes / sizeof(float);
    const int n_cta_n = (Ng >> 6) * groups;
    const int n_tiles_k = K >> 7;
    const int sk_mode = v2_fp8h::w73_dense_smema_streamk_mode();
    const int sk_ext  = v2_fp8h::w73_dense_smema_streamk_ext();
    const bool sk_allow_type = std::is_same_v<OutT, __nv_bfloat16> ||
                               ((sk_ext & 2) != 0 && groups == 1);
    if (sk_mode > 0 && sk_allow_type && im->d_f32_out) {
        const int G = choose_w73_streamk_grid(
            sk_mode, n_cta_n, n_tiles_k, M, f32_cap, false, (sk_ext & 1) != 0);
        if (G > 0) {
            cudaError_t e;
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                e = (groups == 1)
                    ? launch_fp8_w73_raw_smema_streamk_shape<OutT, true, false>(
                          x_fp8, x_scale, w, y, im->d_f32_out, M, Ng, K, 1, ldb, ldsb, G, s, skip_sp, skip_max_sp)
                    : launch_fp8_w73_raw_smema_streamk_shape<OutT, false, false>(
                          x_fp8, x_scale, w, y, im->d_f32_out, M, Ng, K, groups, ldb, ldsb, G, s, skip_sp, skip_max_sp);
            } else {
                e = launch_fp8_w73_raw_smema_streamk_shape<OutT, true, false>(
                    x_fp8, x_scale, w, y, im->d_f32_out, M, Ng, K, 1, ldb, ldsb, G, s, skip_sp, skip_max_sp);
            }
            if (e != cudaSuccess) return false;
            const int n_tiles_n_g = Ng >> 6;
            const int total_work = n_cta_n * n_tiles_k;
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                if (groups == 1) {
                    fp8_w73_streamk_fixup_kernel<OutT, true><<<n_cta_n, 256, 0, s>>>(
                        im->d_f32_out, y, M, Ng, 1, n_tiles_n_g, n_tiles_k, total_work, G, skip_sp, skip_max_sp);
                } else {
                    fp8_w73_streamk_fixup_kernel<OutT, false><<<n_cta_n, 256, 0, s>>>(
                        im->d_f32_out, y, M, Ng, groups, n_tiles_n_g, n_tiles_k, total_work, G, skip_sp, skip_max_sp);
                }
            } else {
                fp8_w73_streamk_fixup_kernel<OutT, true><<<n_cta_n, 256, 0, s>>>(
                    im->d_f32_out, y, M, Ng, 1, n_tiles_n_g, n_tiles_k, total_work, G, skip_sp, skip_max_sp);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }
    const int gsk = v2_fp8h::detail::choose_smema_gsk(
        n_cta_n, n_tiles_k, M, stride, im->d_f32_out, f32_cap);
    if (gsk == 1) {
        cudaError_t e = (groups == 1)
            ? launch_fp8_w73_raw_smema_shape<OutT, true>(
                  x_fp8, x_scale, w, y, M, Ng, K, 1, ldb, ldsb, 1, 0, s, skip_sp, skip_max_sp)
            : launch_fp8_w73_raw_smema_shape<OutT, false>(
                  x_fp8, x_scale, w, y, M, Ng, K, groups, ldb, ldsb, 1, 0, s, skip_sp, skip_max_sp);
        return e == cudaSuccess;
    }
    cudaError_t e = (groups == 1)
        ? launch_fp8_w73_raw_smema_shape<float, true>(
              x_fp8, x_scale, w, im->d_f32_out, M, Ng, K, 1, ldb, ldsb, gsk, stride, s, skip_sp, skip_max_sp)
        : launch_fp8_w73_raw_smema_shape<float, false>(
              x_fp8, x_scale, w, im->d_f32_out, M, Ng, K, groups, ldb, ldsb, gsk, stride, s, skip_sp, skip_max_sp);
    if (e != cudaSuccess) return false;
    v2_fp8h::detail::fp8h_reduce_splitk_kernel<OutT><<<int((stride + 255) / 256), 256, 0, s>>>(
        im->d_f32_out, y, stride, gsk, skip_sp, skip_max_sp);
    return cudaGetLastError() == cudaSuccess;
}
static cudaError_t gemm_prequant_impl(WsState* im, const uint8_t* x_fp8, const uint8_t* x_scale,
        const Fp8Block32Mat& w, void* y, int M, int out_dtype, cudaStream_t s,
        const DeviceStepState* skip_step = nullptr, int skip_max_sp = -1,
        bool lt_packed = false, int ld_y = 0) {
    if (!im || !x_fp8 || !x_scale || !y || !w.weight || !w.scale || M <= 0 || w.rows <= 0 || w.cols <= 0)
        return cudaErrorInvalidValue;
    int K = w.cols, N = w.rows, ng = (K + 31) / 32;
    if (ld_y < 0 || (ld_y > 0 && ld_y < N)) return cudaErrorInvalidValue;
    const int ldc = (ld_y > 0) ? ld_y : N;
    const int ldb = w.ld ? w.ld : K;
    const int ldsb = w.ld_scale ? w.ld_scale : ng;
    if (M > im->max_rows || K > im->max_k || (K & 31)) return cudaErrorInvalidValue;
    if (checkpoint_prefill) {
        // One independent FP8 dot per K32 block, no tensor-core carry
        // between blocks. The checkpoint applies its scales before FP32 addition.
        dim3 grid((N+63)/64,(M+15)/16);
        if (out_dtype==0)
            launch_fp8_mma<float>(grid,x_fp8,K,x_scale,ng,0,0,w.weight,ldb,w.scale,ldsb,0,0,
                static_cast<float*>(y),ldc,0,M,N,K,1,0,true,s);
        else
            launch_fp8_mma<__nv_bfloat16>(grid,x_fp8,K,x_scale,ng,0,0,w.weight,ldb,w.scale,ldsb,0,0,
                static_cast<__nv_bfloat16*>(y),ldc,0,M,N,K,1,0,true,s);
        return cudaGetLastError();
    }
    const bool fast_prefill = im->fast_prefill_lt && M >= 256;
    static const int w68_fp8h_max_m = []() {
        const char* ev = std::getenv("DSV41_W68_FP8H_MAX_M");
        return (ev && *ev) ? std::atoi(ev) : 64;
    }();
    static const int w69_fp8h_k5120_max_m = []() {
        const char* ev = std::getenv("DSV41_W69_FP8H_K5120_MAX_M");
        if (ev && *ev) return std::atoi(ev);
        return v2_fp8h::fp8h_sa_enabled() ? 48 : 24;
    }();
    static const bool w68_skip_mx_m33 = []() {
        const char* ev = std::getenv("DSV41_W68_SKIP_MX_M33");
        return ev && *ev && std::atoi(ev) != 0;
    }();
    const int smema_lk_min = v2_fp8h::w73_dense_smema_largek_min_m();
    const int wqb_fp8h_max = v2_fp8h::w73_wqb_fp8h_max_m();
    const bool keep_wqb_fp8h = (wqb_fp8h_max > 0 && M <= wqb_fp8h_max && K == 1280 &&
                                w.fp8h && w.fp8h->valid() &&
                                w.fp8h->rows == N && w.fp8h->cols == K);
    if (ldc == N && !keep_wqb_fp8h && im->invariant_lt && v2_fp8h::w73_dense_smema_mode() == 2 && M <= 64 && N <= im->max_n &&
            (M >= v2_fp8h::w73_dense_smema_min_m() ||
             (smema_lk_min > 0 && M >= smema_lk_min && K >= 4096))) {
        const bool ok = out_dtype
            ? try_fp8_w73_raw_smema<__nv_bfloat16>(im, x_fp8, x_scale, w, static_cast<__nv_bfloat16*>(y),
                                                   M, 1, s, skip_step, skip_max_sp)
            : try_fp8_w73_raw_smema<float>(im, x_fp8, x_scale, w, static_cast<float*>(y),
                                           M, 1, s, skip_step, skip_max_sp);
        if (ok) return cudaSuccess;
    }
    if (ldc == N && im->invariant_lt && w.fp8h && w.fp8h->valid() &&
            w.fp8h->rows == N && w.fp8h->cols == K && M >= 1 && M <= w68_fp8h_max_m
            && (M <= w69_fp8h_k5120_max_m || K != 5120)) {
        const int32_t* skip_sp = skip_step ? &skip_step->start_pos : nullptr;
        const size_t f32_cap = im->f32_out_bytes / sizeof(float);
        cudaError_t fe = out_dtype
            ? v2_fp8h::fp8h_gemm_bf16_out(x_fp8, x_scale, *w.fp8h, static_cast<__nv_bfloat16*>(y),
                                          M, im->d_f32_out, f32_cap, s, skip_sp, skip_max_sp)
            : v2_fp8h::fp8h_gemm_f32_out(x_fp8, x_scale, *w.fp8h, static_cast<float*>(y),
                                         M, im->d_f32_out, f32_cap, s, skip_sp, skip_max_sp);
        if (fe == cudaSuccess) return cudaSuccess;
    }
    if (ldc == N && im->invariant_lt && w.fp8x && w.fp8x->valid() && M >= 1 && M <= 64) {
        const int32_t* skip_sp = skip_step ? &skip_step->start_pos : nullptr;
        const size_t f32_cap = im->f32_out_bytes / sizeof(float);
        cudaError_t fe = out_dtype
            ? v2_fp8x::fp8x_gemm_bf16_out(x_fp8, x_scale, *w.fp8x, static_cast<__nv_bfloat16*>(y),
                                          M, im->d_f32_out, f32_cap, s, skip_sp, skip_max_sp)
            : v2_fp8x::fp8x_gemm_f32_out(x_fp8, x_scale, *w.fp8x, static_cast<float*>(y),
                                         M, im->d_f32_out, f32_cap, s, skip_sp, skip_max_sp);
        if (fe == cudaSuccess) return cudaSuccess;
    }
    const int mx_max_m = w68_skip_mx_m33 ? 32 : (w53_dense_fast_enabled() ? 64 : 48);
    if (ldc == N && im->invariant_lt && N <= im->max_n && (M <= mx_max_m || w49_short_pack) && (out_dtype
            ? try_mx_decode(x_fp8,x_scale,w,static_cast<__nv_bfloat16*>(y),M,1,s,skip_step,skip_max_sp)
            : try_mx_decode(x_fp8,x_scale,w,static_cast<float*>(y),M,1,s,skip_step,skip_max_sp)))
        return cudaGetLastError();
    if ((!im->invariant_lt || N > im->max_n) && (M <= 32 || wide_verify_dispatch)) {
        int bn = (N + 63) / 64, bm = (M + 15) / 16;
        int sk = 1;
        size_t stride = (size_t)M * N;
        size_t cap_f32 = im->f32_out_bytes / sizeof(float);
        // All verification tiles use the K split of one 16-row tile.
        if (ldc == N && (M <= 16 || wide_verify_dispatch)) sk = choose_split_k_48sm(bn, 1, 1, ng, M, stride, cap_f32);
        if (ldc == N && M <= 16 && (out_dtype == 0
                ? try_fp8_columns(x_fp8, x_scale, w, (float*)y, M, 1, sk, s, skip_step, skip_max_sp)
                : try_fp8_columns(x_fp8, x_scale, w, (__nv_bfloat16*)y, M, 1, sk, s, skip_step, skip_max_sp)))
            return cudaGetLastError();
        dim3 g(bn, bm, sk);
        bool staged = ((size_t)N * K > (1ull << 20));
        if (sk > 1) {
            launch_fp8_mma<float>(g, x_fp8, K, x_scale, ng, 0, 0,
                w.weight, ldb, w.scale, ldsb, 0, 0, im->d_f32_out, N, 0, M, N, K, sk, stride, staged, s,
                skip_step, skip_max_sp);
            if (out_dtype == 0)
                reduce_splitk_kernel<float><<<(int)((stride + 255) / 256), 256, 0, s>>>(
                    im->d_f32_out, (float*)y, stride, sk, skip_step, skip_max_sp);
            else
                reduce_splitk_kernel<__nv_bfloat16><<<(int)((stride + 255) / 256), 256, 0, s>>>(
                    im->d_f32_out, (__nv_bfloat16*)y, stride, sk, skip_step, skip_max_sp);
            return cudaGetLastError();
        }
        if (out_dtype == 0)
            launch_fp8_mma<float>(g, x_fp8, K, x_scale, ng, 0, 0,
                w.weight, ldb, w.scale, ldsb, 0, 0, (float*)y, ldc, 0, M, N, K, 1, 0, staged, s,
                skip_step, skip_max_sp);
        else launch_fp8_mma<__nv_bfloat16>(g, x_fp8, K, x_scale, ng, 0, 0,
                w.weight, ldb, w.scale, ldsb, 0, 0, (__nv_bfloat16*)y, ldc, 0, M, N, K, 1, 0, staged, s,
                skip_step, skip_max_sp);
        return cudaGetLastError();
    }
    uint8_t* lt_fp8 = const_cast<uint8_t*>(x_fp8);
    uint8_t* lt_sc  = const_cast<uint8_t*>(x_scale);
    // External prefill panels may be consumed directly when
    // aligned. Padded tails still use the owned workspace. Never zero or
    // extend somebody else's receive buffer.
    // Tuned TP4 prefill checks each actual row count against the bucket
    // algorithm. Keep padded verification descriptors invariant across widths.
    const bool exact_rows = (fast_prefill || M > MAX_VERIFY_ROWS) && im->tuned.size();
    const bool direct_panel = (exact_rows || !(M & 31)) &&
                              !(reinterpret_cast<uintptr_t>(x_fp8) & 255u);
    if (!direct_panel && (x_fp8 != im->d_act_fp8 || x_scale != im->d_act_scale)) {
        cudaError_t ce = x_fp8 == im->d_act_fp8 ? cudaSuccess :
            cudaMemcpyAsync(im->d_act_fp8, x_fp8, (size_t)M * K, cudaMemcpyDeviceToDevice, s);
        if (ce != cudaSuccess) return ce;
        ce = x_scale == im->d_act_scale ? cudaSuccess :
            cudaMemcpyAsync(im->d_act_scale, x_scale, (size_t)M * ng, cudaMemcpyDeviceToDevice, s);
        if (ce != cudaSuccess) return ce;
        lt_fp8 = im->d_act_fp8;
        lt_sc  = im->d_act_scale;
    }
    const int Mp = exact_rows ? M : (M + 31) & ~31;
    const bool fits = N <= im->max_n;
    const int Mcols = fits ? Mp : M;
    if (fits && Mp > M) {
        cudaMemsetAsync(lt_fp8 + (size_t)M * K, 0, (size_t)(Mp - M) * K, s);
        cudaMemsetAsync(lt_sc + (size_t)M * ng, 127, (size_t)(Mp - M) * ng, s);
    }
    cudaError_t e = cudaSuccess;
    if (!(lt_packed && Mcols == M && lt_sc == im->d_act_scale)) {
        e = launch_pack(lt_sc, im->d_act_lt_scale, Mcols, K, 1, ng, 0, Mcols, s);
        if (e != cudaSuccess) return e;
    }
    const uint8_t* wsc = w.lt_scale;
    if (!wsc) {
        if (Fp8GemmWorkspace::lt_packed_scale_bytes(N, K) > im->w_lt_bytes) return cudaErrorInvalidValue;
        e = Fp8GemmWorkspace::pack_weight_scales_for_lt(w.scale, im->d_w_lt_scale, N, K, s, ldsb);
        if (e != cudaSuccess) return e; wsc = im->d_w_lt_scale; }
    if (!fits) return run_lt(im, N, K, Mcols, K, ldc, out_dtype, w.weight, wsc,
                             lt_fp8, im->d_act_lt_scale, y, s, ldb);
    if ((im->invariant_lt && !fast_prefill) || Mcols != M) {
        if (Mcols == M && !skip_step)
            return run_lt(im, N, K, Mcols, K, ldc, out_dtype, w.weight, wsc,
                          lt_fp8, im->d_act_lt_scale, y, s, ldb);
        e = run_lt(im, N, K, Mcols, K, N, out_dtype, w.weight, wsc,
                   lt_fp8, im->d_act_lt_scale, im->d_f32_out, s, ldb);
        if (e != cudaSuccess) return e;
        if (ldc != N) {
            if (skip_step) return cudaErrorInvalidValue;
            const size_t eb = out_dtype ? sizeof(__nv_bfloat16) : sizeof(float);
            return cudaMemcpy2DAsync(y, (size_t)ldc * eb, im->d_f32_out, (size_t)N * eb,
                                     (size_t)N * eb, M, cudaMemcpyDeviceToDevice, s);
        }
        size_t words = size_t(M) * N * (out_dtype ? 1 : 2);
        trim_lt_result<<<(words + 255) / 256, 256, 0, s>>>(
            (const uint16_t*)im->d_f32_out, (uint16_t*)y, words, skip_step, skip_max_sp);
        return cudaGetLastError();
    }
    // Direct output is safe only for the caller's actual rows.
    if (Mcols == M && Mcols <= im->max_rows) {
        if (run_lt(im, N, K, Mcols, K, ldc, out_dtype, w.weight, wsc,
                   lt_fp8, im->d_act_lt_scale, y, s, ldb) == cudaSuccess) {
            return cudaSuccess;
        }
    }
    e = run_lt(im, N, K, Mcols, K, N, 0, w.weight, wsc,
               lt_fp8, im->d_act_lt_scale, im->d_f32_out, s, ldb);
    if (e != cudaSuccess) return e;
    if (out_dtype == 0) {
        if (ldc != N)
            return cudaMemcpy2DAsync(y, (size_t)ldc * sizeof(float), im->d_f32_out,
                                     (size_t)N * sizeof(float), (size_t)N * sizeof(float), M,
                                     cudaMemcpyDeviceToDevice, s);
        return cudaMemcpyAsync(y, im->d_f32_out, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToDevice, s);
    }
    size_t count = (size_t)M * N;
    if (ldc != N)
        f32_to_bf16_strided_kernel<<<(int)((count + 255) / 256), 256, 0, s>>>(
            im->d_f32_out, (__nv_bfloat16*)y, M, N, ldc);
    else
        f32_to_bf16_kernel<<<(int)((count + 255) / 256), 256, 0, s>>>(im->d_f32_out, (__nv_bfloat16*)y, count);
    return cudaGetLastError();
}
static cudaError_t gemm_common(WsState* im, const __nv_bfloat16* x, const Fp8Block32Mat& w,
        void* y, int M, int out_dtype, cudaStream_t s, int ld_y = 0) {
    if (!im || !x || !y || !w.weight || !w.scale || M <= 0 || w.rows <= 0 || w.cols <= 0) return cudaErrorInvalidValue;
    int K = w.cols;
    if (M > im->max_rows || K > im->max_k || (K & 31)) return cudaErrorInvalidValue;
    static const bool quant_fuse_lt = [] {
        const char* v = std::getenv("DSV41_W72_QUANT_FUSE_LT");
        return !v || !*v || std::atoi(v) != 0;
    }();
    const int ng = K >> 5;
    const long long total = (long long)M * ng;
    bool lt_packed = false;
    cudaError_t e = cudaSuccess;
    const int M_pad = (M + 127) & ~127;
    const long long total_pad = (long long)M_pad * ng;
    if (quant_fuse_lt && !checkpoint_prefill && M >= 256 &&
        ((M & 127) == 0 || v2_w73_gemm::pf_any_m_on()) && (ng & 3) == 0 &&
        total_pad < (1ll << 26) && ((reinterpret_cast<uintptr_t>(x) & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(im->d_act_fp8) & 3) == 0)) {
        const int grid = (int)((total_pad + 31) / 32);
        const int m_fp8_end = (M + 31) & ~31;
        if (K >= 4096)
            quantize_aligned_lt_kernel<true><<<grid, 256, 0, s>>>(
                x, im->d_act_fp8, im->d_act_scale, im->d_act_lt_scale,
                (unsigned)(total * 32), (unsigned)(total_pad * 32), m_fp8_end, ng, ng >> 2);
        else
            quantize_aligned_lt_kernel<false><<<grid, 256, 0, s>>>(
                x, im->d_act_fp8, im->d_act_scale, im->d_act_lt_scale,
                (unsigned)(total * 32), (unsigned)(total_pad * 32), m_fp8_end, ng, ng >> 2);
        e = cudaGetLastError();
        lt_packed = (e == cudaSuccess);
    } else {
        e = launch_quant(x, im->d_act_fp8, im->d_act_scale, M, K, s);
    }
    if (e != cudaSuccess) return e;
    return gemm_prequant_impl(im, im->d_act_fp8, im->d_act_scale, w, y, M, out_dtype, s, nullptr, -1, lt_packed, ld_y);
}
cudaError_t Fp8GemmWorkspace::gemm_f32_out(const __nv_bfloat16* x, const Fp8Block32Mat& w,
        float* y, int M, cudaStream_t s) { return gemm_common(impl_, x, w, y, M, 0, s); }
cudaError_t Fp8GemmWorkspace::gemm_bf16_out(const __nv_bfloat16* x, const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, cudaStream_t s) { return gemm_common(impl_, x, w, y, M, 1, s); }
cudaError_t Fp8GemmWorkspace::gemm_bf16_out_strided(const __nv_bfloat16* x, const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, int ld_y, cudaStream_t s) {
    return gemm_common(impl_, x, w, y, M, 1, s, ld_y);
}
uint32_t Fp8GemmWorkspace::direct_tx_wo_b_ctas(const Fp8Block32Mat& w, int M) const {
    if (!impl_ || !impl_->invariant_lt || M < 1 || M > 32 || M > impl_->max_rows ||
        w.rows != HIDDEN_DIM || w.cols != 2048 || !w.weight || !w.scale)
        return 0u;
    const int smema_mode = v2_fp8h::w73_dense_smema_mode();
    const int smema_min  = v2_fp8h::w73_dense_smema_min_m();
    if (smema_mode == 2 && M >= smema_min) {
        const int ldb = w.ld ? w.ld : w.cols;
        const int ldsb = w.ld_scale ? w.ld_scale : (w.cols / 32);
        if ((reinterpret_cast<uintptr_t>(w.weight) & 31u) == 0 &&
            (reinterpret_cast<uintptr_t>(w.scale) & 3u) == 0 &&
            (ldb & 31) == 0 && (ldsb & 3) == 0)
            return uint32_t(HIDDEN_DIM / 64); // 80 CTAs (Raw FP8 SMEM-A BN=64)
    }
    if (!w.fp8h || !w.fp8h->valid() || w.fp8h->rows != HIDDEN_DIM ||
        w.fp8h->cols != 2048 || w.fp8h->groups != 1 || w.fp8h->kt != 128)
        return 0u;
    static const int w68_fp8h_max_m = []() {
        const char* ev = std::getenv("DSV41_W68_FP8H_MAX_M");
        return (ev && *ev) ? std::atoi(ev) : 64;
    }();
    if (M > w68_fp8h_max_m) return 0u;
    if (smema_mode == 1 && M >= smema_min) return uint32_t(HIDDEN_DIM / 64); // 80 CTAs (FP8H SMEM-A BN=64)
    if (M <= 16) return uint32_t(HIDDEN_DIM / 8); // 640 CTAs (FP8H BN=8 GEMV)
    return 0u;
}
bool Fp8GemmWorkspace::can_fp8h_direct_tx(const Fp8Block32Mat& w, int M) const {
    return direct_tx_wo_b_ctas(w, M) != 0u;
}
cudaError_t Fp8GemmWorkspace::gemm_prequant_bf16_out_direct_tx(
        const uint8_t* x_fp8, const uint8_t* x_ue8m0,
        const Fp8Block32Mat& w, int M, const DecodeDirectTx& dtx, cudaStream_t s) {
    if (!impl_ || !x_fp8 || !x_ue8m0 || !dtx.active()) return cudaErrorInvalidValue;
    const uint32_t expected_ctas = direct_tx_wo_b_ctas(w, M);
    if (expected_ctas == 0u || dtx.total_ctas != expected_ctas) return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(x_fp8) & 31u) != 0 ||
        (reinterpret_cast<uintptr_t>(x_ue8m0) & 3u) != 0)
        return cudaErrorInvalidValue;
    if (v2_fp8h::w73_dense_smema_mode() == 2 && M >= v2_fp8h::w73_dense_smema_min_m()) {
        const int ldb = w.ld ? w.ld : w.cols;
        const int ldsb = w.ld_scale ? w.ld_scale : (w.cols / 32);
        const dim3 grid(w.rows / 64, 1, 1);
        auto run_raw_dtx = [&](auto ttag, auto htag) -> cudaError_t {
            constexpr int T = decltype(ttag)::value;
            constexpr bool H = decltype(htag)::value;
            constexpr int MIN_BLK = (T == 1) ? 4 : 3;
            fp8_w73_raw_smema_kernel<__nv_bfloat16, 8, T, H, true, MIN_BLK, true>
                <<<grid, 8 * 32, 0, s>>>(
                    x_fp8, x_ue8m0, w.weight, w.scale, nullptr,
                    M, w.rows, w.cols, 1, ldb, ldsb, 1, 0, nullptr, -1, dtx);
            return cudaGetLastError();
        };
        if (M <= 8)       return run_raw_dtx(std::integral_constant<int, 1>{}, std::true_type{});
        else if (M <= 16) return run_raw_dtx(std::integral_constant<int, 1>{}, std::false_type{});
        else if (M <= 24) return run_raw_dtx(std::integral_constant<int, 2>{}, std::true_type{});
        else              return run_raw_dtx(std::integral_constant<int, 2>{}, std::false_type{});
    }
    return v2_fp8h::fp8h_gemm_bf16_direct_tx(x_fp8, x_ue8m0, *w.fp8h, M, dtx, s);
}
cudaError_t Fp8GemmWorkspace::gemm_bf16_out_direct_tx(const __nv_bfloat16* x, const Fp8Block32Mat& w,
        int M, const DecodeDirectTx& dtx, cudaStream_t s) {
    if (!impl_ || !x || !dtx.active() || direct_tx_wo_b_ctas(w, M) == 0u) return cudaErrorInvalidValue;
    cudaError_t e = launch_quant(x, impl_->d_act_fp8, impl_->d_act_scale, M, w.cols, s);
    if (e != cudaSuccess) return e;
    return gemm_prequant_bf16_out_direct_tx(impl_->d_act_fp8, impl_->d_act_scale, w, M, dtx, s);
}
// Wave 73-r38 (Cut 1B): Persistent Band-Ordered L2-Copy-and-Fence wo_b (N=5120, K=2048).
// Computes exact SMEM-A MXFP8 GEMM writing normal GPU DRAM C (btx.out_buf) with ZERO
// Direct-TX C2C traffic during compute. GPU-scope __threadfence() + band_cnt[band];
// ONLY 1 Last CTA per 1280-col band copies M*1280 BF16 from L2 C -> tx_for(seq) and
// issues ONE __threadfence_system() + band_ready[band] = tok (4 C2C fences/L vs 160!).
template <int WN, int TILES, bool HALF_LAST, int MIN_BLK>
__global__ __launch_bounds__(WN * 32, MIN_BLK)
void wo_b_w73_bandov_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint8_t* __restrict__ B, const uint8_t* __restrict__ sB,
        DecodeBandTx btx,
        int M, int Ng, int K, int ldb, int ldsb) {
    constexpr int KT = 128;
    constexpr int BN = WN * 8;
    constexpr int BM = TILES * 16 - (HALF_LAST ? 8 : 0);
    constexpr int NT_THREADS = WN * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int n_steps = K >> 7;
    const int ldsa = K >> 5;
    const int total_tiles = Ng / BN;
    const int tiles_per_band = 1280 / BN;
    const int ld_row_in16 = lane & 15;
    const int ld_k16_half = (lane >> 4) & 1;
    __nv_bfloat16* C = btx.out_buf;

    __shared__ __align__(128) uint8_t sA_buf[3][BM * 128];
    __shared__ __align__(16)  uint32_t sAs_buf[3][BM];
    __shared__ uint32_t s_tile;
    __shared__ int s_last_band;

    auto stage_a = [&](int s_step, int buf) {
        const int k_off = s_step * KT;
        const int sk_off = s_step * 4;
        constexpr int TOTAL_CHUNKS = BM * 8;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NT_THREADS) {
            const int row = idx >> 3;
            const int c16 = idx & 7;
            const int row_safe = (row < M) ? row : 0;
            v2_fp8h::detail::smema_cp_async_16(
                v2_fp8h::detail::smema_smem_u32(&sA_buf[buf][v2_fp8h::detail::smema_swz128(row, c16)]),
                A + size_t(row_safe) * K + k_off + (c16 << 4));
        }
        if (tid < BM) {
            const int row_safe = (tid < M) ? tid : 0;
            sAs_buf[buf][tid] = __ldg(reinterpret_cast<const uint32_t*>(
                sA + size_t(row_safe) * ldsa + sk_off));
        }
    };

    #pragma unroll 1
    for (;;) {
        if (tid == 0) s_tile = atomicAdd(btx.band_cnt + 4, 1u);
        __syncthreads();
        const uint32_t tile = s_tile;
        if (tile >= uint32_t(total_tiles)) break;

        const int col = (int(tile) * WN + warp) * 8;
        const uint8_t* Bp = B + size_t(col + r) * ldb + t * 32;
        const uint8_t* sBp = sB + size_t(col >> 5) * ldsb;

        stage_a(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

        v2_fp8h::detail::Frag8 wcur = v2_fp8h::detail::load_v8_stream_raw(reinterpret_cast<const uint32_t*>(Bp));
        unsigned swcur = __ldg(reinterpret_cast<const unsigned*>(sBp));

        float c0[TILES], c1[TILES], c2[TILES], c3[TILES];
        #pragma unroll
        for (int q = 0; q < TILES; ++q) { c0[q] = 0.f; c1[q] = 0.f; c2[q] = 0.f; c3[q] = 0.f; }

        int buf = 0;
        #pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int nxt_buf = (buf == 2) ? 0 : (buf + 1);
            v2_fp8h::detail::Frag8 wnxt{};
            unsigned swnxt = 0u;
            if (s + 1 < n_steps) {
                stage_a(s + 1, nxt_buf);
                asm volatile("cp.async.commit_group;" ::: "memory");
                wnxt = v2_fp8h::detail::load_v8_stream_raw(reinterpret_cast<const uint32_t*>(Bp + (s + 1) * KT));
                swnxt = __ldg(reinterpret_cast<const unsigned*>(sBp + (s + 1) * 4));
            }
            unsigned b0[4] = {wcur.lo.x, wcur.lo.y, wcur.lo.z, wcur.lo.w};
            unsigned b4[4] = {wcur.hi.x, wcur.hi.y, wcur.hi.z, wcur.hi.w};
            v2_fp8h::detail::transpose4x4(b0, t);
            v2_fp8h::detail::transpose4x4(b4, t);

            if (s + 1 < n_steps) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else                 asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
                const int rq = q * 16 + r;
                const int row_sc = (has_hi && (t & 1)) ? (rq + 8) : rq;
                const unsigned sx_row = sAs_buf[buf][row_sc];
                const int sm_r = q * 16 + (has_hi ? ld_row_in16 : (ld_row_in16 & 7));
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c16 = j * 2 + ld_k16_half;
                    uint32_t a0, a1, a2, a3;
                    v2_fp8h::detail::smema_ldmatrix_x4(
                        a0, a1, a2, a3,
                        v2_fp8h::detail::smema_smem_u32(&sA_buf[buf][v2_fp8h::detail::smema_swz128(sm_r, c16)]));
                    v2_fp8h::detail::mma_mxfp8_m16n8k32(
                        c0[q], c1[q], c2[q], c3[q],
                        a0, has_hi ? a1 : 0u, a2, has_hi ? a3 : 0u,
                        b0[j], b4[j],
                        unsigned(uint8_t(sx_row >> (8 * j))),
                        unsigned(uint8_t(swcur >> (8 * j))));
                }
            }
            if (s + 1 < n_steps) { wcur = wnxt; swcur = swnxt; buf = nxt_buf; }
        }

        const int c_col = col + 2 * t;
        #pragma unroll
        for (int q = 0; q < TILES; ++q) {
            const int r0 = q * 16 + r;
            const int r1 = r0 + 8;
            if (r0 < M) v2_fp8h::detail::store_pair(C + size_t(r0) * Ng + c_col, c0[q], c1[q]);
            if (!(HALF_LAST && (q + 1 == TILES)) && r1 < M)
                v2_fp8h::detail::store_pair(C + size_t(r1) * Ng + c_col, c2[q], c3[q]);
        }
        __syncthreads();

        const int band = int(tile) / tiles_per_band;
        if (tid == 0) {
            __threadfence();
            uint32_t prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(btx.band_cnt + band) : "memory");
            s_last_band = (prev + 1u == uint32_t(tiles_per_band)) ? 1 : 0;
        }
        __syncthreads();

        if (s_last_band) {
            const uint32_t seq = btx_seq(btx);
            __nv_bfloat16* tx_s = btx_tx_for_seq(btx, seq);
            constexpr uint32_t vecs_per_row = 1280u / 8u;
            const uint32_t total_bvecs = uint32_t(M) * vecs_per_row;
            const uint4* src_base = reinterpret_cast<const uint4*>(C + band * 1280);
            if (btx.mode >= 6u) {
                // Wave 73-r40/r43 Banded Owner-AG: write [owner_r][band][lr][1280] for
                // remote owners only (hoisted 4-rank zero-division loop; 0 spills).
                const uint32_t rows_per_rank = uint32_t(M) >> 2;
                const uint32_t ng_u4 = uint32_t(Ng) >> 3;
                const uint32_t stride_u4 = rows_per_rank * ng_u4;
                const uint32_t band_u4 = rows_per_rank * vecs_per_row;
                uint4* tx_u4 = reinterpret_cast<uint4*>(tx_s);
                const int my_rank = btx.rank;
                for (int owner_r = 0; owner_r < 4; ++owner_r) {
                    if (owner_r == my_rank) continue;
                    const uint32_t gr_base = uint32_t(owner_r) * rows_per_rank;
                    uint4* dst_band = tx_u4 + size_t(uint32_t(owner_r) * stride_u4 + uint32_t(band) * band_u4);
                    for (uint32_t v = tid; v < band_u4; v += NT_THREADS) {
                        const uint32_t lr = v / vecs_per_row;
                        const uint32_t cb = v - lr * vecs_per_row;
                        __stcs(dst_band + v, __ldcg(src_base + size_t((gr_base + lr) * ng_u4 + cb)));
                    }
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(tx_s + size_t(band) * size_t(M) * 1280u);
                for (uint32_t v = tid; v < total_bvecs; v += NT_THREADS) {
                    const uint32_t rr = v / vecs_per_row;
                    const uint32_t cc = v - rr * vecs_per_row;
                    __stcs(dst + v, __ldcg(src_base + size_t(rr) * (Ng / 8) + cc));
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                const uint32_t tok = seq ? seq : 1u;
                asm volatile("st.release.sys.global.u32 [%0], %1;"
                             :: "l"(btx.band_ready + band), "r"(tok) : "memory");
            }
            __syncthreads();
        }
    }
}

uint32_t Fp8GemmWorkspace::band_tx_wo_b_ctas_per_band(const Fp8Block32Mat& w, int M) const {
    if (!impl_ || !impl_->invariant_lt || M < 1 || M > 64 || M > impl_->max_rows ||
        w.rows != HIDDEN_DIM || w.cols != 2048 || !w.weight || !w.scale)
        return 0u;
    const int ldb = w.ld ? w.ld : w.cols;
    const int ldsb = w.ld_scale ? w.ld_scale : (w.cols / 32);
    if ((reinterpret_cast<uintptr_t>(w.weight) & 31u) != 0 ||
        (reinterpret_cast<uintptr_t>(w.scale) & 3u) != 0 ||
        (ldb & 31) != 0 || (ldsb & 3) != 0)
        return 0u;
    return uint32_t(1280 / 32); // 40 CTAs/band x 4 bands = 160 CTAs (WN=4, BN=32)
}
cudaError_t Fp8GemmWorkspace::gemm_prequant_bf16_out_band_tx(
        const uint8_t* x_fp8, const uint8_t* x_ue8m0,
        const Fp8Block32Mat& w, int M, const DecodeBandTx& btx, cudaStream_t s) {
    if (!impl_ || !x_fp8 || !x_ue8m0 || !btx.active()) return cudaErrorInvalidValue;
    const uint32_t expected_cpb = band_tx_wo_b_ctas_per_band(w, M);
    if (expected_cpb == 0u || btx.ctas_per_band != expected_cpb) return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(x_fp8) & 31u) != 0 ||
        (reinterpret_cast<uintptr_t>(x_ue8m0) & 3u) != 0)
        return cudaErrorInvalidValue;
    const int ldb = w.ld ? w.ld : w.cols;
    const int ldsb = w.ld_scale ? w.ld_scale : (w.cols / 32);
    if (btx.mode >= 3u && btx.out_buf != nullptr) {
        // Wave 73-r43: Opt-in wave-balanced BN=16 (WN=2, 320 tiles = 80/band -> 1.05x vs 1.20x
        // tail on 48-SM GB10) for wo_b_w73_bandov. 0=off (default), 1=288/240/144 CTAs, 2=192 CTAs.
        static const int wob_bn16_mode = []() {
            const char* v = std::getenv("DSV41_W73_WOB_BANDOV_BN16");
            return (v && *v) ? std::max(0, std::min(2, std::atoi(v))) : 0;
        }();
        auto run_bov = [&](auto wntag, auto ttag, auto htag, int g_bov) -> cudaError_t {
            constexpr int WN_B = decltype(wntag)::value;
            constexpr int T = decltype(ttag)::value;
            constexpr bool H = decltype(htag)::value;
            constexpr int MIN_BLK = (WN_B == 8)
                ? ((T == 1) ? 4 : ((T == 2) ? 3 : 2))
                : ((WN_B == 4)
                    ? ((T == 1) ? 6 : ((T == 2) ? 4 : ((T == 3) ? 3 : 2)))
                    : ((T == 1) ? 6 : ((T == 2) ? 5 : ((T == 3) ? 4 : 3))));
            wo_b_w73_bandov_kernel<WN_B, T, H, MIN_BLK><<<g_bov, WN_B * 32, 0, s>>>(
                x_fp8, x_ue8m0, w.weight, w.scale, btx, M, w.rows, w.cols, ldb, ldsb);
            return cudaGetLastError();
        };
        auto dispatch_bov = [&](auto wntag, int g_bov) -> cudaError_t {
            if (M <= 8)       return run_bov(wntag, std::integral_constant<int, 1>{}, std::true_type{},  g_bov);
            else if (M <= 16) return run_bov(wntag, std::integral_constant<int, 1>{}, std::false_type{}, g_bov);
            else if (M <= 24) return run_bov(wntag, std::integral_constant<int, 2>{}, std::true_type{},  g_bov);
            else if (M <= 32) return run_bov(wntag, std::integral_constant<int, 2>{}, std::false_type{}, g_bov);
            else if (M <= 40) return run_bov(wntag, std::integral_constant<int, 3>{}, std::true_type{},  g_bov);
            else if (M <= 48) return run_bov(wntag, std::integral_constant<int, 3>{}, std::false_type{}, g_bov);
            else if (M <= 56) return run_bov(wntag, std::integral_constant<int, 4>{}, std::true_type{},  g_bov);
            else              return run_bov(wntag, std::integral_constant<int, 4>{}, std::false_type{}, g_bov);
        };
        if (wob_bn16_mode > 0) {
            const int g_bn16 = (wob_bn16_mode == 2) ? 192
                             : ((M <= 32) ? 288 : ((M <= 48) ? 240 : 144));
            return dispatch_bov(std::integral_constant<int, 2>{}, g_bn16);
        }
        if (btx.mode == 4u || btx.mode == 7u) return dispatch_bov(std::integral_constant<int, 4>{}, 96);
        return dispatch_bov(std::integral_constant<int, 8>{}, 48);
    }
    constexpr int WN = 4;
    const dim3 grid(w.rows / (WN * 8), 1, 1); // 160 CTAs = 4 bands x 40 CTAs/band
    auto run_btx = [&](auto ttag, auto htag) -> cudaError_t {
        constexpr int T = decltype(ttag)::value;
        constexpr bool H = decltype(htag)::value;
        constexpr int MIN_BLK = (T == 1) ? 6 : ((T == 2) ? 4 : ((T == 3) ? 3 : 2));
        fp8_w73_raw_smema_kernel<__nv_bfloat16, WN, T, H, true, MIN_BLK, false, true>
            <<<grid, WN * 32, 0, s>>>(
                x_fp8, x_ue8m0, w.weight, w.scale, nullptr,
                M, w.rows, w.cols, 1, ldb, ldsb, 1, 0, nullptr, -1, DecodeDirectTx{}, btx);
        return cudaGetLastError();
    };
    if (M <= 8)       return run_btx(std::integral_constant<int, 1>{}, std::true_type{});
    else if (M <= 16) return run_btx(std::integral_constant<int, 1>{}, std::false_type{});
    else if (M <= 24) return run_btx(std::integral_constant<int, 2>{}, std::true_type{});
    else if (M <= 32) return run_btx(std::integral_constant<int, 2>{}, std::false_type{});
    else if (M <= 40) return run_btx(std::integral_constant<int, 3>{}, std::true_type{});
    else if (M <= 48) return run_btx(std::integral_constant<int, 3>{}, std::false_type{});
    else if (M <= 56) return run_btx(std::integral_constant<int, 4>{}, std::true_type{});
    else              return run_btx(std::integral_constant<int, 4>{}, std::false_type{});
}
cudaError_t Fp8GemmWorkspace::gemm_bf16_out_band_tx(const __nv_bfloat16* x, const Fp8Block32Mat& w,
        int M, const DecodeBandTx& btx, cudaStream_t s) {
    if (!impl_ || !x || !btx.active() || band_tx_wo_b_ctas_per_band(w, M) == 0u)
        return cudaErrorInvalidValue;
    cudaError_t e = launch_quant(x, impl_->d_act_fp8, impl_->d_act_scale, M, w.cols, s);
    if (e != cudaSuccess) return e;
    return gemm_prequant_bf16_out_band_tx(impl_->d_act_fp8, impl_->d_act_scale, w, M, btx, s);
}
cudaError_t Fp8GemmWorkspace::gemm_f32_out_reuse(const Fp8Block32Mat& w,
        float* y, int M, cudaStream_t s) {
    return impl_ ? gemm_prequant_impl(impl_, impl_->d_act_fp8, impl_->d_act_scale, w, y, M, 0, s) : cudaErrorInvalidValue;
}
cudaError_t Fp8GemmWorkspace::gemm_bf16_out_reuse(const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, cudaStream_t s) {
    return impl_ ? gemm_prequant_impl(impl_, impl_->d_act_fp8, impl_->d_act_scale, w, y, M, 1, s) : cudaErrorInvalidValue;
}
cudaError_t Fp8GemmWorkspace::gemm_bf16_out_reuse_lt(const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, cudaStream_t s) {
    return impl_ ? gemm_prequant_impl(impl_, impl_->d_act_fp8, impl_->d_act_scale, w, y, M, 1, s, nullptr, -1, true)
                 : cudaErrorInvalidValue;
}
cudaError_t Fp8GemmWorkspace::gemm_bf16_out_reuse_if_needed(const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, const DeviceStepState* skip_step, int skip_max_start_pos, cudaStream_t s) {
    return impl_ ? gemm_prequant_impl(impl_, impl_->d_act_fp8, impl_->d_act_scale, w, y, M, 1, s,
                                      skip_step, skip_max_start_pos)
                 : cudaErrorInvalidValue;
}
cudaError_t Fp8GemmWorkspace::gemm_prequant_bf16_out(const uint8_t* x_fp8, const uint8_t* x_ue8m0,
        const Fp8Block32Mat& w, __nv_bfloat16* y, int M, cudaStream_t s) {
    return impl_ ? gemm_prequant_impl(impl_, x_fp8, x_ue8m0, w, y, M, 1, s) : cudaErrorInvalidValue;
}
cudaError_t Fp8GemmWorkspace::gemm_prequant_f32_out(const uint8_t* x_fp8, const uint8_t* x_ue8m0,
        const Fp8Block32Mat& w, float* y, int M, cudaStream_t s) {
    return impl_ ? gemm_prequant_impl(impl_, x_fp8, x_ue8m0, w, y, M, 0, s) : cudaErrorInvalidValue;
}
cudaError_t Fp8GemmWorkspace::grouped_woa_bf16(const __nv_bfloat16* x, const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, int g_local, cudaStream_t s) {
    if (!impl_ || !x || !y || !w.weight || !w.scale || M <= 0 || g_local <= 0) return cudaErrorInvalidValue;
    WsState* im = impl_; int K = w.cols, Ktot = K * g_local;
    if (w.rows % g_local) return cudaErrorInvalidValue;
    int Ng = w.rows / g_local;
    if (M > im->max_rows || (K & 31) || Ktot > im->max_k || (Ng & 127)) return cudaErrorInvalidValue;
    cudaError_t e = launch_quant(x, im->d_act_fp8, im->d_act_scale, M, Ktot, s);
    if (e != cudaSuccess) return e;
    return grouped_woa_prequant_bf16(w, y, M, g_local, s);
}
// D2 prefill: FP32-output GEMM consuming packed activation rows with a
// configurable byte pitch and embedded UE8M0 scale offset.
cudaError_t Fp8GemmWorkspace::gemm_prequant_f32_out_rows(const uint8_t* x_rows, int pitch,
        int scale_off, const Fp8Block32Mat& w, float* y, int M, cudaStream_t s) {
    if (!impl_ || !x_rows || !y || !w.weight || !w.scale || M <= 0 || w.rows <= 0 || w.cols <= 0 ||
        pitch <= 0 || scale_off < 0)
        return cudaErrorInvalidValue;
    WsState* im = impl_;
    const int K = w.cols, N = w.rows, ng = (K + 31) / 32;
    const int lda_w = w.ld ? w.ld : K;
    if (M > im->max_rows || K > im->max_k || (K & 31) || pitch < K) return cudaErrorInvalidValue;
    if (checkpoint_prefill || M <= 64) return cudaErrorInvalidValue;
    const int Mp = M;
    if (N > im->max_n) return cudaErrorInvalidValue;
    // Pack embedded per-row scales (row pitch = pitch, offset = scale_off) into Lt layout.
    cudaError_t e = launch_pack(x_rows + scale_off, im->d_act_lt_scale, Mp, K, 1, pitch, 0, Mp, s);
    if (e != cudaSuccess) return e;
    const uint8_t* wsc = w.lt_scale;
    if (!wsc) {
        if (lt_packed_scale_bytes(N, K) > im->w_lt_bytes) return cudaErrorInvalidValue;
        e = pack_weight_scales_for_lt(w.scale, im->d_w_lt_scale, N, K, s,
                                      w.ld_scale ? w.ld_scale : ng);
        if (e != cudaSuccess) return e;
        wsc = im->d_w_lt_scale;
    }
    return run_lt(im, N, K, Mp, pitch, N, 0, w.weight, wsc, x_rows, im->d_act_lt_scale, y, s, lda_w);
}
// WO-A in model.py dequantizes weights to BF16, then runs a batched
// BF16 contraction after rounding each activation through its FP8 grid.
static __global__ void expand_woa(const uint8_t* q, const uint8_t* scales, __nv_bfloat16* dst,
                                   int rows, int cols, int block_rows) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=rows*cols) return;
    int scale=(k/cols/block_rows)*(cols/32)+(k%cols)/32;
    const auto h=__nv_cvt_fp8_to_halfraw(q[k],__NV_E4M3);
    dst[k]=__float2bfloat16_rn(__half2float(*reinterpret_cast<const __half*>(&h))*ue8m0_to_float(scales[scale]));
}
static __global__ void scatter_woa(const __nv_bfloat16* x,__nv_bfloat16* y,int m,int g,int n){
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    int row=blockIdx.y, group=blockIdx.z;
    if (col<n) y[(row*g+group)*n+col]=x[(group*m+row)*n+col];
}

cudaError_t Fp8GemmWorkspace::grouped_woa_prequant_bf16(const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, int g_local, cudaStream_t s) {
    if (!impl_ || !y || !w.weight || !w.scale || M <= 0 || g_local <= 0) return cudaErrorInvalidValue;
    WsState* im = impl_; int K = w.cols;
    if (w.rows % g_local) return cudaErrorInvalidValue;
    int Ng = w.rows / g_local, Ktot = K * g_local, ng = K / 32, ngt = Ktot / 32;
    if (M > im->max_rows || (K & 31) || Ktot > im->max_k || (Ng & 127)) return cudaErrorInvalidValue;
    cudaError_t e = cudaSuccess;
    if (checkpoint_prefill) {
        if (M>16 || Ng!=1024 || g_local!=2 || K!=4096) return cudaErrorInvalidValue;
        auto* weights=reinterpret_cast<__nv_bfloat16*>(checkpoint_prefill->scratch);
        auto* act=weights+w.rows*K;
        auto* tmp=act+M*Ktot;
        expand_woa<<<w.rows*K/256,256,0,s>>>(w.weight,w.scale,weights,w.rows,K,32);
        expand_woa<<<M*Ktot/256,256,0,s>>>(im->d_act_fp8,im->d_act_scale,act,M,Ktot,1);
        float a=1,b=0;
        if(cublasSetStream(im->cublas,s)!=CUBLAS_STATUS_SUCCESS ||
           cublasGemmStridedBatchedEx(im->cublas,CUBLAS_OP_T,CUBLAS_OP_N,Ng,M,K,&a,
                weights,CUDA_R_16BF,K,Ng*K,act,CUDA_R_16BF,Ktot,K,&b,
                tmp,CUDA_R_16BF,Ng,M*Ng,g_local,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)!=CUBLAS_STATUS_SUCCESS)
            return cudaErrorUnknown;
        scatter_woa<<<dim3(Ng/256,M,g_local),256,0,s>>>(tmp,y,M,g_local,Ng);
        return cudaGetLastError();
    }
    const int smema_lk_min = v2_fp8h::w73_dense_smema_largek_min_m();
    if (im->invariant_lt && v2_fp8h::w73_dense_smema_mode() == 2 && M <= 64 &&
            (M >= v2_fp8h::w73_dense_smema_min_m() ||
             (smema_lk_min > 0 && M >= smema_lk_min && K >= 4096))) {
        if (try_fp8_w73_raw_smema<__nv_bfloat16>(im, im->d_act_fp8, im->d_act_scale, w, y, M, g_local, s))
            return cudaSuccess;
    }
    static const int w68_fp8h_woa_max_m = []() {
        const char* ev = std::getenv("DSV41_W68_FP8H_WOA_MAX_M");
        if (ev && *ev) return std::atoi(ev);
        const char* ev2 = std::getenv("DSV41_W68_FP8H_MAX_M");
        return (ev2 && *ev2) ? std::atoi(ev2) : 64;
    }();
    if (im->invariant_lt && w.fp8h && w.fp8h->valid() && M >= 1 && M <= w68_fp8h_woa_max_m) {
        const size_t f32_cap = im->f32_out_bytes / sizeof(float);
        if (v2_fp8h::fp8h_grouped_woa_bf16_out(im->d_act_fp8, im->d_act_scale, *w.fp8h,
                                               y, M, g_local, im->d_f32_out, f32_cap, s) == cudaSuccess)
            return cudaSuccess;
    }
    if (im->invariant_lt && w.fp8x && w.fp8x->valid() && M >= 1 && M <= 64) {
        const size_t f32_cap = im->f32_out_bytes / sizeof(float);
        if (v2_fp8x::fp8x_grouped_woa_bf16_out(im->d_act_fp8, im->d_act_scale, *w.fp8x,
                                               y, M, g_local, im->d_f32_out, f32_cap, s) == cudaSuccess)
            return cudaSuccess;
    }
    if (im->invariant_lt && try_mx_decode(im->d_act_fp8,im->d_act_scale,w,y,M,g_local,s))
        return cudaGetLastError();
    if (!im->invariant_lt && M <= 64) {
        int bn = (Ng + 63) / 64, bm = (M + 15) / 16;
        int sk = 1;
        size_t stride = (size_t)M * Ng * g_local;
        size_t cap_f32 = im->f32_out_bytes / sizeof(float);
        // All verification tiles use the K split of one 16-row tile.
        if (M <= 16 || wide_verify_dispatch) sk = choose_split_k_48sm(bn, 1, g_local, ng, M, stride, cap_f32);
        if (M <= 16 && try_fp8_columns(im->d_act_fp8, im->d_act_scale, w, y, M, g_local, sk, s))
            return cudaGetLastError();
        dim3 g(bn, bm, g_local * sk);
        bool staged = ((size_t)w.rows * K > (1ull << 20));
        if (sk > 1) {
            const int wld = w.ld ? w.ld : K, wsld = w.ld_scale ? w.ld_scale : ng;
        launch_fp8_mma<float>(g, im->d_act_fp8, Ktot, im->d_act_scale, ngt, ng, K,
                w.weight, wld, w.scale, wsld, (Ng / 32) * ng, Ng * K,
                im->d_f32_out, Ng * g_local, Ng, M, Ng, K, sk, stride, staged, s);
            reduce_splitk_kernel<__nv_bfloat16><<<(int)((stride + 255) / 256), 256, 0, s>>>(
                im->d_f32_out, y, stride, sk);
            return cudaGetLastError();
        }
        const int wld = w.ld ? w.ld : K, wsld = w.ld_scale ? w.ld_scale : ng;
        launch_fp8_mma<__nv_bfloat16>(g, im->d_act_fp8, Ktot, im->d_act_scale, ngt, ng, K,
            w.weight, wld, w.scale, wsld, (Ng / 32) * ng, Ng * K,
            y, Ng * g_local, Ng, M, Ng, K, 1, 0, staged, s);
        return cudaGetLastError();
    }
    const int Mp = M > MAX_VERIFY_ROWS && im->tuned.size() ? M : (M + 31) & ~31;
    const int totalN = Ng * g_local;
    if (totalN > im->max_n) return cudaErrorInvalidValue;
    if (Mp > M) {
        cudaMemsetAsync(im->d_act_fp8 + (size_t)M * Ktot, 0, (size_t)(Mp - M) * Ktot, s);
        cudaMemsetAsync(im->d_act_scale + (size_t)M * ngt, 127, (size_t)(Mp - M) * ngt, s);
    }
    const uint8_t* wlt = w.lt_scale;
    if (!wlt) {
        if (lt_packed_scale_bytes(w.rows, K) > im->w_lt_bytes) return cudaErrorInvalidValue;
        e = pack_weight_scales_for_lt(w.scale, im->d_w_lt_scale, w.rows, K, s,
                                      w.ld_scale ? w.ld_scale : ng);
        if (e != cudaSuccess) return e; wlt = im->d_w_lt_scale; }
    const int wld_full = w.ld ? w.ld : K;
    int nk4w = (ng + 3) / 4;
    auto *const caller = y;
    if (Mp != M) y = reinterpret_cast<__nv_bfloat16*>(im->d_f32_out);
    bool direct_bf16 = im->invariant_lt || (Mp <= im->max_rows);
    for (int g = 0; g < g_local; ++g) {
        e = launch_pack(im->d_act_scale, im->d_act_lt_scale, Mp, K, 1, ngt, g * ng, Mp, s);
        if (e != cudaSuccess) return e;
        size_t wsoff = (size_t)(g * Ng / 128) * nk4w * 512;
        if (!im->invariant_lt && direct_bf16 && g == 0) {
            if (run_lt(im, Ng, K, Mp, Ktot, totalN, 1, w.weight, wlt,
                       im->d_act_fp8, im->d_act_lt_scale, y, s, wld_full) == cudaSuccess) {
                continue;
            }
            direct_bf16 = false;
        }
        if (direct_bf16) {
            e = run_lt(im, Ng, K, Mp, Ktot, totalN, 1, w.weight + (size_t)g * Ng * K, wlt + wsoff,
                       im->d_act_fp8 + (size_t)g * K, im->d_act_lt_scale,
                       y + (size_t)g * Ng, s, wld_full);
        } else {
            e = run_lt(im, Ng, K, Mp, Ktot, totalN, 0, w.weight + (size_t)g * Ng * K, wlt + wsoff,
                       im->d_act_fp8 + (size_t)g * K, im->d_act_lt_scale,
                       im->d_f32_out + (size_t)g * Ng, s, wld_full);
        }
        if (e != cudaSuccess) return e;
    }
    if (direct_bf16 && y != caller) return cudaMemcpyAsync(caller, y, size_t(M) * totalN * sizeof(*y),
                                               cudaMemcpyDeviceToDevice, s);
    if (direct_bf16) return cudaGetLastError();
    size_t count = (size_t)M * totalN;
    f32_to_bf16_kernel<<<(int)((count + 255) / 256), 256, 0, s>>>(im->d_f32_out, caller, count);
    return cudaGetLastError(); }

cudaError_t Fp8GemmWorkspace::grouped_woa_prequant_fp8(const Fp8Block32Mat& w,
        uint8_t* out_fp8, uint8_t* out_scale, int M, int g_local, cudaStream_t s) {
    if (!impl_ || !out_fp8 || !out_scale || !w.weight || !w.scale ||
        M < 1 || M > 64 || g_local <= 0 || checkpoint_prefill)
        return cudaErrorInvalidValue;
    WsState* im = impl_;
    if (!im->invariant_lt || !im->d_f32_out) return cudaErrorInvalidValue;
    const int K = w.cols;
    if ((w.rows % g_local) != 0) return cudaErrorInvalidValue;
    const int Ng = w.rows / g_local, Ktot = K * g_local;
    if (M > im->max_rows || (K & 127) != 0 || Ktot > im->max_k || (Ng & 63) != 0)
        return cudaErrorInvalidValue;
    const size_t stride = size_t(M) * size_t(w.rows);
    const size_t f32_cap = im->f32_out_bytes / sizeof(float);
    if (f32_cap < stride) return cudaErrorInvalidValue;
    const int smema_lk_min = v2_fp8h::w73_dense_smema_largek_min_m();
    const bool raw_allowed = (v2_fp8h::w73_dense_smema_mode() == 2) &&
                             (M >= v2_fp8h::w73_dense_smema_min_m() ||
                              (smema_lk_min > 0 && M >= smema_lk_min && K >= 4096));
    const bool prefer_raw = raw_allowed || !(w.fp8h && w.fp8h->valid());
    if (!prefer_raw && w.fp8h && w.fp8h->valid() && w.fp8h->kt == 128) {
        return v2_fp8h::fp8h_grouped_woa_fp8_out(
            im->d_act_fp8, im->d_act_scale, *w.fp8h, out_fp8, out_scale,
            M, g_local, im->d_f32_out, f32_cap, s);
    }
    const int ldb = w.ld ? w.ld : K;
    const int ldsb = w.ld_scale ? w.ld_scale : (K / 32);
    if ((reinterpret_cast<uintptr_t>(im->d_act_fp8) & 31u) != 0 ||
        (reinterpret_cast<uintptr_t>(w.weight) & 31u) != 0 ||
        (reinterpret_cast<uintptr_t>(im->d_act_scale) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w.scale) & 3u) != 0 ||
        (ldb & 31) != 0 || (ldsb & 3) != 0)
        return cudaErrorInvalidValue;
    const int n_cta_n = (Ng >> 6) * g_local;
    const int n_tiles_k = K >> 7;
    const int sk_mode = v2_fp8h::w73_dense_smema_streamk_mode();
    if (sk_mode > 0 && g_local > 1) {
        const int G = choose_w73_streamk_grid(sk_mode, n_cta_n, n_tiles_k, M, f32_cap, true);
        if (G > 0) {
            cudaError_t e = launch_fp8_w73_raw_smema_streamk_shape<float, false, true>(
                im->d_act_fp8, im->d_act_scale, w, nullptr, im->d_f32_out,
                M, Ng, K, g_local, ldb, ldsb, G, s, nullptr, -1);
            if (e != cudaSuccess) return e;
            const int n_tiles_n_g = Ng >> 6;
            const int total_work = n_cta_n * n_tiles_k;
            fp8_w73_streamk_fixup_fp8_kernel<false><<<n_cta_n, 256, 0, s>>>(
                im->d_f32_out, out_fp8, out_scale, M, Ng, g_local, n_tiles_n_g, n_tiles_k, total_work, G);
            return cudaGetLastError();
        }
    }
    const int gsk = v2_fp8h::detail::choose_smema_gsk(
        n_cta_n, n_tiles_k, M, stride, im->d_f32_out, f32_cap);
    cudaError_t e = (g_local == 1)
        ? launch_fp8_w73_raw_smema_shape<float, true>(
              im->d_act_fp8, im->d_act_scale, w, im->d_f32_out, M, Ng, K, 1,
              ldb, ldsb, gsk, stride, s, nullptr, -1)
        : launch_fp8_w73_raw_smema_shape<float, false>(
              im->d_act_fp8, im->d_act_scale, w, im->d_f32_out, M, Ng, K, g_local,
              ldb, ldsb, gsk, stride, s, nullptr, -1);
    if (e != cudaSuccess) return e;
    const size_t total_wg = size_t(M) * size_t(w.rows >> 5);
    v2_fp8h::detail::fp8h_reduce_splitk_to_fp8_kernel<<<int((total_wg + 7) / 8), 256, 0, s>>>(
        im->d_f32_out, out_fp8, out_scale, M, w.rows, gsk);
    return cudaGetLastError();
}
// D2 prefill: grouped WO-A consuming an existing Lt-layout activation scale
// tensor (written directly by sp64::sparse_attn_p64_fused_fp8<true>). Skips
// all per-group launch_pack scale reorder kernels.
cudaError_t Fp8GemmWorkspace::grouped_woa_prequant_lt_bf16(const Fp8Block32Mat& w,
        const uint8_t* act_lt, __nv_bfloat16* y, int M, int g_local, cudaStream_t s) {
    if (!impl_ || !y || !w.weight || !w.scale || !act_lt || M <= 0 || g_local <= 0)
        return cudaErrorInvalidValue;
    WsState* im = impl_; int K = w.cols;
    if (w.rows % g_local) return cudaErrorInvalidValue;
    int Ng = w.rows / g_local, Ktot = K * g_local, ng = K / 32;
    if (M > im->max_rows || (K & 31) || Ktot > im->max_k || (Ng & 127))
        return cudaErrorInvalidValue;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    if (M <= 16 && im->invariant_lt &&
        try_mx_decode(im->d_act_fp8, im->d_act_scale, w, y, M, g_local, s))
        return cudaGetLastError();
    if (M <= 64) return cudaErrorInvalidValue; // prefill fast path only
    const int Mp = M;
    const int totalN = Ng * g_local;
    if (totalN > im->max_n) return cudaErrorInvalidValue;
    const uint8_t* wlt = w.lt_scale;
    if (!wlt) {
        if (lt_packed_scale_bytes(w.rows, K) > im->w_lt_bytes) return cudaErrorInvalidValue;
        cudaError_t e = pack_weight_scales_for_lt(w.scale, im->d_w_lt_scale, w.rows, K, s,
                                                  w.ld_scale ? w.ld_scale : ng);
        if (e != cudaSuccess) return e;
        wlt = im->d_w_lt_scale;
    }
    const int wld_full = w.ld ? w.ld : K;
    int nk4w = (ng + 3) / 4;
    const size_t gbytes = lt_packed_scale_bytes(Mp, K);
    static const bool w73_woa_batch8 = [] {
        const char* v = std::getenv("DSV41_W73_WOA_BATCH8");
        return v && *v && std::atoi(v) != 0;
    }();
    if (w73_woa_batch8 && im->woa_batch_bf16_ok && g_local == 8 && wld_full == K &&
        (K & 127) == 0 && (Ng & 127) == 0 && (Mp & 31) == 0) {
        if (run_lt(im, Ng, K, Mp, Ktot, totalN, 1,
                   w.weight, wlt, im->d_act_fp8, act_lt, y, s,
                   wld_full, nullptr, g_local,
                   (int64_t)Ng * K, (int64_t)K, (int64_t)Ng) == cudaSuccess) {
            return cudaGetLastError();
        }
    }
    for (int g = 0; g < g_local; ++g) {
        size_t wsoff = (size_t)(g * Ng / 128) * nk4w * 512;
        cudaError_t e = run_lt(im, Ng, K, Mp, Ktot, totalN, 1,
                               w.weight + (size_t)g * Ng * K, wlt + wsoff,
                               im->d_act_fp8 + (size_t)g * K, act_lt + (size_t)g * gbytes,
                               y + (size_t)g * Ng, s, wld_full);
        if (e != cudaSuccess) return e;
    }
    return cudaGetLastError();
}
cudaError_t Fp8GemmWorkspace::grouped_woa_prequant_lt_fp8(const Fp8Block32Mat& w,
        const uint8_t* act_lt, uint8_t* out_fp8, uint8_t* sd_scratch,
        int M, int g_local, cudaStream_t s) {
    const int min_woa_m = v2_w73_gemm::min_any_m_rows();
    const bool any_m_custom = ((M & 127) != 0) && v2_w73_gemm::pf_any_m_on() &&
                              v2_w73_gemm::woa_custom_mode() > 0 && M >= min_woa_m;
    if (!impl_ || !out_fp8 || (!sd_scratch && !any_m_custom) || !w.weight || !w.scale || !act_lt ||
        M <= 64 || (((M & 127) != 0) && !any_m_custom) || g_local <= 0)
        return cudaErrorInvalidValue;
    WsState* im = impl_;
    const int K = w.cols;
    if (w.rows % g_local) return cudaErrorInvalidValue;
    const int Ng = w.rows / g_local, Ktot = K * g_local, ng = K / 32;
    const int totalN = Ng * g_local;
    if (M > im->max_rows || (K & 31) || Ktot > im->max_k || (Ng & 127) ||
        totalN > im->max_n || totalN > im->max_k || checkpoint_prefill)
        return cudaErrorInvalidValue;
    const uint8_t* wlt = w.lt_scale;
    if (!wlt) {
        if (lt_packed_scale_bytes(w.rows, K) > im->w_lt_bytes) return cudaErrorInvalidValue;
        cudaError_t e = pack_weight_scales_for_lt(w.scale, im->d_w_lt_scale, w.rows, K, s,
                                                  w.ld_scale ? w.ld_scale : ng);
        if (e != cudaSuccess) return e;
        wlt = im->d_w_lt_scale;
    }
    const int wld_full = w.ld ? w.ld : K;
    // Wave 73 (r27 / r39 PF_ANY_M): single-launch persistent 8-group TMA MXFP8->MXFP8+interleaved-LT
    // kernel (0-BIT exact vs 8-call cuBLASLt + interleave, skips sd_scratch & interleave).
    if (v2_w73_gemm::woa_custom_mode() > 0 && g_local == 8 && Ng == 1024 && K == 4096 &&
        wld_full == K && M >= min_woa_m && ((M & 127) == 0 || v2_w73_gemm::pf_any_m_on()) &&
        v2_w73_gemm::try_woa_8g_fp8_out(im->d_act_fp8, act_lt, w.weight, wlt,
                                        out_fp8, im->d_act_lt_scale, M, s)) {
        return cudaGetLastError();
    }
    if ((M & 127) != 0) return cudaErrorInvalidValue;
    const int nk4w = (ng + 3) / 4;
    const size_t gbytes = lt_packed_scale_bytes(M, K);
    const size_t sd_group_bytes = lt_packed_scale_bytes(M, Ng);
    static const bool w73_woa_batch8 = [] {
        const char* v = std::getenv("DSV41_W73_WOA_BATCH8");
        return v && *v && std::atoi(v) != 0;
    }();
    bool did_batch = false;
    if (w73_woa_batch8 && im->woa_batch_fp8_ok && g_local == 8 && wld_full == K &&
        (K & 127) == 0 && (Ng & 127) == 0 && (M & 127) == 0) {
        if (run_lt(im, Ng, K, M, Ktot, totalN, 2,
                   w.weight, wlt, im->d_act_fp8, act_lt, out_fp8, s,
                   wld_full, sd_scratch, g_local,
                   (int64_t)Ng * K, (int64_t)K, (int64_t)Ng) == cudaSuccess) {
            did_batch = true;
        }
    }
    if (!did_batch) {
        for (int g = 0; g < g_local; ++g) {
            const size_t wsoff = (size_t)(g * Ng / 128) * nk4w * 512;
            uint8_t* sfd = sd_scratch + (size_t)g * sd_group_bytes;
            cudaError_t e = run_lt(im, Ng, K, M, Ktot, totalN, 2,
                                   w.weight + (size_t)g * Ng * K, wlt + wsoff,
                                   im->d_act_fp8 + (size_t)g * K, act_lt + (size_t)g * gbytes,
                                   out_fp8 + (size_t)g * Ng, s, wld_full, sfd);
            if (e != cudaSuccess) return e;
        }
    }
    const int mtiles = M >> 7;
    const int nk4_g = Ng >> 7;
    k_w72_interleave_woa_sd_scales<<<mtiles * g_local * nk4_g, 32, 0, s>>>(
        reinterpret_cast<const uint4*>(sd_scratch),
        reinterpret_cast<uint4*>(im->d_act_lt_scale),
        mtiles, g_local, nk4_g);
    return cudaGetLastError();
}
cudaError_t Fp8GemmWorkspace::gemm_prequant_lt_bf16_out(const uint8_t* x_fp8,
        const uint8_t* x_lt_scale, const Fp8Block32Mat& w, __nv_bfloat16* y,
        int M, cudaStream_t s) {
    if (!impl_ || !x_fp8 || !y || !w.weight || !w.scale || M <= 64 || w.rows <= 0 || w.cols <= 0)
        return cudaErrorInvalidValue;
    WsState* im = impl_;
    const int K = w.cols, N = w.rows, ng = (K + 31) / 32;
    const int ldb = w.ld ? w.ld : K;
    const int ldsb = w.ld_scale ? w.ld_scale : ng;
    if (M > im->max_rows || K > im->max_k || (K & 31) || checkpoint_prefill)
        return cudaErrorInvalidValue;
    const uint8_t* sfb = x_lt_scale ? x_lt_scale : im->d_act_lt_scale;
    const uint8_t* wsc = w.lt_scale;
    if (!wsc) {
        if (lt_packed_scale_bytes(N, K) > im->w_lt_bytes) return cudaErrorInvalidValue;
        cudaError_t e = pack_weight_scales_for_lt(w.scale, im->d_w_lt_scale, N, K, s, ldsb);
        if (e != cudaSuccess) return e;
        wsc = im->d_w_lt_scale;
    }
    return run_lt(im, N, K, M, K, N, 1, w.weight, wsc, x_fp8, sfb, y, s, ldb);
}
cudaError_t Fp8GemmWorkspace::head_top1(const __nv_bfloat16* x, const Fp8Block32Mat& head,
        float* logits, Top1Pair* out, int M, int vocab_offset, int valid, cudaStream_t s) {
    if (!out || M <= 0) return cudaErrorInvalidValue;
    cudaError_t e = gemm_f32_out(x, head, logits, M, s);
    if (e != cudaSuccess) return e;
    top1_kernel<<<M, 256, 0, s>>>(logits, head.rows, valid, out, M, vocab_offset);
    return cudaGetLastError(); }
#endif // ALDRISE_BF16_HEAD_ONLY
} // namespace aldrise_dsv41
