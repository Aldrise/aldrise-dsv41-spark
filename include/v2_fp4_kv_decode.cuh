#pragma once
// ALDRISE DSV41 V2 — Wave 43A (W43A-FP4KV-L2HEAD)
// Native lossless packed-FP4 storage + fused decode kernels for `comp_kv`
// (NVFP4 g16 E4M3, 288 B/row) and `index_k` (MXFP4 g32 E8M0, 68 B/row).
//
// Everything here is bit-exact with the in-place FP4 grid already applied by
// nsa_detail::launch_fp4_inplace_grid:
//   * index_k : dim=128, group=32, e4m3_scale=false  (64 B nibbles + 4 B E8M0)
//   * comp_kv : dim=512, group=16, e4m3_scale=true   (256 B nibbles + 32 B E4M3)
// Decoded values are bit-identical to the BF16 buffer left behind by
// launch_fp4_inplace_grid, so indexer scores, top-K selections and sparse
// attention partials/outputs are bit-identical to the BF16 path.
//
// Layouts:
//   AoS helpers: pack_index_k_fp4_68 (68 B/row), pack_comp_kv_fp4_288 (288 B/row)
//   SoA pools  : pack_index_k_fp4_soa (64 B/row nib + 4 B/row scale),
//                pack_comp_kv_fp4_soa (256 B/row nib + 32 B/row scale)
// The fused decode kernels read the SoA pools directly: every row starts on a
// 64B/256B boundary and scale rows are contiguous, enabling coalesced 32-bit /
// 64-bit / 128-bit loads without unaligned 68 B / 288 B row strides.

#include "dsv41_aldrise.cuh"
#include "nsa_rope_quant_impl.cuh"
#include "w22_decode_opt.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <type_traits>

namespace aldrise_dsv41 {
namespace w43kv {

using B  = __nv_bfloat16;
using BF = __nv_bfloat16;
constexpr int kCandidateLimit = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE;

// ---------------------------------------------------------------------------
// 0. Bit-exact FP4 scalar helpers (match nsa_detail::nsa_fp4_inplace_kernel)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint8_t ue8m0_byte_ceil(float amax) {
    amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
    const float r = amax * (1.0f / 6.0f);
    const uint32_t bits = __float_as_uint(r);
    int exp2 = (int)((bits >> 23) & 0xffu);
    if (bits & 0x007fffffu) ++exp2;
    int e = exp2 - 127;
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    return (uint8_t)(e + 127);
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t sb) {
    if (sb == 255u) return __uint_as_float(0x7fc00000u);
    if (sb == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(sb) << 23);
}

// Same E4M3 scale conversion as launch_fp4_inplace_grid (e4m3_scale=true).
__device__ __forceinline__ uint8_t e4m3_byte_from_amax(float amax) {
    amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -9));
    return (uint8_t)__nv_cvt_float_to_fp8(__fdiv_rn(amax, 6.0f), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float e4m3_to_float(uint8_t sb) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

// Exact copy of nsa_detail::nsa_e2m1_round encoded as a 4-bit E2M1 nibble.
__device__ __forceinline__ uint32_t e2m1_code_from_normalized(float v) {
    const float a = fabsf(v);
    uint32_t mag;
    if (a <= 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a <= 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a <= 5.0f) mag = 6u;
    else mag = 7u;
    return mag | ((v < 0.0f) ? 8u : 0u);
}

// Branchless E2M1 code -> FP32 exact value in {0, .5, 1, 1.5, 2, 3, 4, 6}.
__device__ __forceinline__ float e2m1_code_to_float(uint32_t c) {
    const uint32_t mag = c & 7u;
    const float v = (mag & 6u)
        ? __uint_as_float(((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22))
        : ((mag & 1u) ? 0.5f : 0.0f);
    return (c & 8u) ? -v : v;
}

// Decode 16 nibbles (uint2 little-endian: x = nibbles 0..7, y = nibbles 8..15)
// into float values exactly matching the BF16 rows produced by fp4_inplace.
__device__ __forceinline__ void decode_comp16(uint2 nw, float sc, float v[16]) {
    uint32_t h[8];
    asm("{.reg .b8 q0,q1,q2,q3; mov.b32 {q0,q1,q2,q3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, q3;}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(nw.x));
    asm("{.reg .b8 q0,q1,q2,q3; mov.b32 {q0,q1,q2,q3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, q3;}"
        : "=r"(h[4]), "=r"(h[5]), "=r"(h[6]), "=r"(h[7]) : "r"(nw.y));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
        v[2 * i] = f.x * sc;
        v[2 * i + 1] = f.y * sc;
    }
}

// ---------------------------------------------------------------------------
// 1. Pack kernels (bit-exact with launch_fp4_inplace_grid)
// ---------------------------------------------------------------------------
// One warp per row; each lane owns one of the 4 group-32 blocks across 128 dims.
// Shared with the Wave 44 prefill-store and decode-commit pack paths.
__device__ __forceinline__ void pack_index_row_fp4_warp(
        const B* __restrict__ srow, uint8_t* __restrict__ nrow,
        uint8_t* __restrict__ srowp, int lane) {
    uint32_t sw = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float v = __bfloat162float(srow[b * 32 + lane]);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const uint8_t sb = ue8m0_byte_ceil(amax);
        const float sc = __uint_as_float(uint32_t(sb) << 23);
        const uint32_t code = e2m1_code_from_normalized(__fdiv_rn(v, sc));
        const uint32_t other = __shfl_xor_sync(0xffffffffu, code, 1);
        if ((lane & 1) == 0)
            nrow[b * 16 + (lane >> 1)] =
                (uint8_t)((code & 15u) | ((other & 15u) << 4));
        sw |= uint32_t(sb) << (8 * b);
    }
    if (lane == 0)
        *reinterpret_cast<uint32_t*>(srowp) = sw;
}
__global__ void k_pack_index_k_fp4(const B* __restrict__ src,
                                   uint8_t* __restrict__ nib,
                                   uint8_t* __restrict__ scales,
                                   int rows, int src_stride, int nib_stride,
                                   int scale_stride) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int lane = threadIdx.x & 31;
    const B* srow = src + (size_t)r * src_stride;
    uint8_t* nrow = nib + (size_t)r * nib_stride;
    uint8_t* srowp = scales ? (scales + (size_t)r * scale_stride) : (nrow + 64);
    pack_index_row_fp4_warp(srow, nrow, srowp, lane);
}

// One warp per row; each lane owns one group-16 block across 512 dims.
__global__ void k_pack_comp_kv_fp4(const B* __restrict__ src,
                                   uint8_t* __restrict__ nib,
                                   uint8_t* __restrict__ scales,
                                   int rows, int src_stride, int nib_stride,
                                   int scale_stride) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int lane = threadIdx.x & 31;
    const uint4* sp = reinterpret_cast<const uint4*>(src + (size_t)r * src_stride + lane * 16);
    const uint4 u0 = sp[0], u1 = sp[1];
    const uint32_t raw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float v[16];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i]     = __uint_as_float(raw[i] << 16);
        v[2 * i + 1] = __uint_as_float(raw[i] & 0xffff0000u);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    const uint8_t sb = e4m3_byte_from_amax(amax);
    const float sc = e4m3_to_float(sb);
    uint32_t q0 = 0u, q1 = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        q0 |= e2m1_code_from_normalized(__fdiv_rn(v[i], sc)) << (4 * i);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        q1 |= e2m1_code_from_normalized(__fdiv_rn(v[8 + i], sc)) << (4 * i);
    uint8_t* nrow = nib + (size_t)r * nib_stride;
    uint8_t* srow = scales ? (scales + (size_t)r * scale_stride) : (nrow + 256);
    *reinterpret_cast<uint2*>(nrow + (size_t)lane * 8) = make_uint2(q0, q1);
    srow[lane] = sb;
}

inline cudaError_t pack_index_k_fp4_68(const B* src, uint8_t* dst, int rows,
                                       cudaStream_t s = nullptr,
                                       int src_stride = INDEX_HEAD_DIM) {
    if (rows <= 0) return cudaSuccess;
    if (!src || !dst) return cudaErrorInvalidValue;
    const int blocks = (rows + 7) / 8;
    k_pack_index_k_fp4<<<blocks, 256, 0, s>>>(src, dst, nullptr, rows,
                                              src_stride, 68, 4);
    return cudaGetLastError();
}
inline cudaError_t pack_index_k_fp4_soa(const B* src, uint8_t* nib, uint8_t* scales,
                                        int rows, cudaStream_t s = nullptr,
                                        int src_stride = INDEX_HEAD_DIM) {
    if (rows <= 0) return cudaSuccess;
    if (!src || !nib || !scales) return cudaErrorInvalidValue;
    const int blocks = (rows + 7) / 8;
    k_pack_index_k_fp4<<<blocks, 256, 0, s>>>(src, nib, scales, rows,
                                              src_stride, 64, 4);
    return cudaGetLastError();
}
inline cudaError_t pack_comp_kv_fp4_288(const B* src, uint8_t* dst, int rows,
                                        cudaStream_t s = nullptr,
                                        int src_stride = HEAD_DIM) {
    if (rows <= 0) return cudaSuccess;
    if (!src || !dst) return cudaErrorInvalidValue;
    const int blocks = (rows + 7) / 8;
    k_pack_comp_kv_fp4<<<blocks, 256, 0, s>>>(src, dst, nullptr, rows,
                                              src_stride, 288, 32);
    return cudaGetLastError();
}
inline cudaError_t pack_comp_kv_fp4_soa(const B* src, uint8_t* nib, uint8_t* scales,
                                        int rows, cudaStream_t s = nullptr,
                                        int src_stride = HEAD_DIM) {
    if (rows <= 0) return cudaSuccess;
    if (!src || !nib || !scales) return cudaErrorInvalidValue;
    const int blocks = (rows + 7) / 8;
    k_pack_comp_kv_fp4<<<blocks, 256, 0, s>>>(src, nib, scales, rows,
                                              src_stride, 256, 32);
    return cudaGetLastError();
}


// Scatter variants for decode commit: accepted provisional rows (src rows) are
// packed directly into their committed group slots (dst groups).
__global__ void k_pack_index_k_fp4_scatter(const B* __restrict__ src,
                                           const int32_t* __restrict__ src_rows,
                                           const int32_t* __restrict__ dst_groups,
                                           int count, int src_stride,
                                           uint8_t* __restrict__ nib,
                                           uint8_t* __restrict__ scales) {
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= count) return;
    const int lane = threadIdx.x & 31;
    const int r = src_rows ? src_rows[i] : i;
    const int g = dst_groups ? dst_groups[i] : i;
    const B* srow = src + (size_t)r * src_stride;
    uint8_t* nrow = nib + (size_t)g * 64;
    uint8_t* srowp = scales + (size_t)g * 4;
    pack_index_row_fp4_warp(srow, nrow, srowp, lane);
}
__global__ void k_pack_comp_kv_fp4_scatter(const B* __restrict__ src,
                                           const int32_t* __restrict__ src_rows,
                                           const int32_t* __restrict__ dst_groups,
                                           int count, int src_stride,
                                           uint8_t* __restrict__ nib,
                                           uint8_t* __restrict__ scales) {
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= count) return;
    const int lane = threadIdx.x & 31;
    const int r = src_rows ? src_rows[i] : i;
    const int g = dst_groups ? dst_groups[i] : i;
    const uint4* sp = reinterpret_cast<const uint4*>(src + (size_t)r * src_stride + lane * 16);
    const uint4 u0 = sp[0], u1 = sp[1];
    const uint32_t raw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float v[16];
    float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[2 * k]     = __uint_as_float(raw[k] << 16);
        v[2 * k + 1] = __uint_as_float(raw[k] & 0xffff0000u);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    const uint8_t sb = e4m3_byte_from_amax(amax);
    const float sc = e4m3_to_float(sb);
    uint32_t q0 = 0u, q1 = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k)
        q0 |= e2m1_code_from_normalized(__fdiv_rn(v[k], sc)) << (4 * k);
    #pragma unroll
    for (int k = 0; k < 8; ++k)
        q1 |= e2m1_code_from_normalized(__fdiv_rn(v[8 + k], sc)) << (4 * k);
    *reinterpret_cast<uint2*>(nib + (size_t)g * 256 + (size_t)lane * 8) = make_uint2(q0, q1);
    scales[(size_t)g * 32 + lane] = sb;
}
inline cudaError_t pack_index_k_fp4_soa_scatter(
        const B* src, const int32_t* src_rows, const int32_t* dst_groups,
        int count, uint8_t* nib, uint8_t* scales, cudaStream_t s = nullptr,
        int src_stride = INDEX_HEAD_DIM) {
    if (count <= 0) return cudaSuccess;
    k_pack_index_k_fp4_scatter<<<(count + 7) / 8, 256, 0, s>>>(
        src, src_rows, dst_groups, count, src_stride, nib, scales);
    return cudaGetLastError();
}
inline cudaError_t pack_comp_kv_fp4_soa_scatter(
        const B* src, const int32_t* src_rows, const int32_t* dst_groups,
        int count, uint8_t* nib, uint8_t* scales, cudaStream_t s = nullptr,
        int src_stride = HEAD_DIM) {
    if (count <= 0) return cudaSuccess;
    k_pack_comp_kv_fp4_scatter<<<(count + 7) / 8, 256, 0, s>>>(
        src, src_rows, dst_groups, count, src_stride, nib, scales);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 2. Fused FP4-reading indexer scoring + top-K
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool w43_step_visible(const DeviceStepState* step, int row, int i) {
    if (!step || i < 0) return false;
    const uint64_t bit = (i < 64) ? (step->anc_mask[row] >> i)
                                  : (step->anc_mask_hi[row] >> (i - 64));
    return (bit & 1ull) != 0;
}

// Lane `lane` receives the 4 dims {lane, lane+32, lane+64, lane+96} of key `g`
// from the SoA MXFP4 pool (64 B nibbles + 4 B E8M0 scales per key).
__device__ __forceinline__ void load_index_key_fp4(
        const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scales,
        int g, int lane, float& kf0, float& kf1, float& kf2, float& kf3) {
    uint32_t word = 0u;
    if (lane < 16)
        word = *reinterpret_cast<const uint32_t*>(nib + (size_t)g * 64 + lane * 4);
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(scales + (size_t)g * 4);
    float out[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t w = __shfl_sync(0xffffffffu, word, b * 4 + (lane >> 3));
        const uint32_t sh = ((lane >> 1) & 3) * 8u + (lane & 1) * 4u;
        const uint32_t code = (w >> sh) & 15u;
        const uint8_t sb = (uint8_t)((sw >> (8 * b)) & 0xffu);
        out[b] = e2m1_code_to_float(code) * ue8m0_to_float(sb);
    }
    kf0 = out[0]; kf1 = out[1]; kf2 = out[2]; kf3 = out[3];
}

struct Fp4IdxSlot {
    const B* iq = nullptr;
    const float* iw = nullptr;
    const uint8_t* ik_nib = nullptr;
    const uint8_t* ik_scale = nullptr;
    const B* prov_index_k = nullptr;
    float* scores = nullptr;
    const uint8_t* cmask = nullptr;
    int32_t* topk = nullptr;
    const DeviceStepState* step = nullptr;
    int rows = 0;
    int row_begin = 0;
};
struct Fp4IdxTable { Fp4IdxSlot s[8]; int nslots = 0; };

template <bool PRUNE, int ILP = 8, bool MS = false>
__global__ void k_index_scores_fp4_decode(
        const B* iq, const float* iw, const uint8_t* ik_nib,
        const uint8_t* ik_scale, const B* prov_index_k,
        float* scores, int tile_rows, int r0, int max_seq, int start_pos,
        int ratio, const DeviceStepState* step, const uint8_t* cmask,
        w22idx::W22Rows rows = {}, Fp4IdxTable ms = {}) {
    static_assert(ILP == 4 || ILP == 8);
    int lr = blockIdx.x;
    if constexpr (MS) {
        int sl = 0;
        const int gr = blockIdx.x;
        while (sl + 1 < ms.nslots && gr >= ms.s[sl + 1].row_begin) ++sl;
        lr = gr - ms.s[sl].row_begin;
        if (lr < 0 || lr >= ms.s[sl].rows) return;
        iq = ms.s[sl].iq; iw = ms.s[sl].iw;
        ik_nib = ms.s[sl].ik_nib; ik_scale = ms.s[sl].ik_scale;
        prov_index_k = ms.s[sl].prov_index_k;
        scores = ms.s[sl].scores; step = ms.s[sl].step;
        if constexpr (PRUNE) cmask = ms.s[sl].cmask;
        r0 = 0;
        (void)tile_rows;
    } else {
        if (lr >= tile_rows) return;
    }
    int r = r0 + lr;
    int sp = step ? step->start_pos : start_pos;
    int pos = step ? step->positions[r] : rows.pos(start_pos, r);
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
        int M_step = step->rows;
        if (tid < M_step && w43_step_visible(step, r, tid)) {
            int pc = step->positions[tid];
            if (ratio == 1 || (pc & 1) == 1) {
                int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = tid;
            }
        }
    }
    __syncthreads();

    for (int g = (int)blockIdx.y * 4 + warp; g < vis; g += (int)gridDim.y * 4) {
        if constexpr (PRUNE) {
            if (vis > w22idx::W22_CANDIDATE_LIMIT &&
                !cmask[rows.mask_offset(r, max_seq) + g / CANDIDATE_BLOCK_SIZE]) continue;
        }
        float kf0, kf1, kf2, kf3;
        if (!step || g < committed_g) {
            load_index_key_fp4(ik_nib, ik_scale, g, lane, kf0, kf1, kf2, kf3);
        } else {
            int dg = g - committed_g;
            int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
            if (prow < 0 || !prov_index_k) {
                if (lane == 0) scores[(size_t)lr * max_seq + g] = -1e30f;
                continue;
            }
            const B* kr = prov_index_k + (size_t)prow * INDEX_HEAD_DIM;
            kf0 = __bfloat162float(kr[lane + 0]);
            kf1 = __bfloat162float(kr[lane + 32]);
            kf2 = __bfloat162float(kr[lane + 64]);
            kf3 = __bfloat162float(kr[lane + 96]);
        }
        float score = 0.f;
        #pragma unroll
        for (int h0 = 0; h0 < INDEX_HEADS; h0 += ILP) {
            float d[ILP];
            #pragma unroll
            for (int j = 0; j < ILP; ++j) {
                const int h = h0 + j;
                d[j] = s_iq[h][lane + 0]  * kf0 +
                       s_iq[h][lane + 32] * kf1 +
                       s_iq[h][lane + 64] * kf2 +
                       s_iq[h][lane + 96] * kf3;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int j = 0; j < ILP; ++j)
                    d[j] += __shfl_down_sync(0xffffffffu, d[j], off);
            }
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < ILP; ++j)
                    score += s_iw[h0 + j] * fmaxf(d[j], 0.f);
            }
        }
        if (lane == 0) scores[(size_t)lr * max_seq + g] = score;
    }
}

// ---------------------------------------------------------------------------
// 2B. BF16 tensor-core FP4-reading indexer scorer (sm_121a MMA m16n8k16).
// Shares each decoded key tile across RQ query rows x 32 heads (2*RQ m16
// tiles), cutting the scalar warp-shuffle cost by ~4-6x while keeping exact
// BF16 inputs (FP4 keys are exact BF16 multiples) and FP32 accumulation.
// ---------------------------------------------------------------------------
template <bool PRUNE, int RQ, bool MS>
__global__ __launch_bounds__(256)
void k_index_scores_fp4_tc(
        const B* __restrict__ iq, const float* __restrict__ iw,
        const uint8_t* __restrict__ ik_nib, const uint8_t* __restrict__ ik_scale,
        const B* __restrict__ prov_index_k, float* __restrict__ scores,
        int tile_rows, int r0, int max_seq, int start_pos, int ratio,
        const DeviceStepState* __restrict__ step,
        const uint8_t* __restrict__ cmask, w22idx::W22Rows rows,
        Fp4IdxTable ms) {
    static_assert(RQ >= 1 && RQ <= 4);
    int sl = 0;
    if constexpr (MS) {
        sl = blockIdx.z;
        if (sl >= ms.nslots) return;
        const Fp4IdxSlot& q = ms.s[sl];
        iq = q.iq; iw = q.iw;
        ik_nib = q.ik_nib; ik_scale = q.ik_scale;
        prov_index_k = q.prov_index_k; scores = q.scores;
        step = q.step;
        if constexpr (PRUNE) cmask = q.cmask;
        tile_rows = q.rows;
        r0 = 0;
    }
    const int lr0 = (int)blockIdx.x * RQ;
    if (lr0 >= tile_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qm = warp >> 1;
    const int qhalf = warp & 1;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int sp = step ? step->start_pos : start_pos;
    const int committed_g = (step && ratio > 0) ? (sp / ratio) : 0x7fffffff;

    int my_vis_rq[4] = {0, 0, 0, 0};
    int max_vis = 0;
    #pragma unroll
    for (int m = 0; m < RQ; ++m) {
        const int lr = lr0 + m;
        if (lr < tile_rows) {
            const int r = r0 + lr;
            const int pos = step ? step->positions[r] : rows.pos(start_pos, r);
            int v = (pos + 1) / ratio;
            if (v > max_seq) v = max_seq;
            if (v < 0) v = 0;
            my_vis_rq[m] = v;
            if (v > max_vis) max_vis = v;
        }
    }
    if (max_vis <= INDEX_TOPK || (int)blockIdx.y * 32 >= max_vis) return;

    const int lr = lr0 + qm;
    const bool row_valid = (qm < RQ) && (lr < tile_rows);
    const int r = r0 + lr;
    const int my_vis = (qm < RQ) ? my_vis_rq[qm] : 0;
    const bool row_active = row_valid && (my_vis > INDEX_TOPK);

    __shared__ int s_dg2row[MAX_VERIFY_ROWS];
    for (int i = tid; i < MAX_VERIFY_ROWS; i += blockDim.x) s_dg2row[i] = -1;
    __syncthreads();
    if (step) {
        const int M_step = step->rows;
        for (int i = tid; i < M_step; i += blockDim.x) {
            const int pc = step->positions[i];
            if (ratio == 1 || (pc & 1) == 1) {
                const int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_dg2row[dg] = i;
            }
        }
    }
    __syncthreads();

    uint32_t a_reg[8][4];
    float w0 = 0.f, w1 = 0.f;
    const int h0 = qhalf * 16 + group;
    const int h1 = h0 + 8;
    if (row_active) {
        const B* iq_r = iq + (size_t)r * INDEX_HEADS * INDEX_HEAD_DIM;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int koff = ki * 16 + t4 * 2;
            a_reg[ki][0] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h0 * INDEX_HEAD_DIM + koff));
            a_reg[ki][1] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h1 * INDEX_HEAD_DIM + koff));
            a_reg[ki][2] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h0 * INDEX_HEAD_DIM + koff + 8));
            a_reg[ki][3] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h1 * INDEX_HEAD_DIM + koff + 8));
        }
        w0 = iw[(size_t)r * INDEX_HEADS + h0];
        w1 = iw[(size_t)r * INDEX_HEADS + h1];
    }

    constexpr int S_STRIDE = 136;
    __shared__ __align__(16) B s_ik[32 * S_STRIDE];
    __shared__ float s_partial[4][32];

    const int gr_dec = tid >> 3;   // 0..31 key within tile
    const int part = tid & 7;      // 16-dim chunk within the 128-dim key
    const int step_g = (int)gridDim.y * 32;
    for (int g0 = (int)blockIdx.y * 32; g0 < max_vis; g0 += step_g) {
        unsigned keep = ~0u;
        if constexpr (PRUNE) {
            if (row_valid && my_vis > kCandidateLimit) {
                const int gk = g0 + lane;
                const int rmask = rows.mask_offset(r, max_seq);
                keep = __ballot_sync(~0u, gk < my_vis &&
                    cmask[rmask + gk / CANDIDATE_BLOCK_SIZE]);
            } else if (row_valid) {
                keep = ~0u;
            } else {
                keep = 0u;
            }
        }

        // Cooperative decode of one 32-key tile into s_ik[32][136] BF16.
        {
            const int gk = g0 + gr_dec;
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_ik + gr_dec * S_STRIDE + part * 16);
            if (gk >= max_vis) {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            } else if (!step || gk < committed_g) {
                const uint2 nw = *reinterpret_cast<const uint2*>(
                    ik_nib + (size_t)gk * 64 + part * 8);
                const uint8_t sb = ik_scale[(size_t)gk * 4 + (part >> 1)];
                const float sc = ue8m0_to_float(sb);
                float v[16];
                uint32_t h[8];
                asm("{.reg .b8 q0,q1,q2,q3; mov.b32 {q0,q1,q2,q3}, %4;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %3, q3;}"
                    : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(nw.x));
                asm("{.reg .b8 q0,q1,q2,q3; mov.b32 {q0,q1,q2,q3}, %4;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %3, q3;}"
                    : "=r"(h[4]), "=r"(h[5]), "=r"(h[6]), "=r"(h[7]) : "r"(nw.y));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
                    v[2 * i] = f.x * sc;
                    v[2 * i + 1] = f.y * sc;
                }
                uint32_t packed[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    __nv_bfloat162 b = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
                    memcpy(&packed[i], &b, 4);
                }
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
            } else {
                const int dg = gk - committed_g;
                const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_dg2row[dg] : -1;
                if (prow >= 0 && prov_index_k) {
                    const B* src = prov_index_k + (size_t)prow * INDEX_HEAD_DIM + part * 16;
                    reinterpret_cast<uint4*>(dst)[0] = *reinterpret_cast<const uint4*>(src);
                    reinterpret_cast<uint4*>(dst)[1] = *reinterpret_cast<const uint4*>(src + 8);
                } else {
                    reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

        float sc0[4], sc1[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { sc0[nt] = 0.f; sc1[nt] = 0.f; }
        if (row_active && g0 < my_vis) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (!(keep & (1u << (nt * 8)))) continue;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                const int kb_row = nt * 8 + group;
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int koff = ki * 16 + t4 * 2;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_ik + kb_row * S_STRIDE + koff);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_ik + kb_row * S_STRIDE + koff + 8);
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
            const int vis_r = my_vis;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (!(keep & (1u << (nt * 8)))) continue;
                const int c = nt * 8 + t4 * 2;
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int g = g0 + c + e;
                    if (g >= vis_r) continue;
                    float val = (e ? sc1[nt] : sc0[nt]) + s_partial[qm][c + e];
                    if (step && g >= committed_g) {
                        const int dg = g - committed_g;
                        const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_dg2row[dg] : -1;
                        bool ok = (prow >= 0) && prov_index_k;
                        if (ok) ok = w43_step_visible(step, r, prow);
                        if (!ok) val = -1e30f;
                    }
                    scores[(size_t)lr * max_seq + g] = val;
                }
            }
        }
        __syncthreads();
    }
}

// Generic 4-warp radix threshold (same tie ordering as w22idx::radix_topk_thr_w22).
template <int NWARPS, class GetKey>
__device__ uint32_t radix_topk_thr_w43(int n, int k, int tid, int nth, int* sh,
                                       const GetKey& get) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int* wh = sh + warp * 256;
    uint32_t prefix = 0u, mask = 0u;
    int need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < NWARPS * 256; i += nth) sh[i] = 0;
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
        for (int b = tid; b < 256; b += nth) {
            int sum = 0;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) sum += sh[w * 256 + b];
            sh[b] = sum;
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

struct IndexBlockKey {
    const float* sc; int vis, nb;
    __device__ uint32_t operator()(int b) const {
        if (b == nb - 1) return 0xffffffffu;
        float mx = -3.402823466e+38f;
        int e = min(vis, (b + 1) * CANDIDATE_BLOCK_SIZE);
        for (int g = b * CANDIDATE_BLOCK_SIZE; g < e; ++g) mx = fmaxf(mx, sc[g]);
        return w22idx::f2ord_w22(mx);
    }
};

__device__ __forceinline__ int ordered_slot_w43(bool flag, int* warp_counts, int& count) {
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

__global__ void k_candidate_mask_fp4(const float* scores, uint8_t* cmask,
                                     int tile_rows, int r0, int max_seq,
                                     int start_pos, int ratio,
                                     const DeviceStepState* step,
                                     w22idx::W22Rows rows = {}) {
    int lr = blockIdx.x;
    if (lr >= tile_rows) return;
    int r = r0 + lr;
    int pos = step ? step->positions[r] : rows.pos(start_pos, r);
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    if (vis <= 0 || nb <= CANDIDATE_TOPK_BLOCKS) return;
    const float* sc = scores + (size_t)lr * max_seq;
    uint8_t* cm = cmask + (size_t)r * rows.pitch(max_seq);
    int tid = threadIdx.x;
    __shared__ int sh[4 * 256];
    IndexBlockKey bk{sc, vis, nb};
    uint32_t thr = radix_topk_thr_w43<4>(nb, CANDIDATE_TOPK_BLOCKS, tid, blockDim.x, sh, bk);
    __shared__ int cnt;
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int b = tid; b < nb; b += blockDim.x) if (bk(b) > thr) atomicAdd(&cnt, 1);
    __syncthreads();
    const int ng = cnt;
    int ties = 0;
    for (int base = 0; base < nb; base += blockDim.x) {
        const int b = base + tid;
        const uint32_t key = b < nb ? bk(b) : 0u;
        const int slot = ordered_slot_w43(b < nb && key == thr, sh, ties);
        if (b >= nb) continue;
        const bool sel = key > thr || (key == thr && ng + slot < CANDIDATE_TOPK_BLOCKS);
        cm[b] = sel ? 1 : 0;
    }
}

__global__ void k_fill_topk_visible_fp4(const DeviceStepState* __restrict__ step,
                                        int32_t* __restrict__ topk, int M,
                                        int ratio, int max_seq) {
    const int r = blockIdx.x;
    if (r >= M) return;
    int vis = (step->positions[r] + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t* out = topk + (size_t)r * INDEX_TOPK;
    for (int i = threadIdx.x; i < INDEX_TOPK; i += blockDim.x)
        out[i] = (i < vis) ? i : -1;
}

// Exact drop-in for select_index_rows on the decode path (scalar warp path;
// bit-identical FP32 scores). Includes the candidate mask at
// CANDIDATE_SOURCE_L and the fused top-K selection.
inline cudaError_t launch_index_scores_fp4_scalar_decode(
        const B* iq, const float* iw, const uint8_t* ik_nib,
        const uint8_t* ik_scale, const B* prov_index_k,
        float* scores, size_t /*score_words*/, uint8_t* candidate,
        int32_t* topk, int max_seq, int layer_id, int ratio, int start_pos,
        const DeviceStepState* step, int tile_rows, int mask_pitch,
        cudaStream_t s = nullptr, int grid_y_override = 0,
        int r0 = 0) {
    if (tile_rows <= 0) return cudaSuccess;
    const bool source = layer_id == CANDIDATE_SOURCE_L;
    const bool later = layer_id > CANDIDATE_SOURCE_L;
    w22idx::W22Rows wr{};
    wr.step = 1;
    wr.mask_pitch = mask_pitch;
    int grid_y = grid_y_override;
    if (grid_y <= 0) {
        static const int sms = []() {
            int dev = 0, n = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
                return n;
            return 48;
        }();
        const int target = (sms > 0 ? sms * 5 : 240) / std::max(1, tile_rows);
        grid_y = std::min(512, std::max(32, target));
    }
    const bool prune = later && ratio == 1 && max_seq > kCandidateLimit;
    if (prune)
        k_index_scores_fp4_decode<true, 8><<<dim3(tile_rows, grid_y), 128, 0, s>>>(
            iq, iw, ik_nib, ik_scale, prov_index_k, scores, tile_rows, r0,
            max_seq, start_pos, ratio, step, candidate, wr);
    else
        k_index_scores_fp4_decode<false, 8><<<dim3(tile_rows, grid_y), 128, 0, s>>>(
            iq, iw, ik_nib, ik_scale, prov_index_k, scores, tile_rows, r0,
            max_seq, start_pos, ratio, step, candidate, wr);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (source) {
        k_candidate_mask_fp4<<<tile_rows, 128, 0, s>>>(
            scores, candidate, tile_rows, r0, max_seq, start_pos, ratio, step, wr);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    w22idx::k_topk_row_w22<16><<<tile_rows, 512, 0, s>>>(
        scores, candidate, topk, tile_rows, r0, max_seq, start_pos, ratio,
        step, later ? 1 : 0, wr);
    return cudaGetLastError();
}

// Multi-slot variant (nslots <= 8) mirroring MsIdxTable (scalar path).
inline cudaError_t launch_index_scores_fp4_scalar_decode_ms(
        const Fp4IdxTable& tab, int total_rows, int max_seq, int layer_id,
        int ratio, int mask_pitch, cudaStream_t s = nullptr, int grid_y = 0) {
    if (total_rows <= 0) return cudaSuccess;
    const bool source = layer_id == CANDIDATE_SOURCE_L;
    const bool later = layer_id > CANDIDATE_SOURCE_L;
    w22idx::W22Rows wr{};
    wr.step = 1;
    wr.mask_pitch = mask_pitch;
    if (grid_y <= 0) {
        static const int sms = []() {
            int dev = 0, n = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
                return n;
            return 48;
        }();
        grid_y = std::min(512, std::max(32, (sms * 5) / std::max(1, total_rows)));
    }
    const bool prune = later && ratio == 1 && max_seq > kCandidateLimit;
    if (prune)
        k_index_scores_fp4_decode<true, 8, true><<<dim3(total_rows, grid_y), 128, 0, s>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            total_rows, 0, max_seq, 0, ratio, nullptr, nullptr, wr, tab);
    else
        k_index_scores_fp4_decode<false, 8, true><<<dim3(total_rows, grid_y), 128, 0, s>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            total_rows, 0, max_seq, 0, ratio, nullptr, nullptr, wr, tab);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (source) {
        for (int i = 0; i < tab.nslots; ++i) {
            const Fp4IdxSlot& q = tab.s[i];
            k_candidate_mask_fp4<<<q.rows, 128, 0, s>>>(
                q.scores, const_cast<uint8_t*>(q.cmask), q.rows, 0, max_seq, 0,
                ratio, q.step, wr);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
    }
    MsIdxTable mt{};
    mt.nslots = tab.nslots;
    for (int i = 0; i < tab.nslots; ++i) {
        const Fp4IdxSlot& src = tab.s[i];
        MsIdxSlot& d = mt.s[i];
        d.iq = src.iq; d.iw = src.iw; d.index_k = nullptr;
        d.prov_index_k = src.prov_index_k; d.scores = src.scores;
        d.cmask = src.cmask; d.topk = src.topk; d.step = src.step;
        d.rows = src.rows; d.row_begin = src.row_begin;
    }
    w22idx::k_topk_row_w22<16, true><<<total_rows, 512, 0, s>>>(
        nullptr, nullptr, nullptr, total_rows, 0, max_seq, 0, ratio,
        nullptr, later ? 1 : 0, wr, mt);
    return cudaGetLastError();
}

namespace detail_w43 {
inline int pick_rq_single(int rows) {
    int best_rq = 1, best_cost = 1 << 30, best_groups = 1 << 30;
    for (int rq = 1; rq <= 4; ++rq) {
        const int groups = (rows + rq - 1) / rq;
        const int cost = groups * rq;
        if (cost < best_cost || (cost == best_cost && groups < best_groups)) {
            best_cost = cost; best_groups = groups; best_rq = rq;
        }
    }
    return best_rq;
}
inline int pick_rq_ms(const Fp4IdxTable& tab) {
    int best_rq = 1, best_cost = 1 << 30, best_groups = 1 << 30;
    for (int rq = 1; rq <= 4; ++rq) {
        int cost = 0, groups = 0;
        for (int i = 0; i < tab.nslots; ++i) {
            const int g = (tab.s[i].rows + rq - 1) / rq;
            groups += g;
            cost += g * rq;
        }
        if (cost < best_cost || (cost == best_cost && groups < best_groups)) {
            best_cost = cost; best_groups = groups; best_rq = rq;
        }
    }
    return best_rq;
}
template <bool PRUNE, int RQ, bool MS>
inline cudaError_t launch_tc_one(dim3 grid, const B* iq, const float* iw,
        const uint8_t* nib, const uint8_t* scale, const B* prov, float* scores,
        int tile_rows, int r0, int max_seq, int start_pos, int ratio,
        const DeviceStepState* step, const uint8_t* cmask,
        const w22idx::W22Rows& wr, const Fp4IdxTable& tab, cudaStream_t s) {
    k_index_scores_fp4_tc<PRUNE, RQ, MS><<<grid, 256, 0, s>>>(
        iq, iw, nib, scale, prov, scores, tile_rows, r0, max_seq, start_pos,
        ratio, step, cmask, wr, tab);
    return cudaGetLastError();
}
template <bool MS>
inline cudaError_t launch_tc_rq(int rq, dim3 grid, const B* iq, const float* iw,
        const uint8_t* nib, const uint8_t* scale, const B* prov, float* scores,
        int tile_rows, int r0, int max_seq, int start_pos, int ratio,
        const DeviceStepState* step, const uint8_t* cmask, bool prune,
        const w22idx::W22Rows& wr, const Fp4IdxTable& tab, cudaStream_t s) {
    auto go = [&](auto rq_tag) {
        constexpr int RQ = decltype(rq_tag)::value;
        if (prune)
            return launch_tc_one<true, RQ, MS>(grid, iq, iw, nib, scale, prov, scores,
                tile_rows, r0, max_seq, start_pos, ratio, step, cmask, wr, tab, s);
        return launch_tc_one<false, RQ, MS>(grid, iq, iw, nib, scale, prov, scores,
            tile_rows, r0, max_seq, start_pos, ratio, step, cmask, wr, tab, s);
    };
    if (rq == 1) return go(std::integral_constant<int, 1>{});
    if (rq == 2) return go(std::integral_constant<int, 2>{});
    if (rq == 3) return go(std::integral_constant<int, 3>{});
    return go(std::integral_constant<int, 4>{});
}
}  // namespace detail_w43

// ---------------------------------------------------------------------------
// Wave 46: dynamic-row (water-filled) FP4 indexer scoring + top-K.
// Every packed row resolves (bank, local row) from device maps; one 64-thread
// CTA (2 warps = the two 16-head halves) owns one query row.
// ---------------------------------------------------------------------------
struct Fp4DynBankPtrs {
    const uint8_t* ik_nib[8] = {};
    const uint8_t* ik_scale[8] = {};
    const B* prov_index_k[8] = {};
};

// Wave 73-r38 (Cut 2A): Slot-grouped RQ=4 Dynamic FP4 Indexer Scoring (0-ULP exact!).
// Consumes packed int4 group descriptors {slot=bank, row0, nrows<=4, grow0} from
// k_union_plan_dyn so up to 4 sibling speculative rows of the same slot share ONE load
// + dequant of ik_nib + ik_scale (3-4x DRAM reduction on Staggered C=4 @ 15.5K; 0 spills).
template <bool PRUNE>
__global__ __launch_bounds__(256, 1)
void k_index_scores_fp4_tc_dyn_rq4(
        const B* __restrict__ iq_base, const float* __restrict__ iw_base,
        Fp4DynBankPtrs idx,
        float* __restrict__ scores_base,
        const DeviceStepState* __restrict__ steps,
        const int4* __restrict__ d_descs,
        const int32_t* __restrict__ d_ngroups,
        int max_seq, int ratio, int mask_pitch,
        const uint8_t* __restrict__ cmask_base) {
    const int grp = blockIdx.x;
    if (grp >= *d_ngroups) return;
    const int4 gd = d_descs[grp]; // x=bank, y=row0, z=nrows, w=grow0
    const int nrows = gd.z;
    if (nrows <= 0) return;

    const int bank = gd.x;
    const DeviceStepState* step = steps + bank;
    if (((step->start_pos + step->rows) / ratio) <= INDEX_TOPK) return;

    const uint8_t* ik_nib = idx.ik_nib[bank];
    const uint8_t* ik_scale = idx.ik_scale[bank];
    const B* prov_index_k = idx.prov_index_k[bank];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qm = warp >> 1;      // 0..3 row within group
    const int qhalf = warp & 1;    // 0..1 16-head half
    const int group = lane >> 2;
    const int t4 = lane & 3;

    const int sp = step->start_pos;
    const int committed_g = (ratio > 0) ? (sp / ratio) : 0x7fffffff;

    int max_vis = 0;
    int my_vis_rq[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < nrows) {
            const int pos = step->positions[gd.y + m];
            int v = (pos + 1) / ratio;
            if (v > max_seq) v = max_seq;
            if (v < 0) v = 0;
            my_vis_rq[m] = v;
            if (v > max_vis) max_vis = v;
        }
    }
    if (max_vis <= INDEX_TOPK || (int)blockIdx.y * 32 >= max_vis) return;

    const bool row_valid = (qm < nrows);
    const int lr = gd.y + qm;
    const int grow = gd.w + qm;
    const int my_vis = my_vis_rq[qm];
    const bool row_active = row_valid && (my_vis > INDEX_TOPK);

    __shared__ int s_dg2row[MAX_VERIFY_ROWS];
    for (int i = tid; i < MAX_VERIFY_ROWS; i += 256) s_dg2row[i] = -1;
    __syncthreads();
    {
        const int M_step = step->rows;
        for (int i = tid; i < M_step; i += 256) {
            const int pc = step->positions[i];
            if (ratio == 1 || (pc & 1) == 1) {
                const int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_dg2row[dg] = i;
            }
        }
    }
    __syncthreads();

    uint32_t a_reg[8][4];
    float w0 = 0.f, w1 = 0.f;
    const int h0 = qhalf * 16 + group;
    const int h1 = h0 + 8;
    if (row_active) {
        const B* iq_r = iq_base + (size_t)grow * INDEX_HEADS * INDEX_HEAD_DIM;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int koff = ki * 16 + t4 * 2;
            a_reg[ki][0] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h0 * INDEX_HEAD_DIM + koff));
            a_reg[ki][1] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h1 * INDEX_HEAD_DIM + koff));
            a_reg[ki][2] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h0 * INDEX_HEAD_DIM + koff + 8));
            a_reg[ki][3] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h1 * INDEX_HEAD_DIM + koff + 8));
        }
        w0 = iw_base[(size_t)grow * INDEX_HEADS + h0];
        w1 = iw_base[(size_t)grow * INDEX_HEADS + h1];
    }

    constexpr int S_STRIDE = 136;
    __shared__ __align__(16) B s_ik[32 * S_STRIDE];
    __shared__ float s_partial[4][32];

    const uint8_t* cmask = (cmask_base && row_valid) ? (cmask_base + (size_t)grow * mask_pitch) : nullptr;
    float* scores = row_valid ? (scores_base + (size_t)grow * max_seq) : nullptr;

    const int gr_dec = tid >> 3;
    const int part = tid & 7;
    const int step_g = (int)gridDim.y * 32;
    for (int g0 = (int)blockIdx.y * 32; g0 < max_vis; g0 += step_g) {
        unsigned keep = ~0u;
        if constexpr (PRUNE) {
            if (row_valid && my_vis > kCandidateLimit) {
                const int gk = g0 + lane;
                keep = __ballot_sync(~0u, gk < my_vis && cmask[gk / CANDIDATE_BLOCK_SIZE]);
            } else if (row_valid) {
                keep = ~0u;
            } else {
                keep = 0u;
            }
        }
        {
            const int gk = g0 + gr_dec;
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_ik + gr_dec * S_STRIDE + part * 16);
            if (gk >= max_vis) {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            } else if (gk < committed_g) {
                const uint2 nw = __ldg(reinterpret_cast<const uint2*>(
                    ik_nib + (size_t)gk * 64 + part * 8));
                const uint8_t sb = __ldg(ik_scale + (size_t)gk * 4 + (part >> 1));
                const float sc = ue8m0_to_float(sb);
                uint32_t h[8];
                asm("{.reg .b8 q0,q1,q2,q3; mov.b32 {q0,q1,q2,q3}, %4;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %3, q3;}"
                    : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(nw.x));
                asm("{.reg .b8 q0,q1,q2,q3; mov.b32 {q0,q1,q2,q3}, %4;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %3, q3;}"
                    : "=r"(h[4]), "=r"(h[5]), "=r"(h[6]), "=r"(h[7]) : "r"(nw.y));
                uint32_t packed[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
                    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
                    memcpy(&packed[i], &b, 4);
                }
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
            } else {
                const int dg = gk - committed_g;
                const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_dg2row[dg] : -1;
                if (prow >= 0 && prov_index_k) {
                    const B* src = prov_index_k + (size_t)prow * INDEX_HEAD_DIM + part * 16;
                    reinterpret_cast<uint4*>(dst)[0] = *reinterpret_cast<const uint4*>(src);
                    reinterpret_cast<uint4*>(dst)[1] = *reinterpret_cast<const uint4*>(src + 8);
                } else {
                    reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

        float sc0[4], sc1[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { sc0[nt] = 0.f; sc1[nt] = 0.f; }
        if (row_active && g0 < my_vis) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (!(keep & (1u << (nt * 8)))) continue;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                const int kb_row = nt * 8 + group;
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int koff = ki * 16 + t4 * 2;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_ik + kb_row * S_STRIDE + koff);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_ik + kb_row * S_STRIDE + koff + 8);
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
            const int vis_r = my_vis;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (!(keep & (1u << (nt * 8)))) continue;
                const int c = nt * 8 + t4 * 2;
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int g = g0 + c + e;
                    if (g >= vis_r) continue;
                    float val = (e ? sc1[nt] : sc0[nt]) + s_partial[qm][c + e];
                    if (g >= committed_g) {
                        const int dg = g - committed_g;
                        const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_dg2row[dg] : -1;
                        bool ok = (prow >= 0) && prov_index_k;
                        if (ok) ok = w43_step_visible(step, lr, prow);
                        if (!ok) val = -1e30f;
                    }
                    scores[g] = val;
                }
            }
        }
        __syncthreads();
    }
}

template <bool PRUNE>
__global__ __launch_bounds__(64)
void k_index_scores_fp4_tc_dyn(
        const B* __restrict__ iq_base, const float* __restrict__ iw_base,
        Fp4DynBankPtrs idx,
        float* __restrict__ scores_base,
        const DeviceStepState* __restrict__ steps,
        const int32_t* __restrict__ row_slot,
        const int32_t* __restrict__ row_local,
        int total_rows, int max_seq, int ratio, int mask_pitch,
        const uint8_t* __restrict__ cmask_base) {
    const int grow = blockIdx.x;
    if (grow >= total_rows) return;
    const int bank = row_slot[grow];
    const int lr = row_local[grow];
    const DeviceStepState* step = steps + bank;
    if (((step->start_pos + step->rows) / ratio) <= INDEX_TOPK) return;
    const B* iq = iq_base;
    const float* iw = iw_base;
    const uint8_t* ik_nib = idx.ik_nib[bank];
    const uint8_t* ik_scale = idx.ik_scale[bank];
    const B* prov_index_k = idx.prov_index_k[bank];
    float* scores = scores_base + (size_t)grow * max_seq;
    const uint8_t* cmask = cmask_base ? cmask_base + (size_t)grow * mask_pitch : nullptr;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qhalf = warp; // 0 or 1 (two 16-head halves)
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int sp = step->start_pos;
    const int committed_g = (step && ratio > 0) ? (sp / ratio) : 0x7fffffff;
    const int pos = step->positions[lr];
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    if (vis < 0) vis = 0;
    if (vis <= INDEX_TOPK || (int)blockIdx.y * 32 >= vis) return;

    __shared__ int s_dg2row[MAX_VERIFY_ROWS];
    for (int i = tid; i < MAX_VERIFY_ROWS; i += blockDim.x) s_dg2row[i] = -1;
    __syncthreads();
    {
        const int M_step = step->rows;
        for (int i = tid; i < M_step; i += blockDim.x) {
            const int pc = step->positions[i];
            if (ratio == 1 || (pc & 1) == 1) {
                const int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_dg2row[dg] = i;
            }
        }
    }
    __syncthreads();

    uint32_t a_reg[8][4];
    float w0 = 0.f, w1 = 0.f;
    const int h0 = qhalf * 16 + group;
    const int h1 = h0 + 8;
    {
        const B* iq_r = iq + (size_t)grow * INDEX_HEADS * INDEX_HEAD_DIM;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int koff = ki * 16 + t4 * 2;
            a_reg[ki][0] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h0 * INDEX_HEAD_DIM + koff));
            a_reg[ki][1] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h1 * INDEX_HEAD_DIM + koff));
            a_reg[ki][2] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h0 * INDEX_HEAD_DIM + koff + 8));
            a_reg[ki][3] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h1 * INDEX_HEAD_DIM + koff + 8));
        }
        w0 = iw[(size_t)grow * INDEX_HEADS + h0];
        w1 = iw[(size_t)grow * INDEX_HEADS + h1];
    }

    constexpr int S_STRIDE = 136;
    __shared__ __align__(16) B s_ik[32 * S_STRIDE];
    __shared__ float s_partial[4][32];

    const int part = tid & 7;      // 16-dim chunk within the 128-dim key
    const int step_g = (int)gridDim.y * 32;
    for (int g0 = (int)blockIdx.y * 32; g0 < vis; g0 += step_g) {
        unsigned keep = ~0u;
        if constexpr (PRUNE) {
            if (vis > kCandidateLimit) {
                const int gk = g0 + lane;
                keep = __ballot_sync(~0u, gk < vis &&
                    cmask[gk / CANDIDATE_BLOCK_SIZE]);
            } else {
                keep = ~0u;
            }
        }
        // Cooperative decode of 32 keys into s_ik[32][136] with 64 threads.
        for (int rep = 0; rep < 4; ++rep) {
            const int gr_dec = (tid >> 3) + rep * 8;
            const int gk = g0 + gr_dec;
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_ik + gr_dec * S_STRIDE + part * 16);
            if (gk >= vis) {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            } else if (gk < committed_g) {
                const uint2 nw = *reinterpret_cast<const uint2*>(
                    ik_nib + (size_t)gk * 64 + part * 8);
                const uint8_t sb = ik_scale[(size_t)gk * 4 + (part >> 1)];
                const float sc = ue8m0_to_float(sb);
                float v[16];
                uint32_t h[8];
                asm("{.reg .b8 q0,q1,q2,q3; mov.b32 {q0,q1,q2,q3}, %4;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %3, q3;}"
                    : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(nw.x));
                asm("{.reg .b8 q0,q1,q2,q3; mov.b32 {q0,q1,q2,q3}, %4;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %3, q3;}"
                    : "=r"(h[4]), "=r"(h[5]), "=r"(h[6]), "=r"(h[7]) : "r"(nw.y));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
                    v[2 * i] = f.x * sc;
                    v[2 * i + 1] = f.y * sc;
                }
                uint32_t packed[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    __nv_bfloat162 b = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
                    memcpy(&packed[i], &b, 4);
                }
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
            } else {
                const int dg = gk - committed_g;
                const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_dg2row[dg] : -1;
                if (prow >= 0 && prov_index_k) {
                    const B* src = prov_index_k + (size_t)prow * INDEX_HEAD_DIM + part * 16;
                    reinterpret_cast<uint4*>(dst)[0] = *reinterpret_cast<const uint4*>(src);
                    reinterpret_cast<uint4*>(dst)[1] = *reinterpret_cast<const uint4*>(src + 8);
                } else {
                    reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

        float sc0[4], sc1[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { sc0[nt] = 0.f; sc1[nt] = 0.f; }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (!(keep & (1u << (nt * 8)))) continue;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            const int kb_row = nt * 8 + group;
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int koff = ki * 16 + t4 * 2;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_ik + kb_row * S_STRIDE + koff);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_ik + kb_row * S_STRIDE + koff + 8);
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
                s_partial[0][nt * 8 + t4 * 2]     = c0;
                s_partial[0][nt * 8 + t4 * 2 + 1] = c1;
            }
        }
        __syncthreads();

        if (qhalf == 0 && group == 0) {
            const int vis_r = vis;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (!(keep & (1u << (nt * 8)))) continue;
                const int c = nt * 8 + t4 * 2;
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int g = g0 + c + e;
                    if (g >= vis_r) continue;
                    float val = (e ? sc1[nt] : sc0[nt]) + s_partial[0][c + e];
                    if (step && g >= committed_g) {
                        const int dg = g - committed_g;
                        const int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_dg2row[dg] : -1;
                        bool ok = (prow >= 0) && prov_index_k;
                        if (ok) ok = w43_step_visible(step, lr, prow);
                        if (!ok) val = -1e30f;
                    }
                    scores[g] = val;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void k_candidate_mask_fp4_dyn(
        const float* __restrict__ scores_base, uint8_t* __restrict__ cmask_base,
        const DeviceStepState* __restrict__ steps,
        const int32_t* __restrict__ row_slot,
        const int32_t* __restrict__ row_local,
        int total_rows, int max_seq, int ratio, int mask_pitch) {
    const int grow = blockIdx.x;
    if (grow >= total_rows) return;
    const int bank = row_slot[grow];
    const int lr = row_local[grow];
    const DeviceStepState* step = steps + bank;
    const int pos = step->positions[lr];
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    const int nb = (vis + CANDIDATE_BLOCK_SIZE - 1) / CANDIDATE_BLOCK_SIZE;
    if (vis <= 0 || nb <= CANDIDATE_TOPK_BLOCKS) return;
    const float* sc = scores_base + (size_t)grow * max_seq;
    uint8_t* cm = cmask_base + (size_t)grow * mask_pitch;
    const int tid = threadIdx.x;
    __shared__ int sh[4 * 256];
    IndexBlockKey bk{sc, vis, nb};
    uint32_t thr = radix_topk_thr_w43<4>(nb, CANDIDATE_TOPK_BLOCKS, tid, blockDim.x, sh, bk);
    __shared__ int cnt;
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int b = tid; b < nb; b += blockDim.x) if (bk(b) > thr) atomicAdd(&cnt, 1);
    __syncthreads();
    const int ng = cnt;
    int ties = 0;
    for (int base = 0; base < nb; base += blockDim.x) {
        const int b = base + tid;
        const uint32_t key = b < nb ? bk(b) : 0u;
        const int slot = ordered_slot_w43(b < nb && key == thr, sh, ties);
        if (b >= nb) continue;
        const bool sel = key > thr || (key == thr && ng + slot < CANDIDATE_TOPK_BLOCKS);
        cm[b] = sel ? 1 : 0;
    }
}

template <int NWARPS = 16>
__global__ void k_topk_row_fp4_dyn(
        const float* __restrict__ scores_base,
        const uint8_t* __restrict__ cmask_base,
        int32_t* __restrict__ topk_base,
        const DeviceStepState* __restrict__ steps,
        const int32_t* __restrict__ row_slot,
        const int32_t* __restrict__ row_local,
        int total_rows, int max_seq, int ratio, int use_mask, int mask_pitch) {
    static_assert(NWARPS == 8 || NWARPS == 16 || NWARPS == 32);
    constexpr int NTH = NWARPS * 32;
    const int grow = blockIdx.x;
    if (grow >= total_rows) return;
    const int bank = row_slot[grow];
    const int lr = row_local[grow];
    const DeviceStepState* step = steps + bank;
    const int pos = step->positions[lr];
    int vis = (pos + 1) / ratio;
    if (vis > max_seq) vis = max_seq;
    int32_t* out = topk_base + (size_t)grow * INDEX_TOPK;
    const int tid = threadIdx.x;
    if (vis <= INDEX_TOPK) {
        for (int i = tid; i < INDEX_TOPK; i += NTH)
            out[i] = (i < vis) ? i : -1;
        return;
    }
    const bool eff_mask = (use_mask != 0) && (vis > w22idx::W22_CANDIDATE_LIMIT);
    const float* sc = scores_base + (size_t)grow * max_seq;
    const uint8_t* cm = cmask_base + (size_t)grow * mask_pitch;
    __shared__ int hist[NWARPS * 256];
    w22idx::W22ScoreKey key{sc, cm, eff_mask};
    if (tid == 0) hist[255] = 0;
    __syncthreads();
    int local = 0;
    for (int g = tid; g < vis; g += NTH) if (key(g) != 0u) ++local;
    if (local) atomicAdd(&hist[255], local);
    __syncthreads();
    int valid = hist[255];
    __syncthreads();
    int k = valid < INDEX_TOPK ? valid : INDEX_TOPK;
    if (k <= 0) {
        for (int i = tid; i < INDEX_TOPK; i += NTH) out[i] = -1;
        return;
    }
    uint32_t thr = w22idx::radix_topk_thr_w22<NWARPS>(vis, k, tid, NTH, hist, key);
    int filled = 0;
    for (int pass = 0; pass < 2 && filled < k; ++pass) {
        for (int base = 0; base < vis && filled < k; base += NTH) {
            const int g = base + tid;
            const uint32_t score = g < vis ? key(g) : 0u;
            const bool selected = g < vis && (pass == 0 ? score > thr : score == thr);
            const int slot = w22idx::ordered_slot_w22<NWARPS>(selected, hist, filled);
            if (selected && slot < k) out[slot] = g;
        }
    }
    filled = min(filled, k);
    for (int i = filled + tid; i < INDEX_TOPK; i += NTH) out[i] = -1;
}

inline cudaError_t launch_index_scores_fp4_decode_dyn(
        const B* iq_base, const float* iw_base,
        const Fp4DynBankPtrs& idx,
        float* scores_base, uint8_t* cmask_base, int32_t* topk_base,
        const DeviceStepState* steps, const int32_t* row_slot,
        const int32_t* row_local, int total_rows, int max_seq, int layer_id,
        int ratio, int mask_pitch, cudaStream_t s = nullptr, int grid_y = 0) {
    if (total_rows <= 0) return cudaSuccess;
    const bool source = layer_id == CANDIDATE_SOURCE_L;
    const bool later = layer_id > CANDIDATE_SOURCE_L;
    if (grid_y <= 0) {
        static const int sms = []() {
            int dev = 0, n = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
                return n;
            return 48;
        }();
        grid_y = std::min(512, std::max(16, (sms * 6) / std::max(1, total_rows)));
    }
    const bool prune = later && ratio == 1 && max_seq > kCandidateLimit;
    if (prune)
        k_index_scores_fp4_tc_dyn<true><<<dim3(total_rows, grid_y), 64, 0, s>>>(
            iq_base, iw_base, idx, scores_base, steps, row_slot, row_local,
            total_rows, max_seq, ratio, mask_pitch, cmask_base);
    else
        k_index_scores_fp4_tc_dyn<false><<<dim3(total_rows, grid_y), 64, 0, s>>>(
            iq_base, iw_base, idx, scores_base, steps, row_slot, row_local,
            total_rows, max_seq, ratio, mask_pitch, cmask_base);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (source) {
        k_candidate_mask_fp4_dyn<<<total_rows, 128, 0, s>>>(
            scores_base, cmask_base, steps, row_slot, row_local,
            total_rows, max_seq, ratio, mask_pitch);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    k_topk_row_fp4_dyn<16><<<total_rows, 512, 0, s>>>(
        scores_base, cmask_base, topk_base, steps, row_slot, row_local,
        total_rows, max_seq, ratio, later ? 1 : 0, mask_pitch);
    return cudaGetLastError();
}

// Fast tensor-core FP4-reading indexer scoring + top-K (single slot).
inline cudaError_t launch_index_scores_fp4_decode(
        const B* iq, const float* iw, const uint8_t* ik_nib,
        const uint8_t* ik_scale, const B* prov_index_k,
        float* scores, size_t /*score_words*/, uint8_t* candidate,
        int32_t* topk, int max_seq, int layer_id, int ratio, int start_pos,
        const DeviceStepState* step, int tile_rows, int mask_pitch,
        cudaStream_t s = nullptr, int grid_y_override = 0,
        int r0 = 0, int rq_override = 0) {
    if (tile_rows <= 0) return cudaSuccess;
    const bool source = layer_id == CANDIDATE_SOURCE_L;
    const bool later = layer_id > CANDIDATE_SOURCE_L;
    w22idx::W22Rows wr{};
    wr.step = 1;
    wr.mask_pitch = mask_pitch;
    const int rq = rq_override ? rq_override : detail_w43::pick_rq_single(tile_rows);
    int grid_y = grid_y_override;
    if (grid_y <= 0) {
        static const int sms = []() {
            int dev = 0, n = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
                return n;
            return 48;
        }();
        const int groups = (tile_rows + rq - 1) / rq;
        grid_y = std::min(512, std::max(16, (sms * 6) / std::max(1, groups)));
    }
    const bool prune = later && ratio == 1 && max_seq > kCandidateLimit;
    Fp4IdxTable dummy{};
    cudaError_t e = detail_w43::launch_tc_rq<false>(
        rq, dim3((tile_rows + rq - 1) / rq, grid_y), iq, iw, ik_nib, ik_scale,
        prov_index_k, scores, tile_rows, r0, max_seq, start_pos, ratio, step,
        candidate, prune, wr, dummy, s);
    if (e != cudaSuccess) return e;
    if (source) {
        k_candidate_mask_fp4<<<tile_rows, 128, 0, s>>>(
            scores, candidate, tile_rows, r0, max_seq, start_pos, ratio, step, wr);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    w22idx::k_topk_row_w22<16><<<tile_rows, 512, 0, s>>>(
        scores, candidate, topk, tile_rows, r0, max_seq, start_pos, ratio,
        step, later ? 1 : 0, wr);
    return cudaGetLastError();
}

// Fast tensor-core FP4-reading indexer scoring + top-K (multi-slot).
inline cudaError_t launch_index_scores_fp4_decode_ms(
        const Fp4IdxTable& tab, int total_rows, int max_seq, int layer_id,
        int ratio, int mask_pitch, cudaStream_t s = nullptr, int grid_y = 0,
        int rq_override = 0) {
    if (total_rows <= 0) return cudaSuccess;
    const bool source = layer_id == CANDIDATE_SOURCE_L;
    const bool later = layer_id > CANDIDATE_SOURCE_L;
    w22idx::W22Rows wr{};
    wr.step = 1;
    wr.mask_pitch = mask_pitch;
    const int rq = rq_override ? rq_override : detail_w43::pick_rq_ms(tab);
    int max_groups = 1;
    for (int i = 0; i < tab.nslots; ++i)
        max_groups = std::max(max_groups, (tab.s[i].rows + rq - 1) / rq);
    if (grid_y <= 0) {
        static const int sms = []() {
            int dev = 0, n = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
                return n;
            return 48;
        }();
        grid_y = std::min(512, std::max(16, (sms * 6) / std::max(1, max_groups * std::max(1, tab.nslots))));
    }
    const bool prune = later && ratio == 1 && max_seq > kCandidateLimit;
    cudaError_t e = detail_w43::launch_tc_rq<true>(
        rq, dim3(max_groups, grid_y, tab.nslots),
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        total_rows, 0, max_seq, 0, ratio, nullptr, nullptr, prune, wr, tab, s);
    if (e != cudaSuccess) return e;
    if (source) {
        for (int i = 0; i < tab.nslots; ++i) {
            const Fp4IdxSlot& q = tab.s[i];
            k_candidate_mask_fp4<<<q.rows, 128, 0, s>>>(
                q.scores, const_cast<uint8_t*>(q.cmask), q.rows, 0, max_seq, 0,
                ratio, q.step, wr);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
    }
    MsIdxTable mt{};
    mt.nslots = tab.nslots;
    for (int i = 0; i < tab.nslots; ++i) {
        const Fp4IdxSlot& src = tab.s[i];
        MsIdxSlot& d = mt.s[i];
        d.iq = src.iq; d.iw = src.iw; d.index_k = nullptr;
        d.prov_index_k = src.prov_index_k; d.scores = src.scores;
        d.cmask = src.cmask; d.topk = src.topk; d.step = src.step;
        d.rows = src.rows; d.row_begin = src.row_begin;
    }
    w22idx::k_topk_row_w22<16, true><<<total_rows, 512, 0, s>>>(
        nullptr, nullptr, nullptr, total_rows, 0, max_seq, 0, ratio,
        nullptr, later ? 1 : 0, wr, mt);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 3. Fused FP4-reading sparse attention (split + merge)
// ---------------------------------------------------------------------------
struct Fp4SparseTable {
    const B *q[8] = {}, *ring[8] = {}, *prov_win[8] = {}, *prov_comp[8] = {};
    const uint8_t *comp_nib[8] = {}, *comp_scale[8] = {};
    const int32_t *topk[8] = {};
    const DeviceStepState *step[8] = {};
    float *pm[8] = {}, *pl[8] = {}, *pacc[8] = {};
    B *out_bf16[8] = {};
    uint8_t *fp8[8] = {}, *scale[8] = {};
    int row_begin[8] = {}, rows[8] = {}, start_pos[8] = {};
    int nslots = 0, total_rows = 0, M_total = 0;
};

template <int SP, bool RopeQ = false, bool MS = false>
__global__ void k_sparse_attn_split_fp4(const B* q, const B* ring, const B* cat,
                                        const B* prov_win_kv,
                                        const uint8_t* comp_nib, const uint8_t* comp_scale,
                                        const B* prov_comp_kv,
                                        const int32_t* topk, const float* sink,
                                        int M, int heads, int start_pos, int ratio,
                                        const DeviceStepState* step,
                                        float* pm, float* pl, float* pacc,
                                        const float* freq, const Fp4SparseTable ms = {}) {
    (void)sink;
    const int row_g = blockIdx.x;
    int lr = row_g;
    const B* q_v = q; const B* ring_v = ring; const B* prov_win_v = prov_win_kv;
    const uint8_t* nib_v = comp_nib; const uint8_t* scale_v = comp_scale;
    const B* prov_comp_v = prov_comp_kv;
    const int32_t* topk_v = topk;
    const DeviceStepState* step_v = step;
    float* pm_v = pm; float* pl_v = pl; float* pacc_v = pacc;
    int start_pos_v = start_pos;
    if constexpr (MS) {
        int sl = 0;
        while (sl + 1 < ms.nslots && row_g >= ms.row_begin[sl + 1]) ++sl;
        lr = row_g - ms.row_begin[sl];
        q_v = ms.q[sl]; ring_v = ms.ring[sl]; prov_win_v = ms.prov_win[sl];
        nib_v = ms.comp_nib[sl]; scale_v = ms.comp_scale[sl];
        prov_comp_v = ms.prov_comp[sl]; topk_v = ms.topk[sl];
        step_v = ms.step[sl]; pm_v = ms.pm[sl]; pl_v = ms.pl[sl]; pacc_v = ms.pacc[sl];
        start_pos_v = ms.start_pos[sl];
        M = ms.rows[sl];
    }
    static_assert(MAX_VERIFY_ROWS <= 128 && HEAD_DIM == 512);
    static_assert((WINDOW_SIZE + INDEX_TOPK) % (2 * SP) == 0);
    const int head = blockIdx.y;
    const int slice = blockIdx.z;
    const int lane = threadIdx.x;
    const int sp = step_v ? step_v->start_pos : start_pos_v;
    const int pos = step_v ? step_v->positions[lr] : start_pos_v + lr;
    const int committed_g = (step_v && ratio > 0) ? (sp / ratio) : 0x7fffffff;
    const float scale = rsqrtf(512.0f);
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;

    __shared__ int s_g2row[MAX_VERIFY_ROWS];
    __shared__ int s_prov[MAX_VERIFY_ROWS];
    const int ring_n = max(0, min(sp - lo, WINDOW_SIZE));
    int wcount = max(0, min(WINDOW_SIZE, pos - lo + 1));
    if (step_v) {
        for (int i = lane; i < MAX_VERIFY_ROWS; i += 32) s_g2row[i] = -1;
        __syncwarp();
        int visible_rows = 0;
        for (int base = 0; base < M; base += 32) {
            const int i = base + lane;
            const bool active = i < M && w43_step_visible(step_v, lr, i);
            const int pc = active ? step_v->positions[i] : -1;
            const bool visible = active && pc >= lo && pc <= pos;
            const unsigned mask = __ballot_sync(0xffffffffu, visible);
            if (visible) s_prov[visible_rows + __popc(mask & ((1u << lane) - 1u))] = i;
            visible_rows += __popc(mask);
            if (active && (ratio == 1 || (pc & 1))) {
                int dg = (pc / ratio) - committed_g;
                if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = i;
            }
        }
        wcount = min(WINDOW_SIZE, ring_n + visible_rows);
        __syncwarp();
    }
    const int32_t* tk = topk_v + (size_t)lr * INDEX_TOPK;
    auto resolve_window = [&](int j) -> const B* {
        const int p = lo + j;
        if (!step_v) return cat + (size_t)(p < sp ? p & (WINDOW_SIZE - 1) : WINDOW_SIZE + (p - sp)) * HEAD_DIM;
        return j < ring_n ? ring_v + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM
                          : prov_win_v + (size_t)s_prov[j - ring_n] * HEAD_DIM;
    };
    auto resolve_comp = [&](int g, const B*& bf, int& fp4) {
        bf = nullptr; fp4 = -1;
        if (!step_v || g < committed_g) { fp4 = g; return; }
        int dg = g - committed_g;
        int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
        if (prow >= 0 && prov_comp_v) bf = prov_comp_v + (size_t)prow * HEAD_DIM;
        else fp4 = 0;
    };

    constexpr int max_keys = (WINDOW_SIZE + INDEX_TOPK) / SP;
    __shared__ const B* keys_bf[max_keys];
    __shared__ int keys_fp4[max_keys];
    for (int t = lane; t < max_keys; t += 32) {
        int j = slice + t * SP;
        int g = j >= wcount && j < wcount + INDEX_TOPK ? tk[j - wcount] : -1;
        keys_bf[t] = nullptr;
        keys_fp4[t] = -1;
        if (j < wcount) {
            keys_bf[t] = resolve_window(j);
        } else if (g >= 0) {
            const B* bf = nullptr; int fp4 = -1;
            resolve_comp(g, bf, fp4);
            keys_bf[t] = bf; keys_fp4[t] = fp4;
        }
    }
    __syncwarp();

    float qv[16], acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { qv[j] = 0.f; acc[j] = 0.f; }
    const B* qptr = q_v + ((size_t)lr * heads + head) * HEAD_DIM + lane * 16;
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qptr + j);
        float2 f = __bfloat1622float2(b);
        qv[j] = f.x; qv[j + 1] = f.y;
    }
    if constexpr (RopeQ) {
        if (lane >= 28) {
            const float* t = freq + (size_t)pos * 64;
            const int base_i = (lane - 28) * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int j = 2 * k;
                const auto z = nsa_detail::rope_pair(
                    qv[j], qv[j + 1], t[2 * (base_i + k)], t[2 * (base_i + k) + 1], false);
                const float2 f = __bfloat1622float2(z);
                qv[j] = f.x; qv[j + 1] = f.y;
            }
        }
    }
    float m = -1e30f, l = 0.f;

    auto fetch_bf16 = [](const B* ptr, float (&values)[16]) {
        __nv_bfloat162 pairs[8];
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        unsigned u[8];
        asm("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]),
              "=r"(u[4]), "=r"(u[5]), "=r"(u[6]), "=r"(u[7]) : "l"(ptr));
        memcpy(pairs, u, sizeof(u));
#else
        memcpy(pairs, ptr, sizeof(pairs));
#endif
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __bfloat1622float2(pairs[i]);
            values[2 * i] = f.x;
            values[2 * i + 1] = f.y;
        }
    };
    auto fetch_any = [&](int idx, float (&values)[16]) {
        if (keys_fp4[idx] >= 0) {
            const int g = keys_fp4[idx];
            const uint2 nw = *reinterpret_cast<const uint2*>(nib_v + (size_t)g * 256 + lane * 8);
            const uint8_t sb = scale_v[(size_t)g * 32 + lane];
            decode_comp16(nw, e4m3_to_float(sb), values);
        } else {
            fetch_bf16(keys_bf[idx] + lane * 16, values);
        }
    };

    #pragma unroll 1
    for (int j = 0; j < max_keys; j += 2) {
        int j2 = j + 1;
        if (keys_bf[j] == nullptr && keys_fp4[j] < 0) break;
        bool has2 = (j2 < max_keys) && (keys_bf[j2] != nullptr || keys_fp4[j2] >= 0);
        float kv0[16], kv1[16];
        fetch_any(j, kv0);
        if (has2) fetch_any(j2, kv1);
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
                p0[g] += o0; p1[g] += o1;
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

    size_t pidx = ((size_t)lr * heads + head) * SP + slice;
    if (lane == 0) {
        pm_v[pidx] = m;
        pl_v[pidx] = l;
    }
    float* pa = pacc_v + pidx * HEAD_DIM + lane * 16;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
    #pragma unroll
    for (int e = 0; e < 16; e += 8) {
        asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                     :: "l"(pa + e), "f"(acc[e]), "f"(acc[e+1]), "f"(acc[e+2]), "f"(acc[e+3]),
                        "f"(acc[e+4]), "f"(acc[e+5]), "f"(acc[e+6]), "f"(acc[e+7]) : "memory");
    }
#else
    memcpy(pa, acc, sizeof(acc));
#endif
}



// Wave 65-B: inline low-register E2M1->BF16 decode eliminates __noinline__ CALL + 32B stack
// while keeping REG=80 under __launch_bounds__(256, 3) (0 bit diffs).
__device__ __forceinline__ void decode_comp_key_bf16(const uint8_t* __restrict__ nib,
                                                     const uint8_t* __restrict__ scale,
                                                     int g, int lane, uint4& out0, uint4& out1) {
    const uint2 nw = *reinterpret_cast<const uint2*>(nib + (size_t)g * 256 + lane * 8);
    const float sc = e4m3_to_float(scale[(size_t)g * 32 + lane]);
    auto cvt4 = [&](uint32_t word) -> uint4 {
        uint32_t h0, h1, h2, h3;
        asm("{.reg .b8 q0,q1,q2,q3; mov.b32 {q0,q1,q2,q3}, %4;\n\t"
            "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
            "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
            "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
            "cvt.rn.f16x2.e2m1x2 %3, q3;}"
            : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(word));
        auto pack = [&](uint32_t hr) -> uint32_t {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
            __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
            uint32_t u; memcpy(&u, &b, 4); return u;
        };
        return make_uint4(pack(h0), pack(h1), pack(h2), pack(h3));
    };
    out0 = cvt4(nw.x);
    out1 = cvt4(nw.y);
}

// Shared-head FP4 sparse attention: one CTA (16 warps = 512 threads) owns one
// (row, slice) and all 16 heads. Each 16-key tile is decoded ONCE into
// conflict-free transposed shared memory s_kv[key][jj*32 + lane] (32 KiB) and
// then every head warp replays the exact k_sparse_attn_split arithmetic order,
// so pm/pl/pacc and outputs remain bit-identical to the BF16 path while the
// FP4 decode and KV reads are amortized over all heads.
template <int SP, bool RopeQ = false, bool MS = false>
__global__ __launch_bounds__(256, 3)
void k_sparse_attn_split_fp4_sh(const B* q, const B* ring, const B* cat,
                                const B* prov_win_kv,
                                const uint8_t* comp_nib, const uint8_t* comp_scale,
                                const B* prov_comp_kv,
                                const int32_t* topk, const float* sink,
                                int M, int heads, int start_pos, int ratio,
                                const DeviceStepState* step,
                                float* pm, float* pl, float* pacc,
                                const float* freq, const __grid_constant__ Fp4SparseTable ms = {}) {
    (void)sink;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_g = blockIdx.x;
    int lr = row_g;
    const B* q_v = q; const B* ring_v = ring; const B* prov_win_v = prov_win_kv;
    const uint8_t* nib_v = comp_nib; const uint8_t* scale_v = comp_scale;
    const B* prov_comp_v = prov_comp_kv;
    const int32_t* topk_v = topk;
    const DeviceStepState* step_v = step;
    float* pm_v = pm; float* pl_v = pl; float* pacc_v = pacc;
    int start_pos_v = start_pos;
    if constexpr (MS) {
        int sl = 0;
        while (sl + 1 < ms.nslots && row_g >= ms.row_begin[sl + 1]) ++sl;
        lr = row_g - ms.row_begin[sl];
        q_v = ms.q[sl]; ring_v = ms.ring[sl]; prov_win_v = ms.prov_win[sl];
        nib_v = ms.comp_nib[sl]; scale_v = ms.comp_scale[sl];
        prov_comp_v = ms.prov_comp[sl]; topk_v = ms.topk[sl];
        step_v = ms.step[sl]; pm_v = ms.pm[sl]; pl_v = ms.pl[sl]; pacc_v = ms.pacc[sl];
        start_pos_v = ms.start_pos[sl];
        M = ms.rows[sl];
    }
    static_assert(MAX_VERIFY_ROWS <= 128 && HEAD_DIM == 512);
    static_assert((WINDOW_SIZE + INDEX_TOPK) % (2 * SP) == 0);
    const int slice = blockIdx.y;
    const int head = (int)blockIdx.z * 8 + warp;
    const bool head_active = head < heads;
    const int sp = step_v ? step_v->start_pos : start_pos_v;
    const int pos = step_v ? step_v->positions[lr] : start_pos_v + lr;
    const int committed_g = (step_v && ratio > 0) ? (sp / ratio) : 0x7fffffff;
    const float scale = rsqrtf(512.0f);
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;

    __shared__ int s_g2row[MAX_VERIFY_ROWS];
    __shared__ int s_prov[MAX_VERIFY_ROWS];
    constexpr int max_keys = (WINDOW_SIZE + INDEX_TOPK) / SP;
    __shared__ const B* keys_bf[max_keys];
    __shared__ int keys_fp4[max_keys];
    __shared__ int s_nkeys;
    const int ring_n = max(0, min(sp - lo, WINDOW_SIZE));
    int wcount = max(0, min(WINDOW_SIZE, pos - lo + 1));
    if (warp == 0) {
        if (step_v) {
            for (int i = lane; i < MAX_VERIFY_ROWS; i += 32) s_g2row[i] = -1;
            __syncwarp();
            int visible_rows = 0;
            for (int base = 0; base < M; base += 32) {
                const int i = base + lane;
                const bool active = i < M && w43_step_visible(step_v, lr, i);
                const int pc = active ? step_v->positions[i] : -1;
                const bool visible = active && pc >= lo && pc <= pos;
                const unsigned mask = __ballot_sync(0xffffffffu, visible);
                if (visible) s_prov[visible_rows + __popc(mask & ((1u << lane) - 1u))] = i;
                visible_rows += __popc(mask);
                if (active && (ratio == 1 || (pc & 1))) {
                    int dg = (pc / ratio) - committed_g;
                    if (dg >= 0 && dg < MAX_VERIFY_ROWS) s_g2row[dg] = i;
                }
            }
            wcount = min(WINDOW_SIZE, ring_n + visible_rows);
            __syncwarp();
        }
        const int32_t* tk = topk_v + (size_t)lr * INDEX_TOPK;
        for (int t = lane; t < max_keys; t += 32) {
            int j = slice + t * SP;
            int g = (j >= wcount && j < wcount + INDEX_TOPK) ? tk[j - wcount] : -1;
            const B* bf = nullptr;
            int fp4 = -1;
            if (j < wcount) {
                const int p = lo + j;
                if (!step_v)
                    bf = cat + (size_t)(p < sp ? p & (WINDOW_SIZE - 1) : WINDOW_SIZE + (p - sp)) * HEAD_DIM;
                else
                    bf = (j < ring_n) ? (ring_v + (size_t)(p & (WINDOW_SIZE - 1)) * HEAD_DIM)
                                      : (prov_win_v + (size_t)s_prov[j - ring_n] * HEAD_DIM);
            } else if (g >= 0) {
                if (!step_v || g < committed_g) {
                    fp4 = g;
                } else {
                    int dg = g - committed_g;
                    int prow = (dg >= 0 && dg < MAX_VERIFY_ROWS) ? s_g2row[dg] : -1;
                    if (prow >= 0 && prov_comp_v) bf = prov_comp_v + (size_t)prow * HEAD_DIM;
                    else fp4 = 0;
                }
            }
            keys_bf[t] = bf;
            keys_fp4[t] = fp4;
        }
        __syncwarp();
        if (lane == 0) {
            int n = 0;
            for (int t = 0; t < max_keys; ++t) {
                if (keys_bf[t] == nullptr && keys_fp4[t] < 0) break;
                ++n;
            }
            s_nkeys = n;
        }
    }
    __syncthreads();
    const int nkeys = s_nkeys;

    float qv[16], acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { qv[j] = 0.f; acc[j] = 0.f; }
    if (head_active) {
        const B* qptr = q_v + ((size_t)lr * heads + head) * HEAD_DIM + lane * 16;
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qptr + j);
            float2 f = __bfloat1622float2(b);
            qv[j] = f.x; qv[j + 1] = f.y;
        }
        if constexpr (RopeQ) {
            if (lane >= 28) {
                const float* t = freq + (size_t)pos * 64;
                const int base_i = (lane - 28) * 8;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int j = 2 * k;
                    const auto z = nsa_detail::rope_pair(
                        qv[j], qv[j + 1], t[2 * (base_i + k)], t[2 * (base_i + k) + 1], false);
                    const float2 f = __bfloat1622float2(z);
                    qv[j] = f.x; qv[j + 1] = f.y;
                }
            }
        }
    }
    float m = -1e30f, l = 0.f;

    __shared__ __align__(16) uint4 s_kv[16][2][32]; // [key][chunk][lane] = 16 keys x 1 KiB
    auto decode_key_to_shared = [&](int slot, int t) {
        if (keys_fp4[t] >= 0) {
            uint4 a, b;
            decode_comp_key_bf16(nib_v, scale_v, keys_fp4[t], lane, a, b);
            s_kv[slot][0][lane] = a;
            s_kv[slot][1][lane] = b;
        } else {
            const B* ptr = keys_bf[t] + lane * 16;
            uint4 a, b;
            memcpy(&a, ptr, 16);
            memcpy(&b, ptr + 8, 16);
            s_kv[slot][0][lane] = a;
            s_kv[slot][1][lane] = b;
        }
    };

    #pragma unroll 1
    for (int t0 = 0; t0 < nkeys; t0 += 16) {
        #pragma unroll
        for (int kk = warp; kk < 16; kk += 8)
            if (t0 + kk < nkeys) decode_key_to_shared(kk, t0 + kk);
        __syncthreads();
        // Wave 65-B: k+1 tile lookahead L2 prefetch during head compute (-410..-451 us/40L at M=48).
        if (t0 + 16 < nkeys) {
            #pragma unroll
            for (int kk = warp; kk < 16; kk += 8) {
                const int tn = t0 + 16 + kk;
                if (tn < nkeys) {
                    const int gn = keys_fp4[tn];
                    if (gn >= 0) {
                        if (lane == 0 || lane == 16)
                            asm volatile("prefetch.global.L2 [%0];" :: "l"(nib_v + (size_t)gn * 256 + lane * 8));
                        else if (lane == 1)
                            asm volatile("prefetch.global.L2 [%0];" :: "l"(scale_v + (size_t)gn * 32));
                    } else if (keys_bf[tn] != nullptr && (lane & 3) == 0) {
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(keys_bf[tn] + lane * 16));
                    }
                }
            }
        }
        if (head_active) {
            const int ntile = min(16, nkeys - t0);
            #pragma unroll 1
            for (int slot = 0; slot < ntile; ++slot) {
                float kv[16];
                {
                    uint4 a0 = s_kv[slot][0][lane];
                    uint4 a1 = s_kv[slot][1][lane];
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(p0[i]);
                        kv[2 * i] = f.x; kv[2 * i + 1] = f.y;
                        float2 g2 = __bfloat1622float2(p1[i]);
                        kv[8 + 2 * i] = g2.x; kv[9 + 2 * i] = g2.y;
                    }
                }
                float p[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        int jj = g * 4 + e;
                        p[g] += qv[jj] * kv[jj];
                    }
                }
                #pragma unroll
                for (int b = 4; b >= 0; --b) {
                    int off = 1 << b;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g)
                        p[g] += __shfl_xor_sync(0xffffffffu, p[g], off);
                }
                p[0] += p[2]; p[1] += p[3]; p[0] += p[1];
                float sc = __shfl_sync(0xffffffffu, p[0], 0) * scale;
                if (sc > m) {
                    float a = expf(m - sc);
                    l = l * a + 1.f;
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) acc[e] = acc[e] * a + kv[e];
                    m = sc;
                } else {
                    float b = expf(sc - m);
                    l += b;
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) acc[e] += b * kv[e];
                }
            }
        }
        __syncthreads();
    }

    if (head_active) {
        size_t pidx = ((size_t)lr * heads + head) * SP + slice;
        if (lane == 0) {
            pm_v[pidx] = m;
            pl_v[pidx] = l;
        }
        float* pa = pacc_v + pidx * HEAD_DIM + lane * 16;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
        #pragma unroll
        for (int e = 0; e < 16; e += 8) {
            asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                         :: "l"(pa + e), "f"(acc[e]), "f"(acc[e+1]), "f"(acc[e+2]), "f"(acc[e+3]),
                            "f"(acc[e+4]), "f"(acc[e+5]), "f"(acc[e+6]), "f"(acc[e+7]) : "memory");
        }
#else
        memcpy(pa, acc, sizeof(acc));
#endif
    }
}

template <int SP, bool MS = false>
__global__ void k_sparse_attn_merge_w43(const float* pm, const float* pl,
                                        const float* pacc, const float* sink,
                                        B* out, int M, int heads,
                                        const Fp4SparseTable mst = {}) {
    (void)M;
    const int row_g = blockIdx.x / heads;
    const int head = blockIdx.x - row_g * heads;
    int row = row_g; B* out_v = out;
    const float* pm_v = pm; const float* pl_v = pl; const float* pacc_v = pacc;
    if constexpr (MS) {
        if (row_g >= mst.total_rows) return;
        int sl = 0;
        while (sl + 1 < mst.nslots && row_g >= mst.row_begin[sl + 1]) ++sl;
        row = row_g - mst.row_begin[sl];
        out_v = mst.out_bf16[sl];
        pm_v = mst.pm[sl]; pl_v = mst.pl[sl]; pacc_v = mst.pacc[sl];
    } else {
        if (row_g >= M) return;
    }
    const int tid = threadIdx.x;
    const int d0 = tid * 4;
    size_t base = ((size_t)row * heads + head) * SP;
    float ms[SP], ls[SP];
    float mmax = -1e30f;
    #pragma unroll
    for (int s = 0; s < SP; ++s) {
        ms[s] = pm_v[base + s];
        ls[s] = pl_v[base + s];
        mmax = fmaxf(mmax, ms[s]);
    }
    const float sk = sink[head];
    mmax = fmaxf(mmax, sk);
    float lsum = expf(sk - mmax);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < SP; ++s) {
        float w = expf(ms[s] - mmax);
        lsum += ls[s] * w;
        const float* pa = pacc_v + (base + s) * HEAD_DIM + d0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] += pa[e] * w;
    }
    float inv = 1.f / lsum;
    B* optr = out_v + ((size_t)row * heads + head) * HEAD_DIM + d0;
    #pragma unroll
    for (int e = 0; e < 4; e += 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[e] * inv, acc[e + 1] * inv);
        *reinterpret_cast<__nv_bfloat162*>(optr + e) = v;
    }
}

template <int SP, bool MS = false>
__global__ void k_sparse_attn_merge_fp8_w43(const float* pm, const float* pl,
                                            const float* pacc, const float* sink,
                                            uint8_t* out_fp8, uint8_t* out_scale,
                                            const float* freq, int M, int heads,
                                            int start_pos,
                                            const int32_t* d_positions,
                                            bool precise,
                                            const Fp4SparseTable mst = {}) {
    (void)M;
    const int row_g = blockIdx.x / heads;
    const int head_x = blockIdx.x - row_g * heads;
    int row = row_g, head = head_x;
    uint8_t* out_fp8_v = out_fp8; uint8_t* out_scale_v = out_scale;
    const float* pm_v = pm; const float* pl_v = pl; const float* pacc_v = pacc;
    const DeviceStepState* step_v = nullptr;
    int start_pos_v = start_pos;
    if constexpr (MS) {
        if (row_g >= mst.total_rows) return;
        int sl = 0;
        while (sl + 1 < mst.nslots && row_g >= mst.row_begin[sl + 1]) ++sl;
        row = row_g - mst.row_begin[sl];
        head = head_x;
        out_fp8_v = mst.fp8[sl]; out_scale_v = mst.scale[sl];
        pm_v = mst.pm[sl]; pl_v = mst.pl[sl]; pacc_v = mst.pacc[sl];
        step_v = mst.step[sl]; start_pos_v = mst.start_pos[sl];
        (void)M;
    } else {
        if (row_g >= M) return;
    }
    const int tid = threadIdx.x;
    const int d0 = tid * 4;
    size_t base = ((size_t)row * heads + head) * SP;
    float ms[SP], ls[SP];
    float mmax = -1e30f;
    #pragma unroll
    for (int s = 0; s < SP; ++s) {
        ms[s] = pm_v[base + s];
        ls[s] = pl_v[base + s];
        mmax = fmaxf(mmax, ms[s]);
    }
    const float sk = sink[head];
    mmax = fmaxf(mmax, sk);
    float lsum = expf(sk - mmax);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < SP; ++s) {
        float w = expf(ms[s] - mmax);
        lsum += ls[s] * w;
        const float* pa = pacc_v + (base + s) * HEAD_DIM + d0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] += pa[e] * w;
    }
    const float inv = 1.f / lsum;
    float y[4];
    #pragma unroll
    for (int e = 0; e < 4; e += 2) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[e] * inv, acc[e + 1] * inv);
        const float2 f = __bfloat1622float2(v);
        y[e] = f.x;
        y[e + 1] = f.y;
    }
    const long long rh = (long long)row * heads + head;
    if (d0 >= HEAD_DIM - 64) {
        const int row_pos = step_v ? step_v->positions[row]
                                   : (d_positions ? d_positions[row] : (start_pos_v + row));
        const float* t = freq + (size_t)row_pos * 64;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col_e = d0 + 2 * p;
            const int pair_i = (col_e - (HEAD_DIM - 64)) >> 1;
            const float c = t[2 * pair_i];
            const float s_val = -t[2 * pair_i + 1];
            const float ve = y[2 * p];
            const float vo = y[2 * p + 1];
            const float rot_e = precise
                ? __fmaf_rn(ve, c, __fmul_rn(vo, -s_val))
                : (ve * c - vo * s_val);
            const float rot_o = precise
                ? __fmaf_rn(vo, c, __fmul_rn(ve, s_val))
                : (ve * s_val + vo * c);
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
    *reinterpret_cast<uint32_t*>(out_fp8_v + rh * HEAD_DIM + d0) = packed;
    if ((tid & 7) == 0) out_scale_v[rh * (HEAD_DIM / 32) + (tid >> 3)] = ue;
}

inline cudaError_t launch_sparse_attn_split_fp4_decode(
        const B* q, const B* ring, const B* cat, const B* prov_win_kv,
        const uint8_t* comp_nib, const uint8_t* comp_scale,
        const B* prov_comp_kv, const int32_t* topk, const float* sink,
        int M, int heads, int start_pos, int ratio, const DeviceStepState* step,
        float* pm, float* pl, float* pacc, const float* freq, cudaStream_t s = nullptr,
        int sp_sel = 0, bool rope_q = false) {
    if (M <= 0) return cudaSuccess;
    int sp = sp_sel;
    if (sp != 8 && sp != 16 && sp != 32)
        sp = step ? (M <= 4 ? 32 : 16) : 8;
    auto launch = [&](auto tag) {
        constexpr int SP = decltype(tag)::value;
        dim3 grid(M, SP, (heads + 7) / 8);
        if (rope_q)
            k_sparse_attn_split_fp4_sh<SP, true><<<grid, 256, 0, s>>>(
                q, ring, cat, prov_win_kv, comp_nib, comp_scale, prov_comp_kv,
                topk, sink, M, heads, start_pos, ratio, step, pm, pl, pacc, freq);
        else
            k_sparse_attn_split_fp4_sh<SP, false><<<grid, 256, 0, s>>>(
                q, ring, cat, prov_win_kv, comp_nib, comp_scale, prov_comp_kv,
                topk, sink, M, heads, start_pos, ratio, step, pm, pl, pacc, freq);
    };
    if (sp == 32) launch(std::integral_constant<int, 32>{});
    else if (sp == 16) launch(std::integral_constant<int, 16>{});
    else launch(std::integral_constant<int, 8>{});
    return cudaGetLastError();
}

// Full decode path: split + merge (FP8-fused when fp8_out/scale/freq given,
// BF16 otherwise). Numerically identical to launch_sparse_attn.
inline cudaError_t launch_sparse_attn_fp4_decode(
        const B* q, const B* ring, const B* cat, const B* prov_win_kv,
        const uint8_t* comp_nib, const uint8_t* comp_scale,
        const B* prov_comp_kv, const int32_t* topk, const float* sink,
        B* out_bf16, int M, int heads, int start_pos, int ratio,
        const DeviceStepState* step, float* pm, float* pl, float* pacc,
        cudaStream_t s = nullptr, uint8_t* fp8_out = nullptr,
        uint8_t* quant_scale = nullptr, const float* freq = nullptr,
        bool allow_fuse = false, int sp_sel = 0) {
    if (M <= 0) return cudaSuccess;
    int sp = sp_sel;
    if (sp != 8 && sp != 16 && sp != 32)
        sp = step ? (M <= 4 ? 32 : 16) : 8;
    const bool fuse = allow_fuse && step && fp8_out && quant_scale && freq;
    const int32_t* dpos = fuse ? reinterpret_cast<const int32_t*>(
        reinterpret_cast<const uint8_t*>(step) + offsetof(DeviceStepState, positions)) : nullptr;
    auto launch = [&](auto tag) {
        constexpr int SP = decltype(tag)::value;
        dim3 grid(M, SP, (heads + 7) / 8);
        if (fuse) {
            k_sparse_attn_split_fp4_sh<SP, true><<<grid, 256, 0, s>>>(
                q, ring, cat, prov_win_kv, comp_nib, comp_scale, prov_comp_kv,
                topk, sink, M, heads, start_pos, ratio, step, pm, pl, pacc, freq);
            k_sparse_attn_merge_fp8_w43<SP><<<M * heads, 128, 0, s>>>(
                pm, pl, pacc, sink, fp8_out, quant_scale, freq, M, heads,
                start_pos, dpos, false);
        } else {
            k_sparse_attn_split_fp4_sh<SP, false><<<grid, 256, 0, s>>>(
                q, ring, cat, prov_win_kv, comp_nib, comp_scale, prov_comp_kv,
                topk, sink, M, heads, start_pos, ratio, step, pm, pl, pacc, nullptr);
            k_sparse_attn_merge_w43<SP><<<M * heads, 128, 0, s>>>(
                pm, pl, pacc, sink, out_bf16, M, heads);
        }
    };
    if (sp == 32) launch(std::integral_constant<int, 32>{});
    else if (sp == 16) launch(std::integral_constant<int, 16>{});
    else launch(std::integral_constant<int, 8>{});
    return cudaGetLastError();
}

inline cudaError_t launch_sparse_attn_split_fp4_decode_ms(
        const Fp4SparseTable& st, int heads, int sp, int ratio, cudaStream_t s = nullptr) {
    if (st.total_rows <= 0) return cudaSuccess;
    auto launch = [&](auto tag) {
        constexpr int SP = decltype(tag)::value;
        dim3 grid(st.total_rows, SP, (heads + 7) / 8);
        k_sparse_attn_split_fp4_sh<SP, true, true><<<grid, 256, 0, s>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, 0, heads, 0, ratio, nullptr, nullptr, nullptr, nullptr,
            nullptr, st);
    };
    if (sp == 32) launch(std::integral_constant<int, 32>{});
    else if (sp == 16) launch(std::integral_constant<int, 16>{});
    else launch(std::integral_constant<int, 8>{});
    return cudaGetLastError();
}

inline cudaError_t launch_sparse_attn_full_fp4_decode_ms(
        const Fp4SparseTable& st, const float* sink, int heads, int sp, int ratio,
        cudaStream_t s = nullptr, bool fuse = true, const float* freq = nullptr) {
    if (st.total_rows <= 0) return cudaSuccess;
    auto launch = [&](auto tag) {
        constexpr int SP = decltype(tag)::value;
        dim3 grid(st.total_rows, SP, (heads + 7) / 8);
        if (fuse) {
            k_sparse_attn_split_fp4_sh<SP, true, true><<<grid, 256, 0, s>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, 0, heads, 0, ratio, nullptr, nullptr, nullptr, nullptr,
                freq, st);
            k_sparse_attn_merge_fp8_w43<SP, true><<<st.total_rows * heads, 128, 0, s>>>(
                nullptr, nullptr, nullptr, sink, nullptr, nullptr, freq,
                st.total_rows, heads, 0, nullptr, false, st);
        } else {
            k_sparse_attn_split_fp4_sh<SP, false, true><<<grid, 256, 0, s>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, 0, heads, 0, ratio, nullptr, nullptr, nullptr, nullptr,
                nullptr, st);
            k_sparse_attn_merge_w43<SP, true><<<st.total_rows * heads, 128, 0, s>>>(
                nullptr, nullptr, nullptr, sink, nullptr, 0, heads, st);
        }
    };
    if (sp == 32) launch(std::integral_constant<int, 32>{});
    else if (sp == 16) launch(std::integral_constant<int, 16>{});
    else launch(std::integral_constant<int, 8>{});
    return cudaGetLastError();
}

}  // namespace w43kv
}  // namespace aldrise_dsv41
