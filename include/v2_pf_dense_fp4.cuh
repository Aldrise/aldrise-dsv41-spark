#pragma once
// ALDRISE DSV41 V2 Wave 12: dense prefill MXFP4 x MXFP4 GEMMs (DSV41_PF_DENSE_FP4=1).
// Targets the four dense prefill projections on L2..L38 (L0, L1, L39 stay pure FP8):
//   wqkv_a   [1792, 5120]
//   wq_b_full[32768, 1280]
//   wo_a_full[8192, 4096] grouped 8 x [1024, 4096]
//   wo_b_full[5120, 8192]
// Weight format: row-major packed E2M1 nibbles [rows, cols/2] (low nibble = even K)
//                + row-major UE8M0 block-32 scales [rows, cols/32].
// Kernel: 128x128x128 2-stage 256-thread (8 warp) cp.async + ldmatrix + native
//         mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64,
//         34,816 B SMEM, 2 CTAs/SM, 4-N L2 swizzle, coalesced BF16 epilogue.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include "v2_rank_map.cuh"
#include "v2_packed_cache.h"

namespace v2_pf_dense {
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = unsigned long long;
using BF = __nv_bfloat16;

struct Mxfp4DenseMat {
    u8* weight = nullptr;   // [rows, cols/2] E2M1 packed
    u8* scale = nullptr;    // [rows, cols/32] UE8M0
    int rows = 0, cols = 0;
    bool valid() const { return weight && scale && rows > 0 && cols > 0 && (cols % 128) == 0 && (rows % 128) == 0; }
};

struct Fp8Block32Src {
    const u8* weight = nullptr;  // [rows, cols] E4M3 row-major
    const u8* scale = nullptr;   // [rows/32, cols/32] UE8M0 row-major (32x32 block scale)
    int rows = 0, cols = 0;
};

inline bool pf_dense_fp4_env_native() {
    const char* a = std::getenv("DSV41_PF_DENSE_FP4");
    if (a && a[0]) return a[0] == '1' && !a[1];
    const char* b = std::getenv("DSV41_FP4_MODE");
    return b && b[0] == '1' && !b[1];
}
inline bool pf_dense_fp4_env_w50() {
    const char* c = std::getenv("DSV41_W50_PF_DENSE_FP4");
    return c && c[0] == '1' && !c[1];
}
inline bool pf_dense_fp4_enabled() {
    return pf_dense_fp4_env_native() || pf_dense_fp4_env_w50();
}
// L0, L1, L39 (and layer 40+) stay pure FP8; L2..L38 use MXFP4.
// Optional DSV41_W50_PF_DENSE_FP4_MAX_L caps the upper layer for NLL bisection.
inline bool pf_dense_fp4_layer_allowed(int layer, int num_layers = 40) {
    static const int max_l = []() {
        const char* v = std::getenv("DSV41_W50_PF_DENSE_FP4_MAX_L");
        return (v && *v) ? std::atoi(v) : -1;
    }();
    if (max_l >= 0 && layer > max_l) return false;
    return layer >= 2 && layer <= num_layers - 2;
}

#define V2_PFD __device__ __forceinline__
V2_PFD u32 smaddr(const void* p) { return u32(__cvta_generic_to_shared(p)); }
V2_PFD u32 swz64(int row, int chunk) { return u32(row * 64 + 16 * (chunk ^ ((row >> 1) & 3))); }

V2_PFD u8 ue8m0_ceil(float amax, float inv_max) {
    float s = fmaxf(amax, 1e-30f) * inv_max;
    u32 bits = __float_as_uint(s);
    int e = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return (u8)e;
}
V2_PFD float ue8m0_to_f(u8 e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(u32(e) << 23);
}
V2_PFD float e2m1_round(float v) {
    const float a = fabsf(v);
    float q;
    if (a <= 0.25f) q = 0.0f;
    else if (a < 0.75f) q = 0.5f;
    else if (a <= 1.25f) q = 1.0f;
    else if (a < 1.75f) q = 1.5f;
    else if (a <= 2.5f) q = 2.0f;
    else if (a < 3.5f) q = 3.0f;
    else if (a <= 5.0f) q = 4.0f;
    else q = 6.0f;
    return __uint_as_float(__float_as_uint(q) | (__float_as_uint(v) & 0x80000000u));
}
V2_PFD u8 e2m1_code(float q) {
    u8 c = (q == 0.0f) ? 0 : (fabsf(q) == 0.5f) ? 1 : (fabsf(q) == 1.0f) ? 2 :
           (fabsf(q) == 1.5f) ? 3 : (fabsf(q) == 2.0f) ? 4 : (fabsf(q) == 3.0f) ? 5 :
           (fabsf(q) == 4.0f) ? 6 : 7;
    if (__float_as_uint(q) & 0x80000000u) c |= 8;
    return c;
}
V2_PFD u8 e2m1x2_u8(float lo, float hi) {
    u32 r;
    asm("{\n\t.reg .b8 t;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n\t"
        "cvt.u32.u8 %0, t;\n\t}"
        : "=r"(r) : "f"(lo), "f"(hi));
    return u8(r);
}
V2_PFD float fp8_to_f(u8 b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}
V2_PFD void mma_mxf4(float* d, uint4 a, u32 b0, u32 b1, u32 sa, u32 sb, uint16_t byte_id) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "h"(byte_id), "r"(sb));
}
V2_PFD uint4 ldm_x4(u32 addr) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
    return a;
}
V2_PFD void ldm_x2(u32 addr, u32& b0, u32& b1) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
}
V2_PFD void cp16_zero(u32 dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes)
                 : "memory");
}
V2_PFD void cp4_zero(u32 dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(src_bytes)
                 : "memory");
}

// ---------------- Conversion FP8 (32x32 block scales) -> MXFP4 ----------------
static __global__ void k_convert_w_fp8_to_mxfp4(const u8* __restrict__ w8,
                                                const u8* __restrict__ s8,
                                                u8* __restrict__ w4,
                                                u8* __restrict__ s4,
                                                int rows, int cols) {
    const int ng = cols / 32;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= rows * ng) return;
    const int row = wid / ng;
    const int kb = wid - row * ng;
    const int col = kb * 32 + lane;
    const u8 sb = s8[(row >> 5) * ng + kb];
    float v = fp8_to_f(w8[(size_t)row * cols + col]) * ue8m0_to_f(sb);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    u8 ue = ue8m0_ceil(fmaxf(amax, 6.0f * ldexpf(1.0f, -126)), 1.0f / 6.0f);
    float inv = 1.0f / ue8m0_to_f(ue);
    u8 code = e2m1_code(e2m1_round(fminf(fmaxf(v * inv, -6.0f), 6.0f)));
    u8 other = __shfl_xor_sync(0xffffffffu, code, 1);
    if ((lane & 1) == 0)
        w4[(size_t)row * (cols / 2) + kb * 16 + (lane >> 1)] = u8(code | (other << 4));
    if (lane == 0) s4[(size_t)row * ng + kb] = ue;
}

// Convert one dense weight matrix. Allocates via cudaMalloc into dst.
inline cudaError_t convert_weight_fp8_to_mxfp4(Mxfp4DenseMat& dst, const Fp8Block32Src& src,
                                               cudaStream_t stream = 0,
                                               const char* pc_name = nullptr) {
    if (!src.weight || !src.scale || src.rows <= 0 || src.cols <= 0 ||
        (src.rows % 128) || (src.cols % 128))
        return cudaErrorInvalidValue;
    dst = Mxfp4DenseMat{};
    dst.rows = src.rows;
    dst.cols = src.cols;
    const size_t wb = (size_t)src.rows * (src.cols / 2);
    const size_t sb = (size_t)src.rows * (src.cols / 32);
    if (cudaMalloc(reinterpret_cast<void**>(&dst.weight), wb) != cudaSuccess)
        return cudaErrorMemoryAllocation;
    if (cudaMalloc(reinterpret_cast<void**>(&dst.scale), sb) != cudaSuccess) {
        cudaFree(dst.weight);
        dst = Mxfp4DenseMat{};
        return cudaErrorMemoryAllocation;
    }
    if (pc_name && aldrise_dsv41::v2pc::load_mode()) {
        char nw[128], ns[128];
        std::snprintf(nw, sizeof(nw), "%s.w", pc_name);
        std::snprintf(ns, sizeof(ns), "%s.s", pc_name);
        if (aldrise_dsv41::v2pc::restore_device_region(nw, dst.weight, wb) &&
            aldrise_dsv41::v2pc::restore_device_region(ns, dst.scale, sb)) {
            return cudaSuccess;
        }
        // Fallback: recompute derived prefill FP4 view on GPU (~0.1s).
    }
    const long long warps = (long long)src.rows * (src.cols / 32);
    const int blocks = int((warps + 7) / 8);
    k_convert_w_fp8_to_mxfp4<<<blocks, 256, 0, stream>>>(src.weight, src.scale, dst.weight, dst.scale,
                                                         src.rows, src.cols);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaFree(dst.weight);
        cudaFree(dst.scale);
        dst = Mxfp4DenseMat{};
        return e;
    }
    if (pc_name && aldrise_dsv41::v2pc::record_mode()) {
        char nw[128], ns[128];
        std::snprintf(nw, sizeof(nw), "%s.w", pc_name);
        std::snprintf(ns, sizeof(ns), "%s.s", pc_name);
        aldrise_dsv41::v2pc::record_device_region(nw, dst.weight, wb);
        aldrise_dsv41::v2pc::record_device_region(ns, dst.scale, sb);
    }
    return cudaSuccess;
}
inline void free_mxfp4_dense_mat(Mxfp4DenseMat& m) {
    if (m.weight) cudaFree(m.weight);
    if (m.scale) cudaFree(m.scale);
    m = Mxfp4DenseMat{};
}

// ---------------- Activation quantization ----------------
// BF16 [M, ldx] -> packed MXFP4 [M, K/2] + scales [M, K/32] (row-major).
// 4 lanes per 32-element block: each lane loads/stores 16B/4B vectors.
static __global__ void k_quant_bf16_mxfp4(const BF* __restrict__ x, int ldx,
                                          u8* __restrict__ q4, u8* __restrict__ s4,
                                          int M, int K) {
    const int ng = K / 32;
    const int gid = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 2;
    const int lane4 = int(threadIdx.x) & 3;
    if (gid >= M * ng) return;
    const int row = gid / ng;
    const int kb = gid - row * ng;
    const int col = kb * 32 + lane4 * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + (size_t)row * ldx + col);
    float v[8];
    const u32* w = &raw.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 b;
        memcpy(&b, &w[j], 4);
        float2 f = __bfloat1622float2(b);
        v[2 * j] = f.x; v[2 * j + 1] = f.y;
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));
    u8 ue = ue8m0_ceil(fmaxf(amax, 6.0f * ldexpf(1.0f, -126)), 1.0f / 6.0f);
    float inv = 1.0f / ue8m0_to_f(ue);
    u32 packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        packed |= u32(e2m1x2_u8(v[2 * j] * inv, v[2 * j + 1] * inv)) << (8 * j);
    reinterpret_cast<u32*>(q4 + (size_t)row * (K / 2) + kb * 16)[lane4] = packed;
    if (lane4 == 0) s4[(size_t)row * ng + kb] = ue;
}
inline cudaError_t launch_quant_bf16_mxfp4(const BF* x, int ldx, u8* q4, u8* s4, int M, int K,
                                           cudaStream_t stream = 0) {
    if (!x || !q4 || !s4 || M <= 0 || K <= 0 || (K % 32)) return cudaErrorInvalidValue;
    const long long groups = (long long)M * (K / 32);
    const int blocks = int((groups + 63) / 64);
    k_quant_bf16_mxfp4<<<blocks, 256, 0, stream>>>(x, ldx, q4, s4, M, K);
    return cudaGetLastError();
}

static __device__ __forceinline__ u32 lt_off(int row, int kb, int kgroup_cols) {
    return u32(((row / 128) * (kgroup_cols / 128) + kb / 4) * 512 + (row % 32) * 16 +
               ((row / 32) % 4) * 4 + (kb % 4));
}
// FP8 activation + Lt-packed scales (sp64 fused output) -> MXFP4 row-major.
static __global__ void k_quant_fp8_lt_mxfp4(const u8* __restrict__ x8,
                                            const u8* __restrict__ act_lt,
                                            u8* __restrict__ q4, u8* __restrict__ s4,
                                            int M, int Ktot, int group_cols) {
    const int ng = Ktot / 32;
    const int ng_g = group_cols / 32;
    const int gid = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 2;
    const int lane4 = int(threadIdx.x) & 3;
    if (gid >= M * ng) return;
    const int row = gid / ng;
    const int kb = gid - row * ng;
    const int grp = kb / ng_g;
    const int lkb = kb - grp * ng_g;
    const size_t gbytes = (size_t)((M + 127) / 128) * (group_cols / 128) * 512;
    const u8 sb = act_lt[(size_t)grp * gbytes + lt_off(row, lkb, group_cols)];
    const float sc = ue8m0_to_f(sb);
    const uint2 raw = *reinterpret_cast<const uint2*>(x8 + (size_t)row * Ktot + kb * 32 + lane4 * 8);
    float v[8];
    const u32 w[2] = {raw.x, raw.y};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const u32 word = w[j >> 1];
        const uint16_t pair = (uint16_t)(word >> (16 * (j & 1)));
        u32 h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        v[2 * j] = f.x * sc; v[2 * j + 1] = f.y * sc;
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));
    u8 ue = ue8m0_ceil(fmaxf(amax, 6.0f * ldexpf(1.0f, -126)), 1.0f / 6.0f);
    float inv = 1.0f / ue8m0_to_f(ue);
    u32 packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        packed |= u32(e2m1x2_u8(v[2 * j] * inv, v[2 * j + 1] * inv)) << (8 * j);
    reinterpret_cast<u32*>(q4 + (size_t)row * (Ktot / 2) + kb * 16)[lane4] = packed;
    if (lane4 == 0) s4[(size_t)row * ng + kb] = ue;
}
inline cudaError_t launch_quant_fp8_lt_mxfp4(const u8* x8, const u8* act_lt, u8* q4, u8* s4,
                                             int M, int Ktot, int group_cols = 4096,
                                             cudaStream_t stream = 0) {
    if (!x8 || !act_lt || !q4 || !s4 || M <= 0 || Ktot <= 0 || (Ktot % 32) || (group_cols % 128))
        return cudaErrorInvalidValue;
    const long long groups = (long long)M * (Ktot / 32);
    const int blocks = int((groups + 63) / 64);
    k_quant_fp8_lt_mxfp4<<<blocks, 256, 0, stream>>>(x8, act_lt, q4, s4, M, Ktot, group_cols);
    return cudaGetLastError();
}

// Row-major FP8 E4M3 [M, K] + UE8M0 [M, K/32] -> MXFP4 row-major block-32.
static __global__ void k_quant_fp8_b32_mxfp4(const u8* __restrict__ x8,
                                             const u8* __restrict__ xs8,
                                             u8* __restrict__ q4, u8* __restrict__ s4,
                                             int M, int K) {
    const int ng = K / 32;
    const int gid = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 2;
    const int lane4 = int(threadIdx.x) & 3;
    if (gid >= M * ng) return;
    const int row = gid / ng;
    const int kb = gid - row * ng;
    const float sc = ue8m0_to_f(xs8[(size_t)row * ng + kb]);
    const uint2 raw = *reinterpret_cast<const uint2*>(x8 + (size_t)row * K + kb * 32 + lane4 * 8);
    float v[8];
    const u32 w[2] = {raw.x, raw.y};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const u32 word = w[j >> 1];
        const uint16_t pair = (uint16_t)(word >> (16 * (j & 1)));
        u32 h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        v[2 * j] = f.x * sc; v[2 * j + 1] = f.y * sc;
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));
    u8 ue = ue8m0_ceil(fmaxf(amax, 6.0f * ldexpf(1.0f, -126)), 1.0f / 6.0f);
    float inv = 1.0f / ue8m0_to_f(ue);
    u32 packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        packed |= u32(e2m1x2_u8(v[2 * j] * inv, v[2 * j + 1] * inv)) << (8 * j);
    reinterpret_cast<u32*>(q4 + (size_t)row * (K / 2) + kb * 16)[lane4] = packed;
    if (lane4 == 0) s4[(size_t)row * ng + kb] = ue;
}
inline cudaError_t launch_quant_fp8_b32_mxfp4(const u8* x8, const u8* xs8,
                                              u8* q4, u8* s4, int M, int K,
                                              cudaStream_t stream = 0) {
    if (!x8 || !xs8 || !q4 || !s4 || M <= 0 || K <= 0 || (K % 32)) return cudaErrorInvalidValue;
    const long long groups = (long long)M * (K / 32);
    const int blocks = int((groups + 63) / 64);
    k_quant_fp8_b32_mxfp4<<<blocks, 256, 0, stream>>>(x8, xs8, q4, s4, M, K);
    return cudaGetLastError();
}

// Wave 18: BF16 gate_up [M, 2*K] (from MXFP4 shared w13) -> SwiGLU -> MXFP4 act [M,K/2]+[M,K/32].
// Mirrors shared_swiglu_quant_fp8_kernel's exact clamp / BF16-round math but emits
// packed MXFP4 for the shared w2 MXFP4 GEMM (no F32 gate_up DRAM round trip).
static __global__ void k_shared_swiglu_bf16_mxfp4(const BF* __restrict__ gate_up,
                                                  u8* __restrict__ q4, u8* __restrict__ s4,
                                                  int M, int K) {
    const int ng = K / 32;
    const int gid = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 2;
    const int lane4 = int(threadIdx.x) & 3;
    if (gid >= M * ng) return;
    const int row = gid / ng;
    const int kb = gid - row * ng;
    const size_t base = (size_t)row * (2 * K) + kb * 32 + lane4 * 8;
    const uint4 g0 = *reinterpret_cast<const uint4*>(gate_up + base);
    const uint4 g1 = *reinterpret_cast<const uint4*>(gate_up + base + K);
    float v[8];
    const u32 w0[4] = {g0.x, g0.y, g0.z, g0.w};
    const u32 w1[4] = {g1.x, g1.y, g1.z, g1.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 b0, b1;
        memcpy(&b0, &w0[j], 4);
        memcpy(&b1, &w1[j], 4);
        float2 f0 = __bfloat1622float2(b0);
        float2 f1 = __bfloat1622float2(b1);
        float gg0 = fminf(f0.x, 10.0f), uu0 = fminf(fmaxf(f1.x, -10.0f), 10.0f);
        float gg1 = fminf(f0.y, 10.0f), uu1 = fminf(fmaxf(f1.y, -10.0f), 10.0f);
        float y0 = (gg0 / (1.0f + expf(-gg0))) * uu0;
        float y1 = (gg1 / (1.0f + expf(-gg1))) * uu1;
        v[2 * j] = __bfloat162float(__float2bfloat16_rn(y0));
        v[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(y1));
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));
    u8 ue = ue8m0_ceil(fmaxf(amax, 6.0f * ldexpf(1.0f, -126)), 1.0f / 6.0f);
    float inv = 1.0f / ue8m0_to_f(ue);
    u32 packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        packed |= u32(e2m1x2_u8(v[2 * j] * inv, v[2 * j + 1] * inv)) << (8 * j);
    reinterpret_cast<u32*>(q4 + (size_t)row * (K / 2) + kb * 16)[lane4] = packed;
    if (lane4 == 0) s4[(size_t)row * ng + kb] = ue;
}
inline cudaError_t launch_shared_swiglu_bf16_mxfp4(const BF* gate_up, u8* q4, u8* s4,
                                                   int M, int K, cudaStream_t stream = 0) {
    if (!gate_up || !q4 || !s4 || M <= 0 || K <= 0 || (K % 32)) return cudaErrorInvalidValue;
    const long long groups = (long long)M * (K / 32);
    const int blocks = int((groups + 63) / 64);
    k_shared_swiglu_bf16_mxfp4<<<blocks, 256, 0, stream>>>(gate_up, q4, s4, M, K);
    return cudaGetLastError();
}

// ---------------- 128x128x128 2-stage MXFP4 GEMM ----------------
// Output y: [M, ldy] BF16. group_rows divides total N (128-multiple); group g reads
// activation K-slice g*(K/2) with row pitch ldx4 (= groups*K/2 normally) and weight
// rows [g*group_rows, (g+1)*group_rows). Non-grouped: group_rows == total N.
template<bool QuantOut = false>
static __global__ __launch_bounds__(256, 2)
void k_pf_dense_mxfp4_gemm(const u8* __restrict__ xq4, const u8* __restrict__ xs4,
                           int ldx4, int ldsx,
                           const u8* __restrict__ W4, const u8* __restrict__ S4,
                           int M, int N_total, int group_rows, int K,
                           BF* __restrict__ y, int ldy, int group_n,
                           u8* __restrict__ out_q4 = nullptr, u8* __restrict__ out_s4 = nullptr,
                           int ldq4 = 0, int lds4 = 0) {
    extern __shared__ __align__(16) u8 smem[];
    u8* sA0 = smem;               // 2 * 8192
    u8* sB0 = smem + 16384;       // 2 * 8192
    u8* sSA = smem + 32768;       // 2 * 512
    u8* sSB = smem + 33792;       // 2 * 512 -> 34,816 B
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;

    const int n_tiles = gridDim.y, m_tiles = gridDim.x;
    const int flat = blockIdx.y * m_tiles + blockIdx.x;
    const int grp_sz = group_n * m_tiles;
    const int grp_id = flat / grp_sz;
    const int grp_n0 = grp_id * group_n;
    const int gn = min(group_n, n_tiles - grp_n0);
    const int rem = flat - grp_id * grp_sz;
    const int bm = rem / gn;
    const int bn = grp_n0 + (rem % gn);

    const int m0 = bm * 128;
    const int n_cta = bn * 128;
    const int grp = n_cta / group_rows;
    const int P2 = K / 128;
    const int KB4 = K / 32;
    const u8* xq_g = xq4 + (size_t)grp * (K / 2);
    const u8* xs_g = xs4 + (size_t)grp * (K / 32);

    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

    const u32 sA_base = smaddr(sA0);
    const u32 sB_base = smaddr(sB0);
    const u32 sSA_base = smaddr(sSA);
    const u32 sSB_base = smaddr(sSB);

    const int r0_c = tid >> 2, c16_0 = tid & 3;
    const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
    const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
    const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
    const u8* srcA0 = xq_g + (size_t)(gr0 < M ? gr0 : 0) * ldx4 + c16_0 * 16;
    const u8* srcA1 = xq_g + (size_t)(gr1 < M ? gr1 : 0) * ldx4 + c16_1 * 16;
    const u32 dstA0 = u32(r0_c * 64 + 16 * (c16_0 ^ ((r0_c >> 1) & 3)));
    const u32 dstA1 = u32(r1_c * 64 + 16 * (c16_1 ^ ((r1_c >> 1) & 3)));
    const int br0 = n_cta + r0_c, br1 = n_cta + r1_c;
    const u8* srcB0 = W4 + (size_t)br0 * (K / 2) + c16_0 * 16;
    const u8* srcB1 = W4 + (size_t)br1 * (K / 2) + c16_1 * 16;
    const int scA_row = tid;            // 0..127 for tid<128
    const int scB_row = tid - 128;      // 0..127 for tid>=128
    const int gsA = m0 + scA_row;
    const int gsB = n_cta + (scB_row < 0 ? 0 : scB_row);
    const int szsA = (tid < 128 && gsA < M) ? 4 : 0;
    const u8* srcSA = xs_g + (size_t)(gsA < M ? gsA : 0) * ldsx;
    const u8* srcSB = S4 + (size_t)gsB * KB4;

    auto load_ab = [&](int buf) {
      const u32 bA = sA_base + u32(buf) * 8192u;
      const u32 bB = sB_base + u32(buf) * 8192u;
      cp16_zero(bA + dstA0, srcA0, sz0);
      cp16_zero(bA + dstA1, srcA1, sz1);
      cp16_zero(bB + dstA0, srcB0, 16);
      cp16_zero(bB + dstA1, srcB1, 16);
      if (tid < 128)
        cp4_zero(sSA_base + u32(buf) * 512u + u32(tid * 4), srcSA, szsA);
      else
        cp4_zero(sSB_base + u32(buf) * 512u + u32(scB_row * 4), srcSB, 4);
      asm volatile("cp.async.commit_group;" ::: "memory");
      srcA0 += 64; srcA1 += 64; srcB0 += 64; srcB1 += 64; srcSA += 4; srcSB += 4;
    };

    auto compute_buf = [&](int buf) {
      const u32 bA = sA_base + u32(buf) * 8192u;
      const u32 bB = sB_base + u32(buf) * 8192u;
      const u32* SA = reinterpret_cast<const u32*>(sSA + buf * 512);
      const u32* SB = reinterpret_cast<const u32*>(sSB + buf * 512);
      const int m = wm * 64, n = wn * 32;
      u32 bs[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) bs[j] = SB[n + j * 8 + g];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        u32 as[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) as[mi] = SA[m + 16 * mi + g + (t & 1) * 8];
        u32 b0[4], b1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int wrow = n + j * 8 + (lane & 7);
          const int cw = 2 * u + ((lane >> 3) & 1);
          ldm_x2(bB + swz64(wrow, cw), b0[j], b1[j]);
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const uint4 av = ldm_x4(bA + swz64(m + 16 * mi + (lane & 15), 2 * u + (lane >> 4)));
#pragma unroll
          for (int j = 0; j < 4; ++j)
            mma_mxf4(acc[mi][j], av, b0[j], b1[j], as[mi], bs[j], uint16_t(2 * u));
        }
      }
    };

    load_ab(0);
#pragma unroll 1
    for (int p2 = 0; p2 < P2 - 1; ++p2) {
      const int cur = p2 & 1;
      load_ab(cur ^ 1);
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      __syncthreads();
      compute_buf(cur);
      __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    compute_buf((P2 - 1) & 1);
    __syncthreads();

    constexpr int LDC = 136;
    BF* sC = reinterpret_cast<BF*>(smem);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = 64 * wm + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c0 = 32 * wn + 8 * j + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) =
            __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) =
            __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);
      }
    }
    __syncthreads();
    if constexpr (QuantOut) {
      // Wave 21: fused BF16 -> MXFP4 quantization of the tile in shared memory,
      // bit-identical to writing y then running k_quant_bf16_mxfp4.
      #pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + 256 * it, r = idx >> 4, c8 = idx & 15;
        const uint4 raw = *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
        float v[8];
        const u32* w = &raw.x;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          __nv_bfloat162 b;
          memcpy(&b, &w[j], 4);
          float2 f = __bfloat1622float2(b);
          v[2 * j] = f.x; v[2 * j + 1] = f.y;
        }
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));
        u8 ue = ue8m0_ceil(fmaxf(amax, 6.0f * ldexpf(1.0f, -126)), 1.0f / 6.0f);
        float inv = 1.0f / ue8m0_to_f(ue);
        u32 packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          packed |= u32(e2m1x2_u8(v[2 * j] * inv, v[2 * j + 1] * inv)) << (8 * j);
        const int col = n_cta + 8 * c8;
        const int row = m0 + r;
        if (row < M) {
          *reinterpret_cast<u32*>(out_q4 + (size_t)row * ldq4 + (col >> 1)) = packed;
          if ((c8 & 3) == 0) out_s4[(size_t)row * lds4 + (col >> 5)] = ue;
        }
      }
    } else {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + 256 * it, r = idx >> 4, c8 = idx & 15;
      if (m0 + r < M)
        *reinterpret_cast<uint4*>(y + (size_t)(m0 + r) * ldy + n_cta + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
    }
}

// ---------------- Wave 16: fused wq_b -> RoPE(448..511) -> NVFP4 Q shadow ----------------
// Epilogue writes the 288 B/head NVFP4 shadow layout consumed by sp64::kvfp4::PreQ:
//   [0..255]   256 B packed E2M1 nibbles (16 chunks x 16 B, chunk c = dims 32c..32c+31)
//   [256..287]  32 B E4M3 scales (one per 16-dim block)
// Directly from the FP32 MMA accumulator (BF16-rounded to match wq_b + sp64 quantizer bit-for-bit).
V2_PFD u32 wqbq_e2m1x2_lo(float even, float odd) {
    u32 r;
    asm("{.reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t;}"
        : "=r"(r) : "f"(even), "f"(odd));
    return r;
}
V2_PFD void wqbq_rope2(float& x, float& y, float2 c) {
    // Match the exact FP32 FMA association of sp64::kvfp4::rope2 (bit-exact Q shadow).
    float yy = __fmul_rn(y, c.y);
    float yx = __fmul_rn(y, c.x);
    float a = __fmaf_rn(x, c.x, -yy);
    float b = __fmaf_rn(x, c.y, yx);
    x = a; y = b;
}
V2_PFD u8 wqbq_e4m3_scale(float amax) {
    const float am = fmaxf(amax, 0.01171875f);
    return (u8)__nv_cvt_float_to_fp8(__fdiv_rn(am, 6.0f), __NV_SATFINITE, __NV_E4M3);
}
V2_PFD float wqbq_e4m3_to_f(u8 b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}
V2_PFD u32 wqbq_tr4x4(u32 v, int t) {
    u32 p = __shfl_xor_sync(0xffffffffu, v, 1);
    u32 c = (t & 1) ? __byte_perm(v, p, 0x7531) : __byte_perm(v, p, 0x6420);
    u32 q = __shfl_xor_sync(0xffffffffu, c, 2);
    switch (t & 3) {
        case 0: return __byte_perm(c, q, 0x6420);
        case 1: return __byte_perm(c, q, 0x4602);
        case 2: return __byte_perm(c, q, 0x3175);
        default: return __byte_perm(c, q, 0x1357);
    }
}

static __global__ __launch_bounds__(256, 2)
void k_pf_dense_wqb_nvf4_gemm(const u8* __restrict__ xq4, const u8* __restrict__ xs4,
                              int ldx4, int ldsx,
                              const u8* __restrict__ W4, const u8* __restrict__ S4,
                              int M, int N_total, int K,
                              u8* __restrict__ q_shadow,
                              const float* __restrict__ freq,
                              aldrise_dsv41::V2RowPos rp, int group_n) {
    extern __shared__ __align__(16) u8 smem[];
    u8* sA0 = smem;               // 2 * 8192
    u8* sB0 = smem + 16384;       // 2 * 8192
    u8* sSA = smem + 32768;       // 2 * 512
    u8* sSB = smem + 33792;       // 2 * 512 -> 34,816 B
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;

    const int n_tiles = gridDim.y, m_tiles = gridDim.x;
    const int flat = blockIdx.y * m_tiles + blockIdx.x;
    const int grp_sz = group_n * m_tiles;
    const int grp_id = flat / grp_sz;
    const int grp_n0 = grp_id * group_n;
    const int gn = min(group_n, n_tiles - grp_n0);
    const int rem = flat - grp_id * grp_sz;
    const int bm = rem / gn;
    const int bn = grp_n0 + (rem % gn);

    const int m0 = bm * 128;
    const int n_cta = bn * 128;
    const int P2 = K / 128;
    const int KB4 = K / 32;

    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

    const u32 sA_base = smaddr(sA0);
    const u32 sB_base = smaddr(sB0);
    const u32 sSA_base = smaddr(sSA);
    const u32 sSB_base = smaddr(sSB);

    const int r0_c = tid >> 2, c16_0 = tid & 3;
    const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
    const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
    const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
    const u8* srcA0 = xq4 + (size_t)(gr0 < M ? gr0 : 0) * ldx4 + c16_0 * 16;
    const u8* srcA1 = xq4 + (size_t)(gr1 < M ? gr1 : 0) * ldx4 + c16_1 * 16;
    const u32 dstA0 = u32(r0_c * 64 + 16 * (c16_0 ^ ((r0_c >> 1) & 3)));
    const u32 dstA1 = u32(r1_c * 64 + 16 * (c16_1 ^ ((r1_c >> 1) & 3)));
    const int br0 = n_cta + r0_c, br1 = n_cta + r1_c;
    const u8* srcB0 = W4 + (size_t)br0 * (K / 2) + c16_0 * 16;
    const u8* srcB1 = W4 + (size_t)br1 * (K / 2) + c16_1 * 16;
    const int scA_row = tid;            // 0..127 for tid<128
    const int scB_row = tid - 128;      // 0..127 for tid>=128
    const int gsA = m0 + scA_row;
    const int gsB = n_cta + (scB_row < 0 ? 0 : scB_row);
    const int szsA = (tid < 128 && gsA < M) ? 4 : 0;
    const u8* srcSA = xs4 + (size_t)(gsA < M ? gsA : 0) * ldsx;
    const u8* srcSB = S4 + (size_t)gsB * KB4;

    auto load_ab = [&](int buf) {
      const u32 bA = sA_base + u32(buf) * 8192u;
      const u32 bB = sB_base + u32(buf) * 8192u;
      cp16_zero(bA + dstA0, srcA0, sz0);
      cp16_zero(bA + dstA1, srcA1, sz1);
      cp16_zero(bB + dstA0, srcB0, 16);
      cp16_zero(bB + dstA1, srcB1, 16);
      if (tid < 128)
        cp4_zero(sSA_base + u32(buf) * 512u + u32(tid * 4), srcSA, szsA);
      else
        cp4_zero(sSB_base + u32(buf) * 512u + u32(scB_row * 4), srcSB, 4);
      asm volatile("cp.async.commit_group;" ::: "memory");
      srcA0 += 64; srcA1 += 64; srcB0 += 64; srcB1 += 64; srcSA += 4; srcSB += 4;
    };

    auto compute_buf = [&](int buf) {
      const u32 bA = sA_base + u32(buf) * 8192u;
      const u32 bB = sB_base + u32(buf) * 8192u;
      const u32* SA = reinterpret_cast<const u32*>(sSA + buf * 512);
      const u32* SB = reinterpret_cast<const u32*>(sSB + buf * 512);
      const int m = wm * 64, n = wn * 32;
      u32 bs[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) bs[j] = SB[n + j * 8 + g];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        u32 as[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) as[mi] = SA[m + 16 * mi + g + (t & 1) * 8];
        u32 b0[4], b1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int wrow = n + j * 8 + (lane & 7);
          const int cw = 2 * u + ((lane >> 3) & 1);
          ldm_x2(bB + swz64(wrow, cw), b0[j], b1[j]);
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const uint4 av = ldm_x4(bA + swz64(m + 16 * mi + (lane & 15), 2 * u + (lane >> 4)));
#pragma unroll
          for (int j = 0; j < 4; ++j)
            mma_mxf4(acc[mi][j], av, b0[j], b1[j], as[mi], bs[j], uint16_t(2 * u));
        }
      }
    };

    load_ab(0);
#pragma unroll 1
    for (int p2 = 0; p2 < P2 - 1; ++p2) {
      const int cur = p2 & 1;
      load_ab(cur ^ 1);
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      __syncthreads();
      compute_buf(cur);
      __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    compute_buf((P2 - 1) & 1);
    __syncthreads();

    // ---- Fused epilogue: BF16 round -> RoPE(448..511) -> 288B/head NVFP4 Q ----
    constexpr int NSTRIDE = 80;  // bytes/row = 20 words (conflict-free uint32 stores)
    u8* sN = smem;               // [128][80] nibbles (tile-local 64 B used)
    u8* sS = smem + 128 * NSTRIDE;  // [128][8] block-16 E4M3 scales
    const int dtile = n_cta & 511;  // 0,128,256,384 within the head (512 dims)
    const int head = n_cta >> 9;
    const bool rope_tile = (dtile == 384) && (wn >= 2);
    const float2* cs_tbl = reinterpret_cast<const float2*>(freq);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = 64 * wm + 16 * mi + g;
      const int r1 = r0 + 8;
      const int pos0 = (m0 + r0 < M) ? rp.pos(m0 + r0) : 0;
      const int pos1 = (m0 + r1 < M) ? rp.pos(m0 + r1) : 0;
      const float2* cs0 = cs_tbl + (size_t)pos0 * 32;
      const float2* cs1 = cs_tbl + (size_t)pos1 * 32;
      u32 b0 = 0, b1 = 0;
      u8 sc0[2], sc1[2];
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int je = 2 * blk, jo = je + 1;
        float x0e0, x0e1, x0o0, x0o1, x1e0, x1e1, x1o0, x1o1;
        {
          __nv_bfloat162 e0 = __floats2bfloat162_rn(acc[mi][je][0], acc[mi][je][1]);
          __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[mi][jo][0], acc[mi][jo][1]);
          __nv_bfloat162 e1 = __floats2bfloat162_rn(acc[mi][je][2], acc[mi][je][3]);
          __nv_bfloat162 o1 = __floats2bfloat162_rn(acc[mi][jo][2], acc[mi][jo][3]);
          float2 fe0 = __bfloat1622float2(e0), fo0 = __bfloat1622float2(o0);
          float2 fe1 = __bfloat1622float2(e1), fo1 = __bfloat1622float2(o1);
          x0e0 = fe0.x; x0e1 = fe0.y; x0o0 = fo0.x; x0o1 = fo0.y;
          x1e0 = fe1.x; x1e1 = fe1.y; x1o0 = fo1.x; x1o1 = fo1.y;
        }
        if (rope_tile) {
          const int ke = 16 * wn - 32 + 4 * je + t;
          wqbq_rope2(x0e0, x0e1, cs0[ke]);
          wqbq_rope2(x0o0, x0o1, cs0[ke + 4]);
          wqbq_rope2(x1e0, x1e1, cs1[ke]);
          wqbq_rope2(x1o0, x1o1, cs1[ke + 4]);
        }
        float m0v = fmaxf(fmaxf(fabsf(x0e0), fabsf(x0e1)),
                          fmaxf(fabsf(x0o0), fabsf(x0o1)));
        m0v = fmaxf(m0v, __shfl_xor_sync(0xffffffffu, m0v, 1));
        m0v = fmaxf(m0v, __shfl_xor_sync(0xffffffffu, m0v, 2));
        u8 sb0 = wqbq_e4m3_scale(m0v);
        float inv0 = __frcp_rn(wqbq_e4m3_to_f(sb0));
        float m1v = fmaxf(fmaxf(fabsf(x1e0), fabsf(x1e1)),
                          fmaxf(fabsf(x1o0), fabsf(x1o1)));
        m1v = fmaxf(m1v, __shfl_xor_sync(0xffffffffu, m1v, 1));
        m1v = fmaxf(m1v, __shfl_xor_sync(0xffffffffu, m1v, 2));
        u8 sb1 = wqbq_e4m3_scale(m1v);
        float inv1 = __frcp_rn(wqbq_e4m3_to_f(sb1));
        b0 |= wqbq_e2m1x2_lo(x0e0 * inv0, x0e1 * inv0) << (8 * je);
        b0 |= wqbq_e2m1x2_lo(x0o0 * inv0, x0o1 * inv0) << (8 * jo);
        b1 |= wqbq_e2m1x2_lo(x1e0 * inv1, x1e1 * inv1) << (8 * je);
        b1 |= wqbq_e2m1x2_lo(x1o0 * inv1, x1o1 * inv1) << (8 * jo);
        sc0[blk] = sb0; sc1[blk] = sb1;
      }
      const u32 w0 = wqbq_tr4x4(b0, t);
      const u32 w1 = wqbq_tr4x4(b1, t);
      reinterpret_cast<u32*>(sN + r0 * NSTRIDE)[4 * wn + t] = w0;
      reinterpret_cast<u32*>(sN + r1 * NSTRIDE)[4 * wn + t] = w1;
      if (t == 0) {
        *reinterpret_cast<uint16_t*>(sS + r0 * 8 + 2 * wn) = uint16_t(sc0[0] | (sc0[1] << 8));
        *reinterpret_cast<uint16_t*>(sS + r1 * 8 + 2 * wn) = uint16_t(sc1[0] | (sc1[1] << 8));
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + 256 * it;
      const int r = idx >> 2, c = idx & 3;
      if (m0 + r < M) {
        const uint4 v = *reinterpret_cast<const uint4*>(sN + r * NSTRIDE + c * 16);
        u8* p = q_shadow + ((size_t)(m0 + r) * 64 + head) * 288 + (dtile >> 5) * 16 + c * 16;
        *reinterpret_cast<uint4*>(p) = v;
      }
    }
    if (tid < 128) {
      const int r = tid;
      if (m0 + r < M) {
        const uint2 v = *reinterpret_cast<const uint2*>(sS + r * 8);
        u8* p = q_shadow + ((size_t)(m0 + r) * 64 + head) * 288 + 256 + (dtile >> 4);
        *reinterpret_cast<uint2*>(p) = v;
      }
    }
}

constexpr int PfDenseSmem = 34816;
// Wave 18: CTA N-group swizzle. 4 on large L2 (RTX 128 MiB: measured best /
// neutral); 16 on small L2 (GB10 24 MiB) to maximize A-tile reuse across N
// tiles so the K-slice activation is read once instead of 3-10x.
inline int pf_dense_group_n() {
    static const int gn = [] {
        const char* e = std::getenv("DSV41_PF_DENSE_GN");
        if (e && e[0]) { int v = std::atoi(e); return v > 0 ? v : 4; }
        int dev = 0, l2 = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2 > 0)
            return l2 <= (48 << 20) ? 16 : 4;
        return 4;
    }();
    return gn;
}
inline cudaError_t pf_dense_mxfp4_gemm(const u8* xq4, const u8* xs4, int ldx4, int ldsx,
                                       const Mxfp4DenseMat& w, int M, int group_rows,
                                       BF* y, int ldy, cudaStream_t stream = 0) {
    if (!xq4 || !xs4 || !w.valid() || M <= 0 || group_rows <= 0 || (w.rows % group_rows) ||
        (group_rows % 128) || (w.cols % 128))
        return cudaErrorInvalidValue;
    const int groups = w.rows / group_rows;
    const int K = w.cols;
    if (ldx4 < groups * (K / 2) || ldsx < groups * (K / 32)) return cudaErrorInvalidValue;
    const int m_tiles = (M + 127) / 128, n_tiles = w.rows / 128;
    k_pf_dense_mxfp4_gemm<false><<<dim3(m_tiles, n_tiles), 256, PfDenseSmem, stream>>>(
        xq4, xs4, ldx4, ldsx, w.weight, w.scale, M, w.rows, group_rows, K, y, ldy,
        pf_dense_group_n());
    return cudaGetLastError();
}

// Convenience wrappers (scratch must hold M*(Ktot/2 + Ktot/32) bytes, 16-byte aligned).
inline size_t pf_dense_quant_scratch_bytes(int M, int Ktot) {
    return (size_t)M * (size_t)((Ktot / 2 + 15) / 16 * 16 + Ktot / 32);
}
// Wave 16: fused wq_b [64*512, K] -> 288 B/head NVFP4 Q shadow [M, 64, 288].
// Scratch must hold pf_dense_quant_scratch_bytes(M, K); freq is [max_pos, 64] cos/sin.
inline cudaError_t pf_dense_wqb_nvf4_q(const Mxfp4DenseMat& w, const BF* x, u8* q_shadow, int M,
                                       u8* scratch, const float* freq,
                                       aldrise_dsv41::V2RowPos rp, cudaStream_t stream = 0) {
    if (!scratch || !x || !q_shadow || !freq || !w.valid() || M <= 0 ||
        w.rows != 64 * 512 || w.cols <= 0 || (w.cols % 128)) return cudaErrorInvalidValue;
    const int K = w.cols;
    const int ldx_q = K / 2;
    u8* q4 = scratch;
    u8* s4 = scratch + (size_t)M * ldx_q;
    cudaError_t e = launch_quant_bf16_mxfp4(x, K, q4, s4, M, K, stream);
    if (e != cudaSuccess) return e;
    const int m_tiles = (M + 127) / 128, n_tiles = w.rows / 128;
    k_pf_dense_wqb_nvf4_gemm<<<dim3(m_tiles, n_tiles), 256, PfDenseSmem, stream>>>(
        q4, s4, ldx_q, K / 32, w.weight, w.scale, M, w.rows, K, q_shadow, freq, rp,
        pf_dense_group_n());
    return cudaGetLastError();
}
inline cudaError_t pf_dense_gemm_bf16(const Mxfp4DenseMat& w, const BF* x, BF* y, int M,
                                      u8* scratch, cudaStream_t stream = 0) {
    if (!scratch || !x || !y) return cudaErrorInvalidValue;
    const int K = w.cols;
    const int Ng = w.rows;
    const int ldx_q = ((Ng > 0) ? K : K) / 2; // non-grouped
    u8* q4 = scratch;
    u8* s4 = scratch + (size_t)M * ldx_q;
    cudaError_t e = launch_quant_bf16_mxfp4(x, K, q4, s4, M, K, stream);
    if (e != cudaSuccess) return e;
    return pf_dense_mxfp4_gemm(q4, s4, ldx_q, K / 32, w, M, Ng, y, Ng, stream);
}
// Grouped WO-A: x [M, groups*K] BF16 -> y [M, groups*Ng] BF16.
inline cudaError_t pf_dense_grouped_woa_bf16(const Mxfp4DenseMat& w, const BF* x, BF* y, int M,
                                             int groups, u8* scratch, cudaStream_t stream = 0) {
    if (!scratch || !x || !y || groups <= 0 || (w.rows % groups)) return cudaErrorInvalidValue;
    const int K = w.cols, Ktot = K * groups, Ng = w.rows / groups;
    const int ldx_q = Ktot / 2;
    u8* q4 = scratch;
    u8* s4 = scratch + (size_t)M * ldx_q;
    cudaError_t e = launch_quant_bf16_mxfp4(x, Ktot, q4, s4, M, Ktot, stream);
    if (e != cudaSuccess) return e;
    return pf_dense_mxfp4_gemm(q4, s4, ldx_q, Ktot / 32, w, M, Ng, y, w.rows, stream);
}
// Grouped WO-A consuming sp64 fused FP8 output + Lt scales.
inline cudaError_t pf_dense_grouped_woa_fp8_lt(const Mxfp4DenseMat& w, const u8* x8,
                                               const u8* act_lt, BF* y, int M, int groups,
                                               u8* scratch, cudaStream_t stream = 0) {
    if (!scratch || !x8 || !act_lt || !y || groups <= 0 || (w.rows % groups))
        return cudaErrorInvalidValue;
    const int K = w.cols, Ktot = K * groups, Ng = w.rows / groups;
    const int ldx_q = Ktot / 2;
    u8* q4 = scratch;
    u8* s4 = scratch + (size_t)M * ldx_q;
    cudaError_t e = launch_quant_fp8_lt_mxfp4(x8, act_lt, q4, s4, M, Ktot, K, stream);
    if (e != cudaSuccess) return e;
    return pf_dense_mxfp4_gemm(q4, s4, ldx_q, Ktot / 32, w, M, Ng, y, w.rows, stream);
}
// Grouped WO-A consuming sp64 direct MXFP4 output: xq4 [M, Ktot/2] nibbles and
// xs4 [M, Ktot/32] row-major UE8M0 (written by sparse_attn_p64_fused_mxfp4_map).
inline cudaError_t pf_dense_grouped_woa_mxfp4(const Mxfp4DenseMat& w, const u8* xq4,
                                              const u8* xs4, BF* y, int M, int groups,
                                              cudaStream_t stream = 0) {
    if (!xq4 || !xs4 || !y || groups <= 0 || (w.rows % groups)) return cudaErrorInvalidValue;
    const int K = w.cols, Ktot = K * groups, Ng = w.rows / groups;
    if ((Ktot % 128) || (K % 32)) return cudaErrorInvalidValue;
    return pf_dense_mxfp4_gemm(xq4, xs4, Ktot / 2, Ktot / 32, w, M, Ng, y, w.rows, stream);
}
// Wave 21: Grouped WO-A with fused BF16 -> MXFP4 quantization of its output,
// feeding the wo_b MXFP4 GEMM directly (bit-identical to y BF16 + quant kernel).
inline cudaError_t pf_dense_grouped_woa_mxfp4_q(const Mxfp4DenseMat& w, const u8* xq4,
                                                const u8* xs4, u8* out_q4, u8* out_s4,
                                                int M, int groups, cudaStream_t stream = 0) {
    if (!xq4 || !xs4 || !out_q4 || !out_s4 || groups <= 0 || (w.rows % groups))
        return cudaErrorInvalidValue;
    if (!w.valid() || M <= 0 || (w.rows % 128) || (w.cols % 128)) return cudaErrorInvalidValue;
    const int K = w.cols, Ktot = K * groups, Ng = w.rows / groups, N = w.rows;
    const int ldx4 = Ktot / 2, ldsx = Ktot / 32;
    const int m_tiles = (M + 127) / 128, n_tiles = N / 128;
    k_pf_dense_mxfp4_gemm<true><<<dim3(m_tiles, n_tiles), 256, PfDenseSmem, stream>>>(
        xq4, xs4, ldx4, ldsx, w.weight, w.scale, M, N, Ng, K, nullptr, 0,
        pf_dense_group_n(), out_q4, out_s4, N / 2, N / 32);
    return cudaGetLastError();
}
#undef V2_PFD

struct PfDenseFp4Layer {
    Mxfp4DenseMat wqkv_a, wq_b, wo_a, wo_b;
    bool active = false;
};
inline void free_pf_dense_fp4_layer(PfDenseFp4Layer& l) {
    free_mxfp4_dense_mat(l.wqkv_a);
    free_mxfp4_dense_mat(l.wq_b);
    free_mxfp4_dense_mat(l.wo_a);
    free_mxfp4_dense_mat(l.wo_b);
    l.active = false;
}
inline cudaError_t convert_pf_dense_fp4_layer(int layer,
                                              const Fp8Block32Src& wqkv_a,
                                              const Fp8Block32Src& wq_b,
                                              const Fp8Block32Src& wo_b,
                                              PfDenseFp4Layer& out, cudaStream_t s = 0) {
    out.active = false;
    if (!pf_dense_fp4_enabled() || !pf_dense_fp4_layer_allowed(layer)) return cudaSuccess;
    // Wave 50: post-load alias DSV41_W50_PF_DENSE_FP4=1 computes directly on GPU
    // without touching the packed-cache session (0 .pack invalidation / error).
    const bool use_pc = pf_dense_fp4_env_native();
    char pc_name[96];
    std::snprintf(pc_name, sizeof(pc_name), "pf_dense_fp4.L%02d.wqkv_a", layer);
    cudaError_t e = convert_weight_fp8_to_mxfp4(out.wqkv_a, wqkv_a, s, use_pc ? pc_name : nullptr);
    if (e != cudaSuccess) { free_pf_dense_fp4_layer(out); return e; }
    std::snprintf(pc_name, sizeof(pc_name), "pf_dense_fp4.L%02d.wq_b", layer);
    e = convert_weight_fp8_to_mxfp4(out.wq_b, wq_b, s, use_pc ? pc_name : nullptr);
    if (e != cudaSuccess) { free_pf_dense_fp4_layer(out); return e; }
    std::snprintf(pc_name, sizeof(pc_name), "pf_dense_fp4.L%02d.wo_b", layer);
    e = convert_weight_fp8_to_mxfp4(out.wo_b, wo_b, s, use_pc ? pc_name : nullptr);
    if (e != cudaSuccess) { free_pf_dense_fp4_layer(out); return e; }
    out.active = true;
    return cudaSuccess;
}
// Wave 13: also convert wo_a_full [8192,4096] (8 groups x [1024,4096]) so the
// direct sp64->MXFP4 epilogue can feed the 241-TFLOPS wo_a MXFP4 GEMM.
inline cudaError_t convert_pf_dense_fp4_layer(int layer,
                                              const Fp8Block32Src& wqkv_a,
                                              const Fp8Block32Src& wq_b,
                                              const Fp8Block32Src& wo_a,
                                              const Fp8Block32Src& wo_b,
                                              PfDenseFp4Layer& out, cudaStream_t s = 0) {
    cudaError_t e = convert_pf_dense_fp4_layer(layer, wqkv_a, wq_b, wo_b, out, s);
    if (e != cudaSuccess || !out.active) return e;
    const bool use_pc = pf_dense_fp4_env_native();
    char pc_name[96];
    std::snprintf(pc_name, sizeof(pc_name), "pf_dense_fp4.L%02d.wo_a", layer);
    e = convert_weight_fp8_to_mxfp4(out.wo_a, wo_a, s, use_pc ? pc_name : nullptr);
    if (e != cudaSuccess) { free_pf_dense_fp4_layer(out); return e; }
    return cudaSuccess;
}
} // namespace v2_pf_dense
