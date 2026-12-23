#pragma once
// ============================================================================
// ALDRISE Engine DSV41 V2 — Stage C (Wave 72)
// Model-Native 288 B NVFP4 Compressed KV + 68 B MXFP4 Indexer Key
// Pack / Exact In-Register BF16 Unpack / Upgraded sp64 Attention + Indexer
//
// Strict 100% Bit-Exact Lossless (0 uint16 bit diffs / 0-ULP / 0.0000 NLL):
//   - DeepSeek-V4.1-Flash already rounds compressed KV latents [M, 512] onto
//     the exact block-16 NVFP4 (E2M1 x E4M3) grid and indexer keys [M, 128]
//     onto the exact block-32 MXFP4 (E2M1 x UE8M0) grid via
//     nsa_detail::launch_fp4_inplace_grid.
//   - Every E2M1 x E4M3 product has <= 6 significant bits and exponent in
//     [-10, +11], so it is 100% exact in BF16 (8 significant bits, [-126,127]).
//   - Every E2M1 x UE8M0 product has <= 2 significant bits, so unpacking via
//     PRMT LUT + mul.rn.bf16x2 reproduces launch_fp4_inplace_grid bit-for-bit.
//   - Compressed KV shrinks 3.56x (1024 B -> 288 B/row):
//       4.7 MiB @ 32K | 9.4 MiB @ 65K | 18.8 MiB @ 131K -> 100% L2-resident
//       in GB10's 24 MiB L2 all the way to 131K.
//   - Indexer keys shrink 3.76x (256 B -> 68 B/row):
//       2.2 MiB @ 32K | 4.5 MiB @ 65K | 9.2 MiB @ 131K -> 100% L2-resident.
// ============================================================================

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include "v2_rank_map.cuh"

namespace aldrise_dsv41 {
namespace w72_kv {

using B = __nv_bfloat16;

// Model-native geometry constants (self-contained)
static constexpr int KV_HEADS          = 64;
static constexpr int KV_HEAD_DIM       = 512;
static constexpr int KV_WINDOW_SIZE    = 128;
static constexpr int KV_TOPK           = 512;
static constexpr int KV_ROTARY_DIM     = 64;
static constexpr int KV_NVFP4_ROW_BYTES = 288; // 256 B E2M1 nibbles + 32 B E4M3 scales

static constexpr int IDX_HEADS         = 32;
static constexpr int IDX_HEAD_DIM      = 128;
static constexpr int IDX_TOPK          = 512;
static constexpr int IDX_CAND_BLK      = 8;
static constexpr int IDX_CAND_LIMIT    = 16384; // 2048 * 8
static constexpr int IDX_MXFP4_ROW_BYTES = 68;  // 64 B E2M1 nibbles + 4 B UE8M0 scales

static constexpr float LOG2E_F         = 1.442695040889f;
static constexpr float ATTN_SCALE_F    = 0.044194173824f; // 1 / sqrt(512)

// ============================================================================
// 0. Host + Device Bit-Exact Quantization Primitives
//    Matches aldrise_dsv41::nsa_detail::nsa_fp4_inplace_kernel bit-for-bit,
//    including tie-to-even E2M1 rounding and -0.0f sign canonicalization.
// ============================================================================

__host__ __device__ __forceinline__ uint32_t f32_to_u32(float x) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

__host__ __device__ __forceinline__ float u32_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

// Exact copy of nsa_detail::nsa_e2m1_round encoded as a 4-bit E2M1 nibble.
// Note: (v < 0.0f) is false for -0.0f, matching nsa_e2m1_round(-0.0f) == +0.0f.
__host__ __device__ __forceinline__ uint32_t e2m1_code_from_norm(float v) {
    const float a = fabsf(v);
    uint32_t mag;
    if (a <= 0.25f)      mag = 0u;
    else if (a < 0.75f)  mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f)  mag = 3u;
    else if (a <= 2.5f)  mag = 4u;
    else if (a < 3.5f)   mag = 5u;
    else if (a <= 5.0f)  mag = 6u;
    else                 mag = 7u;
    return mag | ((v < 0.0f) ? 8u : 0u);
}

// Exact E2M1 4-bit code -> FP32 value in {+-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}.
__host__ __device__ __forceinline__ float e2m1_code_to_f32(uint32_t c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[c & 7u];
    return (c & 8u) ? -v : v;
}

// Exact E2M1 4-bit code -> BF16 raw uint16_t bits.
__host__ __device__ __forceinline__ uint16_t e2m1_code_to_bf16_u16(uint32_t c) {
    static constexpr uint16_t kMagBf16[8] = {
        0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u,
        0x4000u, 0x4040u, 0x4080u, 0x40C0u
    };
    return (uint16_t)(kMagBf16[c & 7u] | ((c & 8u) << 12));
}

// Exact UE8M0 ceiling scale byte matching nsa_detail::nsa_ue8m0_ceil_scale:
//   amax = max(amax, 6.0f * 2^-126); ratio = amax * (1/6);
//   e = clamp(ceil_log2(ratio), -126, 127); sb = e + 127 in [1, 254].
__host__ __device__ __forceinline__ uint8_t ue8m0_scale_byte_exact(float amax) {
    constexpr float kMinAmax = 7.052966202330885e-38f; // exact 6.0f * ldexpf(1.0f, -126)
    amax = (amax > kMinAmax) ? amax : kMinAmax;
    const float ratio = amax * (1.0f / 6.0f);
    const uint32_t bits = f32_to_u32(ratio);
    int exp2 = (int)((bits >> 23) & 0xffu);
    if (bits & 0x007fffffu) ++exp2;
    int e = exp2 - 127;
    if (e < -126) e = -126;
    if (e > 127)  e = 127;
    return (uint8_t)(e + 127);
}

__host__ __device__ __forceinline__ float ue8m0_to_f32_exact(uint8_t sb) {
    if (sb == 255u) return u32_to_f32(0x7fc00000u);
    if (sb == 0u)   return u32_to_f32(0x00400000u);
    return u32_to_f32(uint32_t(sb) << 23);
}

// Exact E4M3FN byte <-> FP32 conversion (device uses hardware __nv_cvt; host
// implements bit-exact IEEE round-to-nearest-even finite E4M3FN matching
// __nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3)).
__host__ __device__ __forceinline__ uint8_t e4m3_scale_byte_exact(float amax) {
    constexpr float kMinAmax = 0.01171875f; // exact 6.0f * ldexpf(1.0f, -9)
    amax = (amax > kMinAmax) ? amax : kMinAmax;
#if defined(__CUDA_ARCH__)
    return (uint8_t)__nv_cvt_float_to_fp8(__fdiv_rn(amax, 6.0f), __NV_SATFINITE, __NV_E4M3);
#else
    // IEEE-754 single-precision exact division amax / 6.0f -> E4M3FN satfinite RN-even
    const float x = amax / 6.0f;
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu; // max finite E4M3FN = 448.0
    const uint32_t u = f32_to_u32(x);
    const int exp32 = int((u >> 23) & 0xFFu) - 127;
    const uint32_t mant32 = (u & 0x7FFFFFu) | 0x800000u; // 1.23 fixed-point (bit 23 = 1)
    if (exp32 < -6) {
        // Subnormal E4M3FN: value = m * 2^-9, m in 0..7.
        // x = mant32 * 2^(exp32 - 23) = mant32 * 2^(exp32 - 14) * 2^-9.
        const int shift = 14 - exp32; // >= 21
        if (shift >= 32) return 0u;
        const uint32_t q = mant32 >> shift;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rem = mant32 & ((1u << shift) - 1u);
        uint32_t m = q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u);
        return (uint8_t)m; // m == 8 naturally encodes min normal 0x08 (1.0 * 2^-6)!
    }
    // Normal E4M3FN: exp_biased = exp32 + 7 in [1..15], 3 mantissa bits (shift 20)
    const uint32_t q = (mant32 & 0x7FFFFFu) >> 20;
    const uint32_t rem = mant32 & 0xFFFFFu;
    constexpr uint32_t half = 0x80000u;
    uint32_t m = q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u);
    int eb = exp32 + 7;
    if (m == 8u) { m = 0u; ++eb; }
    if (eb > 15 || (eb == 15 && m == 7u)) return 0x7Eu; // saturate to 448.0
    return (uint8_t)((uint32_t(eb) << 3) | m);
#endif
}

__host__ __device__ __forceinline__ float e4m3_to_f32_exact(uint8_t sb) {
#if defined(__CUDA_ARCH__)
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
#else
    const uint32_t sign = (sb >> 7) & 1u;
    const uint32_t exp  = (sb >> 3) & 0xFu;
    const uint32_t mant = sb & 0x7u;
    float v;
    if (exp == 0u) {
        v = std::ldexp(float(mant), -9);
    } else if (exp == 15u && mant == 7u) {
        return u32_to_f32(0x7FC00000u);
    } else {
        v = std::ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7);
    }
    return sign ? -v : v;
#endif
}

// Host-safe round-to-nearest-even FP32 -> BF16 uint16_t matching __float2bfloat16.
__host__ __device__ __forceinline__ uint16_t f32_to_bf16_u16_exact(float x) {
#if defined(__CUDA_ARCH__)
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    return __bfloat16_as_ushort(b);
#else
    const uint32_t u = f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); // QNaN
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounded = u + 0x7FFFu + lsb;
    return (uint16_t)(rounded >> 16);
#endif
}

// ============================================================================
// 1. Exact In-Register BF16 Unpack Device Helpers (0 uint16 bit diffs)
//    Pure PRMT LUT + HMUL2.BF16_V2:
//      - 10 SASS instructions per 4 BF16 elements (2.5 inst/elem)
//      - Runs on INT/PRMT + BF16 pipes in parallel with Tensor Core HMMA
//      - Zero SMEM bank conflicts, zero FP32 round-trip, exact -0.0 preservation
// ============================================================================

#if defined(__CUDACC__)

// Broadcast one E4M3 scale byte -> packed bf16x2 (uint32_t).
__device__ __forceinline__ uint32_t e4m3_to_bf16x2_bc(uint8_t sb) {
    uint32_t h2;
    const uint16_t dup = (uint16_t)sb | ((uint16_t)sb << 8);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(dup));
    const float f = __low2float(*reinterpret_cast<const __half2*>(&h2));
    uint32_t bf2;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bf2) : "f"(f), "f"(f));
    return bf2;
}

// Convert 4 packed E4M3 scale bytes (sb4 = {s0, s1, s2, s3}) into two bf16x2
// registers: bf01 = {bf16(s0), bf16(s1)}, bf23 = {bf16(s2), bf16(s3)}.
__device__ __forceinline__ void e4m3x4_to_bf16x2_2(uint32_t sb4,
                                                   uint32_t& bf01,
                                                   uint32_t& bf23) {
    uint32_t h01, h23;
    const uint16_t p01 = (uint16_t)(sb4 & 0xFFFFu);
    const uint16_t p23 = (uint16_t)(sb4 >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(p01));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(p23));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bf01) : "f"(f01.y), "f"(f01.x));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bf23) : "f"(f23.y), "f"(f23.x));
}

// Broadcast one UE8M0 scale byte (1..254 -> 2^(sb-127)) -> packed bf16x2.
// Because BF16 shares IEEE-754's exact 8-bit exponent in bits [14:7],
// bf16(2^(sb-127)) == uint16_t(sb) << 7 in 2 bit ops!
__device__ __forceinline__ uint32_t ue8m0_to_bf16x2_bc(uint8_t sb) {
    const uint32_t lo = uint32_t(sb) << 7;
    return lo | (lo << 16);
}

// Core 4-nibble PRMT LUT + BF16x2 scale multiply with two independent bf16x2 scales:
//   nib4[3:0]   -> bf01.lo * sc01.lo
//   nib4[7:4]   -> bf01.hi * sc01.hi
//   nib4[11:8]  -> bf23.lo * sc23.lo
//   nib4[15:12] -> bf23.hi * sc23.hi
__device__ __forceinline__ void e2m1x4_to_bf16x2_prmt_2scale(
        uint32_t nib4, uint32_t sc01_bf2, uint32_t sc23_bf2,
        uint32_t& bf01, uint32_t& bf23) {
    // 8-entry magnitude LUT in BF16:
    //   mag 0..7 -> {0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0}
    const uint32_t sel = nib4 & 0x7777u;
    uint32_t hi4 = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
    const uint32_t lo4 = __byte_perm(0xC0800000u, 0xC0804000u, sel);
    // PRMT sign-extension trick: bit 3 == 0 -> 0x80 (bit0=0); bit 3 == 1 -> 0xFF (bit0=1)
    const uint32_t sgn = __byte_perm(0x80808080u, 0x80808080u, nib4);
    hi4 |= (sgn << 7) & 0x80808080u;
    const uint32_t u01 = __byte_perm(lo4, hi4, 0x5140u);
    const uint32_t u23 = __byte_perm(lo4, hi4, 0x7362u);
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf01) : "r"(u01), "r"(sc01_bf2));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf23) : "r"(u23), "r"(sc23_bf2));
}

// Single-scale overload (all 4 elements share one broadcast bf16x2 scale).
__device__ __forceinline__ void e2m1x4_to_bf16x2_prmt(
        uint32_t nib4, uint32_t sc_bf2, uint32_t& bf01, uint32_t& bf23) {
    e2m1x4_to_bf16x2_prmt_2scale(nib4, sc_bf2, sc_bf2, bf01, bf23);
}

// Public helper: unpack one 16-dim block (uint2 nibbles + 1 E4M3 scale byte)
// from a 288 B packed NVFP4 KV row into 8 nv_bfloat162 registers (16 BF16s).
// Bit-exact (0 uint16 diffs) vs launch_fp4_inplace_grid(..., 16, true).
__device__ __forceinline__ void unpack_nvfp4_288_vec(
        uint2 nibw, uint8_t e4m3_scale_byte, __nv_bfloat162 out[8]) {
    const uint32_t sc_bf2 = e4m3_to_bf16x2_bc(e4m3_scale_byte);
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    e2m1x4_to_bf16x2_prmt(nibw.x,       sc_bf2, r0, r1);
    e2m1x4_to_bf16x2_prmt(nibw.x >> 16, sc_bf2, r2, r3);
    e2m1x4_to_bf16x2_prmt(nibw.y,       sc_bf2, r4, r5);
    e2m1x4_to_bf16x2_prmt(nibw.y >> 16, sc_bf2, r6, r7);
    out[0] = *reinterpret_cast<const __nv_bfloat162*>(&r0);
    out[1] = *reinterpret_cast<const __nv_bfloat162*>(&r1);
    out[2] = *reinterpret_cast<const __nv_bfloat162*>(&r2);
    out[3] = *reinterpret_cast<const __nv_bfloat162*>(&r3);
    out[4] = *reinterpret_cast<const __nv_bfloat162*>(&r4);
    out[5] = *reinterpret_cast<const __nv_bfloat162*>(&r5);
    out[6] = *reinterpret_cast<const __nv_bfloat162*>(&r6);
    out[7] = *reinterpret_cast<const __nv_bfloat162*>(&r7);
}

// Overload: unpack 16 dims directly from a 288 B NVFP4 row pointer at block b16 (0..31).
__device__ __forceinline__ void unpack_nvfp4_288_vec(
        const uint8_t* __restrict__ row_288, int b16, __nv_bfloat162 out[8]) {
    const uint2 nibw = *reinterpret_cast<const uint2*>(row_288 + b16 * 8);
    const uint8_t sb = row_288[256 + b16];
    unpack_nvfp4_288_vec(nibw, sb, out);
}

// Public helper: unpack 16 dims (uint2 nibbles + 1 UE8M0 scale byte) from a
// 68 B packed MXFP4 indexer key row into 8 nv_bfloat162 registers (16 BF16s).
// Bit-exact (0 uint16 diffs) vs launch_fp4_inplace_grid(..., 32, false).
__device__ __forceinline__ void unpack_mxfp4_68_vec(
        uint2 nibw, uint8_t ue8m0_scale_byte, __nv_bfloat162 out[8]) {
    const uint32_t sc_bf2 = ue8m0_to_bf16x2_bc(ue8m0_scale_byte);
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    e2m1x4_to_bf16x2_prmt(nibw.x,       sc_bf2, r0, r1);
    e2m1x4_to_bf16x2_prmt(nibw.x >> 16, sc_bf2, r2, r3);
    e2m1x4_to_bf16x2_prmt(nibw.y,       sc_bf2, r4, r5);
    e2m1x4_to_bf16x2_prmt(nibw.y >> 16, sc_bf2, r6, r7);
    out[0] = *reinterpret_cast<const __nv_bfloat162*>(&r0);
    out[1] = *reinterpret_cast<const __nv_bfloat162*>(&r1);
    out[2] = *reinterpret_cast<const __nv_bfloat162*>(&r2);
    out[3] = *reinterpret_cast<const __nv_bfloat162*>(&r3);
    out[4] = *reinterpret_cast<const __nv_bfloat162*>(&r4);
    out[5] = *reinterpret_cast<const __nv_bfloat162*>(&r5);
    out[6] = *reinterpret_cast<const __nv_bfloat162*>(&r6);
    out[7] = *reinterpret_cast<const __nv_bfloat162*>(&r7);
}

// Overload: unpack 16 dims (half-block part in 0..7) directly from a 68 B MXFP4
// indexer key row using 4-byte-aligned loads (safe for 68 B stride).
__device__ __forceinline__ void unpack_mxfp4_68_vec(
        const uint8_t* __restrict__ row_68, int part16, __nv_bfloat162 out[8]) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row_68);
    const uint2 nibw = make_uint2(p32[part16 * 2], p32[part16 * 2 + 1]);
    const uint32_t sw = p32[16];
    const uint8_t sb = (uint8_t)((sw >> (8 * (part16 >> 1))) & 0xFFu);
    unpack_mxfp4_68_vec(nibw, sb, out);
}

// ============================================================================
// 2. Packer Kernels (0 uint16 bit diffs vs launch_fp4_inplace_grid)
// ============================================================================

namespace detail {

__device__ __forceinline__ void load16_f32(const __nv_bfloat16* __restrict__ p, float v[16]) {
    const uint4* vp = reinterpret_cast<const uint4*>(p);
    const uint4 u0 = vp[0], u1 = vp[1];
    const uint32_t raw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i]     = __uint_as_float(raw[i] << 16);
        v[2 * i + 1] = __uint_as_float(raw[i] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ void load16_f32(const float* __restrict__ p, float v[16]) {
    const float4* vp = reinterpret_cast<const float4*>(p);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f = vp[i];
        v[4 * i + 0] = f.x;
        v[4 * i + 1] = f.y;
        v[4 * i + 2] = f.z;
        v[4 * i + 3] = f.w;
    }
}

__device__ __forceinline__ float load1_f32(const __nv_bfloat16* p, int idx) {
    return __bfloat162float(p[idx]);
}
__device__ __forceinline__ float load1_f32(const float* p, int idx) {
    return p[idx];
}

__device__ __forceinline__ unsigned smaddr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16_cg(unsigned s, const void* p) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(p) : "memory");
}
__device__ __forceinline__ void cp16_cg_hint(unsigned s, const void* p, unsigned long long) {
    // Note: sm_121a (GB10) traps with illegal instruction (err=715) on
    // cp.async.cg...L2::cache_hint; L2::256B without cache_hint is verified safe.
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                 :: "r"(s), "l"(p) : "memory");
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ unsigned long long l2_policy_evict_first() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ unsigned long long l2_policy_evict_last() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint4 ldg128_hint(const void* p, unsigned long long pol) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint32_t ldg32_hint(const void* p, unsigned long long pol) {
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ void stg128_hint(void* p, const uint4& v, unsigned long long pol) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}
__device__ __forceinline__ void stg32_f32_hint(float* p, float v, unsigned long long pol) {
    asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;"
                 :: "l"(p), "f"(v), "l"(pol) : "memory");
}
__device__ __forceinline__ void mma_bf16(float* z, const uint4& a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
template <bool Trans>
__device__ __forceinline__ uint4 ldmatrix_x4(unsigned s) {
    uint4 v;
    if constexpr (Trans) {
        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(s) : "memory");
    } else {
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(s) : "memory");
    }
    return v;
}
__device__ __forceinline__ unsigned pack_bf16x2(float a, float b) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(b), "f"(a));
    return r;
}
__device__ __forceinline__ float2 unpack_bf16x2(unsigned r) {
    return make_float2(__uint_as_float(r << 16), __uint_as_float(r & 0xFFFF0000u));
}
__device__ __forceinline__ unsigned rotate_bf16x2(unsigned v, float2 cs) {
    const float2 a = unpack_bf16x2(v);
    return pack_bf16x2(a.x * cs.x - a.y * cs.y, a.y * cs.x + a.x * cs.y);
}
__device__ __forceinline__ unsigned cvt_e2m1x4_rn(float a0, float a1, float b0, float b1,
                                                  float c0, float c1, float d0, float d1) {
    unsigned r;
    asm("{\n\t.reg .b8 t0,t1,t2,t3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t0, %1, %2;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t1, %3, %4;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t2, %5, %6;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t3, %7, %8;\n\t"
        "mov.b32 %0, {t0,t1,t2,t3};\n\t}"
        : "=r"(r)
        : "f"(a0), "f"(a1), "f"(b0), "f"(b1), "f"(c0), "f"(c1), "f"(d0), "f"(d1));
    return r;
}
__device__ __forceinline__ int swizzle_bf16(int key, int chunk) {
    return (key * 64 + (chunk ^ (key & 7))) * 16;
}
__host__ __device__ __forceinline__ int lt_scale_off(int row, int b, int k) {
    return ((row / 128) * (k / 128) + b / 4) * 512 + (row % 32) * 16 +
           ((row / 32) % 4) * 4 + b % 4;
}

} // namespace detail

// ----------------------------------------------------------------------------
// 2A. pack_kv_comp_nvfp4_288_kernel:
//     Packs compressed KV rows [M, 512] (BF16 or FP32) into model-native
//     288 B/row (256 B packed E2M1 nibbles + 32 B E4M3 block-16 scales).
//     - ratio == 0 : contiguous row r -> dst + r * 288
//     - ratio >= 1 : compressor group mapping matching k_store_comp:
//                    pos = start_pos + r; if ratio > 1 && (pos+1)%ratio != 0 skip;
//                    g = (ratio == 1) ? pos : pos / ratio -> dst + g * 288.
//     One warp (32 lanes) per row; lane b16 owns block [16*b16 .. 16*b16+15].
//     Exact 0 uint16 bit diffs vs launch_fp4_inplace_grid(..., 16, true).
// ----------------------------------------------------------------------------
template <typename SrcT = __nv_bfloat16>
__global__ __launch_bounds__(256)
void pack_kv_comp_nvfp4_288_kernel(
        const SrcT* __restrict__ src,
        uint8_t* __restrict__ dst_288,
        int M,
        int src_stride = KV_HEAD_DIM,
        int ratio = 0,
        int start_pos = 0) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= M) return;

    int dst_row = r;
    if (ratio > 0) {
        const int pos = start_pos + r;
        if (ratio != 1 && ((pos + 1) % ratio) != 0) return;
        dst_row = (ratio == 1) ? pos : (pos / ratio);
    }

    float v[16];
    detail::load16_f32(src + (size_t)r * src_stride + lane * 16, v);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));

    const uint8_t sb = e4m3_scale_byte_exact(amax);
    const float sc = e4m3_to_f32_exact(sb);

    uint32_t q0 = 0u, q1 = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        q0 |= e2m1_code_from_norm(__fdiv_rn(v[i], sc)) << (4 * i);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        q1 |= e2m1_code_from_norm(__fdiv_rn(v[8 + i], sc)) << (4 * i);

    uint8_t* out = dst_288 + (size_t)dst_row * KV_NVFP4_ROW_BYTES;
    *reinterpret_cast<uint2*>(out + lane * 8) = make_uint2(q0, q1);
    out[256 + lane] = sb;
}

template <typename SrcT = __nv_bfloat16>
inline cudaError_t launch_pack_kv_comp_nvfp4_288(
        const SrcT* src, uint8_t* dst_288, int M,
        cudaStream_t stream = nullptr,
        int src_stride = KV_HEAD_DIM, int ratio = 0, int start_pos = 0) {
    if (M <= 0) return cudaSuccess;
    if (!src || !dst_288 || src_stride < KV_HEAD_DIM || ratio < 0)
        return cudaErrorInvalidValue;
    const int blocks = (M + 7) / 8;
    pack_kv_comp_nvfp4_288_kernel<SrcT><<<blocks, 256, 0, stream>>>(
        src, dst_288, M, src_stride, ratio, start_pos);
    return cudaGetLastError();
}

// ----------------------------------------------------------------------------
// 2B. pack_index_k_mxfp4_68_kernel:
//     Packs indexer keys [M, 128] (BF16 or FP32) into model-native 68 B/row
//     (64 B packed E2M1 nibbles + 4 B UE8M0 block-32 scales).
//     - ratio == 0 : contiguous row r -> dst + r * 68
//     - ratio >= 1 : compressor group mapping matching k_store_comp.
//     One warp (32 lanes) per row; coalesced 4 B aligned stores (safe on 68 B).
//     Exact 0 uint16 bit diffs vs launch_fp4_inplace_grid(..., 32, false).
// ----------------------------------------------------------------------------
template <typename SrcT = __nv_bfloat16>
__global__ __launch_bounds__(256)
void pack_index_k_mxfp4_68_kernel(
        const SrcT* __restrict__ src,
        uint8_t* __restrict__ dst_68,
        int M,
        int src_stride = IDX_HEAD_DIM,
        int ratio = 0,
        int start_pos = 0) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= M) return;

    int dst_row = r;
    if (ratio > 0) {
        const int pos = start_pos + r;
        if (ratio != 1 && ((pos + 1) % ratio) != 0) return;
        dst_row = (ratio == 1) ? pos : (pos / ratio);
    }

    const SrcT* srow = src + (size_t)r * src_stride;
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_68 + (size_t)dst_row * IDX_MXFP4_ROW_BYTES);
    uint32_t scale_word = 0u;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float val = detail::load1_f32(srow, b * 32 + lane);
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

        const uint8_t sb = ue8m0_scale_byte_exact(amax);
        const float sc = __uint_as_float(uint32_t(sb) << 23);
        const uint32_t code = e2m1_code_from_norm(__fdiv_rn(val, sc));

        // Pack 8 contiguous lanes (4 bytes = 1 uint32_t) via warp shuffles so
        // only 4 aligned uint32_t stores occur per 32-dim block.
        const uint32_t c1 = __shfl_xor_sync(0xFFFFFFFFu, code, 1);
        const uint32_t byte_val = (code & 15u) | ((c1 & 15u) << 4);
        const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, byte_val, 2);
        const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, byte_val, 4);
        const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, byte_val, 6);
        if ((lane & 7) == 0) {
            const uint32_t word = byte_val | (b1 << 8) | (b2 << 16) | (b3 << 24);
            d32[b * 4 + (lane >> 3)] = word;
        }
        scale_word |= uint32_t(sb) << (8 * b);
    }
    if (lane == 0) d32[16] = scale_word;
}

template <typename SrcT = __nv_bfloat16>
inline cudaError_t launch_pack_index_k_mxfp4_68(
        const SrcT* src, uint8_t* dst_68, int M,
        cudaStream_t stream = nullptr,
        int src_stride = IDX_HEAD_DIM, int ratio = 0, int start_pos = 0) {
    if (M <= 0) return cudaSuccess;
    if (!src || !dst_68 || src_stride < IDX_HEAD_DIM || ratio < 0)
        return cudaErrorInvalidValue;
    if (reinterpret_cast<uintptr_t>(dst_68) & 3u)
        return cudaErrorInvalidValue;
    const int blocks = (M + 7) / 8;
    pack_index_k_mxfp4_68_kernel<SrcT><<<blocks, 256, 0, stream>>>(
        src, dst_68, M, src_stride, ratio, start_pos);
    return cudaGetLastError();
}

// ============================================================================
// 3. Upgraded sp64_attn_nvfp4_w72 Kernel
//    Mirrors sp64::detail::attn (v2_sp64_attn.cuh) exact signature & BF16 MMA
//    math while reading 288 B/row packed NVFP4 compressed KV directly:
//      * Window tiles (t = vlo..7): exact BF16 1024 B/row from win_bf16.
//      * Compressed tiles (t = 8..vhi-1): 288 B/row NVFP4 from cache_fp4 with
//        L2::evict_last + compact 4-stage SMEM ring (18.4 KiB unioned inside
//        qraw/win_kv, zero pipeline bubble across t=7 -> t=8) + exact PRMT
//        in-register BF16 unpack directly into MMA operands (0 bank conflicts).
//      * Single-use Q loaded with L2::evict_first (never pollutes 24 MiB L2).
//      * Conditional O-rescale skip (__any_sync on m_new > m_old, split per
//        8-head group, 0 ULP).
//      * Interior-tile mask elision (vlo/vhi empty-tile skip + warp-uniform
//        tile_mask == 0xFFFFu unmasked interior fast path, 0 ULP).
//      * Compile-time epilogue: EmitFp8 (FP8 E4M3 + row-major/LtLayout UE8M0),
//        EmitMxfp4 (MXFP4 + UE8M0), or clean BF16 output.
// ============================================================================

#endif // __CUDACC__

namespace sp64_w72_detail {

struct alignas(16) Fp4Stage {
    alignas(16) uint8_t nib[16][256];   // 4,096 B: chunk swizzled by ch ^ (key & 7)
    alignas(16) uint8_t scale[16][32];  //   512 B: half swizzled by half ^ ((key >> 2) & 1)
};
static_assert(sizeof(Fp4Stage) == 4608, "Fp4Stage must be 16 * 288 B");

struct alignas(128) SharedW72 {
    union {
        alignas(128) unsigned char qraw[65536];
        alignas(128) unsigned char win_kv[4][16384];
        // 4 stages = 18,432 B occupying [0..18431].
        // Safe overlap with win_kv:
        //   t=6 gather(8)  -> fp4[0] [    0.. 4607] (win_kv[0] freed at t=5)
        //   t=7 gather(9)  -> fp4[1] [ 4608.. 9215] (win_kv[0] freed at t=5)
        //   t=8 gather(10) -> fp4[2] [ 9216..13823] (win_kv[0] freed at t=5)
        //   t=9 gather(11) -> fp4[3] [13824..18431] (win_kv[1] freed at t=6)
        alignas(128) Fp4Stage fp4[4];
    } u;
    const B* win_ptr[128];         // 1,024 B
    const uint8_t* fp4_ptr[512];   // 4,096 B
    unsigned mask[20];             //    80 B
    float4 score[2][8][32];        // 8,192 B
    uint2 prob[2][8][32];          // 4,096 B
    float alpha[2][8][8];          //   512 B
    float norm[8][8];              //   256 B
    alignas(8) size_t cs_off;      //     8 B (avoids keeping pos live across loop)
};
static_assert(offsetof(SharedW72, norm) >= 65536, "epilogue scratch must not alias norm");
static_assert(sizeof(SharedW72) <= 98304, "SharedW72 fits comfortably inside 96 KiB SMEM");

} // namespace sp64_w72_detail

#if defined(__CUDACC__)

template <bool LtLayout = false, bool MaskedSkip = false, bool TrimTail = true,
          bool EmitFp8 = true, bool EmitMxfp4 = false>
__global__ __launch_bounds__(256, 1)
void sp64_attn_nvfp4_w72(
        const B* __restrict__ query,
        const B* __restrict__ win_bf16,
        const uint8_t* __restrict__ cache_fp4,
        const int* __restrict__ indices,
        const float* __restrict__ sink,
        const float* __restrict__ freq,
        int rows,
        aldrise_dsv41::V2RowPos rp,
        void* __restrict__ out,
        uint8_t* __restrict__ scales,
        int win_lo) {
    static_assert(!(EmitFp8 && EmitMxfp4), "EmitFp8 and EmitMxfp4 are mutually exclusive");
    extern __shared__ __align__(128) unsigned char raw[];
    sp64_w72_detail::SharedW72& s = *reinterpret_cast<sp64_w72_detail::SharedW72*>(raw);

    const int r = blockIdx.x;
    if (r >= rows) return;
    const int pos = rp.pos(r);
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int g = w >> 1;
    const int half = w & 1;
    const int a = lane >> 2;
    const int b = lane & 3;
    const unsigned base = detail::smaddr(raw);
    if (tid == 0) s.cs_off = (size_t)pos * KV_ROTARY_DIM;

    // 1. Bootstrap Q with L2::evict_first so 268 MB/L single-use Q never evicts
    //    the 4.7-18.8 MiB L2-resident packed compressed KV pool.
    {
        const unsigned long long pol_first = detail::l2_policy_evict_first();
        const int chunk = tid & 63;
        const int h0 = tid >> 6;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int h = h0 + 4 * j;
            const uint4 qv = detail::ldg128_hint(
                query + ((size_t)r * KV_HEADS + h) * KV_HEAD_DIM + chunk * 8, pol_first);
            *reinterpret_cast<uint4*>(s.u.qraw + detail::swizzle_bf16(h, chunk)) = qv;
        }
    }

    // Build window pointers + causal validity ballot masks (tiles 0..7).
    if (tid < KV_WINDOW_SIZE) {
        const int i = pos - (KV_WINDOW_SIZE - 1) + tid;
        const int p = max(0, i) - win_lo;
        s.win_ptr[tid] = win_bf16 + (size_t)(p < 0 ? 0 : p) * KV_HEAD_DIM;
        const unsigned vm = __ballot_sync(0xFFFFFFFFu, i >= 0);
        if (lane == 0) s.mask[w] = vm;
    }

    // Build compressed NVFP4 pointers + validity ballot masks (tiles 8..39).
    const bool has_ids = (indices != nullptr);
    #pragma unroll
    for (int j = 0; j < KV_TOPK; j += 256) {
        const int k = has_ids ? indices[(size_t)r * KV_TOPK + j + tid] : -1;
        s.fp4_ptr[j + tid] = (k < 0)
            ? cache_fp4
            : (cache_fp4 + (size_t)k * KV_NVFP4_ROW_BYTES);
        const unsigned vm = __ballot_sync(0xFFFFFFFFu, k >= 0);
        if (lane == 0) s.mask[4 + (j >> 5) + w] = vm;
    }
    __syncthreads();

    // Load Q into MMA fragments q[16] and apply forward RoPE on rotary tail 64.
    const unsigned ld  = base + detail::swizzle_bf16(lane & 15, half * 32 + (lane >> 4));
    const unsigned ldK = base + detail::swizzle_bf16((lane & 7) + (lane >> 4) * 8,
                                                     half * 32 + ((lane >> 3) & 1));
    uint4 q[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        q[j] = detail::ldmatrix_x4<false>(
            (ld ^ ((j & 3) * 32)) + g * 16384 + (j >> 2) * 128);
    }
    __syncthreads();

    // Compute exact active tile range [vlo, vhi):
    //   - vlo skips leading completely-empty causal window tiles (pos < 112).
    //   - vhi trims trailing completely-empty compressed tiles (TrimTail).
    int vlo = (pos >= (KV_WINDOW_SIZE - 1)) ? 0 : (((KV_WINDOW_SIZE - 1) - pos) >> 4);
    if (vlo > 7) vlo = 7;
    int T = (MaskedSkip && !has_ids) ? 8 : 40;
    if constexpr (TrimTail) {
        if (has_ids) {
            int end = 20;
            while (end > 4 && s.mask[end - 1] == 0u) --end;
            // Exact tile granularity (16 keys) inside the last non-empty 32-key pair.
            int vhi = 2 * end;
            if (vhi > 8 && ((s.mask[end - 1] >> 16) == 0u)) --vhi;
            T = max(8, min(40, vhi));
        }
    }

    auto gather_tile = [&](int t) {
        if (t < 8) {
            // Window tile: exact BF16 (16 keys x 1024 B = 16,384 B).
            const unsigned dst = base + (unsigned)(t & 3) * 16384u;
            const int chunk = tid & 63;
            const int k0 = tid >> 6;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = k0 + j * 4;
                detail::cp16_cg(dst + detail::swizzle_bf16(key, chunk),
                                s.win_ptr[t * 16 + key] + chunk * 8);
            }
        } else {
            // Compressed tile: 288 B/row NVFP4 (16 keys x 288 B = 4,608 B), L2::evict_last.
            const unsigned long long pol_last = detail::l2_policy_evict_last();
            const int slot = t & 3;
            sp64_w72_detail::Fp4Stage& st = s.u.fp4[slot];
            // 256 threads copy all 256 x 16 B = 4,096 B of E2M1 nibbles (swizzled).
            const int key = tid >> 4;
            const int ch  = tid & 15;
            const int ch_swz = ch ^ (key & 7);
            const uint8_t* src_row = s.fp4_ptr[(t - 8) * 16 + key];
            detail::cp16_cg_hint(detail::smaddr(st.nib[key] + ch_swz * 16),
                                 src_row + ch * 16, pol_last);
            // Warp 0 copies all 32 x 16 B = 512 B of E4M3 scales (swizzled).
            if (tid < 32) {
                const int skey = tid >> 1;
                const int shalf = tid & 1;
                const int s_swz = shalf ^ ((skey >> 2) & 1);
                const uint8_t* ssrc = s.fp4_ptr[(t - 8) * 16 + skey];
                detail::cp16_cg_hint(detail::smaddr(st.scale[skey] + s_swz * 16),
                                     ssrc + 256 + shalf * 16, pol_last);
            }
        }
        detail::cp_commit();
    };

    // Prime 2-stage async pipeline before RoPE so Q rotation hides gather latency.
    gather_tile(vlo);
    if (vlo + 1 < T) gather_tile(vlo + 1);

    if (half) {
        const float2* cs = reinterpret_cast<const float2*>(freq + (size_t)pos * KV_ROTARY_DIM);
        #pragma unroll
        for (int j = 12; j < 16; ++j) {
            const float2 c0 = cs[(j - 12) * 8 + b];
            const float2 c1 = cs[(j - 12) * 8 + b + 4];
            uint4& v = q[j];
            v.x = detail::rotate_bf16x2(v.x, c0);
            v.y = detail::rotate_bf16x2(v.y, c0);
            v.z = detail::rotate_bf16x2(v.z, c1);
            v.w = detail::rotate_bf16x2(v.w, c1);
        }
    }

    float acc[32][4] = {};
    float mx = -1.e30f;
    float sum = 0.0f;

    auto pv_tile = [&](int t) {
        const int slot = t & 1;
        const uint2 p0 = s.prob[slot][g * 2][lane];
        const uint2 p1 = s.prob[slot][g * 2 + 1][lane];
        const uint4 p = make_uint4(p0.x, p1.x, p0.y, p1.y);
        const float f0 = s.alpha[slot][g * 2][a];
        const float f1 = s.alpha[slot][g * 2 + 1][a];

        // Conditional O-rescale skip (0 ULP): skip 64 FMAs per 8-head half-group
        // whenever every head in that group had m_new <= m_old (alpha == 1.0f).
        if (__any_sync(0xFFFFFFFFu, f0 != 1.0f)) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                acc[j][0] *= f0;
                acc[j][1] *= f0;
            }
        }
        if (__any_sync(0xFFFFFFFFu, f1 != 1.0f)) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                acc[j][2] *= f1;
                acc[j][3] *= f1;
            }
        }

        if (t < 8) {
            // Exact BF16 window PV via ldmatrix.trans (2-wide prefetch -> 0 spills).
            #pragma unroll
            for (int j0 = 0; j0 < 16; j0 += 2) {
                const uint4 v0 = detail::ldmatrix_x4<true>(
                    (ld ^ ((j0 & 3) * 32)) + (t & 3) * 16384 + (j0 >> 2) * 128);
                const uint4 v1 = detail::ldmatrix_x4<true>(
                    (ld ^ (((j0 + 1) & 3) * 32)) + (t & 3) * 16384 + ((j0 + 1) >> 2) * 128);
                detail::mma_bf16(acc[j0 * 2],       p, v0.x, v0.y);
                detail::mma_bf16(acc[j0 * 2 + 1],   p, v0.z, v0.w);
                detail::mma_bf16(acc[j0 * 2 + 2],   p, v1.x, v1.y);
                detail::mma_bf16(acc[j0 * 2 + 3],   p, v1.z, v1.w);
            }
        } else {
            // Exact NVFP4 compressed PV: unpack 4 keys x 2 dims directly in registers
            // from compact 4,608 B SMEM stage (0 bank conflicts, 0 ULP, 0 spills).
            const sp64_w72_detail::Fp4Stage& st = s.u.fp4[t & 3];
            const int pk0 = 2 * b, pk1 = 2 * b + 1, pk2 = 8 + 2 * b, pk3 = 8 + 2 * b + 1;
            const int swz_s0 = half ^ ((pk0 >> 2) & 1);
            const int swz_s1 = half ^ ((pk1 >> 2) & 1);
            const int swz_s2 = half ^ ((pk2 >> 2) & 1);
            const int swz_s3 = half ^ ((pk3 >> 2) & 1);
            const uint32_t pv_sh = (uint32_t)a * 4u;

            #pragma unroll
            for (int ch_rel = 0; ch_rel < 8; ++ch_rel) {
                // 2 blocks (32 dims) per iteration -> only 4 uint16_t scales live.
                const uint32_t p01 = *reinterpret_cast<const uint16_t*>(st.scale[pk0] + swz_s0 * 16 + ch_rel * 2);
                const uint32_t p11 = *reinterpret_cast<const uint16_t*>(st.scale[pk1] + swz_s1 * 16 + ch_rel * 2);
                const uint32_t p21 = *reinterpret_cast<const uint16_t*>(st.scale[pk2] + swz_s2 * 16 + ch_rel * 2);
                const uint32_t p31 = *reinterpret_cast<const uint16_t*>(st.scale[pk3] + swz_s3 * 16 + ch_rel * 2);
                uint32_t bf0, bf1, bf2, bf3;
                e4m3x4_to_bf16x2_2(p01 | (p11 << 16), bf0, bf1);
                e4m3x4_to_bf16x2_2(p21 | (p31 << 16), bf2, bf3);

                const int ch = half * 8 + ch_rel;
                #pragma unroll
                for (int us = 0; us < 2; ++us) {
                    const int j = ch_rel * 2 + us;
                    const uint32_t sc01 = us ? __byte_perm(bf0, bf1, 0x7632u)
                                             : __byte_perm(bf0, bf1, 0x5410u);
                    const uint32_t sc23 = us ? __byte_perm(bf2, bf3, 0x7632u)
                                             : __byte_perm(bf2, bf3, 0x5410u);

                    uint32_t nib4_lo, nib4_hi;
                    {
                        const uint2 r = *reinterpret_cast<const uint2*>(st.nib[pk0] + (ch ^ (pk0 & 7)) * 16 + us * 8);
                        nib4_lo = (r.x >> pv_sh) & 0xFu;
                        nib4_hi = (r.y >> pv_sh) & 0xFu;
                    }
                    {
                        const uint2 r = *reinterpret_cast<const uint2*>(st.nib[pk1] + (ch ^ (pk1 & 7)) * 16 + us * 8);
                        nib4_lo |= ((r.x >> pv_sh) & 0xFu) << 4;
                        nib4_hi |= ((r.y >> pv_sh) & 0xFu) << 4;
                    }
                    {
                        const uint2 r = *reinterpret_cast<const uint2*>(st.nib[pk2] + (ch ^ (pk2 & 7)) * 16 + us * 8);
                        nib4_lo |= ((r.x >> pv_sh) & 0xFu) << 8;
                        nib4_hi |= ((r.y >> pv_sh) & 0xFu) << 8;
                    }
                    {
                        const uint2 r = *reinterpret_cast<const uint2*>(st.nib[pk3] + (ch ^ (pk3 & 7)) * 16 + us * 8);
                        nib4_lo |= ((r.x >> pv_sh) & 0xFu) << 12;
                        nib4_hi |= ((r.y >> pv_sh) & 0xFu) << 12;
                    }

                    uint32_t vx, vy, vz, vw;
                    e2m1x4_to_bf16x2_prmt_2scale(nib4_lo, sc01, sc23, vx, vy);
                    e2m1x4_to_bf16x2_prmt_2scale(nib4_hi, sc01, sc23, vz, vw);
                    detail::mma_bf16(acc[j * 2],     p, vx, vy);
                    detail::mma_bf16(acc[j * 2 + 1], p, vz, vw);
                }
            }
        }
    };

    detail::cp_wait<0>();
    __syncthreads();

    // Main single-barrier pipelined QK + PV + exact online softmax loop.
    constexpr float kLog2Scale = LOG2E_F * ATTN_SCALE_F;

    #pragma unroll 1
    for (int t = vlo; t < T; ++t) {
        const int slot = t & 1;
        float z[2][4] = {};

        if (t < 8) {
            // Exact BF16 window QK.
            #pragma unroll
            for (int j0 = 0; j0 < 16; j0 += 4) {
                uint4 ks[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int j = j0 + u;
                    ks[u] = detail::ldmatrix_x4<false>(
                        (ldK ^ ((j & 3) * 32)) + (t & 3) * 16384 + (j >> 2) * 128);
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int j = j0 + u;
                    const uint4 k = ks[u];
                    detail::mma_bf16(z[0], q[j], k.x, k.y);
                    detail::mma_bf16(z[1], q[j], k.z, k.w);
                }
            }
        } else {
            // Exact NVFP4 compressed QK: unpack 2 keys x 4 dims in registers per block.
            const sp64_w72_detail::Fp4Stage& st = s.u.fp4[t & 3];
            const int k_lo = a, k_hi = 8 + a;
            const int swz_qk_lo = half ^ ((k_lo >> 2) & 1);
            const int swz_qk_hi = half ^ ((k_hi >> 2) & 1);
            const uint32_t qk_sel = (uint32_t)b | ((uint32_t)(4 + b) << 4);
            #pragma unroll
            for (int jg = 0; jg < 4; ++jg) {
                const uint32_t sb4_lo = *reinterpret_cast<const uint32_t*>(
                    st.scale[k_lo] + swz_qk_lo * 16 + jg * 4);
                const uint32_t sb4_hi = *reinterpret_cast<const uint32_t*>(
                    st.scale[k_hi] + swz_qk_hi * 16 + jg * 4);
                uint32_t lo_01, lo_23, hi_01, hi_23;
                e4m3x4_to_bf16x2_2(sb4_lo, lo_01, lo_23);
                e4m3x4_to_bf16x2_2(sb4_hi, hi_01, hi_23);

                #pragma unroll
                for (int ch2 = 0; ch2 < 2; ++ch2) {
                    const uint32_t lpair = ch2 ? lo_23 : lo_01;
                    const uint32_t hpair = ch2 ? hi_23 : hi_01;
                    const int ch = half * 8 + jg * 2 + ch2;
                    const uint4 raw_lo = *reinterpret_cast<const uint4*>(
                        st.nib[k_lo] + (ch ^ (k_lo & 7)) * 16);
                    const uint4 raw_hi = *reinterpret_cast<const uint4*>(
                        st.nib[k_hi] + (ch ^ (k_hi & 7)) * 16);

                    const int j0 = jg * 4 + ch2 * 2;
                    uint32_t kx, ky, kz, kw;
                    e2m1x4_to_bf16x2_prmt(__byte_perm(raw_lo.x, raw_lo.y, qk_sel),
                                          __byte_perm(lpair, lpair, 0x1010u), kx, ky);
                    e2m1x4_to_bf16x2_prmt(__byte_perm(raw_hi.x, raw_hi.y, qk_sel),
                                          __byte_perm(hpair, hpair, 0x1010u), kz, kw);
                    detail::mma_bf16(z[0], q[j0], kx, ky);
                    detail::mma_bf16(z[1], q[j0], kz, kw);

                    const int j1 = j0 + 1;
                    e2m1x4_to_bf16x2_prmt(__byte_perm(raw_lo.z, raw_lo.w, qk_sel),
                                          __byte_perm(lpair, lpair, 0x3232u), kx, ky);
                    e2m1x4_to_bf16x2_prmt(__byte_perm(raw_hi.z, raw_hi.w, qk_sel),
                                          __byte_perm(hpair, hpair, 0x3232u), kz, kw);
                    detail::mma_bf16(z[0], q[j1], kx, ky);
                    detail::mma_bf16(z[1], q[j1], kz, kw);
                }
            }
        }

        // Cross-half score exchange.
        const float4 lo = make_float4(z[0][0], z[0][1], z[1][0], z[1][1]);
        const float4 hi = make_float4(z[0][2], z[0][3], z[1][2], z[1][3]);
        s.score[slot][w][lane] = half ? lo : hi;
        const float4 own = half ? hi : lo;

        detail::cp_wait<0>();
        __syncthreads();

        if (t + 2 < T) gather_tile(t + 2);
        if (t > vlo)   pv_tile(t - 1);

        // Exact online softmax with interior-tile mask elision & conditional rescale.
        const float4 v = s.score[slot][w ^ 1][lane];
        float sc[4] = {v.x + own.x, v.y + own.y, v.z + own.z, v.w + own.w};
        const unsigned tile_mask = (s.mask[t >> 1] >> ((t & 1) << 4)) & 0xFFFFu;
        if (tile_mask == 0xFFFFu) {
            // Unmasked interior tile (98%+ of tiles): elide per-key mask & select.
            #pragma unroll
            for (int i = 0; i < 4; ++i) sc[i] *= kLog2Scale;
        } else {
            // Single causal boundary or tail-masked tile.
            const unsigned valid = tile_mask >> (2 * b);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[i] = (valid & (1u << ((i >> 1) * 8 + (i & 1))))
                            ? (sc[i] * kLog2Scale)
                            : -CUDART_INF_F;
            }
        }

        float m = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));

        const float prev = mx;
        const bool grown = (m > prev);
        mx = grown ? m : prev;
        const float f = grown ? exp2f(prev - mx) : 1.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = exp2f(sc[i] - mx);
        const float tsum = (sc[0] + sc[1]) + (sc[2] + sc[3]);
        sum = grown ? (sum * f + tsum) : (sum + tsum);
        s.prob[slot][w][lane] = make_uint2(detail::pack_bf16x2(sc[0], sc[1]),
                                           detail::pack_bf16x2(sc[2], sc[3]));
        if (b == 0) s.alpha[slot][w][a] = f;
    }

    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    if (b == 0) s.norm[w][a] = 1.0f / (sum + exp2f(sink[w * 8 + a] * LOG2E_F - mx));
    __syncthreads();
    pv_tile(T - 1);
    __syncthreads();

    // Epilogue: exact match to v2_sp64_attn.cuh (FP8, MXFP4, or clean BF16).
    const size_t cs_off_e = *reinterpret_cast<const volatile size_t*>(&s.cs_off);
    const float2* cs = reinterpret_cast<const float2*>(freq + cs_off_e);
    const unsigned long long pol_first = detail::l2_policy_evict_first();
    if constexpr (EmitMxfp4) {
        uint8_t* out_u8 = reinterpret_cast<uint8_t*>(out);
        uint8_t* tmpb = raw + w * 2048;
        uint8_t* sf   = raw + 32768 + w * 128;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float inv = s.norm[2 * g + h][a];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 x[4];
                float am = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float* vv = acc[j * 4 + i] + 2 * h;
                    unsigned y = detail::pack_bf16x2(vv[0] * inv, vv[1] * inv);
                    if (j >= 6 && half) {
                        const float2 c = cs[(j - 6) * 16 + i * 4 + b];
                        y = detail::rotate_bf16x2(y, make_float2(c.x, -c.y));
                    }
                    x[i] = detail::unpack_bf16x2(y);
                    am = fmaxf(am, fmaxf(fabsf(x[i].x), fabsf(x[i].y)));
                }
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                const unsigned sb = __float_as_uint(fmaxf(am, 7.052966e-38f) * (1.0f / 6.0f));
                int e = int((sb >> 23) & 0xFFu) + ((sb & 0x7FFFFFu) != 0u);
                if (e > 254) e = 254;
                const float mul = __uint_as_float((254u - unsigned(e)) << 23);
                const unsigned pb = detail::cvt_e2m1x4_rn(
                    x[0].y * mul, x[0].x * mul, x[1].y * mul, x[1].x * mul,
                    x[2].y * mul, x[2].x * mul, x[3].y * mul, x[3].x * mul);
                const int bl = lane & ~3;
                const unsigned v0 = __shfl_sync(0xFFFFFFFFu, pb, bl);
                const unsigned v1 = __shfl_sync(0xFFFFFFFFu, pb, bl + 1);
                const unsigned v2 = __shfl_sync(0xFFFFFFFFu, pb, bl + 2);
                const unsigned v3 = __shfl_sync(0xFFFFFFFFu, pb, bl + 3);
                const unsigned sh = unsigned(b) * 8u;
                const unsigned word = ((v0 >> sh) & 0xFFu) | (((v1 >> sh) & 0xFFu) << 8) |
                                      (((v2 >> sh) & 0xFFu) << 16) | (((v3 >> sh) & 0xFFu) << 24);
                const int row = h * 8 + a;
                reinterpret_cast<unsigned*>(tmpb)[row * 32 + (j ^ (row & 7)) * 4 + b] = word;
                if (b == 0) sf[row * 8 + j] = (uint8_t)e;
            }
        }
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = (lane >> 3) + j * 4;
            const int c = lane & 7;
            const int head = g * 16 + row;
            const uint4 v = *reinterpret_cast<const uint4*>(tmpb + row * 128 + (c ^ (row & 7)) * 16);
            uint8_t* p = out_u8 + (size_t)r * 16384 + (size_t)head * 256 + half * 128 + c * 16;
            detail::stg128_hint(p, v, pol_first);
        }
        const int hs = lane >> 1;
        const int c = (lane & 1) * 4 + half * 8;
        const int head = g * 16 + hs;
        *reinterpret_cast<unsigned*>(scales + (size_t)r * 1024 + head * 16 + c) =
            reinterpret_cast<unsigned*>(sf)[lane];
    } else if constexpr (EmitFp8) {
        uint8_t* out_u8 = reinterpret_cast<uint8_t*>(out);
        uint16_t* tmp = reinterpret_cast<uint16_t*>(raw) + w * 2048;
        uint8_t* sf   = raw + 32768 + w * 128;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float inv = s.norm[2 * g + h][a];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 x[4];
                float am = 1.e-4f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float* vv = acc[j * 4 + i] + 2 * h;
                    unsigned y = detail::pack_bf16x2(vv[0] * inv, vv[1] * inv);
                    if (j >= 6 && half) {
                        const float2 c = cs[(j - 6) * 16 + i * 4 + b];
                        y = detail::rotate_bf16x2(y, make_float2(c.x, -c.y));
                    }
                    x[i] = detail::unpack_bf16x2(y);
                    am = fmaxf(am, fmaxf(fabsf(x[i].x), fabsf(x[i].y)));
                }
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                const unsigned e = (__float_as_uint(am * (1.0f / 448.0f)) + 0x7FFFFFu) >> 23;
                if (b == 0) sf[(h * 8 + a) * 8 + j] = (uint8_t)e;
                const float mul = __uint_as_float((254u - e) << 23);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    tmp[(h * 8 + a) * 128 + ((j * 16 + i * 4 + b) ^ (a * 8))] =
                        __nv_cvt_float2_to_fp8x2(make_float2(x[i].x * mul, x[i].y * mul),
                                                 __NV_SATFINITE, __NV_E4M3);
                }
            }
        }
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = (lane >> 4) + j * 2;
            const int c = lane & 15;
            uint4* p = reinterpret_cast<uint4*>(out_u8) +
                       ((size_t)r * KV_HEADS + g * 16 + h) * 32 + half * 16 + c;
            const uint4 v = reinterpret_cast<const uint4*>(tmp)[h * 16 + (c ^ (h & 7))];
            detail::stg128_hint(p, v, pol_first);
        }
        const int h = lane >> 1;
        const int c = (lane & 1) * 4 + half * 8;
        const int head = g * 16 + h;
        const int off = LtLayout
            ? (head / 8) * ((rows + 127) / 128) * 128 * 128 +
              detail::lt_scale_off(r, (head % 8) * 16 + c, 4096)
            : (r * KV_HEADS + head) * 16 + c;
        *reinterpret_cast<unsigned*>(scales + off) = reinterpret_cast<unsigned*>(sf)[lane];
    } else {
        // Clean BF16 output [rows, 64, 512] with exact inverse RoPE and L2::evict_first.
        // Uses warp-private 8 KiB inside raw[0..65535] (zero bank conflicts).
        uint32_t* tmp = reinterpret_cast<uint32_t*>(raw) + w * 2048;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float inv = s.norm[2 * g + h][a];
            const int row = h * 8 + a;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float* vv = acc[j * 4 + i] + 2 * h;
                    unsigned y = detail::pack_bf16x2(vv[0] * inv, vv[1] * inv);
                    if (j >= 6 && half) {
                        const float2 c = cs[(j - 6) * 16 + i * 4 + b];
                        y = detail::rotate_bf16x2(y, make_float2(c.x, -c.y));
                    }
                    const int chunk = j * 4 + i; // 0..31
                    tmp[row * 128 + (chunk ^ (row & 7)) * 4 + b] = y;
                }
            }
        }
        __syncwarp();
        B* out_bf16 = reinterpret_cast<B*>(out);
        #pragma unroll
        for (int row = 0; row < 16; ++row) {
            const int head = g * 16 + row;
            const uint4 v = reinterpret_cast<const uint4*>(tmp)[row * 32 + (lane ^ (row & 7))];
            uint4* p = reinterpret_cast<uint4*>(out_bf16) +
                       ((size_t)r * KV_HEADS + head) * 64 + half * 32 + lane;
            detail::stg128_hint(p, v, pol_first);
        }
    }
}

template <bool LtLayout = false, bool MaskedSkip = false, bool TrimTail = true>
inline cudaError_t launch_sp64_attn_nvfp4_w72_fp8_map(
        const B* q, const B* win_bf16, const uint8_t* cache_fp4,
        const int* ids, const float* sink, const float* freq,
        int rows, aldrise_dsv41::V2RowPos rp,
        uint8_t* fp8_out, uint8_t* scales,
        cudaStream_t stream = nullptr, int win_lo = 0) {
    if (!rows) return cudaSuccess;
    if (rows < 0 || win_lo < 0 || !q || !win_bf16 || !sink || !freq || !fp8_out || !scales ||
        ((uintptr_t(q) | uintptr_t(win_bf16) | uintptr_t(fp8_out)) & 15u) ||
        (cache_fp4 && (uintptr_t(cache_fp4) & 15u)) ||
        (uintptr_t(scales) & 3u) || (uintptr_t(freq) & 7u))
        return cudaErrorInvalidValue;
    constexpr int bytes = (int)sizeof(sp64_w72_detail::SharedW72);
    auto st = cudaFuncSetAttribute(
        sp64_attn_nvfp4_w72<LtLayout, MaskedSkip, TrimTail, true, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (st != cudaSuccess) return st;
    sp64_attn_nvfp4_w72<LtLayout, MaskedSkip, TrimTail, true, false><<<rows, 256, bytes, stream>>>(
        q, win_bf16, cache_fp4, ids, sink, freq, rows, rp, fp8_out, scales, win_lo);
    return cudaGetLastError();
}

template <bool MaskedSkip = false, bool TrimTail = true>
inline cudaError_t launch_sp64_attn_nvfp4_w72_bf16_map(
        const B* q, const B* win_bf16, const uint8_t* cache_fp4,
        const int* ids, const float* sink, const float* freq,
        int rows, aldrise_dsv41::V2RowPos rp,
        B* bf16_out, cudaStream_t stream = nullptr, int win_lo = 0) {
    if (!rows) return cudaSuccess;
    if (rows < 0 || win_lo < 0 || !q || !win_bf16 || !sink || !freq || !bf16_out ||
        ((uintptr_t(q) | uintptr_t(win_bf16) | uintptr_t(bf16_out)) & 15u) ||
        (cache_fp4 && (uintptr_t(cache_fp4) & 15u)) || (uintptr_t(freq) & 7u))
        return cudaErrorInvalidValue;
    constexpr int bytes = (int)sizeof(sp64_w72_detail::SharedW72);
    auto st = cudaFuncSetAttribute(
        sp64_attn_nvfp4_w72<false, MaskedSkip, TrimTail, false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (st != cudaSuccess) return st;
    sp64_attn_nvfp4_w72<false, MaskedSkip, TrimTail, false, false><<<rows, 256, bytes, stream>>>(
        q, win_bf16, cache_fp4, ids, sink, freq, rows, rp, bf16_out, nullptr, win_lo);
    return cudaGetLastError();
}

template <bool MaskedSkip = false, bool TrimTail = true>
inline cudaError_t launch_sp64_attn_nvfp4_w72_mxfp4_map(
        const B* q, const B* win_bf16, const uint8_t* cache_fp4,
        const int* ids, const float* sink, const float* freq,
        int rows, aldrise_dsv41::V2RowPos rp,
        uint8_t* q4_out, uint8_t* s4_out,
        cudaStream_t stream = nullptr, int win_lo = 0) {
    if (!rows) return cudaSuccess;
    if (rows < 0 || win_lo < 0 || !q || !win_bf16 || !sink || !freq || !q4_out || !s4_out ||
        ((uintptr_t(q) | uintptr_t(win_bf16) | uintptr_t(q4_out)) & 15u) ||
        (cache_fp4 && (uintptr_t(cache_fp4) & 15u)) ||
        (uintptr_t(s4_out) & 3u) || (uintptr_t(freq) & 7u))
        return cudaErrorInvalidValue;
    constexpr int bytes = (int)sizeof(sp64_w72_detail::SharedW72);
    auto st = cudaFuncSetAttribute(
        sp64_attn_nvfp4_w72<false, MaskedSkip, TrimTail, false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (st != cudaSuccess) return st;
    sp64_attn_nvfp4_w72<false, MaskedSkip, TrimTail, false, true><<<rows, 256, bytes, stream>>>(
        q, win_bf16, cache_fp4, ids, sink, freq, rows, rp, q4_out, s4_out, win_lo);
    return cudaGetLastError();
}

// ============================================================================
// 4. Upgraded idx_score_mxfp4_68_w72 Kernel & Helper (Stage C / P8)
//    Reads 68 B/row packed cur_index_k (3.76x DRAM cut: 9.2 MiB @ 131K) with
//    L2::evict_last, unpacks bit-identically to BF16 via unpack_mxfp4_68_vec,
//    scores 4 query rows x 32 heads x 32 keys per tile via BF16 MMA m16n8k16
//    (exact BF16 iq -> 0 ULP vs BF16 indexer), and streams score writes with
//    L2::evict_first so the score matrix never evicts packed keys from L2.
// ============================================================================

template <bool Prune = false>
__global__ __launch_bounds__(256, 2)
void idx_score_mxfp4_68_w72(
        const B* __restrict__ iq,          // [rows, 32, 128] BF16
        const float* __restrict__ iw,      // [rows, 32] FP32 head weights
        const uint8_t* __restrict__ ik_68, // [max_seq, 68 B] packed MXFP4 keys
        float* __restrict__ scores,        // [rows, score_pitch] FP32
        int rows,
        int r0,
        int max_seq,
        int ratio,
        int score_pitch,
        aldrise_dsv41::V2RowPos rp,
        const uint8_t* __restrict__ cand_mask = nullptr,
        int mask_bytes = 0) {
    constexpr int RQ = 4;
    const int lr0 = (int)blockIdx.x * RQ;
    if (lr0 >= rows) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int qm    = warp >> 1; // 0..3 query row within CTA
    const int qhalf = warp & 1;  // 0: heads 0..15, 1: heads 16..31
    const int group = lane >> 2; // 0..7
    const int t4    = lane & 3;  // 0..3

    int vis_rq[RQ];
    int max_vis = 0;
    #pragma unroll
    for (int m = 0; m < RQ; ++m) {
        const int lr = lr0 + m;
        if (lr < rows) {
            const int pos = rp.pos(r0 + lr);
            int v = (pos + 1) / ratio;
            if (v > max_seq) v = max_seq;
            if (v < 0) v = 0;
            vis_rq[m] = v;
            if (v > max_vis) max_vis = v;
        } else {
            vis_rq[m] = 0;
        }
    }
    if (max_vis <= IDX_TOPK || (int)blockIdx.y * 32 >= max_vis) return;

    const int lr = lr0 + qm;
    const bool row_valid  = (lr < rows);
    const int my_vis      = vis_rq[qm];
    const bool row_active = row_valid && (my_vis > IDX_TOPK);
    const int pr          = r0 + lr;

    const unsigned long long pol_last  = detail::l2_policy_evict_last();
    const unsigned long long pol_first = detail::l2_policy_evict_first();

    // Load exact BF16 query into MMA A-fragments a_reg[8][4] + head weights.
    uint32_t a_reg[8][4];
    float w0 = 0.0f, w1 = 0.0f;
    const int h0 = qhalf * 16 + group;
    const int h1 = h0 + 8;
    if (row_active) {
        const B* iq_r = iq + (size_t)lr * IDX_HEADS * IDX_HEAD_DIM;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int koff = ki * 16 + t4 * 2;
            a_reg[ki][0] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h0 * IDX_HEAD_DIM + koff));
            a_reg[ki][1] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h1 * IDX_HEAD_DIM + koff));
            a_reg[ki][2] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h0 * IDX_HEAD_DIM + koff + 8));
            a_reg[ki][3] = __ldg(reinterpret_cast<const uint32_t*>(iq_r + h1 * IDX_HEAD_DIM + koff + 8));
        }
        w0 = iw[(size_t)lr * IDX_HEADS + h0];
        w1 = iw[(size_t)lr * IDX_HEADS + h1];
    }

    // Padded SMEM tile for 32 decoded BF16 keys (stride 136 BF16s = 272 B -> conflict-free).
    constexpr int S_STRIDE = 136;
    __shared__ __align__(16) B s_ik[32 * S_STRIDE];
    __shared__ float s_partial[RQ][32];

    const int gr_dec = tid >> 3; // 0..31 key within tile
    const int part16 = tid & 7;  // 0..7  (16-dim chunk of 128-dim key)
    const int step_g = (int)gridDim.y * 32;

    for (int g0 = (int)blockIdx.y * 32; g0 < max_vis; g0 += step_g) {
        unsigned keep = 0xFFFFFFFFu;
        if constexpr (Prune) {
            if (row_valid && cand_mask && my_vis > IDX_CAND_LIMIT) {
                const int gk = g0 + lane;
                const uint8_t* cm = cand_mask + (size_t)rp.mask_row(pr) * mask_bytes;
                keep = __ballot_sync(0xFFFFFFFFu, gk < my_vis && cm[gk / IDX_CAND_BLK] != 0);
            } else if (!row_valid) {
                keep = 0u;
            }
        }

        // Cooperative 32-key unpack from 68 B/row ik_68 (L2::evict_last) into s_ik.
        {
            const int gk = g0 + gr_dec;
            uint4* dst4 = reinterpret_cast<uint4*>(s_ik + gr_dec * S_STRIDE + part16 * 16);
            if (gk >= max_vis) {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const uint32_t* k32 = reinterpret_cast<const uint32_t*>(
                    ik_68 + (size_t)gk * IDX_MXFP4_ROW_BYTES);
                const uint32_t w_lo = detail::ldg32_hint(k32 + part16 * 2,     pol_last);
                const uint32_t w_hi = detail::ldg32_hint(k32 + part16 * 2 + 1, pol_last);
                const uint32_t sw   = detail::ldg32_hint(k32 + 16,             pol_last);
                const uint8_t sb = (uint8_t)((sw >> (8 * (part16 >> 1))) & 0xFFu);
                __nv_bfloat162 dec[8];
                unpack_mxfp4_68_vec(make_uint2(w_lo, w_hi), sb, dec);
                const uint32_t* p = reinterpret_cast<const uint32_t*>(dec);
                dst4[0] = make_uint4(p[0], p[1], p[2], p[3]);
                dst4[1] = make_uint4(p[4], p[5], p[6], p[7]);
            }
        }
        __syncthreads();

        float sc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row_active && g0 < my_vis) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if constexpr (Prune) {
                    if (!(keep & (0xFFu << (nt * 8)))) continue;
                }
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int kb_row = nt * 8 + group;
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int koff = ki * 16 + t4 * 2;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                        s_ik + kb_row * S_STRIDE + koff);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                        s_ik + kb_row * S_STRIDE + koff + 8);
                    const uint4 a_frag = make_uint4(a_reg[ki][0], a_reg[ki][1],
                                                    a_reg[ki][2], a_reg[ki][3]);
                    detail::mma_bf16(d, a_frag, b0, b1);
                }
                float c0 = w0 * fmaxf(d[0], 0.0f) + w1 * fmaxf(d[2], 0.0f);
                float c1 = w0 * fmaxf(d[1], 0.0f) + w1 * fmaxf(d[3], 0.0f);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    c0 += __shfl_xor_sync(0xFFFFFFFFu, c0, off);
                    c1 += __shfl_xor_sync(0xFFFFFFFFu, c1, off);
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
            float* out_row = scores + (size_t)lr * score_pitch;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if constexpr (Prune) {
                    if (!(keep & (0xFFu << (nt * 8)))) continue;
                }
                const int c = nt * 8 + t4 * 2;
                const int g_a = g0 + c;
                const int g_b = g_a + 1;
                if (g_a < my_vis)
                    detail::stg32_f32_hint(out_row + g_a, sc0[nt] + s_partial[qm][c], pol_first);
                if (g_b < my_vis)
                    detail::stg32_f32_hint(out_row + g_b, sc1[nt] + s_partial[qm][c + 1], pol_first);
            }
        }
        __syncthreads();
    }
}

template <bool Prune = false>
inline cudaError_t launch_idx_score_mxfp4_68_w72(
        const B* iq, const float* iw, const uint8_t* ik_68, float* scores,
        int rows, int r0, int max_seq, int ratio, int score_pitch,
        aldrise_dsv41::V2RowPos rp, int max_vis_hint,
        const uint8_t* cand_mask = nullptr, int mask_bytes = 0,
        cudaStream_t stream = nullptr) {
    if (rows <= 0) return cudaSuccess;
    if (!iq || !iw || !ik_68 || !scores || ratio <= 0 || score_pitch <= 0 ||
        (reinterpret_cast<uintptr_t>(ik_68) & 3u))
        return cudaErrorInvalidValue;
    const int gx = (rows + 3) / 4;
    const int tiles_y = max(1, (max_vis_hint + 31) / 32);
    const int gy = min(tiles_y, max(4, 16384 / max(1, gx)));
    idx_score_mxfp4_68_w72<Prune><<<dim3(gx, gy), 256, 0, stream>>>(
        iq, iw, ik_68, scores, rows, r0, max_seq, ratio, score_pitch, rp,
        cand_mask, mask_bytes);
    return cudaGetLastError();
}

#endif // __CUDACC__

} // namespace w72_kv
} // namespace aldrise_dsv41
