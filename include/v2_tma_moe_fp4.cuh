#pragma once
// ALDRISE DSV41 V2: Production MXFP4 x MXFP4 MoE prefill (DSV41_PF_MOE_FP4=1).
// Drop-in companion to v2_tma_moe.cuh. Uses 100% unmodified stock weights via
// load-time packed E2M1 weights already produced by v2_moe::pack_w13/pack_w2.
//
// Wire/activation row (2768 B, multiple of 16):
//   [0..2559]   5120 E2M1 (low nibble = even K)
//   [2560..2719] 160 UE8M0 block-32 scales
//   [2720..2767] 48 B Route48
// Add `case 2768: return 6;` to Ring::width_code in include/v2_lean_rdma.cuh.
//
// W13 output: y[pair, 288 B E2M1] + ys[pair, 18 B UE8M0] (306 B/row).
// W2 consumes that Y and writes the exact 4-band direct-MR cyclic layout plus
// the band_ready atomic publish protocol of v2_moe::launch_v2_directmr_w2_dev.
#include "v2_tma_moe.cuh"
#include <cuda_fp16.h>
#include <cmath>

namespace v2_moe_fp4 {
using byte = uint8_t;
using u32 = uint32_t;
using u64 = unsigned long long;
using BF = __nv_bfloat16;
constexpr int H = v2_moe::H, I = v2_moe::I, E = v2_moe::E, K = v2_moe::K;
constexpr int PackRow = 2768, PackScales = 2560, PackRoutes = 2720;
struct Route48 { int32_t ids[6]; float w[6]; };
static_assert(sizeof(Route48) == 48);
inline bool pf_moe_fp4_enabled() {
    const char* nat = std::getenv("DSV41_W72_PF_MOE_NATIVE");
    if (nat && nat[0] == '1' && !nat[1]) return false;
    const char* a = std::getenv("DSV41_PF_MOE_FP4");
    if (a && a[0]) return a[0] == '1' && !a[1];
    const char* b = std::getenv("DSV41_FP4_MODE");
    return b && b[0] == '1' && !b[1];
}

#define V2_FP4_D __device__ __forceinline__

V2_FP4_D u32 sm(const void* p) { return u32(__cvta_generic_to_shared(p)); }
V2_FP4_D u64 stream_hint() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 0.125;" : "=l"(p));
    return p;
}
V2_FP4_D u64 cold() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
V2_FP4_D u64 keep_hint() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
V2_FP4_D void bar_init(u32 b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
V2_FP4_D void bar_publish() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
V2_FP4_D void bar_wait(u32 b, int phase) {
    asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"
                 ::"r"(b), "r"(phase) : "memory");
}
V2_FP4_D void bar_arrive(u32 b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}
V2_FP4_D void bar_expect(u32 b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
}
V2_FP4_D void tma2d(u32 dst, const CUtensorMap& obj, int x, int y, u32 bar, u64 hint) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1, {%2,%3}], [%4], %5;" ::"r"(dst), "l"(&obj), "r"(x), "r"(y), "r"(bar),
                 "l"(hint) : "memory");
}
V2_FP4_D void tma3d(u32 dst, const CUtensorMap& obj, int x, int y, int z, u32 bar, u64 hint) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1, {%2,%3,%4}], [%5], %6;" ::"r"(dst), "l"(&obj), "r"(x), "r"(y), "r"(z),
                 "r"(bar), "l"(hint) : "memory");
}
V2_FP4_D void cp16(u32 dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
V2_FP4_D uint4 ldm_x4(u32 addr) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
    return a;
}
V2_FP4_D void ldm_x2(u32 addr, u32& b0, u32& b1) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
}
V2_FP4_D void acquire(const int* flag, int target) {
    int v;
    do {
        asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(flag) : "memory");
    } while (v != target);
}
V2_FP4_D void release(int* flag, int value) {
    asm volatile("st.release.gpu.global.u32 [%0],%1;" ::"l"(flag), "r"(value) : "memory");
}
V2_FP4_D void publish() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
V2_FP4_D void red_add_bf16x2(void* p, u32 v) {
    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
V2_FP4_D float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
V2_FP4_D uint2 ld_hint_u2(const void* p, u64 h) {
    uint2 r;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(h) : "memory");
    return r;
}
V2_FP4_D void st_hint_u2(void* p, uint2 v, u64 h) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "l"(h) : "memory");
}
V2_FP4_D uint4 ld_hint_u4(const void* p, u64 h) {
    uint4 r;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(h) : "memory");
    return r;
}
V2_FP4_D void st_hint_u4(void* p, uint4 v, u64 h) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(h) : "memory");
}
V2_FP4_D void group_sync(int id) {
    asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory");
}

// ---------------- MXFP4 helpers ----------------
V2_FP4_D uint8_t ue8m0_ceil(float amax, float inv_max) {
    float s = fmaxf(amax, 1e-30f) * inv_max;
    u32 bits = __float_as_uint(s);
    int e = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return (uint8_t)e;
}
V2_FP4_D float ue8m0_to_f(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(u32(e) << 23);
}
// Wave 21: MXFP8 block-32 ReduceScatter helpers. E4M3 is packed with the
// first (lo) value in the low byte; satfinite guarantees no inf/NaN.
V2_FP4_D float e8m0_inv_scale(uint8_t e) {
    // Exact reciprocal by exponent construction (no float division). e==0
    // (all-zero block) returns 0 so 0*0=0 (no 0*inf NaN under fast-math).
    if (e == 0u) return 0.0f;
    if (e >= 254u)
        return e == 255u ? __uint_as_float(0x7fc00000u) : __uint_as_float(0x00400000u);
    return __uint_as_float(u32(254u - e) << 23);
}
V2_FP4_D uint16_t e4m3x2_u16(float lo, float hi) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
V2_FP4_D uint8_t mxfp8_scale(float amax) {
    return amax > 0.0f ? ue8m0_ceil(amax, 1.0f / 448.0f) : uint8_t(0);
}
// Per-row scale stride inside each owner-band: 16-byte aligned row stride so
// the band block size is 16-byte aligned for EVERY loc_pad (incl. 1021).
__host__ __device__ constexpr int mxfp8_scale_stride(int bands) {
    return bands == 4 ? 48 : (bands == 8 ? 32 : 16);
}
V2_FP4_D float e2m1_round(float v) {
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
V2_FP4_D uint8_t e2m1_code(float q) {
    uint8_t c = (q == 0.0f) ? 0 : (fabsf(q) == 0.5f) ? 1 : (fabsf(q) == 1.0f) ? 2 :
                (fabsf(q) == 1.5f) ? 3 : (fabsf(q) == 2.0f) ? 4 : (fabsf(q) == 3.0f) ? 5 :
                (fabsf(q) == 4.0f) ? 6 : 7;
    if (__float_as_uint(q) & 0x80000000u) c |= 8;
    return c;
}
// Wave 18: single-instruction E2M1x2 conversion (round-to-nearest-even +
// satfinite). Exhaustively parity-checked 0 diffs vs e2m1_round+e2m1_code on
// 4.19M float pairs incl. every tie/boundary/signed-zero; low nibble = lo.
V2_FP4_D uint8_t e2m1x2_u8(float lo, float hi) {
    u32 r;
    asm("{\n\t.reg .b8 t;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n\t"
        "cvt.u32.u8 %0, t;\n\t}"
        : "=r"(r) : "f"(lo), "f"(hi));
    return uint8_t(r);
}
// Swizzled shared offsets (verified against TMA SWIZZLE_64B/SWIZZLE_32B on sm_120a).
V2_FP4_D u32 swz64_off(int row, int chunk) {
    return u32(row * 64 + 16 * (chunk ^ ((row >> 1) & 3)));
}
V2_FP4_D u32 swz32_off(int row, int chunk) {
    return u32(row * 32 + 16 * (chunk ^ ((row >> 2) & 1)));
}

// ---------------- Route packing / compact kernels ----------------
// Pack BF16 x[rows, 5120] + routes[rows, 48] -> 2768 B/row.
// Padding rows [local_valid, local_pad) are fully zeroed.
static __global__ void k_pack_mxfp4_route(const BF* __restrict__ x, const uint8_t* __restrict__ routes_in,
                                   uint8_t* __restrict__ dst, int local_valid, int local_pad,
                                   int src_row_off, int dst_row_off) {
    const int r = blockIdx.x;
    if (r >= local_pad) return;
    const int dr = r + dst_row_off;
    uint4* out16 = reinterpret_cast<uint4*>(dst + (size_t)dr * PackRow);
    const int tid = threadIdx.x;
    if (r >= local_valid) {
        for (int i = tid; i < PackRow / 16; i += blockDim.x) out16[i] = make_uint4(0, 0, 0, 0);
        return;
    }
    // Stage the 2768 B row in shared memory so writes to host-mapped ring.tx_mr()
    // are 100% coalesced 16-byte uint4 stores instead of scalar 1-byte C2C stores.
    __shared__ __align__(16) uint8_t srow[PackRow];
    const int sr = r + src_row_off;
    const BF* row = x + (size_t)sr * H;
    // Wave 18: vectorized 16 B loads (8 BF16/lane, 4-lane quad = 32-element block),
    // 4-byte packed SMEM store per lane; bit-identical to the scalar packer.
    const int quad = tid >> 2, l4 = tid & 3;
#pragma unroll
    for (int kb = quad; kb < H / 32; kb += (blockDim.x >> 2)) {
        const uint4 u = *reinterpret_cast<const uint4*>(row + kb * 32 + l4 * 8);
        const u32 w[4] = {u.x, u.y, u.z, u.w};
        float v[8];
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = __uint_as_float(w[i] << 16);
            v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
            amax = fmaxf(amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));
        uint8_t ue = ue8m0_ceil(fmaxf(amax, 6.0f * ldexpf(1.0f, -126)), 1.0f / 6.0f);
        float inv = 1.0f / ue8m0_to_f(ue);
        u32 pk = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            u32 byte = u32(e2m1x2_u8(v[2 * j] * inv, v[2 * j + 1] * inv));
            pk |= byte << (8 * j);
        }
        reinterpret_cast<u32*>(srow + kb * 16)[l4] = pk;
        if (l4 == 0) srow[PackScales + kb] = ue;
    }
    if (tid < 3) {
        reinterpret_cast<uint4*>(srow + PackRoutes)[tid] = routes_in
            ? reinterpret_cast<const uint4*>(routes_in + (size_t)sr * 48)[tid]
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    const uint4* s16 = reinterpret_cast<const uint4*>(srow);
    for (int i = tid; i < PackRow / 16; i += blockDim.x) out16[i] = s16[i];
}
inline cudaError_t launch_pack_mxfp4_route(const BF* x, const uint8_t* routes, uint8_t* dst,
                                           int local_valid, int local_pad, int src_row_off = 0,
                                           int dst_row_off = 0, cudaStream_t stream = 0) {
    if (!x || !dst || local_pad < 0 || local_valid < 0 || local_valid > local_pad)
        return cudaErrorInvalidValue;
    k_pack_mxfp4_route<<<local_pad, 256, 0, stream>>>(x, routes, dst, local_valid, local_pad,
                                                      src_row_off, dst_row_off);
    return cudaGetLastError();
}
// Wave 24-B: patch 48-byte route trailers into already MXFP4-packed 2768 B
// rows (nibbles + block-32 scales emitted directly by mhc_post_and_next_collapse
// while x_l is in registers). Padding rows are zeroed like k_pack_mxfp4_route.
static __global__ void k_patch_route_mxfp4(uint8_t* __restrict__ dst,
                                           const uint8_t* __restrict__ routes_in,
                                           int local_valid, int local_pad,
                                           int src_row_off, int dst_row_off) {
    const int r = blockIdx.x;
    if (r >= local_pad) return;
    const int dr = r + dst_row_off;
    uint8_t* row = dst + (size_t)dr * PackRow;
    const int tid = threadIdx.x;
    if (r >= local_valid) {
        if (tid < PackRow / 16) reinterpret_cast<uint4*>(row)[tid] = make_uint4(0, 0, 0, 0);
        return;
    }
    if (tid < 3) {
        const int sr = r + src_row_off;
        reinterpret_cast<uint4*>(row + PackRoutes)[tid] =
            reinterpret_cast<const uint4*>(routes_in + (size_t)sr * 48)[tid];
    }
}
inline cudaError_t launch_patch_route_mxfp4(uint8_t* dst, const uint8_t* routes,
                                            int local_valid, int local_pad,
                                            int src_row_off = 0, int dst_row_off = 0,
                                            cudaStream_t stream = 0) {
    if (!dst || !routes || local_pad < 0 || local_valid < 0 || local_valid > local_pad)
        return cudaErrorInvalidValue;
    k_patch_route_mxfp4<<<local_pad, 256, 0, stream>>>(dst, routes, local_valid, local_pad,
                                                       src_row_off, dst_row_off);
    return cudaGetLastError();
}

// Count experts directly from 2768-byte packed rows (route at +2720).
static __global__ void k_count_experts_fp4(const uint8_t* __restrict__ full_pack,
                                    int32_t* __restrict__ counts, int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * K) return;
    const int row = p / K, ord = p % K;
    const Route48* rr =
        reinterpret_cast<const Route48*>(full_pack + (size_t)row * PackRow + PackRoutes);
    const int e = rr->ids[ord];
    if (e >= 0 && e < E) atomicAdd(counts + e, 1);
}
// Count experts + compact each 48-byte route to [M,48] (route at +2720, stride 2768).
static __global__ void k_count_experts_compact_fp4(const uint8_t* __restrict__ full_pack,
                                            uint8_t* __restrict__ routes_out,
                                            int32_t* __restrict__ counts, int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * K) return;
    const int row = p / K, ord = p % K;
    const Route48* rr =
        reinterpret_cast<const Route48*>(full_pack + (size_t)row * PackRow + PackRoutes);
    const int e = rr->ids[ord];
    if (e >= 0 && e < E) atomicAdd(counts + e, 1);
    if (ord == 0) {
        const uint4* src = reinterpret_cast<const uint4*>(rr);
        uint4* dst = reinterpret_cast<uint4*>(routes_out + (size_t)row * 48);
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
}
static __global__ void k_scatter_pairs_compact_fp4(const uint8_t* __restrict__ routes,
                                            const int32_t* __restrict__ cursor,
                                            int32_t* __restrict__ tokens,
                                            float* __restrict__ weights,
                                            int32_t* __restrict__ pairs, int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * K) return;
    const int row = p / K, ord = p % K;
    const Route48* rr =
        reinterpret_cast<const Route48*>(routes + (size_t)row * 48);
    const int e = rr->ids[ord];
    if (e < 0 || e >= E) return;
    const int slot = atomicAdd(const_cast<int32_t*>(cursor) + e, 1);
    tokens[slot] = row;
    weights[slot] = rr->w[ord];
    pairs[slot] = row * K + ord;
}
// Non-compact route scatter directly from the 2768-byte rows (route at +2720).
static __global__ void k_scatter_pairs_fp4(const uint8_t* __restrict__ full_pack,
                                    const int32_t* __restrict__ cursor,
                                    int32_t* __restrict__ tokens,
                                    float* __restrict__ weights,
                                    int32_t* __restrict__ pairs, int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * K) return;
    const int row = p / K, ord = p % K;
    const Route48* rr =
        reinterpret_cast<const Route48*>(full_pack + (size_t)row * PackRow + PackRoutes);
    const int e = rr->ids[ord];
    if (e < 0 || e >= E) return;
    const int slot = atomicAdd(const_cast<int32_t*>(cursor) + e, 1);
    tokens[slot] = row;
    weights[slot] = rr->w[ord];
    pairs[slot] = row * K + ord;
}
inline cudaError_t launch_count_experts_fp4(const uint8_t* full, int32_t* counts, int M, cudaStream_t s = 0) {
    int b = (M * K + 255) / 256;
    k_count_experts_fp4<<<b, 256, 0, s>>>(full, counts, M);
    return cudaGetLastError();
}
inline cudaError_t launch_count_experts_compact_fp4(const uint8_t* full, uint8_t* routes_out,
                                                    int32_t* counts, int M, cudaStream_t s = 0) {
    if (!full || !routes_out || !counts || M < 0) return cudaErrorInvalidValue;
    int b = (M * K + 255) / 256;
    k_count_experts_compact_fp4<<<b, 256, 0, s>>>(full, routes_out, counts, M);
    return cudaGetLastError();
}
// Wave 23: zero-copy rank-major RX read for packed MXFP4 rows.
// View::rx(seq) = tx + bank*(1 + (seq & 1)); Control::seq is at offset 0.
V2_FP4_D const byte* rx_bank_ptr(const byte* tx, u32 bank, const u32* seq_ptr) {
    u32 s;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(s) : "l"(seq_ptr) : "memory");
    return tx + (size_t)bank * (size_t)(1u + (s & 1u));
}
V2_FP4_D const byte* rx_pack_row(const byte* rx, u32 rx_stride, int row) {
    return rx + (size_t)(row & 3) * (size_t)rx_stride + (size_t)(row >> 2) * (size_t)PackRow;
}
static __global__ void k_count_experts_compact_fp4_rx(const byte* __restrict__ rx_tx,
                                              u32 rx_bank, const u32* __restrict__ rx_seq,
                                              u32 rx_stride, uint8_t* __restrict__ routes_out,
                                              int32_t* __restrict__ counts, int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * K) return;
    const byte* rx = rx_bank_ptr(rx_tx, rx_bank, rx_seq);
    const int row = p / K, ord = p % K;
    const Route48* rr = reinterpret_cast<const Route48*>(
        rx_pack_row(rx, rx_stride, row) + PackRoutes);
    const int e = rr->ids[ord];
    if (e >= 0 && e < E) atomicAdd(counts + e, 1);
    if (ord == 0) {
        const uint4* src = reinterpret_cast<const uint4*>(rr);
        uint4* dst = reinterpret_cast<uint4*>(routes_out + (size_t)row * 48);
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
}
inline cudaError_t launch_count_experts_compact_fp4_rx(
    const uint8_t* rx_tx, uint32_t rx_bank, const uint32_t* rx_seq, uint32_t rx_stride,
    uint8_t* routes_out, int32_t* counts, int M, cudaStream_t s = 0) {
    if (!rx_tx || !rx_seq || !routes_out || !counts || M < 0) return cudaErrorInvalidValue;
    int b = (M * K + 255) / 256;
    k_count_experts_compact_fp4_rx<<<b, 256, 0, s>>>(rx_tx, rx_bank, rx_seq, rx_stride,
                                                     routes_out, counts, M);
    return cudaGetLastError();
}
inline cudaError_t launch_scatter_pairs_compact_fp4(const uint8_t* routes, const int32_t* cursor,
                                                    int32_t* tokens, float* weights, int32_t* pairs,
                                                    int M, cudaStream_t s = 0) {
    if (!routes || !cursor || !tokens || !weights || !pairs || M < 0) return cudaErrorInvalidValue;
    int b = (M * K + 255) / 256;
    k_scatter_pairs_compact_fp4<<<b, 256, 0, s>>>(routes, cursor, tokens, weights, pairs, M);
    return cudaGetLastError();
}
inline cudaError_t launch_scatter_pairs_fp4(const uint8_t* full, const int32_t* cursor,
                                            int32_t* tokens, float* weights, int32_t* pairs,
                                            int M, cudaStream_t s = 0) {
    if (!full || !cursor || !tokens || !weights || !pairs || M < 0) return cudaErrorInvalidValue;
    int b = (M * K + 255) / 256;
    k_scatter_pairs_fp4<<<b, 256, 0, s>>>(full, cursor, tokens, weights, pairs, M);
    return cudaGetLastError();
}

// ---------------- MXFP4 x MXFP4 MMA ----------------
V2_FP4_D void mma_mxf4(float* d, uint4 a, u32 b0, u32 b1, u32 sa, u32 sb, uint16_t byte_id) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "h"(byte_id), "r"(sb));
}

// ---------------- TMA descriptor helpers ----------------
namespace detail {
inline cudaError_t map_u8_3d(CUtensorMap& tm, const byte* ptr, int width, int rows, int experts,
                             int bw, int bh, CUtensorMapSwizzle swz) {
    cuuint64_t dim[] = {cuuint64_t(width), cuuint64_t(rows), cuuint64_t(experts)};
    cuuint64_t stride[] = {cuuint64_t(width), size_t(width) * size_t(rows)};
    cuuint32_t box[] = {cuuint32_t(bw), cuuint32_t(bh), 1};
    cuuint32_t elem[] = {1, 1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<byte*>(ptr), dim, stride, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}
inline cudaError_t map_u8_2d(CUtensorMap& tm, const byte* ptr, int width, int rows, int bw, int bh,
                             CUtensorMapSwizzle swz) {
    cuuint64_t dim[] = {cuuint64_t(width), cuuint64_t(rows)};
    cuuint64_t stride[] = {cuuint64_t(width)};
    cuuint32_t box[] = {cuuint32_t(bw), cuuint32_t(bh)};
    cuuint32_t elem[] = {1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<byte*>(ptr), dim, stride, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}
} // namespace detail

// =====================================================================
// W13: fused SwiGLU MXFP4 x MXFP4 TMA kernel (48-CTA persistent)
// =====================================================================
// =====================================================================
// W13: fused SwiGLU MXFP4 x MXFP4 TMA kernel (48-CTA persistent)
// =====================================================================
template <int M, int N, int D>
struct UpFp4 {
    static constexpr int P = M, C = M / 32 * (N / 32), T = C * 32 + P;
    static constexpr int step = (M + 2 * N) * 64;
    static constexpr int bytes = D * step + (M + 2 * N) * 32;
};
template <int M, int N, int D, bool DirectRx = false, bool ColdW = false>
__global__ __launch_bounds__(UpFp4<M, N, D>::T, 1)
void w13_fp4(const __grid_constant__ CUtensorMap w1, const __grid_constant__ CUtensorMap w3,
             const __grid_constant__ CUtensorMap s1, const __grid_constant__ CUtensorMap s3,
             const byte* __restrict__ x, const byte* __restrict__ xs,
             const v2_moe::Tile* tiles, const int* token, const float* rw,
             byte* __restrict__ y, byte* __restrict__ ys, const int* nt_dev,
             int ldx, int ldxs, const byte* rx_tx, u32 rx_bank, const u32* rx_seq,
             u32 rx_stride) {
    using U = UpFp4<M, N, D>;
    constexpr int C = U::C, Step = U::step, W = M * 64, S = (M + 2 * N) * 16;
    constexpr int Yrow = I / 2;
    constexpr int Ysrow = I / 32;
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[2 * D];
    const int t = threadIdx.x, warp = t / 32, lane = t & 31;
    const int g = lane / 4, q = lane & 3;
    const u32 base = sm(data), full = sm(bars), empty = sm(bars + D);
    if (!t) {
#pragma unroll
        for (int i = 0; i < D; ++i) {
            bar_init(full + 8 * i, M + 1);
            bar_init(empty + 8 * i, C);
        }
        bar_publish();
    }
    __syncthreads();
    const int nt = nt_dev ? *nt_dev : int(gridDim.x) / (I / N);
    const int total = nt * (I / N);
    const int stride = nt_dev ? int(gridDim.x) : total;
    const int m = (warp % (M / 32)) * 32, n = (warp / (M / 32)) * 32;
    constexpr u64 whint = ColdW ? 0x12F0000000000000ULL : 0ULL;
    for (int b0 = int(blockIdx.x); b0 < total; b0 += stride) {
        constexpr int G = 6;
        const int start = (b0 / (G * (I / N))) * G;
        const int span = min(G, nt - start);
        const int off = b0 - start * (I / N);
        const v2_moe::Tile tile = tiles[start + off % span];
        const int p = tile.begin, cnt = tile.count, col = (off / span) * N;
        if (warp >= C) {
            const byte* rxbase = nullptr;
            if constexpr (DirectRx) rxbase = rx_bank_ptr(rx_tx, rx_bank, rx_seq);
            const int u = t - C * 32; // 0..127
            const int row_s = token[p + min(u, cnt - 1)];
            const byte* xs_row = DirectRx ? (rx_pack_row(rxbase, rx_stride, row_s) + PackScales)
                                          : (xs + (size_t)row_s * ldxs);
            // Hoist gather row tokens/addrs out of the K loop.
            int rtok[4];
            const byte* xrow[4];
            u32 dsto[4];
            int rvalid[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int a = u + i * 128;
                const int row = a >> 2, chunk = a & 3;
                rvalid[i] = row < cnt;
                rtok[i] = token[p + min(row, cnt - 1)];
                xrow[i] = DirectRx ? (rx_pack_row(rxbase, rx_stride, rtok[i]) + chunk * 16)
                                   : (x + (size_t)rtok[i] * ldx + chunk * 16);
                dsto[i] = swz64_off(row, chunk);
            }
#pragma unroll 1
            for (int k = 0; k < H / 128; ++k) {
                const int slot = k % D;
                const u32 fb = full + slot * 8, dst = base + slot * Step;
                const u32 sc = base + D * Step + ((k / 4) & 1) * S;
                if (k >= D) bar_wait(empty + slot * 8, ((k / D) - 1) & 1);
                if (!u) {
                    const u64 h = ColdW ? cold() : keep_hint();
                    (void)whint;
                    bar_expect(fb, 2 * N * 64 + ((k & 3) ? 0 : 2 * N * 16));
                    tma3d(dst + W, w1, 0, col, tile.e * 40 + k, fb, h);
                    tma3d(dst + W + N * 64, w3, 0, col, tile.e * 40 + k, fb, h);
                    if (!(k & 3)) {
                        tma3d(sc + M * 16, s1, 0, col, tile.e * 10 + k / 4, fb, h);
                        tma3d(sc + (M + N) * 16, s3, 0, col, tile.e * 10 + k / 4, fb, h);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (rvalid[i]) cp16(dst + dsto[i], xrow[i] + k * 64);
                if (!(k & 3) && u < cnt) cp16(sc + u * 16, xs_row + k * 4);
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(fb) : "memory");
            }
        } else {
            float acc[2][8][4] = {};
#pragma unroll 1
            for (int k = 0; k < H / 128; ++k) {
                const int slot = k % D;
                const u32 buf = base + slot * Step;
                const auto* sc = reinterpret_cast<const u32*>(data + D * Step + ((k / 4) & 1) * S) + (k & 3);
                bar_wait(full + 8 * slot, (k / D) & 1);
                if (m < cnt) {
                    u32 as[2], bs[8];
#pragma unroll
                    for (int r = 0; r < 2; ++r) as[r] = sc[4 * (m + 16 * r + g + (q & 1) * 8)];
#pragma unroll
                    for (int j = 0; j < 8; ++j) bs[j] = sc[4 * (M + n + (j / 4) * N + (j & 3) * 8 + g)];
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        uint4 av[2];
                        const int cA = 2 * b + (lane >> 4);
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const int row = m + 16 * r + (lane & 15);
                            av[r] = ldm_x4(buf + swz64_off(row, cA));
                        }
                        const int cw = 2 * b + ((lane >> 3) & 1);
                        const u32 w1b = buf + W, w3b = buf + W + N * 64;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int wrow = n + (j & 3) * 8 + (lane & 7);
                            u32 b0, b1;
                            ldm_x2((j < 4 ? w1b : w3b) + swz64_off(wrow, cw), b0, b1);
                            const uint16_t bid = uint16_t(2 * b);
#pragma unroll
                            for (int r = 0; r < 2; ++r)
                                mma_mxf4(acc[r][j], av[r], b0, b1, as[r], bs[j], bid);
                        }
                    }
                }
                __syncwarp();
                if (!lane) bar_arrive(empty + 8 * slot);
            }
            for (int h = 0; h < 4; ++h) {
                const int r = m + g + 8 * h;
                if (r >= cnt) continue;
                const int rowp = p + r;
                const float wgt = rw[rowp];
                const int q2 = h & 1;
                float val[4][2];
                float peak = 1.e-4f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float gate = fminf(10.f, bf(acc[h / 2][j][2 * q2 + i]));
                        float up = fminf(10.f, fmaxf(-10.f, bf(acc[h / 2][j + 4][2 * q2 + i])));
                        float v = bf((gate / (1.f + expf(-gate))) * up * wgt);
                        peak = fmaxf(peak, fabsf(v));
                        val[j][i] = v;
                    }
                }
                const unsigned mask = 15u << (lane & 28);
                peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 2, 4));
                peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 1, 4));
                uint8_t ue = ue8m0_ceil(fmaxf(peak, 6.0f * ldexpf(1.0f, -126)), 1.0f / 6.0f);
                float inv = 1.0f / ue8m0_to_f(ue);
                byte* yrow = y + (size_t)rowp * Yrow;
                const int byte_base = (col + n) / 2;
                // Wave 18: pack the 4 per-j bytes in registers, 4x4 byte transpose
                // across the quad, then one 32-bit store per lane (4 coalesced u32
                // per row instead of 16 byte stores). Bit-identical output bytes.
                u32 pk = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    u32 byte = u32(e2m1x2_u8(val[j][0] * inv, val[j][1] * inv));
                    pk |= byte << (8 * j);
                }
                u32 p1 = __shfl_xor_sync(mask, pk, 1, 4);
                u32 c = (q & 1) ? __byte_perm(pk, p1, 0x7351) : __byte_perm(pk, p1, 0x6240);
                u32 q2v = __shfl_xor_sync(mask, c, 2, 4);
                u32 word;
                if (q == 0)      word = __byte_perm(c, q2v, 0x5410);
                else if (q == 1) word = __byte_perm(c, q2v, 0x4501);
                else if (q == 2) word = __byte_perm(c, q2v, 0x3276);
                else             word = __byte_perm(c, q2v, 0x2367);
                *reinterpret_cast<u32*>(yrow + byte_base + q * 4) = word;
                if (!q) ys[(size_t)rowp * Ysrow + (col + n) / 32] = ue;
            }
        }
        __syncthreads();
    }
}

constexpr int Rows13 = 128, Cols13 = 96, Depth13 = 2;
struct W13Fp4Maps {
    CUtensorMap w1, w3, s1, s3;
};
// Build descriptors from the same packed W1/W3 pointers used by prepare_w13.
inline cudaError_t prepare_w13_fp4(W13Fp4Maps& d, const byte* w1, const byte* s1,
                                   const byte* w3, const byte* s3) {
    if (!w1 || !s1 || !w3 || !s3) return cudaErrorInvalidValue;
    using namespace detail;
    for (int i = 0; i < 2; ++i) {
        cudaError_t err = map_u8_3d(i ? d.w3 : d.w1, i ? w3 : w1, 64, I, E * 40, 64, Cols13,
                                    CU_TENSOR_MAP_SWIZZLE_64B);
        if (err != cudaSuccess) return err;
        err = map_u8_3d(i ? d.s3 : d.s1, i ? s3 : s1, 16, I, E * 10, 16, Cols13,
                        CU_TENSOR_MAP_SWIZZLE_NONE);
        if (err != cudaSuccess) return err;
    }
    // Wave 18: also prepare the 4-stage pipeline attribute for the optional
    // Wave 18: also prepare the 4-stage pipeline attribute for the optional
    // DSV41_V2_W13_DEPTH=4 path (RTX -8.7..-12.7% bit-exact; GB10 A/B gated).
    cudaError_t e2 = cudaFuncSetAttribute(w13_fp4<Rows13, Cols13, Depth13, false, false>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          UpFp4<Rows13, Cols13, Depth13>::bytes);
    if (e2 != cudaSuccess) return e2;
    e2 = cudaFuncSetAttribute(w13_fp4<Rows13, Cols13, Depth13, true, false>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              UpFp4<Rows13, Cols13, Depth13>::bytes);
    if (e2 != cudaSuccess) return e2;
    e2 = cudaFuncSetAttribute(w13_fp4<Rows13, Cols13, 4, false, false>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              UpFp4<Rows13, Cols13, 4>::bytes);
    if (e2 != cudaSuccess) return e2;
    e2 = cudaFuncSetAttribute(w13_fp4<Rows13, Cols13, 4, true, false>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              UpFp4<Rows13, Cols13, 4>::bytes);
    if (e2 != cudaSuccess) return e2;
    return cudaFuncSetAttribute(w13_fp4<Rows13, Cols13, 4, false, true>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                UpFp4<Rows13, Cols13, 4>::bytes);
}
// Same interface as v2_moe::launch_v2_tma_w13_dev. For packed 2768 B rows pass
// x=packed, xs=packed+2560, ldx=ldxs=2768.
inline cudaError_t launch_v2_tma_w13_fp4_dev(const W13Fp4Maps& d, const byte* x, const byte* xs,
                                             const v2_moe::Tile* tiles, const int* nt_dev,
                                             const int* token, const float* weight, byte* y, byte* ys,
                                             int ldx, int ldxs, int blocks = 48,
                                             cudaStream_t stream = 0,
                                             const byte* rx_tx = nullptr, uint32_t rx_bank = 0,
                                             const uint32_t* rx_seq = nullptr,
                                             uint32_t rx_stride = 0) {
    if (!nt_dev || blocks <= 0 || !tiles || !x || !xs || !token || !weight || !y || !ys)
        return cudaErrorInvalidValue;
    static const int depth4 = [] {
        const char* e = std::getenv("DSV41_V2_W13_DEPTH");
        return e && e[0] == '4' && !e[1];
    }();
    static const int wcold = [] {
        const char* e = std::getenv("DSV41_V2_W13_WCOLD");
        return (e && e[0] == '1' && !e[1]) ? 1 : 0;
    }();
    if (depth4) {
        using U4 = UpFp4<Rows13, Cols13, 4>;
        if (rx_tx) {
            w13_fp4<Rows13, Cols13, 4, true, false><<<blocks, U4::T, U4::bytes, stream>>>(
                d.w1, d.w3, d.s1, d.s3, x, xs, tiles, token, weight, y, ys, nt_dev, ldx, ldxs,
                rx_tx, rx_bank, rx_seq, rx_stride);
        } else if (wcold) {
            w13_fp4<Rows13, Cols13, 4, false, true><<<blocks, U4::T, U4::bytes, stream>>>(
                d.w1, d.w3, d.s1, d.s3, x, xs, tiles, token, weight, y, ys, nt_dev, ldx, ldxs,
                nullptr, 0, nullptr, 0);
        } else {
            w13_fp4<Rows13, Cols13, 4, false, false><<<blocks, U4::T, U4::bytes, stream>>>(
                d.w1, d.w3, d.s1, d.s3, x, xs, tiles, token, weight, y, ys, nt_dev, ldx, ldxs,
                nullptr, 0, nullptr, 0);
        }
        return cudaGetLastError();
    }
    using U = UpFp4<Rows13, Cols13, Depth13>;
    if (rx_tx) {
        w13_fp4<Rows13, Cols13, Depth13, true, false><<<blocks, U::T, U::bytes, stream>>>(
            d.w1, d.w3, d.s1, d.s3, x, xs, tiles, token, weight, y, ys, nt_dev, ldx, ldxs,
            rx_tx, rx_bank, rx_seq, rx_stride);
    } else {
        w13_fp4<Rows13, Cols13, Depth13, false, false><<<blocks, U::T, U::bytes, stream>>>(
            d.w1, d.w3, d.s1, d.s3, x, xs, tiles, token, weight, y, ys, nt_dev, ldx, ldxs,
            nullptr, 0, nullptr, 0);
    }
    return cudaGetLastError();
}

// =====================================================================
// W2: production direct-MR MXFP4 x MXFP4 cooperative kernel
// =====================================================================
constexpr int Rows2 = 128;
struct W2Fp4Maps {
    CUtensorMap y, w, tail;
    int rows = 0;
};
inline cudaError_t prepare_w2_fp4_attrs();
// y: [m*K, 288 B] MXFP4 W13 output. w: v2_moe::pack_w2 packed weights.
inline cudaError_t prepare_w2_fp4(W2Fp4Maps& d, const byte* y, const byte* w, int m,
                                  cudaStream_t = 0) {
    d.rows = 0;
    if (!y || !w || m <= 0 || m > 32768 || m % v2_moe::TP) return cudaErrorInvalidValue;
    using namespace detail;
    cudaError_t err = map_u8_2d(d.y, y, I / 2, m * K, 32, 32, CU_TENSOR_MAP_SWIZZLE_32B);
    if (err != cudaSuccess) return err;
    err = map_u8_3d(d.w, w, 64, H, E * 4, 32, Rows2, CU_TENSOR_MAP_SWIZZLE_32B);
    if (err != cudaSuccess) return err;
    err = map_u8_3d(d.tail, w + size_t(E) * H * 256, 64, H / 2, E, 64, 64,
                    CU_TENSOR_MAP_SWIZZLE_64B);
    if (err != cudaSuccess) return err;
    err = prepare_w2_fp4_attrs();
    if (err != cudaSuccess) return err;
    d.rows = m;
    return cudaSuccess;
}

namespace w2detail {
constexpr int YSub = 32 * 32;          // 1,024 B (32 rows x 32 B K64 sub-piece)
constexpr int YSlot = 128 * 64;        // 8,192 B (two K64 sub-pieces per 32-row block)
constexpr int WSub = 128 * 32;         // 4,096 B (128 rows x 32 B K64 sub-buffer)
constexpr int Fp4Step = YSlot + 2 * WSub; // 16,384 B per K128 stage
// Wave 12 W2: ordered shared-redistribution epilogue (same one-flag-per-
// (token,128-col-slice) scheme as production FP8 mode 0) with BF16 partials
// (1.91x less L2 traffic) and 4-slice chunks (tmp still 16.8 MB at M=16384).
constexpr int EpiBytes = 128 * 128 * sizeof(float);
constexpr int DownBytes = EpiBytes + 2 * 128 * 18;

template <int bands, int G, bool FlatOut, bool Atomic = false, bool Opt = true,
          bool WarpEpi = false, bool RsFp8 = false>
__global__ __launch_bounds__(512, 1) void w2_direct_fp4(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap w,
    const __grid_constant__ CUtensorMap tail, const byte* __restrict__ ys,
    const byte* __restrict__ ws, const v2_moe::Tile* tiles, int nt_host, const int* nt_dev,
    const int* pair, int rows, const float* __restrict__ shared, float* tmp,
    __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad) {
    const int nt = nt_dev ? *nt_dev : nt_host;
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 bars[4];
    auto ys16 = reinterpret_cast<uint16_t*>(data + EpiBytes);
    auto ws16 = ys16 + 128 * 9;
    int t = threadIdx.x, warp = t / 32, l = t & 31, q = l & 3, g = l / 4;
    int m = warp / 4 * 32, n = warp % 4 * 32;
    const u32 base = sm(data), bar = sm(bars);
    const u64 kh = keep_hint();
    byte* tmpb = reinterpret_cast<byte*>(tmp);
    __nv_bfloat16* part = reinterpret_cast<__nv_bfloat16*>(tmpb);
    const size_t part_bytes = (size_t)G * (size_t)rows * 128 * sizeof(__nv_bfloat16);
    int* flags = nullptr;
    int* counters = nullptr;
    if constexpr (!Atomic) {
        flags = reinterpret_cast<int*>(tmpb + part_bytes);
        counters = flags + (size_t)G * rows;
        for (int a = blockIdx.x * 512 + t; a < rows * G; a += gridDim.x * 512) flags[a] = 0;
    } else {
        counters = reinterpret_cast<int*>(tmpb + part_bytes);
        const size_t n16 = part_bytes / 16;
        for (size_t a = blockIdx.x * 512 + t; a < n16; a += (size_t)gridDim.x * 512)
            reinterpret_cast<uint4*>(tmpb)[a] = make_uint4(0, 0, 0, 0);
    }
    if (!blockIdx.x && t < H / 128) counters[t] = 0;
    __shared__ int tk;
    if (!t) {
        const int niss = Opt ? 6 : 1;
        bar_init(bar, niss);
        bar_init(bar + 8, niss);
        if constexpr (WarpEpi) {
            bar_init(bar + 16, 16);
            bar_init(bar + 24, 16);
        }
        bar_publish();
    }
    grid.sync();
    const int width = H / bands;
    static_assert(!RsFp8 || !FlatOut, "RsFp8 direct-MR only");
    const int rs_ss = mxfp8_scale_stride(bands);
    const int rs_row_bytes = width + rs_ss;
    const size_t rs_band_bytes = (size_t)loc_pad * (size_t)rs_row_bytes;
    byte* mrb = reinterpret_cast<byte*>(mr);
    int iter = 0;
#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += G * 128) {
            const int slices = min(G, (width - start) / 128);
            const int epoch = (b * H + start) * K;
            for (;;) {
                if (!t) tk = atomicAdd(counters + (b * width + start) / 128, 1);
                __syncthreads();
                int task = tk;
                if (task >= nt * slices) break;
                const v2_moe::Tile tile = tiles[task / slices];
                int slice = task % slices, col = b * width + start + slice * 128;
                int first = tile.begin, cnt = tile.count;
                const int pcs = (cnt + 31) >> 5;
                auto stage = [&](int kb) {
                    const int s = (iter + kb) & 1;
                    if constexpr (Opt) {
                        // Wave 17: 6-warp parallel TMA issue; each issuer arrives
                        // with its own byte count (bar_init count = 6).
                        if (l == 0 && warp < 6) {
                            const u32 dst = base + s * Fp4Step, fb = bar + 8 * s;
                            if constexpr (WarpEpi) {
                                if (kb >= 2)
                                    bar_wait(bar + 16 + 8 * s, ((iter + kb - 2) >> 1) & 1);
                            }
                            int bytes = 0;
                            if (kb < 4) {
                                if (warp < 4) {
                                    if (warp < pcs) {
                                        bytes = 2048;
                                        tma2d(dst + warp * 2048, y, 64 * kb, first + warp * 32, fb, cold());
                                        tma2d(dst + warp * 2048 + YSub, y, 64 * kb + 32, first + warp * 32, fb, cold());
                                    }
                                } else {
                                    const int ch = warp - 4;
                                    bytes = 4096;
                                    tma3d(dst + YSlot + ch * WSub, w, ch * 32, col, tile.e * 4 + kb, fb, cold());
                                }
                            } else {
                                if (warp < 4) {
                                    if (warp < pcs) {
                                        bytes = 1024;
                                        tma2d(dst + warp * 2048, y, 256, first + warp * 32, fb, cold());
                                    }
                                } else if (warp == 4) {
                                    bytes = 4096;
                                    tma3d(dst + YSlot, tail, 0, col >> 1, tile.e, fb, cold());
                                }
                            }
                            bar_expect(fb, bytes);
                        }
                    } else if (!t) {
                        u32 dst = base + s * Fp4Step, fb = bar + 8 * s;
                        if (kb < 4) {
                            bar_expect(fb, pcs * 2048 + 8192);
#pragma unroll
                            for (int p = 0; p < 4; ++p)
                                if (p < pcs) {
                                    tma2d(dst + p * 2048, y, 64 * kb, first + p * 32, fb, cold());
                                    tma2d(dst + p * 2048 + YSub, y, 64 * kb + 32, first + p * 32, fb, cold());
                                }
                            tma3d(dst + YSlot, w, 0, col, tile.e * 4 + kb, fb, cold());
                            tma3d(dst + YSlot + WSub, w, 32, col, tile.e * 4 + kb, fb, cold());
                        } else {
                            bar_expect(fb, pcs * 1024 + 4096);
#pragma unroll
                            for (int p = 0; p < 4; ++p)
                                if (p < pcs) tma2d(dst + p * 2048, y, 256, first + p * 32, fb, cold());
                            tma3d(dst + YSlot, tail, 0, col >> 1, tile.e, fb, cold());
                        }
                    }
                };
                stage(0);
                stage(1);
                // Load Y scales (cnt x 9 u16) and W scales (128 x 9 u16).
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    int a = t + i * 512;
                    if (a < cnt * 9) ys16[a] = reinterpret_cast<const uint16_t*>(ys)[first * 9 + a];
                }
                if (t < 144)
                    reinterpret_cast<uint4*>(ws16)[t] =
                        reinterpret_cast<const uint4*>(ws + (tile.e * H + col) * 18)[t];
                if (shared) {
                    int sigp = pair[first + min(warp + (l & 7) * 16, cnt - 1)];
                    if (sigp % K == K - 1)
                        asm volatile("prefetch.global.L2 [%0];" ::"l"(shared + (size_t)(sigp / K) * H + col + (l / 8) * 32)
                                     : "memory");
                }
                float acc[2][4][4] = {};
                __syncthreads();
#pragma unroll
                for (int kb = 0; kb < 5; ++kb) {
                    int s = (iter + kb) & 1;
                    u32 buf = base + s * Fp4Step;
                    bar_wait(bar + 8 * s, ((iter + kb) >> 1) & 1);
                    if (m < cnt) {
                        const int nb = (kb < 4) ? 2 : 1;
#pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            if (b >= nb) break;
                            const int kk = (kb < 4) ? (2 * kb + b) : 8;
                            uint4 av[2];
                            const u32 yb = buf + (warp >> 2) * 2048 + b * YSub;
                            const int cA = l >> 4;
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                const int lr = 16 * r + (l & 15);
                                av[r] = ldm_x4(yb + swz32_off(lr, cA));
                            }
                            u32 sa[2];
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                int sr = m + 16 * r + g + (q & 1) * 8;
                                if (sr >= cnt) sr = cnt - 1;
                                sa[r] = ys16[sr * 9 + kk];
                            }
                            const u32 wb = buf + YSlot + b * WSub;
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const int wrow = n + c * 8 + (l & 7);
                                u32 b0, b1;
                                if (kb < 4) {
                                    const int ch = (l >> 3) & 1;
                                    ldm_x2(wb + swz32_off(wrow, ch), b0, b1);
                                } else {
                                    const int rt = wrow >> 1;
                                    const int ch = ((wrow & 1) << 1) + ((l >> 3) & 1);
                                    ldm_x2(wb + 64 * rt + 16 * (ch ^ ((rt >> 1) & 3)), b0, b1);
                                }
                                const u32 sb = ws16[(n + c * 8 + g) * 9 + kk];
#pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    mma_mxf4(acc[r][c], av[r], b0, b1, sa[r], sb, uint16_t(0));
                            }
                        }
                    }
                    if constexpr (WarpEpi) {
                        __syncwarp();
                        if (l == 0) bar_arrive(bar + 16 + 8 * s);
                        if (kb < 3) stage(kb + 2);
                    } else {
                        __syncthreads();
                        if (kb < 3) stage(kb + 2);
                    }
                }
                iter += 5;
                if constexpr (WarpEpi) {
                    // Wave 20: warp-local epilogue. No SMEM xpose, no block
                    // syncs in the K loop/epilogue; 4x4 warp-shuffle transpose
                    // of float2 pairs yields 8 contiguous columns per lane
                    // (16 B vector RMW). Bit-exact vs the shared-redistribution
                    // epilogue (0 byte diffs, cos=1.0 on random/uniform).
                    const int mq = warp >> 2;
                    const int cq = warp & 3;
                    // Wave 22: per-mq row metadata (idh for rows finalized by
                    // this rank, -1 otherwise) staged next to the FP8 tile.
                    int* s_idh = reinterpret_cast<int*>(data + 49664 + mq * 128);
                    const int row_l = m + l;
                    const int sig_l = pair[first + min(row_l, cnt - 1)];
                    int* myflag = flags + (size_t)slice * rows + sig_l / K;
                    if (cq == 0 && row_l < cnt && (sig_l % K))
                        acquire(myflag, epoch + sig_l % K);
                    group_sync(1 + mq);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int lrow = g + 16 * r + 8 * half;
                            const int rr = m + lrow;
                            const int idh = __shfl_sync(0xffffffffu, sig_l, lrow);
                            float2 a[4];
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                a[c] = make_float2(acc[r][c][2 * half], acc[r][c][2 * half + 1]);
#pragma unroll
                            for (int bb = 1; bb >= 0; --bb) {
                                const int msk = 1 << bb;
                                float2 old[4];
#pragma unroll
                                for (int c = 0; c < 4; ++c) old[c] = a[c];
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    const float2 src = old[c ^ msk];
                                    float2 sh;
                                    sh.x = __shfl_xor_sync(0xffffffffu, src.x, msk);
                                    sh.y = __shfl_xor_sync(0xffffffffu, src.y, msk);
                                    a[c] = (((c >> bb) & 1) != ((q >> bb) & 1)) ? sh : old[c];
                                }
                            }
                            if (rr < cnt) {
                                const int token = idh / K, ord = idh % K;
                                if constexpr (RsFp8) {
                                    if (cq == 0 && q == 0)
                                        s_idh[lrow] = (ord == K - 1) ? idh : -1;
                                }
                                const int coloff = n + 8 * q;
                                __nv_bfloat16* ptr = part + ((size_t)slice * rows + token) * 128 + coloff;
                                if (ord) {
                                    uint4 raw = ld_hint_u4(ptr, kh);
                                    __nv_bfloat162 p0, p1, p2, p3;
                                    memcpy(&p0, &raw.x, 4); memcpy(&p1, &raw.y, 4);
                                    memcpy(&p2, &raw.z, 4); memcpy(&p3, &raw.w, 4);
                                    float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                                    float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
                                    a[0].x += f0.x; a[0].y += f0.y;
                                    a[1].x += f1.x; a[1].y += f1.y;
                                    a[2].x += f2.x; a[2].y += f2.y;
                                    a[3].x += f3.x; a[3].y += f3.y;
                                }
                                if (ord == K - 1) {
                                    if (shared) {
                                        float4 z0 = v2_moe::detail::read4(
                                            shared + (size_t)token * H + col + coloff, cold());
                                        float4 z1 = v2_moe::detail::read4(
                                            shared + (size_t)token * H + col + coloff + 4, cold());
                                        a[0].x += z0.x; a[0].y += z0.y;
                                        a[1].x += z0.z; a[1].y += z0.w;
                                        a[2].x += z1.x; a[2].y += z1.y;
                                        a[3].x += z1.z; a[3].y += z1.w;
                                    }
                                    if constexpr (RsFp8) {
                                        float amax = 0.f;
#pragma unroll
                                        for (int c = 0; c < 4; ++c)
                                            amax = fmaxf(amax, fmaxf(fabsf(a[c].x), fabsf(a[c].y)));
                                        const unsigned qmask = 15u << (l & 28);
                                        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1, 4));
                                        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2, 4));
                                        const uint8_t sc = mxfp8_scale(amax);
                                        const float inv = e8m0_inv_scale(sc);
                                        const u32 w0 = u32(e4m3x2_u16(a[0].x * inv, a[0].y * inv)) |
                                                       (u32(e4m3x2_u16(a[1].x * inv, a[1].y * inv)) << 16);
                                        const u32 w1 = u32(e4m3x2_u16(a[2].x * inv, a[2].y * inv)) |
                                                       (u32(e4m3x2_u16(a[3].x * inv, a[3].y * inv)) << 16);
                                        // Wave 22: stage each mq group's 32x128 FP8 tile +
                                        // 32x4 scale bytes in the unused upper half of data[]
                                        // (TMA staging uses only data[0..32768)). The
                                        // cooperative writeout below emits one coalesced 128-byte
                                        // cache line (8 contiguous uint4) and one 4-byte uint32
                                        // scale word per row instead of scattered 8B/1B stores.
                                        byte* s_fp8 = data + 32768 + mq * 4096;
                                        uint8_t* s_sc = data + 32768 + 16384 + mq * 128;
                                        *reinterpret_cast<uint2*>(s_fp8 + (size_t)lrow * 128 +
                                                                  (size_t)(n + 8 * q)) =
                                            make_uint2(w0, w1);
                                        if (q == 0) s_sc[lrow * 4 + cq] = sc;
                                    } else {
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                        if constexpr (FlatOut) {
                                            st_hint_u4(mr + (size_t)token * H + col + coloff, bits, cold());
                                        } else {
                                            int owner = 0, lrow2 = 0;
                                            v2_moe::detail::w2_scatter_owner_local(rmap, token, owner, lrow2);
                                            int pos = ((owner * bands + b) * loc_pad + lrow2) * width + start +
                                                      slice * 128 + coloff;
                                            st_hint_u4(mr + pos, bits, cold());
                                        }
                                    }
                                } else {
                                    struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                    Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                               __floats2bfloat162_rn(a[1].x, a[1].y)};
                                    Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                               __floats2bfloat162_rn(a[3].x, a[3].y)};
                                    uint4 bits;
                                    memcpy(&bits.x, &v0, 8); memcpy(&bits.z, &v1, 8);
                                    st_hint_u4(ptr, bits, kh);
                                }
                            }
                        }
                    }
                    if constexpr (RsFp8) {
                        // Wave 22: 128 threads of the mq group emit 16 rows at a
                        // time; 8 consecutive threads write each row as one full
                        // coalesced 128-byte cache line (8 x uint4) and c8==0
                        // writes the row's 4 block scales as one 4-byte uint32.
                        group_sync(1 + mq);
                        const int lt = cq * 32 + l;
                        const int ridx = lt >> 3;
                        const int c8 = lt & 7;
                        const byte* s_fp8 = data + 32768 + mq * 4096;
                        const uint8_t* s_sc = data + 32768 + 16384 + mq * 128;
                        const int col_base = start + slice * 128;
                        const int scl0 = col_base / 32;
#pragma unroll
                        for (int pass = 0; pass < 2; ++pass) {
                            const int rs_row = pass * 16 + ridx;
                            const int rr = m + rs_row;
                            if (rr >= cnt) continue;
                            const int idh = s_idh[rs_row];
                            if (idh < 0) continue;
                            const int token = idh / K;
                            int owner = 0, lrow2 = 0;
                            v2_moe::detail::w2_scatter_owner_local(rmap, token, owner, lrow2);
                            byte* bbase = mrb + (size_t)(owner * bands + b) * rs_band_bytes;
                            byte* dptr = bbase + (size_t)lrow2 * (size_t)width +
                                         (size_t)col_base + (size_t)c8 * 16;
                            uint4 v = reinterpret_cast<const uint4*>(
                                s_fp8 + (size_t)rs_row * 128)[c8];
                            st_hint_u4(dptr, v, cold());
                            if (c8 == 0) {
                                const u32 sc4 = reinterpret_cast<const u32*>(s_sc)[rs_row];
                                byte* sptr = bbase + (size_t)loc_pad * (size_t)width +
                                             (size_t)lrow2 * (size_t)rs_ss + (size_t)scl0;
                                asm volatile("st.global.L2::cache_hint.u32 [%0],%1,%2;"
                                             ::"l"(sptr), "r"(sc4), "l"(cold()) : "memory");
                            }
                        }
                    }
                    group_sync(1 + mq);
                    if (cq == 0 && row_l < cnt && sig_l % K != K - 1)
                        release(myflag, epoch + sig_l % K + 1);
                } else {
                int id[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) id[h] = pair[first + min(warp + h * 16, cnt - 1)];
                int sig = pair[first + min(warp + (l & 7) * 16, cnt - 1)];
                int* myflag = flags + (size_t)slice * rows + sig / K;
                // Whole-warp per row redistribution (128 rows x 128 cols).
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int rr = m + g + 16 * r + 8 * half;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            float2 v = {acc[r][c][2 * half], acc[r][c][2 * half + 1]};
                            reinterpret_cast<float2*>(data)[rr * 64 +
                                ((n / 2 + c * 4 + q) ^ ((rr & 7) * 4))] = v;
                        }
                    }
                }
                __syncthreads();
                if constexpr (Atomic) {
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        const int r = warp + 16 * h;
                        if (r >= cnt) continue;
                        const int token = id[h] / K;
                        float4 a = reinterpret_cast<float4*>(data)[r * 32 + (l ^ ((r & 7) * 2))];
                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                        Pack vv = {__floats2bfloat162_rn(a.x, a.y),
                                   __floats2bfloat162_rn(a.z, a.w)};
                        u32 lo, hi;
                        memcpy(&lo, &vv.x, 4); memcpy(&hi, &vv.y, 4);
                        __nv_bfloat16* sp = part + (size_t)token * (G * 128) + slice * 128 + l * 4;
                        red_add_bf16x2(sp, lo);
                        red_add_bf16x2(sp + 2, hi);
                    }
                    publish();
                    __syncthreads();
                } else {
                    if (l < 8 && warp + 16 * l < cnt && sig % K)
                        acquire(myflag, epoch + sig % K);
                    __syncwarp();
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        const int r = warp + 16 * h;
                        if (r >= cnt) continue;
                        const int idh = id[h];
                        const int token = idh / K, ord = idh % K;
                        __nv_bfloat16* ptr = part + ((size_t)slice * rows + token) * 128 + l * 4;
                        float4 a = reinterpret_cast<float4*>(data)[r * 32 + (l ^ ((r & 7) * 2))];
                        float4 v = a;
                        if (ord) {
                            uint2 raw = Opt ? ld_hint_u2(ptr, kh)
                                            : *reinterpret_cast<const uint2*>(ptr);
                            __nv_bfloat162 p0, p1;
                            memcpy(&p0, &raw.x, 4);
                            memcpy(&p1, &raw.y, 4);
                            float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                            v.x += f0.x; v.y += f0.y; v.z += f1.x; v.w += f1.y;
                        }
                        if (ord == K - 1) {
                            if (shared) {
                                float4 z = v2_moe::detail::read4(shared + (size_t)token * H + col + l * 4, cold());
                                v.x += z.x; v.y += z.y; v.z += z.z; v.w += z.w;
                            }
                            if constexpr (RsFp8) {
                                float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                                   fmaxf(fabsf(v.z), fabsf(v.w)));
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                                const uint8_t sc = mxfp8_scale(amax);
                                const float inv = e8m0_inv_scale(sc);
                                const u32 bits32 = u32(e4m3x2_u16(v.x * inv, v.y * inv)) |
                                                   (u32(e4m3x2_u16(v.z * inv, v.w * inv)) << 16);
                                int owner = 0, lrow = 0;
                                v2_moe::detail::w2_scatter_owner_local(rmap, token, owner, lrow);
                                byte* bbase = mrb + (size_t)(owner * bands + b) * rs_band_bytes;
                                byte* dptr = bbase + (size_t)lrow * (size_t)width +
                                             (size_t)(start + slice * 128 + l * 4);
                                asm volatile("st.global.L2::cache_hint.u32 [%0],%1,%2;" ::"l"(dptr),
                                             "r"(bits32), "l"(cold()) : "memory");
                                // Wave 22: pack the four block-32 scales of this
                                // 128-col row into one 4-byte aligned uint32 store.
                                const u32 sc0 = __shfl_sync(0xffffffffu, u32(sc), 0);
                                const u32 sc1 = __shfl_sync(0xffffffffu, u32(sc), 8);
                                const u32 sc2 = __shfl_sync(0xffffffffu, u32(sc), 16);
                                const u32 sc3 = __shfl_sync(0xffffffffu, u32(sc), 24);
                                if (l == 0) {
                                    const u32 sc4 = sc0 | (sc1 << 8) | (sc2 << 16) | (sc3 << 24);
                                    const int scl0 = (start + slice * 128) / 32;
                                    byte* sptr = bbase + (size_t)loc_pad * (size_t)width +
                                                 (size_t)lrow * (size_t)rs_ss + (size_t)scl0;
                                    asm volatile("st.global.L2::cache_hint.u32 [%0],%1,%2;"
                                                 ::"l"(sptr), "r"(sc4), "l"(cold()) : "memory");
                                }
                            } else {
                                struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                Pack vv = {__floats2bfloat162_rn(v.x, v.y),
                                           __floats2bfloat162_rn(v.z, v.w)};
                                u64 bits;
                                memcpy(&bits, &vv, sizeof(bits));
                                if constexpr (FlatOut) {
                                    asm volatile("st.global.L2::cache_hint.u64 [%0],%1,%2;" ::"l"(
                                                     mr + (size_t)token * H + col + l * 4),
                                                 "l"(bits), "l"(cold()) : "memory");
                                } else {
                                    int owner = 0, lrow = 0;
                                    v2_moe::detail::w2_scatter_owner_local(rmap, token, owner, lrow);
                                    int pos = ((owner * bands + b) * loc_pad + lrow) * width + start +
                                              slice * 128 + l * 4;
                                    asm volatile("st.global.L2::cache_hint.u64 [%0],%1,%2;" ::"l"(mr + pos),
                                                 "l"(bits), "l"(cold()) : "memory");
                                }
                            }
                        } else {
                            struct alignas(8) Pack { __nv_bfloat162 x, y; };
                            Pack vv = {__floats2bfloat162_rn(v.x, v.y),
                                       __floats2bfloat162_rn(v.z, v.w)};
                            if (Opt) {
                                uint2 raw;
                                memcpy(&raw, &vv, 8);
                                st_hint_u2(ptr, raw, kh);
                            } else {
                                *reinterpret_cast<Pack*>(ptr) = vv;
                            }
                        }
                    }
                    __syncwarp();
                    if (l < 8 && warp + 16 * l < cnt && sig % K != K - 1)
                        release(myflag, epoch + sig % K + 1);
                    publish();
                    __syncthreads();
                }
                }
            }
            if constexpr (Atomic) {
                __threadfence();
                grid.sync();
                const int chunk_cols = slices * 128;
                const int cols4 = chunk_cols >> 2;
                const size_t total4 = (size_t)rows * (size_t)cols4;
                const size_t stride4 = (size_t)gridDim.x * 512;
                for (size_t idx = (size_t)blockIdx.x * 512 + t; idx < total4; idx += stride4) {
                    const int token = int(idx / cols4);
                    const int local = int(idx - (size_t)token * cols4) << 2;
                    const int gcol = b * width + start + local;
                    __nv_bfloat16* sp = part + (size_t)token * (G * 128) + local;
                    uint2 raw = *reinterpret_cast<const uint2*>(sp);
                    __nv_bfloat162 p0, p1;
                    memcpy(&p0, &raw.x, 4); memcpy(&p1, &raw.y, 4);
                    float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                    float4 v = {f0.x, f0.y, f1.x, f1.y};
                    if (shared) {
                        float4 z = v2_moe::detail::read4(shared + (size_t)token * H + gcol, cold());
                        v.x += z.x; v.y += z.y; v.z += z.z; v.w += z.w;
                    }
                    struct alignas(8) Pack { __nv_bfloat162 x, y; };
                    Pack vv = {__floats2bfloat162_rn(v.x, v.y),
                               __floats2bfloat162_rn(v.z, v.w)};
                    u64 bits;
                    memcpy(&bits, &vv, sizeof(bits));
                    if constexpr (FlatOut) {
                        asm volatile("st.global.L2::cache_hint.u64 [%0],%1,%2;" ::"l"(
                                         mr + (size_t)token * H + gcol),
                                     "l"(bits), "l"(cold()) : "memory");
                    } else {
                        int owner = 0, lrow = 0;
                        v2_moe::detail::w2_scatter_owner_local(rmap, token, owner, lrow);
                        int pos = ((owner * bands + b) * loc_pad + lrow) * width + start + local;
                        asm volatile("st.global.L2::cache_hint.u64 [%0],%1,%2;" ::"l"(mr + pos),
                                     "l"(bits), "l"(cold()) : "memory");
                    }
                    *reinterpret_cast<uint2*>(sp) = make_uint2(0, 0);
                }
                __threadfence();
                grid.sync();
            } else {
                grid.sync();
            }
        }
        if constexpr (!FlatOut) {
            if (!blockIdx.x && !t) {
                if (ready_value) sequence = *ready_value;
                __threadfence_system();
                asm volatile("st.release.sys.global.u32 [%0],%1;" ::"l"(ready + b), "r"(sequence) : "memory");
            }
        }
    }
}
// =====================================================================
// Wave 50-D: 128-row Resident-Y W2 MXFP4 kernel (DSV41_V2_W2_TILE_Y=1)
// All 128 rows of MXFP4 Y (128 x 288 B = 36 KiB) stay resident in SMEM
// across all slices of a claimed tile, eliminating (G-1)/G of Y TMA traffic.
// Uses a cross-slice WD-deep W ring buffer, double-buffered cp.async.bulk W
// scales, and the bit-exact WarpEpi shuffle-transpose epilogue (0 SMEM xpose).
// =====================================================================
constexpr int TileYMemBytes = 128 * (I / 2);            // 36,864 B (36 KiB)
constexpr int TileWSlotBytes = 2 * WSub;                //  8,192 B ( 8 KiB)
constexpr int TileRsBytes = 128 * 128 + 128 * 4 + 128 * 4; // 17,408 B (17 KiB)
constexpr int TileYsBytes = 128 * (I / 32);             //  2,304 B
constexpr int TileWsSliceBytes = 128 * (I / 32);        //  2,304 B
constexpr int TileWsBytes = 2 * TileWsSliceBytes;       //  4,608 B
static_assert(TileYMemBytes == 36864 && TileWSlotBytes == 8192 && TileRsBytes == 17408);

template <int WD, bool RsFp8>
constexpr int tile_y_dyn_bytes() {
    return TileYMemBytes + WD * TileWSlotBytes + (RsFp8 ? TileRsBytes : 0) + TileYsBytes +
           TileWsBytes;
}
static_assert(tile_y_dyn_bytes<2, false>() == 60160);
static_assert(tile_y_dyn_bytes<2, true>() == 77568);
static_assert(tile_y_dyn_bytes<4, false>() == 76544);
static_assert(tile_y_dyn_bytes<4, true>() == 93952);

template <int bands, int G, bool RsFp8 = false, int WD = 4>
__global__ __launch_bounds__(512, 1) void w2_tile_y_fp4(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap w,
    const __grid_constant__ CUtensorMap tail, const byte* __restrict__ ys,
    const byte* __restrict__ ws, const v2_moe::Tile* tiles, int nt_host, const int* nt_dev,
    const int* pair, int rows, const float* __restrict__ shared, float* tmp,
    __nv_bfloat16* __restrict__ mr, u32* ready, u32 sequence, const u32* ready_value,
    aldrise_dsv41::V2RankMap rmap, int loc_pad) {
    static_assert(WD == 2 || WD == 4, "WD must be 2 or 4");
    const int nt = nt_dev ? *nt_dev : nt_host;
    auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) byte data[];
    __shared__ u64 y_bar;
    __shared__ u64 w_full[WD], w_empty[WD];
    __shared__ u64 ws_full[2], ws_empty[2];
    __shared__ int tk;

    byte* const y_mem = data;
    byte* const w_mem = y_mem + TileYMemBytes;
    byte* const rs_mem = w_mem + WD * TileWSlotBytes;
    auto ys16 = reinterpret_cast<uint16_t*>(rs_mem + (RsFp8 ? TileRsBytes : 0));
    byte* const ws_mem = reinterpret_cast<byte*>(ys16) + TileYsBytes;

    const u32 y_base = sm(y_mem), w_base = sm(w_mem), ws_base = sm(ws_mem);
    const u32 yb_sm = sm(&y_bar);
    const u32 wf_sm = sm(w_full), we_sm = sm(w_empty);
    const u32 wsf_sm = sm(ws_full), wse_sm = sm(ws_empty);

    const int t = threadIdx.x, warp = t >> 5, l = t & 31, q = l & 3, g = l >> 2;
    const int mq = warp >> 2, cq = warp & 3;
    const int m = mq * 32, n = cq * 32;
    const u64 kh = keep_hint();

    byte* tmpb = reinterpret_cast<byte*>(tmp);
    __nv_bfloat16* part = reinterpret_cast<__nv_bfloat16*>(tmpb);
    const size_t part_bytes = (size_t)G * (size_t)rows * 128 * sizeof(__nv_bfloat16);
    int* flags = reinterpret_cast<int*>(tmpb + part_bytes);
    int* counters = flags + (size_t)G * rows;
    for (int a = blockIdx.x * 512 + t; a < rows * G; a += gridDim.x * 512) flags[a] = 0;
    if (!blockIdx.x && t < H / 128) counters[t] = 0;
    if (!t) {
        bar_init(yb_sm, 4);
#pragma unroll
        for (int i = 0; i < WD; ++i) {
            bar_init(wf_sm + 8 * i, 2);
            bar_init(we_sm + 8 * i, 16);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            bar_init(wsf_sm + 8 * i, 1);
            bar_init(wse_sm + 8 * i, 16);
        }
        bar_publish();
    }
    grid.sync();

    constexpr int width = H / bands;
    const int rs_ss = mxfp8_scale_stride(bands);
    const int rs_row_bytes = width + rs_ss;
    const size_t rs_band_bytes = (size_t)loc_pad * (size_t)rs_row_bytes;
    byte* mrb = reinterpret_cast<byte*>(mr);

    int y_phase = 0;
    int w_iter = 0;
    int ws_iter = 0;
    constexpr int WMask = WD - 1;
    constexpr int WShift = (WD == 4) ? 2 : 1;

#pragma unroll 1
    for (int b = 0; b < bands; ++b) {
#pragma unroll 1
        for (int start = 0; start < width; start += G * 128) {
            const int slices = min(G, (width - start) / 128);
            const int epoch = (b * H + start) * K;
            const int tile_total_w = slices * 5;
            const int col0 = b * width + start;
            for (;;) {
                if (!t) tk = atomicAdd(counters + col0 / 128, 1);
                __syncthreads();
                const int task = tk;
                if (task >= nt) break;

                const v2_moe::Tile tile = tiles[task];
                const int first = tile.begin, cnt = tile.count;
                const int pcs = (cnt + 31) >> 5;
                const int te = tile.e;

                auto issue_w = [&](int step_in_tile) {
                    if (l == 0 && (warp == 4 || warp == 5)) {
                        const int gstep = w_iter + step_in_tile;
                        const int slot = gstep & WMask;
                        const int gen = gstep >> WShift;
                        if (gstep >= WD) bar_wait(we_sm + 8 * slot, (gen - 1) & 1);
                        const int sl = step_in_tile / 5;
                        const int kb = step_in_tile - sl * 5;
                        const int col_sl = col0 + sl * 128;
                        const u32 dst = w_base + slot * TileWSlotBytes;
                        const u32 fb = wf_sm + 8 * slot;
                        if (kb < 4) {
                            const int ch = warp - 4;
                            tma3d(dst + ch * WSub, w, ch * 32, col_sl, te * 4 + kb, fb, cold());
                            bar_expect(fb, 4096);
                        } else {
                            if (warp == 4) {
                                tma3d(dst, tail, 0, col_sl >> 1, te, fb, cold());
                                bar_expect(fb, 4096);
                            } else {
                                bar_expect(fb, 0);
                            }
                        }
                    }
                };
                auto issue_ws = [&](int sl) {
                    if (!t) {
                        const int gsl = ws_iter + sl;
                        const int sslot = gsl & 1;
                        const int sgen = gsl >> 1;
                        if (gsl >= 2) bar_wait(wse_sm + 8 * sslot, (sgen - 1) & 1);
                        const u32 dst = ws_base + sslot * TileWsSliceBytes;
                        const u32 sb = wsf_sm + 8 * sslot;
                        const byte* src = ws + (size_t(te) * H + col0 + sl * 128) * 18;
                        bar_expect(sb, TileWsSliceBytes);
                        asm volatile(
                            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                            "[%0], [%1], %2, [%3];"
                            :: "r"(dst), "l"(src), "r"(TileWsSliceBytes), "r"(sb)
                            : "memory");
                    }
                };

                // 1) Issue ALL 128 rows of Y (up to 4 pieces x 9 K64 chunks = 36 KiB) ONCE per tile!
                if (l == 0 && warp < 4) {
                    if (warp < pcs) {
                        const u32 yp = y_base + warp * YSub;
                        const int yrow = first + warp * 32;
#pragma unroll
                        for (int kk = 0; kk < 9; ++kk)
                            tma2d(yp + kk * 4096, y, kk * 32, yrow, yb_sm, cold());
                        bar_expect(yb_sm, 9 * YSub);
                    } else {
                        bar_expect(yb_sm, 0);
                    }
                }
                // 2) Overlap W ring prefill and first W scale bulk DMA with Y load!
                const int pre_w = min(WD, tile_total_w);
                for (int p = 0; p < pre_w; ++p) issue_w(p);
                issue_ws(0);

                // 3) Load Y scales (cnt x 9 u16) ONCE per tile!
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    int a = t + i * 512;
                    if (a < cnt * 9) ys16[a] = reinterpret_cast<const uint16_t*>(ys)[first * 9 + a];
                }
                // Hoist token/ordinal lookup ONCE per tile (invariant across slices).
                const int row_l = m + l;
                const int sig_l = pair[first + min(row_l, cnt - 1)];
                const int my_tok = sig_l / K;
                const int my_ord = sig_l % K;
                const int row_valid = row_l < cnt;

                // Ensure all threads see ys16 and Y TMA completion before slice 0 MMA.
                bar_wait(yb_sm, y_phase);
                y_phase ^= 1;
                __syncthreads();

                const u32 yp_base = y_base + mq * YSub;
                const int cA = l >> 4;
                const int srow0 = m + g + (q & 1) * 8;
                const int srow1 = m + 16 + g + (q & 1) * 8;
                const int sr0 = min(srow0, cnt - 1);
                const int sr1 = min(srow1, cnt - 1);

#pragma unroll 1
                for (int slice = 0; slice < slices; ++slice) {
                    const int col_in_band = start + slice * 128;
                    const int col = b * width + col_in_band;
                    if (slice + 1 < slices) issue_ws(slice + 1);
                    const int gsl = ws_iter + slice;
                    const int sslot = gsl & 1;
                    const auto* ws16 = reinterpret_cast<const uint16_t*>(
                        ws_mem + sslot * TileWsSliceBytes);
                    bar_wait(wsf_sm + 8 * sslot, (gsl >> 1) & 1);

                    float acc[2][4][4] = {};
#pragma unroll
                    for (int kb = 0; kb < 5; ++kb) {
                        const int cur = slice * 5 + kb;
                        const int gstep = w_iter + cur;
                        const int slot = gstep & WMask;
                        const u32 wbuf = w_base + slot * TileWSlotBytes;
                        bar_wait(wf_sm + 8 * slot, (gstep >> WShift) & 1);
                        if (m < cnt) {
                            const int nb = (kb < 4) ? 2 : 1;
#pragma unroll
                            for (int bi = 0; bi < 2; ++bi) {
                                if (bi >= nb) break;
                                const int kk = (kb < 4) ? (2 * kb + bi) : 8;
                                uint4 av[2];
                                const u32 yb = yp_base + kk * 4096;
#pragma unroll
                                for (int r = 0; r < 2; ++r) {
                                    const int lr = 16 * r + (l & 15);
                                    av[r] = ldm_x4(yb + swz32_off(lr, cA));
                                }
                                const u32 sa0 = ys16[sr0 * 9 + kk];
                                const u32 sa1 = ys16[sr1 * 9 + kk];
                                const u32 wb = wbuf + bi * WSub;
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    const int wrow = n + c * 8 + (l & 7);
                                    u32 b0, b1;
                                    if (kb < 4) {
                                        const int ch = (l >> 3) & 1;
                                        ldm_x2(wb + swz32_off(wrow, ch), b0, b1);
                                    } else {
                                        const int rt = wrow >> 1;
                                        const int ch = ((wrow & 1) << 1) + ((l >> 3) & 1);
                                        ldm_x2(wb + 64 * rt + 16 * (ch ^ ((rt >> 1) & 3)), b0, b1);
                                    }
                                    const u32 sb = ws16[(n + c * 8 + g) * 9 + kk];
                                    mma_mxf4(acc[0][c], av[0], b0, b1, sa0, sb, uint16_t(0));
                                    mma_mxf4(acc[1][c], av[1], b0, b1, sa1, sb, uint16_t(0));
                                }
                            }
                        }
                        __syncwarp();
                        if (l == 0) bar_arrive(we_sm + 8 * slot);
                        if (cur + WD < tile_total_w) issue_w(cur + WD);
                    }
                    if (l == 0) bar_arrive(wse_sm + 8 * sslot);

                    // Bit-exact warp-local epilogue (zero SMEM xpose, zero block syncs).
                    int* myflag = flags + (size_t)slice * rows + my_tok;
                    if (cq == 0 && row_valid && my_ord) acquire(myflag, epoch + my_ord);
                    group_sync(1 + mq);
                    int* s_idh = RsFp8 ? reinterpret_cast<int*>(rs_mem + 16384 + 512 + mq * 128)
                                       : nullptr;
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int lrow = g + 16 * r + 8 * half;
                            const int rr = m + lrow;
                            const int idh = __shfl_sync(0xffffffffu, sig_l, lrow);
                            float2 a[4];
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                a[c] = make_float2(acc[r][c][2 * half], acc[r][c][2 * half + 1]);
#pragma unroll
                            for (int bb = 1; bb >= 0; --bb) {
                                const int msk = 1 << bb;
                                float2 old[4];
#pragma unroll
                                for (int c = 0; c < 4; ++c) old[c] = a[c];
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    const float2 src = old[c ^ msk];
                                    float2 sh;
                                    sh.x = __shfl_xor_sync(0xffffffffu, src.x, msk);
                                    sh.y = __shfl_xor_sync(0xffffffffu, src.y, msk);
                                    a[c] = (((c >> bb) & 1) != ((q >> bb) & 1)) ? sh : old[c];
                                }
                            }
                            if (rr < cnt) {
                                const int token = idh / K, ord = idh % K;
                                if constexpr (RsFp8) {
                                    if (cq == 0 && q == 0)
                                        s_idh[lrow] = (ord == K - 1) ? idh : -1;
                                }
                                const int coloff = n + 8 * q;
                                __nv_bfloat16* ptr =
                                    part + ((size_t)slice * rows + token) * 128 + coloff;
                                if (ord) {
                                    uint4 raw = ld_hint_u4(ptr, kh);
                                    __nv_bfloat162 p0, p1, p2, p3;
                                    memcpy(&p0, &raw.x, 4);
                                    memcpy(&p1, &raw.y, 4);
                                    memcpy(&p2, &raw.z, 4);
                                    memcpy(&p3, &raw.w, 4);
                                    float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                                    float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
                                    a[0].x += f0.x; a[0].y += f0.y;
                                    a[1].x += f1.x; a[1].y += f1.y;
                                    a[2].x += f2.x; a[2].y += f2.y;
                                    a[3].x += f3.x; a[3].y += f3.y;
                                }
                                if (ord == K - 1) {
                                    if (shared) {
                                        float4 z0 = v2_moe::detail::read4(
                                            shared + (size_t)token * H + col + coloff, cold());
                                        float4 z1 = v2_moe::detail::read4(
                                            shared + (size_t)token * H + col + coloff + 4, cold());
                                        a[0].x += z0.x; a[0].y += z0.y;
                                        a[1].x += z0.z; a[1].y += z0.w;
                                        a[2].x += z1.x; a[2].y += z1.y;
                                        a[3].x += z1.z; a[3].y += z1.w;
                                    }
                                    if constexpr (RsFp8) {
                                        float amax = 0.f;
#pragma unroll
                                        for (int c = 0; c < 4; ++c)
                                            amax = fmaxf(amax, fmaxf(fabsf(a[c].x), fabsf(a[c].y)));
                                        const unsigned qmask = 15u << (l & 28);
                                        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1, 4));
                                        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2, 4));
                                        const uint8_t sc = mxfp8_scale(amax);
                                        const float inv = e8m0_inv_scale(sc);
                                        const u32 w0 = u32(e4m3x2_u16(a[0].x * inv, a[0].y * inv)) |
                                                       (u32(e4m3x2_u16(a[1].x * inv, a[1].y * inv)) << 16);
                                        const u32 w1 = u32(e4m3x2_u16(a[2].x * inv, a[2].y * inv)) |
                                                       (u32(e4m3x2_u16(a[3].x * inv, a[3].y * inv)) << 16);
                                        byte* s_fp8 = rs_mem + mq * 4096;
                                        uint8_t* s_sc = rs_mem + 16384 + mq * 128;
                                        *reinterpret_cast<uint2*>(s_fp8 + (size_t)lrow * 128 +
                                                                  (size_t)(n + 8 * q)) =
                                            make_uint2(w0, w1);
                                        if (q == 0) s_sc[lrow * 4 + cq] = sc;
                                    } else {
                                        struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                        Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                                   __floats2bfloat162_rn(a[1].x, a[1].y)};
                                        Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                                   __floats2bfloat162_rn(a[3].x, a[3].y)};
                                        uint4 bits;
                                        memcpy(&bits.x, &v0, 8);
                                        memcpy(&bits.z, &v1, 8);
                                        int owner = 0, lrow2 = 0;
                                        v2_moe::detail::w2_scatter_owner_local(rmap, token, owner, lrow2);
                                        int pos = ((owner * bands + b) * loc_pad + lrow2) * width +
                                                  col_in_band + coloff;
                                        st_hint_u4(mr + pos, bits, cold());
                                    }
                                } else {
                                    struct alignas(8) Pack { __nv_bfloat162 x, y; };
                                    Pack v0 = {__floats2bfloat162_rn(a[0].x, a[0].y),
                                               __floats2bfloat162_rn(a[1].x, a[1].y)};
                                    Pack v1 = {__floats2bfloat162_rn(a[2].x, a[2].y),
                                               __floats2bfloat162_rn(a[3].x, a[3].y)};
                                    uint4 bits;
                                    memcpy(&bits.x, &v0, 8);
                                    memcpy(&bits.z, &v1, 8);
                                    st_hint_u4(ptr, bits, kh);
                                }
                            }
                        }
                    }
                    if constexpr (RsFp8) {
                        group_sync(1 + mq);
                        const int lt = cq * 32 + l;
                        const int ridx = lt >> 3;
                        const int c8 = lt & 7;
                        const byte* s_fp8 = rs_mem + mq * 4096;
                        const uint8_t* s_sc = rs_mem + 16384 + mq * 128;
                        const int scl0 = col_in_band / 32;
#pragma unroll
                        for (int pass = 0; pass < 2; ++pass) {
                            const int rs_row = pass * 16 + ridx;
                            const int rr = m + rs_row;
                            if (rr >= cnt) continue;
                            const int idh = s_idh[rs_row];
                            if (idh < 0) continue;
                            const int token = idh / K;
                            int owner = 0, lrow2 = 0;
                            v2_moe::detail::w2_scatter_owner_local(rmap, token, owner, lrow2);
                            byte* bbase = mrb + (size_t)(owner * bands + b) * rs_band_bytes;
                            byte* dptr = bbase + (size_t)lrow2 * (size_t)width +
                                         (size_t)col_in_band + (size_t)c8 * 16;
                            uint4 v = reinterpret_cast<const uint4*>(
                                s_fp8 + (size_t)rs_row * 128)[c8];
                            st_hint_u4(dptr, v, cold());
                            if (c8 == 0) {
                                const u32 sc4 = reinterpret_cast<const u32*>(s_sc)[rs_row];
                                byte* sptr = bbase + (size_t)loc_pad * (size_t)width +
                                             (size_t)lrow2 * (size_t)rs_ss + (size_t)scl0;
                                asm volatile("st.global.L2::cache_hint.u32 [%0],%1,%2;"
                                             :: "l"(sptr), "r"(sc4), "l"(cold()) : "memory");
                            }
                        }
                    }
                    group_sync(1 + mq);
                    if (cq == 0 && row_valid && my_ord != K - 1)
                        release(myflag, epoch + my_ord + 1);
                }
                w_iter += tile_total_w;
                ws_iter += slices;
                __syncthreads();
            }
            grid.sync();
        }
        if (!blockIdx.x && !t) {
            if (ready_value) sequence = *ready_value;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0],%1;" ::"l"(ready + b), "r"(sequence)
                         : "memory");
        }
    }
}

template <int bands, int G, bool RsFp8, int WD = 4>
inline const void* w2_kern_tile_y() {
    return (const void*)w2_tile_y_fp4<bands, G, RsFp8, WD>;
}
template <int bands, bool RsFp8, int WD = 4>
inline const void* down_kernel_fp4_tile_y_g(int G) {
    switch (G) {
    case 1: return w2_kern_tile_y<bands, 1, RsFp8, WD>();
    case 2: return w2_kern_tile_y<bands, 2, RsFp8, WD>();
    case 4: return w2_kern_tile_y<bands, 4, RsFp8, WD>();
    case 5: return w2_kern_tile_y<bands, 5, RsFp8, WD>();
    case 8: return w2_kern_tile_y<bands, 8, RsFp8, WD>();
    case 10: return w2_kern_tile_y<bands, 10, RsFp8, WD>();
    default: return w2_kern_tile_y<bands, 4, RsFp8, WD>();
    }
}
inline const void* down_kernel_fp4_tile_y(int bands, int G, bool rs_fp8 = false) {
    if (bands == 4)
        return rs_fp8 ? down_kernel_fp4_tile_y_g<4, true, 4>(G)
                      : down_kernel_fp4_tile_y_g<4, false, 4>(G);
    return rs_fp8 ? down_kernel_fp4_tile_y_g<8, true, 4>(G)
                  : down_kernel_fp4_tile_y_g<8, false, 4>(G);
}
inline bool w2_tile_y_on() {
    static const bool env = [] {
        const char* e = std::getenv("DSV41_V2_W2_TILE_Y");
        return e && e[0] == '1' && !e[1];
    }();
    return env;
}

// Wave 13: explicit chunk-slice count G (G=4 default, G=5 fits 21 MB BF16
// scratch in GB10 24 MB L2 and cuts Y re-read passes from 12 to 8; G=8/10
// need larger scratch and exceed GB10 L2 unless partial traffic fits).
template <int bands, int G, bool Atomic, bool Opt, bool RsFp8 = false>
inline const void* w2_kern_one() {
    static_assert(!(Atomic && RsFp8), "RsFp8 does not support atomic mode");
    return (const void*)w2_direct_fp4<bands, G, false, Atomic, Opt, false, RsFp8>;
}
template <int bands, bool Atomic, bool Opt, bool RsFp8 = false>
inline const void* down_kernel_fp4_g(int G) {
    switch (G) {
    case 1: return w2_kern_one<bands, 1, Atomic, Opt, RsFp8>();
    case 2: return w2_kern_one<bands, 2, Atomic, Opt, RsFp8>();
    case 4: return w2_kern_one<bands, 4, Atomic, Opt, RsFp8>();
    case 5: return w2_kern_one<bands, 5, Atomic, Opt, RsFp8>();
    case 8: return w2_kern_one<bands, 8, Atomic, Opt, RsFp8>();
    case 10: return w2_kern_one<bands, 10, Atomic, Opt, RsFp8>();
    default: return w2_kern_one<bands, 4, Atomic, Opt, RsFp8>();
    }
}
template <bool Opt, bool RsFp8 = false>
inline const void* down_kernel_fp4_o(int bands, int G, bool atomic) {
    if (atomic) G = (G == 1) ? 1 : 4;
    if (bands != 4) {
        if (atomic) return down_kernel_fp4_g<8, true, false>(G == 1 ? 1 : 4);
        return down_kernel_fp4_g<8, false, Opt, RsFp8>(G);
    }
    return atomic ? down_kernel_fp4_g<4, true, false>(G) : down_kernel_fp4_g<4, false, Opt, RsFp8>(G);
}
inline const void* down_kernel_fp4(int bands, int G, bool atomic = false, bool opt = true,
                                   bool rs_fp8 = false) {
    const bool use_opt = opt;
    if (use_opt)
        return rs_fp8 ? down_kernel_fp4_o<true, true>(bands, G, atomic)
                      : down_kernel_fp4_o<true, false>(bands, G, atomic);
    return rs_fp8 ? down_kernel_fp4_o<false, true>(bands, G, atomic)
                  : down_kernel_fp4_o<false, false>(bands, G, atomic);
}
template <int bands, int G, bool RsFp8 = false>
inline const void* w2_kern_warp() {
    return (const void*)w2_direct_fp4<bands, G, false, false, true, true, RsFp8>;
}
template <int bands, bool RsFp8 = false>
inline const void* down_kernel_fp4_warp_g(int G) {
    switch (G) {
    case 1: return w2_kern_warp<bands, 1, RsFp8>();
    case 2: return w2_kern_warp<bands, 2, RsFp8>();
    case 4: return w2_kern_warp<bands, 4, RsFp8>();
    case 5: return w2_kern_warp<bands, 5, RsFp8>();
    case 8: return w2_kern_warp<bands, 8, RsFp8>();
    case 10: return w2_kern_warp<bands, 10, RsFp8>();
    default: return w2_kern_warp<bands, 4, RsFp8>();
    }
}
inline const void* down_kernel_fp4_warp(int bands, int G) {
    return bands == 4 ? down_kernel_fp4_warp_g<4>(G) : down_kernel_fp4_warp_g<8>(G);
}
inline const void* down_kernel_fp4_warp_rs8(int bands, int G) {
    return bands == 4 ? down_kernel_fp4_warp_g<4, true>(G) : down_kernel_fp4_warp_g<8, true>(G);
}
inline bool w2_opt_on() {
    static const bool env = [] {
        const char* e = std::getenv("DSV41_V2_W2_OPT");
        if (!e || !e[0]) return true;
        return std::atoi(e) != 0;
    }();
    return env;
}
// Wave 20: DSV41_V2_W2_OPT=0 legacy single-issuer, =1 legacy 6-warp depth-2,
// =2 (default) bit-exact warp-local epilogue for m >= 12288, smaller M keeps
// the legacy OPT=1 kernel to avoid unnecessary ordered-flag waits.
inline int w2_opt_level() {
    static const int env = [] {
        const char* e = std::getenv("DSV41_V2_W2_OPT");
        if (!e || !e[0]) return 2;
        return std::atoi(e);
    }();
    return env;
}
// Wave 20: DSV41_V2_W2_RED=1 gates the lock-free BF16 red.add atomic path
// (non-bit-exact: cos>=0.99999 vs ordered, 0 NaN, band_ready exact; default off).
inline bool w2_red_on() {
    static const bool env = [] {
        const char* e = std::getenv("DSV41_V2_W2_RED");
        return e && e[0] == '1' && !e[1];
    }();
    return env;
}
inline int w2_g_for_m(int m) {
    static const int env = [] {
        const char* e = std::getenv("DSV41_V2_W2_G");
        int v = e && e[0] ? std::atoi(e) : 0;
        if (v == 1 || v == 2 || v == 4 || v == 5 || v == 8 || v == 10) return v;
        return 0;
    }();
    if (m <= 0) return 4;
    if (env) return env;
    // L2-aware chunk size: keep the BF16 ordered partial scratch <= 87.5% of
    // L2 (GB10 24 MiB -> G=5 at m=16384, RTX 128 MiB -> G=10).
    static const size_t l2 = [] {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev) == cudaSuccess && v > 0)
            return (size_t)v;
        return (size_t)24 * 1024u * 1024u;
    }();
    const size_t budget = l2 * 7u / 8u;
    // Wave 20: GB10 24 MiB L2 keeps the proven G=4 default (r30: G=5 regressed
    // +17.6 ms/21L from partial-scratch L2 thrash); larger L2 uses the largest
    // G under the existing 87.5% L2 budget (G=10 on 128 MiB).
    if (l2 <= (size_t)32 * 1024u * 1024u) {
        if (m <= 8192) {
            for (int g : {5, 4, 2, 1})
                if ((size_t)g * (size_t)m * 128u * sizeof(__nv_bfloat16) <= budget) return g;
            return 1;
        }
        for (int g : {4, 2, 1})
            if ((size_t)g * (size_t)m * 128u * sizeof(__nv_bfloat16) <= budget) return g;
        return 1;
    }
    for (int g : {10, 8, 5, 4, 2, 1})
        if ((size_t)g * (size_t)m * 128u * sizeof(__nv_bfloat16) <= budget) return g;
    return 1;
}
// Exact scratch requirement for the Wave-13 BF16 ordered partial + flags
// (bytes) for chunk slices G (default 4). Engine allocation should max() this
// with v2_moe::scratch_bytes(m).
inline size_t scratch_bytes_fp4(int m, int G = 4) {
    if (m <= 0) return 0;
    size_t part = (size_t)G * (size_t)m * 128 * sizeof(__nv_bfloat16);
    return part + (size_t)G * (size_t)m * sizeof(int) + (size_t)(H / 128) * sizeof(int);
}
} // namespace w2detail
inline size_t scratch_bytes_fp4(int m, int G = 4) {
    return w2detail::scratch_bytes_fp4(m, G);
}

// Drop-in equivalent of v2_moe::launch_v2_directmr_w2_dev using MXFP4 Y.
// Wave 12: default (-1/0/1) uses the ordered shared-redistribution epilogue with
// BF16 FP32 partials and K128-stage pipeline (1.3x faster than r19 FP8 ordered
// on GB10). atomic_mode == 2 selects the lock-free BF16 atomic-add variant
// (faster on RTX, slower on GB10 L2 atomics; cos verified, band_ready exact).
inline cudaError_t launch_v2_directmr_w2_fp4_dev(
    const W2Fp4Maps& d, const byte* ys, const byte* ws, const v2_moe::Tile* tiles,
    const int* nt_dev, const int* pair, int m, const float* shared, float* tmp,
    __nv_bfloat16* mr, u32* ready, u32 sequence, int bands = 4, cudaStream_t stream = 0,
    const u32* ready_value = nullptr, int atomic_mode = -1,
    const aldrise_dsv41::V2RankMap* rmap_in = nullptr, int loc_pad_in = 0,
    bool rs_fp8 = false) {
    if (m <= 0 || m != d.rows || (bands != 4 && bands != 8) || !nt_dev || !ys || !ws || !tiles ||
        !pair || !tmp || !mr || !ready || (!sequence && !ready_value) ||
        (reinterpret_cast<uintptr_t>(tmp) & 127) || (reinterpret_cast<uintptr_t>(mr) & 7) ||
        (reinterpret_cast<uintptr_t>(ready) & 3))
        return cudaErrorInvalidValue;
    int group = w2detail::w2_g_for_m(m);
    int nt_host = 0;
    aldrise_dsv41::V2RankMap rmap = rmap_in ? *rmap_in : aldrise_dsv41::V2RankMap::balanced_map();
    int loc_pad = loc_pad_in > 0 ? loc_pad_in : m / 4;
    void* args[] = {const_cast<CUtensorMap*>(&d.y), const_cast<CUtensorMap*>(&d.w),
                    const_cast<CUtensorMap*>(&d.tail), &ys, &ws, &tiles, &nt_host, &nt_dev,
                    &pair, &m, &shared, &tmp, &mr, &ready, &sequence, &ready_value, &rmap, &loc_pad};
    const bool atomic = (atomic_mode == 2) || w2detail::w2_red_on();
    if (atomic) {
        // Atomic BF16 path cannot emit MXFP8; callers must finish as BF16.
        const void* kern = w2detail::down_kernel_fp4(bands, group, true, true);
        return cudaLaunchCooperativeKernel(kern, 48, 512, args, w2detail::DownBytes, stream);
    }
    if (w2detail::w2_tile_y_on()) {
        const void* kern = w2detail::down_kernel_fp4_tile_y(bands, group, rs_fp8);
        const int dyn = rs_fp8 ? w2detail::tile_y_dyn_bytes<4, true>()
                               : w2detail::tile_y_dyn_bytes<4, false>();
        return cudaLaunchCooperativeKernel(kern, 48, 512, args, dyn, stream);
    }
    const int lvl = w2detail::w2_opt_level();
    if (lvl >= 2 && m >= 12288) {
        const void* kern = rs_fp8 ? w2detail::down_kernel_fp4_warp_rs8(bands, group)
                                  : w2detail::down_kernel_fp4_warp(bands, group);
        return cudaLaunchCooperativeKernel(kern, 48, 512, args, w2detail::DownBytes, stream);
    }
    const bool opt = w2detail::w2_opt_on();
    const void* kern = w2detail::down_kernel_fp4(bands, group, false, opt, rs_fp8);
    return cudaLaunchCooperativeKernel(kern, 48, 512, args, w2detail::DownBytes, stream);
}
// Also set dynamic shared-memory limits for all instantiations once.
inline cudaError_t prepare_w2_fp4_attrs() {
    using namespace w2detail;
    const void* ks[128];
    int nk = 0;
    for (int bands : {4, 8}) {
        for (int g : {1, 2, 4, 5, 8, 10}) {
            ks[nk++] = down_kernel_fp4(bands, g, false, true);
            ks[nk++] = down_kernel_fp4(bands, g, false, false);
            ks[nk++] = down_kernel_fp4(bands, g, false, true, true);
            ks[nk++] = down_kernel_fp4(bands, g, false, false, true);
            ks[nk++] = down_kernel_fp4_warp(bands, g);
            ks[nk++] = down_kernel_fp4_warp_rs8(bands, g);
        }
        ks[nk++] = down_kernel_fp4(bands, 4, true, false);
        ks[nk++] = down_kernel_fp4(bands, 4, true, true);
    }
    for (int i = 0; i < nk; ++i) {
        cudaError_t e = cudaFuncSetAttribute(ks[i], cudaFuncAttributeMaxDynamicSharedMemorySize, DownBytes);
        if (e != cudaSuccess) return e;
    }
    for (int bands : {4, 8}) {
        for (int g : {1, 2, 4, 5, 8, 10}) {
            cudaError_t e = cudaFuncSetAttribute(
                down_kernel_fp4_tile_y(bands, g, false),
                cudaFuncAttributeMaxDynamicSharedMemorySize, tile_y_dyn_bytes<4, false>());
            if (e != cudaSuccess) return e;
            e = cudaFuncSetAttribute(
                down_kernel_fp4_tile_y(bands, g, true),
                cudaFuncAttributeMaxDynamicSharedMemorySize, tile_y_dyn_bytes<4, true>());
            if (e != cudaSuccess) return e;
        }
    }
    return cudaSuccess;
}
#undef V2_FP4_D
} // namespace v2_moe_fp4
