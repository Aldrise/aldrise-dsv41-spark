#pragma once
// ============================================================================
// ALDRISE DSV41 V2 — Wave 65-E: FP8X-Bit6-Inline29 Lossless FP8 Weight Codec
// Drop-in header for `include/v2_fp8x.cuh`.
//
// Format overview (100% bit-exact lossless E4M3 weight compression):
//   - KT=128 (cols % 128 == 0, Inline29):
//       Each 8-row x 128-col warp tile (1024 FP8 weights) packs into exactly
//       29 x 32B = 928 bytes (232 uint32_t, 32B-aligned):
//         * words   0..127 (512 B): 4-bit sign+mantissa in exact MMA lane order
//         * words 128..223 (384 B): 3-bit e[2:0] coalesced across 32 lanes
//         * words 224..231 ( 32 B): inline bit-6-zero exception packet:
//             - fast path (tot <= 29, ~95-99% of real tiles): 3B header + up to
//               29 x 1B (lane<<3 | bit) codes -> 0 global pointer chases!
//             - overflow path (tot > 29): byte0 = 0xFF sentinel, word1 = ov_blk
//               index into shared 128B-per-slot exact per-lane 32-bit flip masks
//               (1 coalesced __ldg per lane, 0 loops, 0 bit errors guaranteed).
//   - KT=64 (cols % 128 == 64, e.g. TP4 shared_w2 K=576, Inline15):
//       Each 8-row x 64-col warp tile (512 FP8 weights) packs into exactly
//       15 x 32B = 480 bytes (120 uint32_t, 32B-aligned):
//         * words   0.. 63 (256 B): 4-bit sign+mantissa (uint2 per lane)
//         * words  64..111 (192 B): 3-bit e[2:0] (32 u32 + 16 paired u32)
//         * words 112..119 ( 32 B): identical 32B inline exception packet
//           (up to 29 exceptions per 512 weights -> >99.5% zero-chase!).
//
// Tile layout is (col_blk, k_tile) independent of Split-K, so one encoded
// matrix supports every SK / NSTEPS / inter-CTA Split-K dispatch at runtime
// and matches production sm_121a/sm_120a MXFP8 GEMV (W55/W54/W53) to 0-ULP!
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace v2_fp8x {

static constexpr int    TILE128_U32    = 232; // 29 * 8 u32 = 928 B / 1024 weights
static constexpr int    TILE128_BYTES  = TILE128_U32 * 4;
static constexpr int    TILE64_U32     = 120; // 15 * 8 u32 = 480 B / 512 weights
static constexpr int    TILE64_BYTES   = TILE64_U32 * 4;
static constexpr int    OVF_SLOT_U32   = 32;  // 32 lanes * 4B = 128 B / overflow tile
static constexpr int    OVF_SLOT_BYTES = OVF_SLOT_U32 * 4;
static constexpr size_t ALIGN_BYTES    = 256;

inline bool fp8x_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W65_FP8X");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

// ----------------------------------------------------------------------------
// Core Matrix & Single-Slab Descriptors
// ----------------------------------------------------------------------------
struct Fp8xMat {
    const uint8_t*  tiles     = nullptr; // [n_tiles_n * n_tiles_k * tile_bytes], 32B-aligned
    const uint8_t*  ovf       = nullptr; // Overflow pool: [ovf_cap * 128B] (uint32_t[32] per slot)
    const uint32_t* ovf_off   = nullptr; // Optional device uint32_t overflow counter / offset
    const uint8_t*  scale     = nullptr; // UE8M0 [ceil(rows/32), ceil(cols/32)] (borrowed)
    int rows      = 0;                   // Total output rows (= groups * Ng for grouped wo_a)
    int cols      = 0;                   // Input K per group (divisible by 128 or 64)
    int n_tiles_n = 0;                   // rows / 8
    int n_tiles_k = 0;                   // cols / kt
    size_t bytes  = 0;                   // Compressed weight bytes (tiles + actual/allocated ovf)
    int ld_scale  = 0;                   // Scale row pitch in bytes (0 => cols / 32)
    int groups    = 1;                   // 1 for dense GEMM, g_local (2..8) for grouped wo_a
    int kt        = 128;                 // 128 (Inline29) or 64 (Inline15)
    uint32_t ovf_tiles = 0;              // Actual overflow tiles (standalone encode)
    bool owns_mem = false;               // True if `tiles` was cudaMalloc'd directly by fp8x_encode_mat

    __host__ __device__ bool valid() const {
        return tiles != nullptr && scale != nullptr &&
               rows > 0 && cols > 0 && n_tiles_n > 0 && n_tiles_k > 0 &&
               (kt == 128 || kt == 64);
    }
};

struct Fp8xSlab {
    uint8_t*  base        = nullptr; // Single contiguous cudaMalloc for all layers
    size_t    total_bytes = 0;       // Total allocated bytes
    size_t    tiles_cap   = 0;       // Byte capacity of the tiles region [0 .. tiles_cap)
    size_t    tiles_used  = 0;       // Bump cursor in tiles region (always ALIGN_BYTES-aligned)
    uint8_t*  ovf_base    = nullptr; // Shared overflow pool at base + tiles_cap
    uint32_t* d_ovf_cnt   = nullptr; // Device atomic overflow slot counter
    uint32_t  ovf_cap     = 0;       // Capacity in 128B overflow slots
    uint32_t  ovf_used    = 0;       // Actual overflow slots populated on fp8x_slab_finalize()
    int       mat_count   = 0;
};

// ----------------------------------------------------------------------------
// Host Sizing Helpers
// ----------------------------------------------------------------------------
__host__ __device__ inline size_t fp8x_align_up(size_t n, size_t a = ALIGN_BYTES) {
    return (n + (a - 1)) & ~(a - 1);
}

__host__ __device__ inline int fp8x_tile_kt(int cols) {
    if (cols > 0 && (cols % 128) == 0) return 128;
    if (cols > 0 && (cols % 64)  == 0) return 64;
    return 0;
}

__host__ __device__ inline bool fp8x_shape_supported(int rows, int cols, int groups = 1) {
    if (rows <= 0 || cols <= 0 || groups <= 0 || (rows % groups) != 0) return false;
    const int ng = rows / groups;
    return (ng % 8) == 0 && (rows % 32) == 0 && fp8x_tile_kt(cols) != 0;
}

__host__ __device__ inline size_t fp8x_tile_bytes(int kt) {
    return (kt == 128) ? size_t(TILE128_BYTES) : size_t(TILE64_BYTES);
}

__host__ __device__ inline size_t fp8x_num_tiles(int rows, int cols) {
    const int kt = fp8x_tile_kt(cols);
    if (kt == 0 || rows <= 0 || (rows % 8) != 0) return 0;
    return size_t(rows / 8) * size_t(cols / kt);
}

__host__ __device__ inline size_t fp8x_tiles_bytes(int rows, int cols) {
    const int kt = fp8x_tile_kt(cols);
    if (kt == 0 || rows <= 0 || (rows % 8) != 0) return 0;
    return fp8x_num_tiles(rows, cols) * fp8x_tile_bytes(kt);
}

// Required device scratch bytes if caller supplies a reusable scratch buffer to fp8x_encode_mat().
// Layout: [256B ovf_counter | aligned tiles staging | n_tiles * 128B worst-case ovf staging].
inline size_t fp8x_encode_scratch_bytes(int rows, int cols) {
    const size_t tb = fp8x_align_up(fp8x_tiles_bytes(rows, cols));
    const size_t ob = fp8x_num_tiles(rows, cols) * size_t(OVF_SLOT_BYTES);
    return ALIGN_BYTES + tb + ob;
}

// ----------------------------------------------------------------------------
// Device Bit-Manipulation & Inline-Exception Primitives
// ----------------------------------------------------------------------------
namespace detail {

__device__ __forceinline__ uint32_t pack_sm8(uint32_t b0, uint32_t b4) {
    const uint32_t sm0 = ((b0 & 0x80808080u) >> 4) | (b0 & 0x07070707u);
    const uint32_t sm4 = ((b4 & 0x80808080u) >> 4) | (b4 & 0x07070707u);
    return sm0 | (sm4 << 4);
}

__device__ __forceinline__ void unpack_sm8(uint32_t sm_w, uint32_t& b0_sm, uint32_t& b4_sm) {
    b0_sm = ((sm_w & 0x08080808u) << 4) | (sm_w & 0x07070707u);
    const uint32_t hi = sm_w >> 4;
    b4_sm = ((hi & 0x08080808u) << 4) | (hi & 0x07070707u);
}

__device__ __forceinline__ uint32_t expand_e3x4(uint32_t e12) {
    return 0x40404040u |
           ((e12 & 0x007u) << 3) |
           ((e12 & 0x038u) << 8) |
           ((e12 & 0x1C0u) << 13) |
           ((e12 & 0xE00u) << 18);
}

__device__ __forceinline__ uint32_t expand_flip4(uint32_t fm4) {
    return ((fm4 * 0x01020408u) & 0x08080808u) << 3;
}

__device__ __forceinline__ uint32_t decode_inline_flips(
        const uint32_t* s_exc8, uint32_t* s_flip32,
        const uint32_t* __restrict__ ov_masks, int lane) {
    const uint32_t hdr = s_exc8[0];
    if ((hdr & 0x3Fu) == 0x3Fu) {
        const uint32_t ov_blk = s_exc8[1];
        return __ldg(ov_masks + size_t(ov_blk) * OVF_SLOT_U32 + lane);
    }
    const int c0 = int(hdr & 0x3Fu);
    const int c1 = int((hdr >> 6) & 0x3Fu);
    const int c2 = int((hdr >> 12) & 0x3Fu);
    const int c3 = int((hdr >> 18) & 0x3Fu);
    const int c01 = c0 + c1;
    const int c012 = c01 + c2;
    const int tot = c012 + c3;
    if (tot == 0) return 0u;
    s_flip32[lane] = 0u;
    __syncwarp();
    if (lane < tot) {
        const uint8_t* sb = reinterpret_cast<const uint8_t*>(s_exc8);
        const uint8_t code = sb[3 + lane];
        const int j = int(lane >= c0) + int(lane >= c01) + int(lane >= c012);
        atomicOr(&s_flip32[code >> 3], 1u << (j * 8 + (code & 7)));
    }
    __syncwarp();
    return s_flip32[lane];
}

struct Frag8 { uint4 lo, hi; };

template <int W_HINT>
__device__ __forceinline__ Frag8 load_v8_stream(const uint32_t* ptr) {
    Frag8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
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
    v.hi = __ldcs(reinterpret_cast<const uint4*>(ptr + 4));
#endif
    return v;
}

__device__ __forceinline__ Frag8 load_v8_act(const uint8_t* ptr) {
    Frag8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
    asm volatile("ld.global.nc.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
#else
    v.lo = __ldg(reinterpret_cast<const uint4*>(ptr));
    v.hi = __ldg(reinterpret_cast<const uint4*>(ptr + 16));
#endif
    return v;
}

__device__ __forceinline__ uint4 load_v4_act(const uint8_t* ptr) {
    return __ldg(reinterpret_cast<const uint4*>(ptr));
}

__device__ __forceinline__ void transpose4x4(unsigned x[4], int t) {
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
}

__device__ __forceinline__ void mma_mxfp8_m16n8k32(
        float& c0, float& c1, float& c2, float& c3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3,
        unsigned b0, unsigned b4,
        unsigned sa_byte, unsigned sb_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%11}, %12, {%11,%11};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b4),
          "r"(sa_byte), "h"(uint16_t(0)), "r"(sb_byte));
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b4;
    (void)sa_byte; (void)sb_byte;
#endif
}

template <typename OutT>
__device__ __forceinline__ void store_pair(OutT* dst, float v0, float v1) {
    if constexpr (std::is_same_v<OutT, float>)
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
    else
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
}

// ----------------------------------------------------------------------------
// Single-Pass GPU Encoders (1 warp per tile, 8 warps/CTA, SK-independent layout)
// ----------------------------------------------------------------------------
static __global__ void encode_inline29_k128_kernel(
        const uint8_t* __restrict__ B, int ldb,
        int n_tiles_n, int n_tiles_k,
        uint32_t* __restrict__ tiles_u32,
        uint32_t* __restrict__ ov_counter,
        uint32_t* __restrict__ ov_masks,
        uint32_t ov_cap) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const uint32_t tile_idx = uint32_t(blockIdx.x) * 8u + uint32_t(warp);
    const uint32_t total_tiles = uint32_t(n_tiles_n) * uint32_t(n_tiles_k);
    if (tile_idx >= total_tiles) return;

    const int col_blk = int(tile_idx / uint32_t(n_tiles_k));
    const int kt      = int(tile_idx - uint32_t(col_blk) * uint32_t(n_tiles_k));
    const int r = lane >> 2, t = lane & 3;
    const uint8_t* row_p = B + size_t(col_blk * 8 + r) * size_t(ldb) + size_t(kt) * 128;
    uint32_t* tbase = tiles_u32 + size_t(tile_idx) * size_t(TILE128_U32);

    // Coalesced 32B streaming load per lane + warp transpose4x4 (replaces 8 scalar 4B loads).
    const Frag8 raw = load_v8_stream<1>(reinterpret_cast<const uint32_t*>(row_p + t * 32));
    unsigned b_lo[4] = {raw.lo.x, raw.lo.y, raw.lo.z, raw.lo.w};
    unsigned b_hi[4] = {raw.hi.x, raw.hi.y, raw.hi.z, raw.hi.w};
    transpose4x4(b_lo, t);
    transpose4x4(b_hi, t);

    uint32_t sm_arr[4], e24[4];
    uint32_t my_flip = 0u;
    uint8_t flip_m[4];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = b_lo[j];
        const uint32_t b4 = b_hi[j];
        sm_arr[j] = pack_sm8(b0, b4);

        uint32_t e_pack = 0u;
        uint8_t fm = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t e = (b0 >> (k * 8 + 3)) & 0xFu;
            e_pack |= (e & 7u) << (k * 3);
            if (e < 8u) fm |= uint8_t(1u << k);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t e = (b4 >> (k * 8 + 3)) & 0xFu;
            e_pack |= (e & 7u) << (12 + k * 3);
            if (e < 8u) fm |= uint8_t(1u << (4 + k));
        }
        e24[j] = e_pack;
        flip_m[j] = fm;
        my_flip |= uint32_t(fm) << (j * 8);
    }

    // L2 write-combining stores (faster than __stcs for 928B non-power-of-2 tiles).
    *reinterpret_cast<uint4*>(tbase + lane * 4) = make_uint4(sm_arr[0], sm_arr[1], sm_arr[2], sm_arr[3]);
    tbase[128 + 0 * 32 + lane] = e24[0] | (e24[1] << 24);
    tbase[128 + 1 * 32 + lane] = (e24[1] >> 8) | (e24[2] << 16);
    tbase[128 + 2 * 32 + lane] = (e24[2] >> 16) | (e24[3] << 8);

    int tot_j[4], prefix_j[4];
    int tot_all = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int my_c = __popc(uint32_t(flip_m[j]));
        int scan = my_c;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan += v;
        }
        prefix_j[j] = scan - my_c;
        tot_j[j] = __shfl_sync(0xffffffffu, scan, 31);
        tot_all += tot_j[j];
    }

    __shared__ uint32_t s_exc_u32[8][8];
    if (lane < 8) s_exc_u32[warp][lane] = 0u;
    __syncwarp();

    if (tot_all <= 29) {
        uint8_t* sb = reinterpret_cast<uint8_t*>(s_exc_u32[warp]);
        if (lane == 0) {
            const uint32_t hdr = uint32_t(tot_j[0]) | (uint32_t(tot_j[1]) << 6) |
                                 (uint32_t(tot_j[2]) << 12) | (uint32_t(tot_j[3]) << 18);
            sb[0] = uint8_t(hdr & 0xFFu);
            sb[1] = uint8_t((hdr >> 8) & 0xFFu);
            sb[2] = uint8_t((hdr >> 16) & 0xFFu);
        }
        int base_off = 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int pos = base_off + prefix_j[j];
            uint32_t fm = flip_m[j];
            while (fm) {
                const int bit = __ffs(fm) - 1;
                fm &= fm - 1;
                sb[pos++] = uint8_t((lane << 3) | bit);
            }
            base_off += tot_j[j];
        }
        __syncwarp();
        if (lane < 8) tbase[224 + lane] = s_exc_u32[warp][lane];
    } else {
        uint32_t ov_blk = 0u;
        if (lane == 0) ov_blk = atomicAdd(ov_counter, 1u);
        ov_blk = __shfl_sync(0xffffffffu, ov_blk, 0);
        if (ov_blk < ov_cap) {
            ov_masks[size_t(ov_blk) * OVF_SLOT_U32 + lane] = my_flip;
        }
        if (lane == 0) {
            tbase[224 + 0] = 0x000000FFu;
            tbase[224 + 1] = ov_blk;
            #pragma unroll
            for (int k = 2; k < 8; ++k) tbase[224 + k] = 0u;
        }
    }
}

static __global__ void encode_inline15_k64_kernel(
        const uint8_t* __restrict__ B, int ldb,
        int n_tiles_n, int n_tiles_k,
        uint32_t* __restrict__ tiles_u32,
        uint32_t* __restrict__ ov_counter,
        uint32_t* __restrict__ ov_masks,
        uint32_t ov_cap) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t tile_idx = size_t(blockIdx.x) * (blockDim.x >> 5) + warp;
    const size_t total_tiles = size_t(n_tiles_n) * size_t(n_tiles_k);
    if (tile_idx >= total_tiles) return;

    const int col_blk = int(tile_idx / size_t(n_tiles_k));
    const int kt      = int(tile_idx - size_t(col_blk) * size_t(n_tiles_k));
    const int r = lane >> 2, t = lane & 3;
    const uint8_t* row_p = B + size_t(col_blk * 8 + r) * size_t(ldb) + size_t(kt) * 64;
    uint32_t* tbase = tiles_u32 + tile_idx * size_t(TILE64_U32);

    uint32_t sm_arr[2], e24[2];
    uint32_t my_flip = 0u;
    uint8_t flip_m[2];

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint8_t* p0 = row_p + j * 32 + t * 4;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p0);
        const uint32_t b4 = *reinterpret_cast<const uint32_t*>(p0 + 16);
        sm_arr[j] = pack_sm8(b0, b4);

        uint32_t e_pack = 0u;
        uint8_t fm = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t e = (b0 >> (k * 8 + 3)) & 0xFu;
            e_pack |= (e & 7u) << (k * 3);
            if (e < 8u) fm |= uint8_t(1u << k);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t e = (b4 >> (k * 8 + 3)) & 0xFu;
            e_pack |= (e & 7u) << (12 + k * 3);
            if (e < 8u) fm |= uint8_t(1u << (4 + k));
        }
        e24[j] = e_pack;
        flip_m[j] = fm;
        my_flip |= uint32_t(fm) << (j * 8);
    }

    *reinterpret_cast<uint2*>(tbase + lane * 2) = make_uint2(sm_arr[0], sm_arr[1]);
    tbase[64 + lane] = e24[0] | (e24[1] << 24);
    const uint32_t hi16 = e24[1] >> 8;
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, hi16, 1);
    if ((lane & 1) == 0) {
        tbase[96 + (lane >> 1)] = hi16 | (peer << 16);
    }

    int tot_j[2], prefix_j[2];
    int tot_all = 0;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int my_c = __popc(uint32_t(flip_m[j]));
        int scan = my_c;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan += v;
        }
        prefix_j[j] = scan - my_c;
        tot_j[j] = __shfl_sync(0xffffffffu, scan, 31);
        tot_all += tot_j[j];
    }

    __shared__ uint32_t s_exc_u32[8][8];
    if (lane < 8) s_exc_u32[warp][lane] = 0u;
    __syncwarp();

    if (tot_all <= 29) {
        uint8_t* sb = reinterpret_cast<uint8_t*>(s_exc_u32[warp]);
        if (lane == 0) {
            const uint32_t hdr = uint32_t(tot_j[0]) | (uint32_t(tot_j[1]) << 6);
            sb[0] = uint8_t(hdr & 0xFFu);
            sb[1] = uint8_t((hdr >> 8) & 0xFFu);
            sb[2] = uint8_t((hdr >> 16) & 0xFFu);
        }
        int base_off = 3;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int pos = base_off + prefix_j[j];
            uint32_t fm = flip_m[j];
            while (fm) {
                const int bit = __ffs(fm) - 1;
                fm &= fm - 1;
                sb[pos++] = uint8_t((lane << 3) | bit);
            }
            base_off += tot_j[j];
        }
        __syncwarp();
        if (lane < 8) tbase[112 + lane] = s_exc_u32[warp][lane];
    } else {
        uint32_t ov_blk = 0u;
        if (lane == 0) ov_blk = atomicAdd(ov_counter, 1u);
        ov_blk = __shfl_sync(0xffffffffu, ov_blk, 0);
        if (ov_blk < ov_cap) {
            ov_masks[size_t(ov_blk) * OVF_SLOT_U32 + lane] = my_flip;
        }
        if (lane == 0) {
            tbase[112 + 0] = 0x000000FFu;
            tbase[112 + 1] = ov_blk;
            #pragma unroll
            for (int k = 2; k < 8; ++k) tbase[112 + k] = 0u;
        }
    }
}

// ----------------------------------------------------------------------------
// Round-Trip Lossless Verification Decoders (8 warps/CTA, 1 warp/tile)
// ----------------------------------------------------------------------------
static __global__ void decode_inline29_k128_kernel(
        const uint32_t* __restrict__ tiles_u32,
        const uint32_t* __restrict__ ov_masks,
        uint8_t* __restrict__ B_out, int ldb,
        int n_tiles_n, int n_tiles_k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t tile_idx = size_t(blockIdx.x) * (blockDim.x >> 5) + warp;
    const size_t total_tiles = size_t(n_tiles_n) * size_t(n_tiles_k);
    if (tile_idx >= total_tiles) return;

    const int col_blk = int(tile_idx / size_t(n_tiles_k));
    const int kt      = int(tile_idx - size_t(col_blk) * size_t(n_tiles_k));
    const int r = lane >> 2, t = lane & 3;
    uint8_t* row_p = B_out + size_t(col_blk * 8 + r) * size_t(ldb) + size_t(kt) * 128;
    const uint32_t* tbase = tiles_u32 + tile_idx * size_t(TILE128_U32);

    __shared__ __align__(16) uint32_t s_tile[8][TILE128_U32];
    __shared__ uint32_t s_flip[8][32];

    if (lane < 29) {
        const Frag8 v = load_v8_stream<1>(tbase + lane * 8);
        *reinterpret_cast<uint4*>(&s_tile[warp][lane * 8 + 0]) = v.lo;
        *reinterpret_cast<uint4*>(&s_tile[warp][lane * 8 + 4]) = v.hi;
    }
    __syncwarp();

    const uint4 sm_tile = *reinterpret_cast<const uint4*>(&s_tile[warp][lane * 4]);
    const uint32_t w0 = s_tile[warp][128 + 0 * 32 + lane];
    const uint32_t w1 = s_tile[warp][128 + 1 * 32 + lane];
    const uint32_t w2 = s_tile[warp][128 + 2 * 32 + lane];
    const uint32_t my_flip = decode_inline_flips(&s_tile[warp][224], s_flip[warp], ov_masks, lane);

    const uint32_t e24[4] = {
        w0 & 0xFFFFFFu,
        (w0 >> 24) | ((w1 & 0xFFFFu) << 8),
        (w1 >> 16) | ((w2 & 0xFFu) << 16),
        w2 >> 8
    };
    const uint32_t sm_arr[4] = {sm_tile.x, sm_tile.y, sm_tile.z, sm_tile.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t b0_sm, b4_sm;
        unpack_sm8(sm_arr[j], b0_sm, b4_sm);
        const uint32_t b0 = (b0_sm | expand_e3x4(e24[j] & 0xFFFu)) ^ expand_flip4((my_flip >> (j * 8)) & 0xFu);
        const uint32_t b4 = (b4_sm | expand_e3x4(e24[j] >> 12))     ^ expand_flip4((my_flip >> (j * 8 + 4)) & 0xFu);
        uint8_t* p0 = row_p + j * 32 + t * 4;
        *reinterpret_cast<uint32_t*>(p0) = b0;
        *reinterpret_cast<uint32_t*>(p0 + 16) = b4;
    }
}

static __global__ void decode_inline15_k64_kernel(
        const uint32_t* __restrict__ tiles_u32,
        const uint32_t* __restrict__ ov_masks,
        uint8_t* __restrict__ B_out, int ldb,
        int n_tiles_n, int n_tiles_k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t tile_idx = size_t(blockIdx.x) * (blockDim.x >> 5) + warp;
    const size_t total_tiles = size_t(n_tiles_n) * size_t(n_tiles_k);
    if (tile_idx >= total_tiles) return;

    const int col_blk = int(tile_idx / size_t(n_tiles_k));
    const int kt      = int(tile_idx - size_t(col_blk) * size_t(n_tiles_k));
    const int r = lane >> 2, t = lane & 3;
    uint8_t* row_p = B_out + size_t(col_blk * 8 + r) * size_t(ldb) + size_t(kt) * 64;
    const uint32_t* tbase = tiles_u32 + tile_idx * size_t(TILE64_U32);

    __shared__ __align__(16) uint32_t s_tile[8][TILE64_U32];
    __shared__ uint32_t s_flip[8][32];

    if (lane < 15) {
        const Frag8 v = load_v8_stream<1>(tbase + lane * 8);
        *reinterpret_cast<uint4*>(&s_tile[warp][lane * 8 + 0]) = v.lo;
        *reinterpret_cast<uint4*>(&s_tile[warp][lane * 8 + 4]) = v.hi;
    }
    __syncwarp();

    const uint2 sm_tile = *reinterpret_cast<const uint2*>(&s_tile[warp][lane * 2]);
    const uint32_t w0 = s_tile[warp][64 + lane];
    const uint32_t w1_pair = s_tile[warp][96 + (lane >> 1)];
    const uint32_t hi16 = (lane & 1) ? (w1_pair >> 16) : (w1_pair & 0xFFFFu);
    const uint32_t my_flip = decode_inline_flips(&s_tile[warp][112], s_flip[warp], ov_masks, lane);

    const uint32_t e24[2] = {w0 & 0xFFFFFFu, (w0 >> 24) | (hi16 << 8)};
    const uint32_t sm_arr[2] = {sm_tile.x, sm_tile.y};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t b0_sm, b4_sm;
        unpack_sm8(sm_arr[j], b0_sm, b4_sm);
        const uint32_t b0 = (b0_sm | expand_e3x4(e24[j] & 0xFFFu)) ^ expand_flip4((my_flip >> (j * 8)) & 0xFu);
        const uint32_t b4 = (b4_sm | expand_e3x4(e24[j] >> 12))     ^ expand_flip4((my_flip >> (j * 8 + 4)) & 0xFu);
        uint8_t* p0 = row_p + j * 32 + t * 4;
        *reinterpret_cast<uint32_t*>(p0) = b0;
        *reinterpret_cast<uint32_t*>(p0 + 16) = b4;
    }
}

// ----------------------------------------------------------------------------
// Fused Production GEMV Kernel 1: FP8X-Bit6-Inline29 (KT=128, Intra-CTA Split-K)
// Covers both BF16 & F32 outputs, M=1..16 (HI=false/true), dense & grouped wo_a.
// Zero spills (LOCAL:0, STACK:0), 0-ULP bit-exact with W55/W54 MXFP8 kernels.
// ----------------------------------------------------------------------------
template <typename OutT, int SK, int NSTEPS, int W_HINT, bool HI>
__global__ void fp8x_inline29_gemv_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ tiles_u32,
        const uint32_t* __restrict__ ov_masks,
        const uint8_t* __restrict__ sB,
        OutT* __restrict__ C,
        int M, int Ng, int K, int groups, int ldsb,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 128;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = blockIdx.y;
    const int col_blk = blockIdx.x;
    const int col = col_blk * 8;
    if (col >= Ng) return;

    const int n_tiles_k = SK * NSTEPS;
    const int global_col_blk = g * (Ng >> 3) + col_blk;
    const int count = NSTEPS * KT;
    const int k0 = warp * count;
    const int lda = K * groups;
    const int ldc = Ng * groups;
    const int row0 = (r < M) ? r : 0;
    const int row1 = (HI && (r + 8 < M)) ? (r + 8) : row0;

    const uint8_t* Ap0  = A  + size_t(row0) * lda + size_t(g) * K + k0;
    const uint8_t* sAp0 = sA + (size_t(row0) * lda + size_t(g) * K + k0) / 32;
    const uint8_t* Ap1  = A  + size_t(row1) * lda + size_t(g) * K + k0;
    const uint8_t* sAp1 = sA + (size_t(row1) * lda + size_t(g) * K + k0) / 32;
    const uint8_t* sBp  = sB + size_t((g * Ng + col) / 32) * ldsb + k0 / 32;

    using PType = std::conditional_t<HI, float4, float2>;
    union SmemUnion {
        struct {
            uint32_t tile[SK][TILE128_U32];
            uint32_t flip[SK][32];
        } d;
        PType partial[SK > 1 ? SK : 1][32];
    };
    __shared__ __align__(16) SmemUnion smem;

    auto fetch_t29 = [&](const uint32_t* tbase) -> Frag8 {
        Frag8 v{};
        if (lane < 29) v = load_v8_stream<W_HINT>(tbase + lane * 8);
        return v;
    };

    const int start = t * 32;
    const uint32_t* tbase0 = tiles_u32 +
        (size_t(global_col_blk) * size_t(n_tiles_k) + size_t(warp) * NSTEPS) * size_t(TILE128_U32);
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;

    Frag8 wc = fetch_t29(tbase0);
    unsigned swc = __ldg(reinterpret_cast<const unsigned*>(sBp));

    #pragma unroll 1
    for (int s = 0; s < NSTEPS; ++s) {
        __syncwarp();
        if (lane < 29) {
            *reinterpret_cast<uint4*>(&smem.d.tile[warp][lane * 8 + 0]) = wc.lo;
            *reinterpret_cast<uint4*>(&smem.d.tile[warp][lane * 8 + 4]) = wc.hi;
        }
        Frag8 wn{};
        unsigned swn = 0u;
        if constexpr (NSTEPS > 1) {
            if (s + 1 < NSTEPS) {
                wn  = fetch_t29(tbase0 + size_t(s + 1) * TILE128_U32);
                swn = __ldg(reinterpret_cast<const unsigned*>(sBp + (s + 1) * 4));
            }
        }
        // Load L2-pinned activations for current step (avoids overlapping xn0/xn1 with xc0/xc1 -> cuts 8-16 regs!)
        const int aoff = s * KT;
        const Frag8 xc0 = load_v8_act(Ap0 + start + aoff);
        Frag8 xc1{};
        if constexpr (HI) xc1 = load_v8_act(Ap1 + start + aoff);
        const unsigned sxc0 = __ldg(reinterpret_cast<const unsigned*>(sAp0 + s * 4));
        const unsigned sxc1 = HI ? __ldg(reinterpret_cast<const unsigned*>(sAp1 + s * 4)) : 0u;
        __syncwarp();

        const uint4 sm_tile = *reinterpret_cast<const uint4*>(&smem.d.tile[warp][lane * 4]);
        const uint32_t w0 = smem.d.tile[warp][128 + 0 * 32 + lane];
        const uint32_t w1 = smem.d.tile[warp][128 + 1 * 32 + lane];
        const uint32_t w2 = smem.d.tile[warp][128 + 2 * 32 + lane];
        const uint32_t my_flip = decode_inline_flips(&smem.d.tile[warp][224], smem.d.flip[warp], ov_masks, lane);

        unsigned a_lo[4] = {xc0.lo.x, xc0.lo.y, xc0.lo.z, xc0.lo.w};
        unsigned a_hi[4] = {xc0.hi.x, xc0.hi.y, xc0.hi.z, xc0.hi.w};
        unsigned h_lo[4] = {0u, 0u, 0u, 0u};
        unsigned h_hi[4] = {0u, 0u, 0u, 0u};
        transpose4x4(a_lo, t);
        transpose4x4(a_hi, t);
        if constexpr (HI) {
            h_lo[0] = xc1.lo.x; h_lo[1] = xc1.lo.y; h_lo[2] = xc1.lo.z; h_lo[3] = xc1.lo.w;
            h_hi[0] = xc1.hi.x; h_hi[1] = xc1.hi.y; h_hi[2] = xc1.hi.z; h_hi[3] = xc1.hi.w;
            transpose4x4(h_lo, t);
            transpose4x4(h_hi, t);
        }
        const unsigned sx_row = (HI && (t & 1)) ? sxc1 : sxc0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t e24_j;
            if (j == 0)      e24_j = w0 & 0xFFFFFFu;
            else if (j == 1) e24_j = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
            else if (j == 2) e24_j = (w1 >> 16) | ((w2 & 0xFFu) << 16);
            else             e24_j = w2 >> 8;
            const uint32_t sm_j = (j == 0) ? sm_tile.x : (j == 1) ? sm_tile.y : (j == 2) ? sm_tile.z : sm_tile.w;
            uint32_t b0_sm, b4_sm;
            unpack_sm8(sm_j, b0_sm, b4_sm);
            const uint32_t b0 = (b0_sm | expand_e3x4(e24_j & 0xFFFu)) ^ expand_flip4((my_flip >> (j * 8)) & 0xFu);
            const uint32_t b4 = (b4_sm | expand_e3x4(e24_j >> 12))     ^ expand_flip4((my_flip >> (j * 8 + 4)) & 0xFu);
            mma_mxfp8_m16n8k32(
                c0, c1, c2, c3,
                a_lo[j], HI ? h_lo[j] : 0u, a_hi[j], HI ? h_hi[j] : 0u,
                b0, b4,
                unsigned(uint8_t(sx_row >> (8 * j))),
                unsigned(uint8_t(swc >> (8 * j))));
        }
        if constexpr (NSTEPS > 1) {
            wc = wn; swc = swn;
        }
    }

    if constexpr (SK > 1) {
        __syncthreads();
        if constexpr (HI) smem.partial[warp][lane] = make_float4(c0, c1, c2, c3);
        else              smem.partial[warp][lane] = make_float2(c0, c1);
        __syncthreads();
        if (warp != 0) return;
        c0 = c1 = c2 = c3 = 0.f;
        #pragma unroll
        for (int sk = 0; sk < SK; ++sk) {
            const auto p = smem.partial[sk][lane];
            c0 += p.x; c1 += p.y;
            if constexpr (HI) { c2 += p.z; c3 += p.w; }
        }
    }
    OutT* Cbase = C + size_t(g) * Ng + col + t * 2;
    if (r < M) store_pair(Cbase + size_t(r) * ldc, c0, c1);
    if constexpr (HI) {
        if (r + 8 < M) store_pair(Cbase + size_t(r + 8) * ldc, c2, c3);
    }
}

// ----------------------------------------------------------------------------
// Fused Production GEMM Kernel 1b: FP8X-Bit6-Inline29 Multi-Panel (M=17..64)
// Decodes each 8x128 FP8X weight tile ONCE into 8 regs (b0[4], b4[4]) and
// reuses it across TILES=2..4 16-row panels via zero-SMEM register transpose.
// Matches W54 exact (SK, NSTEPS) schedules -> 0-ULP bit-exact for M=17..64!
// ----------------------------------------------------------------------------
template <typename OutT, int SK, int NSTEPS, int W_HINT, int TILES, bool HALF_LAST>
__global__ __launch_bounds__(SK * 32, (TILES == 4 && SK == 4) ? 3 : ((SK <= 4) ? 4 : ((SK <= 8) ? 2 : 1)))
void fp8x_inline29_gemm_m64_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ tiles_u32,
        const uint32_t* __restrict__ ov_masks,
        const uint8_t* __restrict__ sB,
        OutT* __restrict__ C,
        int M, int Ng, int K, int groups, int ldsb,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 128;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = blockIdx.y;
    const int col_blk = blockIdx.x;
    const int col = col_blk * 8;
    if (col >= Ng) return;

    const int n_tiles_k = SK * NSTEPS;
    const int global_col_blk = g * (Ng >> 3) + col_blk;
    const int count = NSTEPS * KT;
    const int k0 = warp * count;
    const int lda = K * groups;
    const int ldc = Ng * groups;
    const int a_gk0 = g * K + k0;
    const int s_gk0 = a_gk0 >> 5;
    const int ldsa  = lda >> 5;
    const uint8_t* sBp = sB + size_t((g * Ng + col) / 32) * ldsb + (k0 >> 5);

    union SmemUnion {
        struct {
            uint32_t tile[SK][TILE128_U32];
            uint32_t flip[SK][32];
        } d;
        float4 partial[SK > 1 ? SK : 1][32];
    };
    __shared__ __align__(16) SmemUnion smem;

    auto fetch_t29 = [&](const uint32_t* tbase) -> Frag8 {
        Frag8 v{};
        if (lane < 29) v = load_v8_stream<W_HINT>(tbase + lane * 8);
        return v;
    };

    const int start = t * 32;
    const uint32_t* tbase0 = tiles_u32 +
        (size_t(global_col_blk) * size_t(n_tiles_k) + size_t(warp) * NSTEPS) * size_t(TILE128_U32);

    float c0[TILES], c1[TILES], c2[TILES], c3[TILES];
    #pragma unroll
    for (int q = 0; q < TILES; ++q) { c0[q] = 0.f; c1[q] = 0.f; c2[q] = 0.f; c3[q] = 0.f; }

    Frag8 wc = fetch_t29(tbase0);
    unsigned swc = __ldg(reinterpret_cast<const unsigned*>(sBp));

    #pragma unroll 1
    for (int s = 0; s < NSTEPS; ++s) {
        __syncwarp();
        if (lane < 29) {
            *reinterpret_cast<uint4*>(&smem.d.tile[warp][lane * 8 + 0]) = wc.lo;
            *reinterpret_cast<uint4*>(&smem.d.tile[warp][lane * 8 + 4]) = wc.hi;
        }
        Frag8 wn{};
        unsigned swn = 0u;
        if constexpr (NSTEPS > 1) {
            if (s + 1 < NSTEPS) {
                wn  = fetch_t29(tbase0 + size_t(s + 1) * TILE128_U32);
                swn = __ldg(reinterpret_cast<const unsigned*>(sBp + (s + 1) * 4));
            }
        }
        __syncwarp();

        const uint4 sm_tile = *reinterpret_cast<const uint4*>(&smem.d.tile[warp][lane * 4]);
        const uint32_t w0 = smem.d.tile[warp][128 + 0 * 32 + lane];
        const uint32_t w1 = smem.d.tile[warp][128 + 1 * 32 + lane];
        const uint32_t w2 = smem.d.tile[warp][128 + 2 * 32 + lane];
        const uint32_t my_flip = decode_inline_flips(&smem.d.tile[warp][224], smem.d.flip[warp], ov_masks, lane);

        uint32_t b0[4], b4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t e24_j;
            if (j == 0)      e24_j = w0 & 0xFFFFFFu;
            else if (j == 1) e24_j = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
            else if (j == 2) e24_j = (w1 >> 16) | ((w2 & 0xFFu) << 16);
            else             e24_j = w2 >> 8;
            const uint32_t sm_j = (j == 0) ? sm_tile.x : (j == 1) ? sm_tile.y : (j == 2) ? sm_tile.z : sm_tile.w;
            uint32_t b0_sm, b4_sm;
            unpack_sm8(sm_j, b0_sm, b4_sm);
            b0[j] = (b0_sm | expand_e3x4(e24_j & 0xFFFu)) ^ expand_flip4((my_flip >> (j * 8)) & 0xFu);
            b4[j] = (b4_sm | expand_e3x4(e24_j >> 12))     ^ expand_flip4((my_flip >> (j * 8 + 4)) & 0xFu);
        }

        const int aoff = a_gk0 + s * KT + start;
        const int soff = s_gk0 + s * 4;
        #pragma unroll
        for (int q = 0; q < TILES; ++q) {
            const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
            const int rq = q * 16 + r;
            const int row0 = (rq < M) ? rq : 0;
            const int row1 = (has_hi && (rq + 8 < M)) ? (rq + 8) : row0;
            const Frag8 xc0 = load_v8_act(A + size_t(row0) * lda + aoff);
            Frag8 xc1{};
            if (has_hi) xc1 = load_v8_act(A + size_t(row1) * lda + aoff);
            const unsigned sxc0 = __ldg(reinterpret_cast<const unsigned*>(sA + size_t(row0) * ldsa + soff));
            const unsigned sxc1 = has_hi ? __ldg(reinterpret_cast<const unsigned*>(sA + size_t(row1) * ldsa + soff)) : 0u;

            unsigned a_lo[4] = {xc0.lo.x, xc0.lo.y, xc0.lo.z, xc0.lo.w};
            unsigned a_hi[4] = {xc0.hi.x, xc0.hi.y, xc0.hi.z, xc0.hi.w};
            unsigned h_lo[4] = {0u, 0u, 0u, 0u};
            unsigned h_hi[4] = {0u, 0u, 0u, 0u};
            transpose4x4(a_lo, t);
            transpose4x4(a_hi, t);
            if (has_hi) {
                h_lo[0] = xc1.lo.x; h_lo[1] = xc1.lo.y; h_lo[2] = xc1.lo.z; h_lo[3] = xc1.lo.w;
                h_hi[0] = xc1.hi.x; h_hi[1] = xc1.hi.y; h_hi[2] = xc1.hi.z; h_hi[3] = xc1.hi.w;
                transpose4x4(h_lo, t);
                transpose4x4(h_hi, t);
            }
            const unsigned sx_row = (has_hi && (t & 1)) ? sxc1 : sxc0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                mma_mxfp8_m16n8k32(
                    c0[q], c1[q], c2[q], c3[q],
                    a_lo[j], has_hi ? h_lo[j] : 0u, a_hi[j], has_hi ? h_hi[j] : 0u,
                    b0[j], b4[j],
                    unsigned(uint8_t(sx_row >> (8 * j))),
                    unsigned(uint8_t(swc >> (8 * j))));
            }
            asm volatile("" ::: "memory");
        }
        if constexpr (NSTEPS > 1) {
            wc = wn; swc = swn;
        }
    }

    OutT* Cbase = C + size_t(g) * Ng + col + t * 2;
    #pragma unroll
    for (int q = 0; q < TILES; ++q) {
        const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
        float r0 = c0[q], r1 = c1[q], r2 = c2[q], r3 = c3[q];
        if constexpr (SK > 1) {
            __syncthreads();
            smem.partial[warp][lane] = make_float4(r0, r1, r2, r3);
            __syncthreads();
            if (warp == 0) {
                r0 = r1 = r2 = r3 = 0.f;
                #pragma unroll
                for (int sk = 0; sk < SK; ++sk) {
                    const float4 p = smem.partial[sk][lane];
                    r0 += p.x; r1 += p.y;
                    if (has_hi) { r2 += p.z; r3 += p.w; }
                }
            }
        }
        if (SK == 1 || warp == 0) {
            const int rq = q * 16 + r;
            if (rq < M) store_pair(Cbase + size_t(rq) * ldc, r0, r1);
            if (has_hi) {
                if (rq + 8 < M) store_pair(Cbase + size_t(rq + 8) * ldc, r2, r3);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Fused Production GEMM Kernel 2b: FP8X-Bit6-Inline15 Multi-Panel (KT=64, M=17..64)
// ----------------------------------------------------------------------------
template <typename OutT, int WP, int W_HINT, int TILES, bool HALF_LAST>
__global__ void fp8x_inline15_k64_gemm_m64_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ tiles_u32,
        const uint32_t* __restrict__ ov_masks,
        const uint8_t* __restrict__ sB,
        OutT* __restrict__ C,
        int M, int Ng, int K, int groups, int ldsb,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 64;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = blockIdx.y;
    const int col_blk = blockIdx.x * WP + warp;
    const int col = col_blk * 8;
    if (col >= Ng) return;

    const int n_tiles_k = K >> 6;
    const int global_col_blk = g * (Ng >> 3) + col_blk;
    const int lda = K * groups;
    const int ldc = Ng * groups;
    const int ldsa = lda >> 5;
    const int a_gk0 = g * K;
    const int s_gk0 = a_gk0 >> 5;
    const uint8_t* sBp = sB + size_t((g * Ng + col) / 32) * ldsb;

    __shared__ __align__(16) uint32_t s_tile[WP][TILE64_U32];
    __shared__ uint32_t s_flip[WP][32];

    auto fetch_t15 = [&](const uint32_t* tbase) -> Frag8 {
        Frag8 v{};
        if (lane < 15) v = load_v8_stream<W_HINT>(tbase + lane * 8);
        return v;
    };

    const int start = t * 16;
    const uint32_t* tbase0 = tiles_u32 + size_t(global_col_blk) * size_t(n_tiles_k) * size_t(TILE64_U32);
    float c0[TILES], c1[TILES], c2[TILES], c3[TILES];
    #pragma unroll
    for (int q = 0; q < TILES; ++q) { c0[q] = 0.f; c1[q] = 0.f; c2[q] = 0.f; c3[q] = 0.f; }

    Frag8 wc = fetch_t15(tbase0);
    uint16_t swc = __ldg(reinterpret_cast<const uint16_t*>(sBp));

    #pragma unroll 1
    for (int s = 0; s < n_tiles_k; ++s) {
        __syncwarp();
        if (lane < 15) {
            *reinterpret_cast<uint4*>(&s_tile[warp][lane * 8 + 0]) = wc.lo;
            *reinterpret_cast<uint4*>(&s_tile[warp][lane * 8 + 4]) = wc.hi;
        }
        Frag8 wn{};
        uint16_t swn = 0u;
        if (s + 1 < n_tiles_k) {
            wn  = fetch_t15(tbase0 + size_t(s + 1) * TILE64_U32);
            swn = __ldg(reinterpret_cast<const uint16_t*>(sBp + (s + 1) * 2));
        }
        __syncwarp();

        const uint2 sm_tile = *reinterpret_cast<const uint2*>(&s_tile[warp][lane * 2]);
        const uint32_t w0 = s_tile[warp][64 + lane];
        const uint32_t w1_pair = s_tile[warp][96 + (lane >> 1)];
        const uint32_t hi16 = (lane & 1) ? (w1_pair >> 16) : (w1_pair & 0xFFFFu);
        const uint32_t my_flip = decode_inline_flips(&s_tile[warp][112], s_flip[warp], ov_masks, lane);

        uint32_t b0[2], b4[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t e24_j = (j == 0) ? (w0 & 0xFFFFFFu) : ((w0 >> 24) | (hi16 << 8));
            const uint32_t sm_j  = (j == 0) ? sm_tile.x : sm_tile.y;
            uint32_t b0_sm, b4_sm;
            unpack_sm8(sm_j, b0_sm, b4_sm);
            b0[j] = (b0_sm | expand_e3x4(e24_j & 0xFFFu)) ^ expand_flip4((my_flip >> (j * 8)) & 0xFu);
            b4[j] = (b4_sm | expand_e3x4(e24_j >> 12))     ^ expand_flip4((my_flip >> (j * 8 + 4)) & 0xFu);
        }

        const int aoff = a_gk0 + s * KT + start;
        const int soff = s_gk0 + s * 2;
        #pragma unroll
        for (int q = 0; q < TILES; ++q) {
            const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
            const int rq = q * 16 + r;
            const int row0 = (rq < M) ? rq : 0;
            const int row1 = (has_hi && (rq + 8 < M)) ? (rq + 8) : row0;
            const uint4 xc0 = load_v4_act(A + size_t(row0) * lda + aoff);
            uint4 xc1{};
            if (has_hi) xc1 = load_v4_act(A + size_t(row1) * lda + aoff);
            const uint16_t sxc0 = __ldg(reinterpret_cast<const uint16_t*>(sA + size_t(row0) * ldsa + soff));
            const uint16_t sxc1 = has_hi ? __ldg(reinterpret_cast<const uint16_t*>(sA + size_t(row1) * ldsa + soff)) : uint16_t(0);

            unsigned a4[4] = {xc0.x, xc0.y, xc0.z, xc0.w};
            unsigned h4[4] = {0u, 0u, 0u, 0u};
            transpose4x4(a4, t);
            if (has_hi) {
                h4[0] = xc1.x; h4[1] = xc1.y; h4[2] = xc1.z; h4[3] = xc1.w;
                transpose4x4(h4, t);
            }
            const unsigned sx_row = (has_hi && (t & 1)) ? unsigned(sxc1) : unsigned(sxc0);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                mma_mxfp8_m16n8k32(
                    c0[q], c1[q], c2[q], c3[q],
                    a4[j * 2], has_hi ? h4[j * 2] : 0u, a4[j * 2 + 1], has_hi ? h4[j * 2 + 1] : 0u,
                    b0[j], b4[j],
                    unsigned(uint8_t(sx_row >> (8 * j))),
                    unsigned(uint8_t(unsigned(swc) >> (8 * j))));
            }
            asm volatile("" ::: "memory");
        }
        wc = wn; swc = swn;
    }

    OutT* Cbase = C + size_t(g) * Ng + col + t * 2;
    #pragma unroll
    for (int q = 0; q < TILES; ++q) {
        const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
        const int rq = q * 16 + r;
        if (rq < M) store_pair(Cbase + size_t(rq) * ldc, c0[q], c1[q]);
        if (has_hi) {
            if (rq + 8 < M) store_pair(Cbase + size_t(rq + 8) * ldc, c2[q], c3[q]);
        }
    }
}

// ----------------------------------------------------------------------------
// Fused Production GEMV Kernel 2: FP8X-Bit6-Inline15 (KT=64, WP=4, SK=1)
// Handles K % 128 == 64 shapes such as TP4 shared_w2 [5120, 576] with zero
// padding overhead, 0 spills, and 0-ULP parity vs W53/W54 KT=64 kernels.
// ----------------------------------------------------------------------------
template <typename OutT, int WP, int W_HINT, bool HI>
__global__ void fp8x_inline15_k64_gemv_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ tiles_u32,
        const uint32_t* __restrict__ ov_masks,
        const uint8_t* __restrict__ sB,
        OutT* __restrict__ C,
        int M, int Ng, int K, int groups, int ldsb,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 64;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = blockIdx.y;
    const int col_blk = blockIdx.x * WP + warp;
    const int col = col_blk * 8;
    if (col >= Ng) return;

    const int n_tiles_k = K >> 6;
    const int global_col_blk = g * (Ng >> 3) + col_blk;
    const int lda = K * groups;
    const int ldc = Ng * groups;
    const int row0 = (r < M) ? r : 0;
    const int row1 = (HI && (r + 8 < M)) ? (r + 8) : row0;

    const uint8_t* Ap0  = A  + size_t(row0) * lda + size_t(g) * K;
    const uint8_t* sAp0 = sA + (size_t(row0) * lda + size_t(g) * K) / 32;
    const uint8_t* Ap1  = A  + size_t(row1) * lda + size_t(g) * K;
    const uint8_t* sAp1 = sA + (size_t(row1) * lda + size_t(g) * K) / 32;
    const uint8_t* sBp  = sB + size_t((g * Ng + col) / 32) * ldsb;

    __shared__ __align__(16) uint32_t s_tile[WP][TILE64_U32];
    __shared__ uint32_t s_flip[WP][32];

    auto fetch_t15 = [&](const uint32_t* tbase) -> Frag8 {
        Frag8 v{};
        if (lane < 15) v = load_v8_stream<W_HINT>(tbase + lane * 8);
        return v;
    };

    const int start = t * 16;
    const uint32_t* tbase0 = tiles_u32 + size_t(global_col_blk) * size_t(n_tiles_k) * size_t(TILE64_U32);
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;

    Frag8 wc = fetch_t15(tbase0);
    uint16_t swc = __ldg(reinterpret_cast<const uint16_t*>(sBp));

    #pragma unroll 1
    for (int s = 0; s < n_tiles_k; ++s) {
        __syncwarp();
        if (lane < 15) {
            *reinterpret_cast<uint4*>(&s_tile[warp][lane * 8 + 0]) = wc.lo;
            *reinterpret_cast<uint4*>(&s_tile[warp][lane * 8 + 4]) = wc.hi;
        }
        Frag8 wn{};
        uint16_t swn = 0u;
        if (s + 1 < n_tiles_k) {
            wn  = fetch_t15(tbase0 + size_t(s + 1) * TILE64_U32);
            swn = __ldg(reinterpret_cast<const uint16_t*>(sBp + (s + 1) * 2));
        }
        const int aoff = s * KT;
        const uint4 xc0 = load_v4_act(Ap0 + start + aoff);
        uint4 xc1{};
        if constexpr (HI) xc1 = load_v4_act(Ap1 + start + aoff);
        const uint16_t sxc0 = __ldg(reinterpret_cast<const uint16_t*>(sAp0 + s * 2));
        const uint16_t sxc1 = HI ? __ldg(reinterpret_cast<const uint16_t*>(sAp1 + s * 2)) : uint16_t(0);
        __syncwarp();

        const uint2 sm_tile = *reinterpret_cast<const uint2*>(&s_tile[warp][lane * 2]);
        const uint32_t w0 = s_tile[warp][64 + lane];
        const uint32_t w1_pair = s_tile[warp][96 + (lane >> 1)];
        const uint32_t hi16 = (lane & 1) ? (w1_pair >> 16) : (w1_pair & 0xFFFFu);
        const uint32_t my_flip = decode_inline_flips(&s_tile[warp][112], s_flip[warp], ov_masks, lane);

        unsigned a4[4] = {xc0.x, xc0.y, xc0.z, xc0.w};
        unsigned h4[4] = {0u, 0u, 0u, 0u};
        transpose4x4(a4, t);
        if constexpr (HI) {
            h4[0] = xc1.x; h4[1] = xc1.y; h4[2] = xc1.z; h4[3] = xc1.w;
            transpose4x4(h4, t);
        }
        const unsigned sx_row = (HI && (t & 1)) ? unsigned(sxc1) : unsigned(sxc0);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t e24_j = (j == 0) ? (w0 & 0xFFFFFFu) : ((w0 >> 24) | (hi16 << 8));
            const uint32_t sm_j  = (j == 0) ? sm_tile.x : sm_tile.y;
            uint32_t b0_sm, b4_sm;
            unpack_sm8(sm_j, b0_sm, b4_sm);
            const uint32_t b0 = (b0_sm | expand_e3x4(e24_j & 0xFFFu)) ^ expand_flip4((my_flip >> (j * 8)) & 0xFu);
            const uint32_t b4 = (b4_sm | expand_e3x4(e24_j >> 12))     ^ expand_flip4((my_flip >> (j * 8 + 4)) & 0xFu);
            mma_mxfp8_m16n8k32(
                c0, c1, c2, c3,
                a4[j * 2], HI ? h4[j * 2] : 0u, a4[j * 2 + 1], HI ? h4[j * 2 + 1] : 0u,
                b0, b4,
                unsigned(uint8_t(sx_row >> (8 * j))),
                unsigned(uint8_t(unsigned(swc) >> (8 * j))));
        }
        wc = wn; swc = swn;
    }

    OutT* Cbase = C + size_t(g) * Ng + col + t * 2;
    if (r < M) store_pair(Cbase + size_t(r) * ldc, c0, c1);
    if constexpr (HI) {
        if (r + 8 < M) store_pair(Cbase + size_t(r + 8) * ldc, c2, c3);
    }
}

// ----------------------------------------------------------------------------
// Fused General & Inter-CTA Split-K Kernel (1 warp/CTA, arbitrary n_tiles_k)
// When grid_sk == 1, writes directly to OutT* C.
// When grid_sk >  1, writes float partials to f32_scratch[sk * stride + idx],
// followed by fp8x_reduce_splitk_kernel<OutT> (0-ULP identical to SK=grid_sk!).
// ----------------------------------------------------------------------------
template <typename OutT, int W_HINT, bool HI>
__global__ void fp8x_inline29_splitk_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ tiles_u32,
        const uint32_t* __restrict__ ov_masks,
        const uint8_t* __restrict__ sB,
        OutT* __restrict__ C,
        int M, int Ng, int K, int groups, int ldsb,
        int grid_sk, size_t split_stride,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 128;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2, t = lane & 3;
    const int g = blockIdx.y;
    const int sk = blockIdx.z;
    const int col_blk = blockIdx.x;
    const int col = col_blk * 8;
    if (col >= Ng) return;

    const int n_tiles_k = K >> 7;
    const int kt_begin = (sk * n_tiles_k) / grid_sk;
    const int kt_end   = ((sk + 1) * n_tiles_k) / grid_sk;
    const int n_steps  = kt_end - kt_begin;
    const int global_col_blk = g * (Ng >> 3) + col_blk;
    const int k0 = kt_begin * KT;
    const int lda = K * groups;
    const int ldc = Ng * groups;
    const int row0 = (r < M) ? r : 0;
    const int row1 = (HI && (r + 8 < M)) ? (r + 8) : row0;

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    if (n_steps > 0) {
        const uint8_t* Ap0  = A  + size_t(row0) * lda + size_t(g) * K + k0;
        const uint8_t* sAp0 = sA + (size_t(row0) * lda + size_t(g) * K + k0) / 32;
        const uint8_t* Ap1  = A  + size_t(row1) * lda + size_t(g) * K + k0;
        const uint8_t* sAp1 = sA + (size_t(row1) * lda + size_t(g) * K + k0) / 32;
        const uint8_t* sBp  = sB + size_t((g * Ng + col) / 32) * ldsb + k0 / 32;

        __shared__ __align__(16) uint32_t s_tile[TILE128_U32];
        __shared__ uint32_t s_flip[32];

        auto fetch_t29 = [&](const uint32_t* tbase) -> Frag8 {
            Frag8 v{};
            if (lane < 29) v = load_v8_stream<W_HINT>(tbase + lane * 8);
            return v;
        };

        const int start = t * 32;
        const uint32_t* tbase0 = tiles_u32 +
            (size_t(global_col_blk) * size_t(n_tiles_k) + size_t(kt_begin)) * size_t(TILE128_U32);

        Frag8 wc = fetch_t29(tbase0);
        unsigned swc = __ldg(reinterpret_cast<const unsigned*>(sBp));

        #pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            __syncwarp();
            if (lane < 29) {
                *reinterpret_cast<uint4*>(&s_tile[lane * 8 + 0]) = wc.lo;
                *reinterpret_cast<uint4*>(&s_tile[lane * 8 + 4]) = wc.hi;
            }
            Frag8 wn{};
            unsigned swn = 0u;
            if (s + 1 < n_steps) {
                wn  = fetch_t29(tbase0 + size_t(s + 1) * TILE128_U32);
                swn = __ldg(reinterpret_cast<const unsigned*>(sBp + (s + 1) * 4));
            }
            const int aoff = s * KT;
            const Frag8 xc0 = load_v8_act(Ap0 + start + aoff);
            Frag8 xc1{};
            if constexpr (HI) xc1 = load_v8_act(Ap1 + start + aoff);
            const unsigned sxc0 = __ldg(reinterpret_cast<const unsigned*>(sAp0 + s * 4));
            const unsigned sxc1 = HI ? __ldg(reinterpret_cast<const unsigned*>(sAp1 + s * 4)) : 0u;
            __syncwarp();

            const uint4 sm_tile = *reinterpret_cast<const uint4*>(&s_tile[lane * 4]);
            const uint32_t w0 = s_tile[128 + 0 * 32 + lane];
            const uint32_t w1 = s_tile[128 + 1 * 32 + lane];
            const uint32_t w2 = s_tile[128 + 2 * 32 + lane];
            const uint32_t my_flip = decode_inline_flips(&s_tile[224], s_flip, ov_masks, lane);

            unsigned a_lo[4] = {xc0.lo.x, xc0.lo.y, xc0.lo.z, xc0.lo.w};
            unsigned a_hi[4] = {xc0.hi.x, xc0.hi.y, xc0.hi.z, xc0.hi.w};
            unsigned h_lo[4] = {0u, 0u, 0u, 0u};
            unsigned h_hi[4] = {0u, 0u, 0u, 0u};
            transpose4x4(a_lo, t);
            transpose4x4(a_hi, t);
            if constexpr (HI) {
                h_lo[0] = xc1.lo.x; h_lo[1] = xc1.lo.y; h_lo[2] = xc1.lo.z; h_lo[3] = xc1.lo.w;
                h_hi[0] = xc1.hi.x; h_hi[1] = xc1.hi.y; h_hi[2] = xc1.hi.z; h_hi[3] = xc1.hi.w;
                transpose4x4(h_lo, t);
                transpose4x4(h_hi, t);
            }
            const unsigned sx_row = (HI && (t & 1)) ? sxc1 : sxc0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t e24_j;
                if (j == 0)      e24_j = w0 & 0xFFFFFFu;
                else if (j == 1) e24_j = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
                else if (j == 2) e24_j = (w1 >> 16) | ((w2 & 0xFFu) << 16);
                else             e24_j = w2 >> 8;
                const uint32_t sm_j = (j == 0) ? sm_tile.x : (j == 1) ? sm_tile.y : (j == 2) ? sm_tile.z : sm_tile.w;
                uint32_t b0_sm, b4_sm;
                unpack_sm8(sm_j, b0_sm, b4_sm);
                const uint32_t b0 = (b0_sm | expand_e3x4(e24_j & 0xFFFu)) ^ expand_flip4((my_flip >> (j * 8)) & 0xFu);
                const uint32_t b4 = (b4_sm | expand_e3x4(e24_j >> 12))     ^ expand_flip4((my_flip >> (j * 8 + 4)) & 0xFu);
                mma_mxfp8_m16n8k32(
                    c0, c1, c2, c3,
                    a_lo[j], HI ? h_lo[j] : 0u, a_hi[j], HI ? h_hi[j] : 0u,
                    b0, b4,
                    unsigned(uint8_t(sx_row >> (8 * j))),
                    unsigned(uint8_t(swc >> (8 * j))));
            }
            wc = wn; swc = swn;
        }
    }

    OutT* Cbase = C + size_t(sk) * split_stride + size_t(g) * Ng + col + t * 2;
    if (r < M) store_pair(Cbase + size_t(r) * ldc, c0, c1);
    if constexpr (HI) {
        if (r + 8 < M) store_pair(Cbase + size_t(r + 8) * ldc, c2, c3);
    }
}

template <typename OutT>
__global__ void fp8x_reduce_splitk_kernel(
        const float* __restrict__ partials, OutT* __restrict__ dst,
        size_t stride, int grid_sk,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    float acc = 0.f;
    for (int sk = 0; sk < grid_sk; ++sk) {
        acc += partials[size_t(sk) * stride + i];
    }
    if constexpr (std::is_same_v<OutT, float>)
        dst[i] = acc;
    else
        dst[i] = __float2bfloat16_rn(acc);
}

inline cudaError_t launch_encode_raw(
        const uint8_t* raw_w, int rows, int cols, int ld,
        uint8_t* dst_tiles, uint32_t* d_ov_cnt, uint8_t* dst_ovf, uint32_t ov_cap,
        cudaStream_t s) {
    const int kt = fp8x_tile_kt(cols);
    if (kt == 0 || (rows % 8) != 0) return cudaErrorInvalidValue;
    const int n_tiles_n = rows / 8;
    const int n_tiles_k = cols / kt;
    const size_t total_tiles = size_t(n_tiles_n) * size_t(n_tiles_k);
    const int ldb = ld > 0 ? ld : cols;
    const int grid = int((total_tiles + 7) / 8);
    if (kt == 128) {
        encode_inline29_k128_kernel<<<grid, 256, 0, s>>>(
            raw_w, ldb, n_tiles_n, n_tiles_k,
            reinterpret_cast<uint32_t*>(dst_tiles),
            d_ov_cnt,
            reinterpret_cast<uint32_t*>(dst_ovf),
            ov_cap);
    } else {
        encode_inline15_k64_kernel<<<grid, 256, 0, s>>>(
            raw_w, ldb, n_tiles_n, n_tiles_k,
            reinterpret_cast<uint32_t*>(dst_tiles),
            d_ov_cnt,
            reinterpret_cast<uint32_t*>(dst_ovf),
            ov_cap);
    }
    return cudaGetLastError();
}

template <typename OutT>
inline cudaError_t dispatch_gemm_impl(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8xMat& w, OutT* y, int M,
        float* f32_scratch, size_t f32_cap,
        cudaStream_t s,
        int groups_override = 0,
        int force_grid_sk = 0,
        const int32_t* skip_start_pos = nullptr,
        int skip_max_sp = -1) {
    if (!act_fp8 || !act_scale || !y || !w.valid() || M < 1 || M > 64)
        return cudaErrorInvalidValue;
    const int groups = groups_override > 0 ? groups_override : w.groups;
    if (groups <= 0 || (w.rows % groups) != 0) return cudaErrorInvalidValue;
    const int Ng = w.rows / groups;
    const int K  = w.cols;
    if ((Ng & 7) != 0) return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(act_fp8) & 31u) != 0 ||
        (reinterpret_cast<uintptr_t>(act_scale) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & (2 * sizeof(OutT) - 1)) != 0) {
        return cudaErrorInvalidValue;
    }

    const int ldsb = w.ld_scale > 0 ? w.ld_scale : (K / 32);
    const uint32_t* tiles_u32 = reinterpret_cast<const uint32_t*>(w.tiles);
    const uint32_t* ov_u32    = reinterpret_cast<const uint32_t*>(w.ovf);

    // Multi-panel M = 17..64 path (0-ULP exact with W54 SK schedules across all 6 TP4/TP3 shapes!)
    if (M > 16) {
        if (force_grid_sk > 0) return cudaErrorInvalidValue;
        auto dispatch_m64 = [&](auto ttag, auto htag) -> cudaError_t {
            constexpr int T = decltype(ttag)::value;
            constexpr bool H = decltype(htag)::value;
            if (w.kt == 64) {
                if (groups == 1 && K == 576) {
                    const dim3 grid((Ng / 8 + 3) / 4, 1);
                    fp8x_inline15_k64_gemm_m64_kernel<OutT, 4, 1, T, H><<<grid, 4 * 32, 0, s>>>(
                        act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                        M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    return cudaGetLastError();
                }
                return cudaErrorInvalidValue;
            }
            const dim3 grid(Ng / 8, groups);
            if (groups == 1) {
                if (K == 5120) {
                    if constexpr (T == 4)
                        fp8x_inline29_gemm_m64_kernel<OutT, 4, 10, 1, T, H><<<grid, 4 * 32, 0, s>>>(
                            act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else
                        fp8x_inline29_gemm_m64_kernel<OutT, 10, 4, 1, T, H><<<grid, 10 * 32, 0, s>>>(
                            act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    return cudaGetLastError();
                }
                if (K == 1280) {
                    if constexpr (T == 4)
                        fp8x_inline29_gemm_m64_kernel<OutT, 2, 5, 0, T, H><<<grid, 2 * 32, 0, s>>>(
                            act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else
                        fp8x_inline29_gemm_m64_kernel<OutT, 5, 2, 0, T, H><<<grid, 5 * 32, 0, s>>>(
                            act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    return cudaGetLastError();
                }
                if (K == 2048) {
                    if constexpr (T == 4)
                        fp8x_inline29_gemm_m64_kernel<OutT, 2, 8, 1, T, H><<<grid, 2 * 32, 0, s>>>(
                            act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else
                        fp8x_inline29_gemm_m64_kernel<OutT, 4, 4, 1, T, H><<<grid, 4 * 32, 0, s>>>(
                            act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    return cudaGetLastError();
                }
                if (K == 3072) {
                    if constexpr (T == 4)
                        fp8x_inline29_gemm_m64_kernel<OutT, 4, 6, 1, T, H><<<grid, 4 * 32, 0, s>>>(
                            act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else
                        fp8x_inline29_gemm_m64_kernel<OutT, 6, 4, 1, T, H><<<grid, 6 * 32, 0, s>>>(
                            act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    return cudaGetLastError();
                }
                return cudaErrorInvalidValue;
            }
            if (K == 4096 && groups >= 2 && groups <= 8) {
                if constexpr (T == 4)
                    fp8x_inline29_gemm_m64_kernel<OutT, 4, 8, 1, T, H><<<grid, 4 * 32, 0, s>>>(
                        act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                        M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
                else
                    fp8x_inline29_gemm_m64_kernel<OutT, 8, 4, 1, T, H><<<grid, 8 * 32, 0, s>>>(
                        act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                        M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
                return cudaGetLastError();
            }
            return cudaErrorInvalidValue;
        };
        if (M <= 24)      return dispatch_m64(std::integral_constant<int, 2>{}, std::true_type{});
        else if (M <= 32) return dispatch_m64(std::integral_constant<int, 2>{}, std::false_type{});
        else if (M <= 40) return dispatch_m64(std::integral_constant<int, 3>{}, std::true_type{});
        else if (M <= 48) return dispatch_m64(std::integral_constant<int, 3>{}, std::false_type{});
        else if (M <= 56) return dispatch_m64(std::integral_constant<int, 4>{}, std::true_type{});
        else              return dispatch_m64(std::integral_constant<int, 4>{}, std::false_type{});
    }

    const bool is_hi = (M > 8);

    // KT=64 path (e.g., TP4 shared_w2 [5120, 576]): WP=4, SK=1, 0-ULP exact with W53/W54!
    if (w.kt == 64) {
        const dim3 grid((Ng / 8 + 3) / 4, groups);
        if (!is_hi) {
            fp8x_inline15_k64_gemv_kernel<OutT, 4, 1, false><<<grid, 4 * 32, 0, s>>>(
                act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
        } else {
            fp8x_inline15_k64_gemv_kernel<OutT, 4, 1, true><<<grid, 4 * 32, 0, s>>>(
                act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
        }
        return cudaGetLastError();
    }

    // Explicit inter-CTA Split-K path (uses f32_scratch + fp8x_reduce_splitk_kernel).
    auto run_inter_cta_splitk = [&](int gsk) -> cudaError_t {
        const size_t stride = size_t(M) * size_t(w.rows);
        if (gsk <= 1) {
            const dim3 grid(Ng / 8, groups, 1);
            if (!is_hi) {
                fp8x_inline29_splitk_kernel<OutT, 1, false><<<grid, 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, groups, ldsb, 1, 0, skip_start_pos, skip_max_sp);
            } else {
                fp8x_inline29_splitk_kernel<OutT, 1, true><<<grid, 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, groups, ldsb, 1, 0, skip_start_pos, skip_max_sp);
            }
            return cudaGetLastError();
        }
        if (!f32_scratch || f32_cap < size_t(gsk) * stride)
            return cudaErrorInvalidValue;
        const dim3 grid(Ng / 8, groups, gsk);
        if (!is_hi) {
            fp8x_inline29_splitk_kernel<float, 1, false><<<grid, 32, 0, s>>>(
                act_fp8, act_scale, tiles_u32, ov_u32, w.scale, f32_scratch,
                M, Ng, K, groups, ldsb, gsk, stride, skip_start_pos, skip_max_sp);
        } else {
            fp8x_inline29_splitk_kernel<float, 1, true><<<grid, 32, 0, s>>>(
                act_fp8, act_scale, tiles_u32, ov_u32, w.scale, f32_scratch,
                M, Ng, K, groups, ldsb, gsk, stride, skip_start_pos, skip_max_sp);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        fp8x_reduce_splitk_kernel<OutT><<<int((stride + 255) / 256), 256, 0, s>>>(
            f32_scratch, y, stride, gsk, skip_start_pos, skip_max_sp);
        return cudaGetLastError();
    };

    if (force_grid_sk > 0) {
        const int gsk = std::min(force_grid_sk, w.n_tiles_k);
        return run_inter_cta_splitk(gsk);
    }

    // Optimal Intra-CTA Split-K dispatch table matching production W55 (M<=8) and W54 (M=9..16)
    // exact K-split schedules -> 0-ULP bit-exact parity + 1.07x-1.12x cold-DRAM speedup!
    const dim3 grid(Ng / 8, groups);
    if (groups == 1) {
        // K = 5120 (wqkv_a [1792,5120], shared_w13 [1152/1536,5120], shared_w13_full [4608,5120])
        if (K == 5120) {
            if (!is_hi) {
                fp8x_inline29_gemv_kernel<OutT, 20, 2, 1, false><<<grid, 20 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            } else {
                fp8x_inline29_gemv_kernel<OutT, 10, 4, 1, true><<<grid, 10 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            }
            return cudaGetLastError();
        }
        // K = 1280 (wq_b [8192/12288/32768,1280], idx_wq_b [4096,1280])
        if (K == 1280) {
            if (!is_hi) {
                fp8x_inline29_gemv_kernel<OutT, 10, 1, 0, false><<<grid, 10 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            } else {
                fp8x_inline29_gemv_kernel<OutT, 10, 1, 0, true><<<grid, 10 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            }
            return cudaGetLastError();
        }
        // K = 2048 (wo_b TP4 [5120,2048])
        if (K == 2048) {
            if (!is_hi) {
                fp8x_inline29_gemv_kernel<OutT, 16, 1, 1, false><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            } else {
                fp8x_inline29_gemv_kernel<OutT, 4, 4, 1, true><<<grid, 4 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            }
            return cudaGetLastError();
        }
        // K = 3072 (wo_b TP3 [5120,3072])
        if (K == 3072) {
            if (!is_hi) {
                fp8x_inline29_gemv_kernel<OutT, 12, 2, 1, false><<<grid, 12 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            } else {
                fp8x_inline29_gemv_kernel<OutT, 6, 4, 1, true><<<grid, 6 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            }
            return cudaGetLastError();
        }
        // K = 768 (shared_w2 TP3 [5120,768])
        if (K == 768) {
            if (!is_hi) {
                fp8x_inline29_gemv_kernel<OutT, 6, 1, 1, false><<<grid, 6 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            } else {
                // Production W54 falls through to SK=1 fp8_decode_columns on K=768 for M=9..16.
                return run_inter_cta_splitk(1);
            }
            return cudaGetLastError();
        }
        // K = 8192 (wo_b_full [5120,8192])
        if (K == 8192) {
            if (!is_hi) {
                fp8x_inline29_gemv_kernel<OutT, 16, 4, 1, false><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            } else {
                fp8x_inline29_gemv_kernel<OutT, 16, 4, 1, true><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            }
            return cudaGetLastError();
        }
    } else if (K == 4096) {
        // Grouped wo_a (g_local=2..8, Ng=1024, K=4096): W55 SK=16x2 (M<=8), W54 SK=8x4 (M=9..16)
        if (!is_hi) {
            fp8x_inline29_gemv_kernel<OutT, 16, 2, 1, false><<<grid, 16 * 32, 0, s>>>(
                act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
        } else {
            fp8x_inline29_gemv_kernel<OutT, 8, 4, 1, true><<<grid, 8 * 32, 0, s>>>(
                act_fp8, act_scale, tiles_u32, ov_u32, w.scale, y,
                M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
        }
        return cudaGetLastError();
    }

    // General K % 128 == 0 fallback: pick a clean divisor for inter-CTA Split-K if f32_scratch fits,
    // otherwise single-pass SK=1 (zero scratch required).
    const size_t stride = size_t(M) * size_t(w.rows);
    int gsk = 1;
    if (f32_scratch && stride > 0) {
        const int max_sk = int(std::min<size_t>(size_t(w.n_tiles_k), f32_cap / stride));
        for (int cand : {8, 6, 4, 2}) {
            if (cand <= max_sk && (w.n_tiles_k % cand) == 0 && (Ng / 8) * groups * cand <= 4096) {
                gsk = cand;
                break;
            }
        }
    }
    return run_inter_cta_splitk(gsk);
}

} // namespace detail

// ----------------------------------------------------------------------------
// Public API: Single-Matrix Encode / Decode / Free
// ----------------------------------------------------------------------------
inline void fp8x_free_mat(Fp8xMat& m) {
    if (m.owns_mem && m.tiles) {
        cudaFree(const_cast<uint8_t*>(m.tiles));
    }
    m = Fp8xMat{};
}

// Single-pass GPU encoder for one matrix.
// - If `scratch != nullptr`, caller provides >= fp8x_encode_scratch_bytes(rows, cols)
//   of device memory (256B aligned) so zero temporary cudaMallocs occur.
// - Allocates one compact contiguous device buffer [tiles | actual_ovf] owned by `out`
//   (free with fp8x_free_mat(out)). For 40-layer single-slab boot with zero D2D copies
//   and zero per-matrix syncs, use fp8x_slab_alloc() + fp8x_slab_encode_mat().
inline cudaError_t fp8x_encode_mat(
        const uint8_t* raw_w, const uint8_t* raw_scale,
        int rows, int cols, Fp8xMat& out, void* scratch, cudaStream_t s,
        int ld = 0, int ld_scale = 0, int groups = 1) {
    out = Fp8xMat{};
    if (!raw_w || !raw_scale || !fp8x_shape_supported(rows, cols, groups))
        return cudaErrorInvalidValue;

    const int kt = fp8x_tile_kt(cols);
    const int n_tiles_n = rows / 8;
    const int n_tiles_k = cols / kt;
    const size_t n_tiles = size_t(n_tiles_n) * size_t(n_tiles_k);
    const size_t tiles_bytes = n_tiles * fp8x_tile_bytes(kt);
    const size_t tiles_aligned = fp8x_align_up(tiles_bytes);

    uint8_t* tmp_base = static_cast<uint8_t*>(scratch);
    bool own_scratch = false;
    if (!tmp_base) {
        cudaError_t e = cudaMalloc(&tmp_base, fp8x_encode_scratch_bytes(rows, cols));
        if (e != cudaSuccess) return e;
        own_scratch = true;
    }

    uint32_t* d_cnt   = reinterpret_cast<uint32_t*>(tmp_base);
    uint8_t*  d_tiles = tmp_base + ALIGN_BYTES;
    uint8_t*  d_ovf   = d_tiles + tiles_aligned;

    auto cleanup = [&]() {
        if (own_scratch && tmp_base) cudaFree(tmp_base);
    };

    cudaError_t e = cudaMemsetAsync(d_cnt, 0, sizeof(uint32_t), s);
    if (e != cudaSuccess) { cleanup(); return e; }

    e = detail::launch_encode_raw(raw_w, rows, cols, ld, d_tiles, d_cnt, d_ovf, uint32_t(n_tiles), s);
    if (e != cudaSuccess) { cleanup(); return e; }

    uint32_t h_ov_cnt = 0u;
    e = cudaMemcpyAsync(&h_ov_cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) { cleanup(); return e; }
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) { cleanup(); return e; }

    const size_t ovf_bytes = size_t(h_ov_cnt) * size_t(OVF_SLOT_BYTES);
    const size_t final_bytes = tiles_aligned + (ovf_bytes > 0 ? ovf_bytes : size_t(OVF_SLOT_BYTES));
    uint8_t* final_buf = nullptr;
    e = cudaMalloc(&final_buf, final_bytes);
    if (e != cudaSuccess) { cleanup(); return e; }

    e = cudaMemcpyAsync(final_buf, d_tiles, tiles_bytes, cudaMemcpyDeviceToDevice, s);
    if (e == cudaSuccess && ovf_bytes > 0) {
        e = cudaMemcpyAsync(final_buf + tiles_aligned, d_ovf, ovf_bytes, cudaMemcpyDeviceToDevice, s);
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    cleanup();
    if (e != cudaSuccess) {
        cudaFree(final_buf);
        return e;
    }

    out.tiles     = final_buf;
    out.ovf       = final_buf + tiles_aligned;
    out.ovf_off   = nullptr;
    out.scale     = raw_scale;
    out.rows      = rows;
    out.cols      = cols;
    out.n_tiles_n = n_tiles_n;
    out.n_tiles_k = n_tiles_k;
    out.bytes     = tiles_bytes + ovf_bytes;
    out.ld_scale  = ld_scale;
    out.groups    = groups;
    out.kt        = kt;
    out.ovf_tiles = h_ov_cnt;
    out.owns_mem  = true;
    return cudaSuccess;
}

// Exact lossless round-trip decoder (for verification / testing).
inline cudaError_t fp8x_decode_mat(
        const Fp8xMat& m, uint8_t* dst_raw_w, cudaStream_t s, int ld = 0) {
    if (!m.valid() || !dst_raw_w) return cudaErrorInvalidValue;
    const size_t total_tiles = size_t(m.n_tiles_n) * size_t(m.n_tiles_k);
    const int ldb = ld > 0 ? ld : m.cols;
    const int grid = int((total_tiles + 7) / 8);
    if (m.kt == 128) {
        detail::decode_inline29_k128_kernel<<<grid, 256, 0, s>>>(
            reinterpret_cast<const uint32_t*>(m.tiles),
            reinterpret_cast<const uint32_t*>(m.ovf),
            dst_raw_w, ldb, m.n_tiles_n, m.n_tiles_k);
    } else {
        detail::decode_inline15_k64_kernel<<<grid, 256, 0, s>>>(
            reinterpret_cast<const uint32_t*>(m.tiles),
            reinterpret_cast<const uint32_t*>(m.ovf),
            dst_raw_w, ldb, m.n_tiles_n, m.n_tiles_k);
    }
    return cudaGetLastError();
}

// ----------------------------------------------------------------------------
// Public API: Single-Slab Multi-Matrix Async Boot Encoder (1 cudaMalloc, ~9ms)
// ----------------------------------------------------------------------------
inline cudaError_t fp8x_slab_alloc(
        Fp8xSlab& slab, size_t total_tiles_bytes_aligned, size_t total_tiles,
        cudaStream_t s, int ovf_reserve_pct = 10) {
    slab = Fp8xSlab{};
    if (total_tiles_bytes_aligned == 0 || total_tiles == 0) return cudaErrorInvalidValue;
    const size_t tiles_cap = fp8x_align_up(total_tiles_bytes_aligned);
    const uint32_t ovf_cap = std::max<uint32_t>(
        256u, uint32_t((total_tiles * size_t(std::max(1, ovf_reserve_pct)) + 99u) / 100u));
    const size_t ovf_bytes_aligned = fp8x_align_up(size_t(ovf_cap) * size_t(OVF_SLOT_BYTES));
    const size_t total_bytes = tiles_cap + ovf_bytes_aligned + ALIGN_BYTES;

    uint8_t* base = nullptr;
    cudaError_t e = cudaMalloc(&base, total_bytes);
    if (e != cudaSuccess) return e;

    uint8_t*  ovf_base  = base + tiles_cap;
    uint32_t* d_ovf_cnt = reinterpret_cast<uint32_t*>(ovf_base + ovf_bytes_aligned);
    e = cudaMemsetAsync(d_ovf_cnt, 0, sizeof(uint32_t), s);
    if (e != cudaSuccess) {
        cudaFree(base);
        return e;
    }

    slab.base        = base;
    slab.total_bytes = total_bytes;
    slab.tiles_cap   = tiles_cap;
    slab.tiles_used  = 0;
    slab.ovf_base    = ovf_base;
    slab.d_ovf_cnt   = d_ovf_cnt;
    slab.ovf_cap     = ovf_cap;
    slab.ovf_used    = 0;
    slab.mat_count   = 0;
    return cudaSuccess;
}

// Asynchronous zero-sync single-pass encode into a pre-allocated Fp8xSlab.
inline cudaError_t fp8x_slab_encode_mat(
        Fp8xSlab& slab, const uint8_t* raw_w, const uint8_t* raw_scale,
        int rows, int cols, Fp8xMat& out, cudaStream_t s,
        int ld = 0, int ld_scale = 0, int groups = 1) {
    out = Fp8xMat{};
    if (!slab.base || !raw_w || !raw_scale || !fp8x_shape_supported(rows, cols, groups))
        return cudaErrorInvalidValue;

    const int kt = fp8x_tile_kt(cols);
    const int n_tiles_n = rows / 8;
    const int n_tiles_k = cols / kt;
    const size_t tiles_bytes = size_t(n_tiles_n) * size_t(n_tiles_k) * fp8x_tile_bytes(kt);
    const size_t tiles_step  = fp8x_align_up(tiles_bytes);
    if (slab.tiles_used + tiles_step > slab.tiles_cap) return cudaErrorMemoryAllocation;

    uint8_t* dst_tiles = slab.base + slab.tiles_used;
    cudaError_t e = detail::launch_encode_raw(
        raw_w, rows, cols, ld, dst_tiles, slab.d_ovf_cnt, slab.ovf_base, slab.ovf_cap, s);
    if (e != cudaSuccess) return e;

    slab.tiles_used += tiles_step;
    slab.mat_count  += 1;

    out.tiles     = dst_tiles;
    out.ovf       = slab.ovf_base;
    out.ovf_off   = slab.d_ovf_cnt;
    out.scale     = raw_scale;
    out.rows      = rows;
    out.cols      = cols;
    out.n_tiles_n = n_tiles_n;
    out.n_tiles_k = n_tiles_k;
    out.bytes     = tiles_bytes;
    out.ld_scale  = ld_scale;
    out.groups    = groups;
    out.kt        = kt;
    out.ovf_tiles = 0;
    out.owns_mem  = false;
    return cudaSuccess;
}

// Single stream sync after encoding all matrices; verifies overflow pool did not exceed capacity.
inline cudaError_t fp8x_slab_finalize(Fp8xSlab& slab, cudaStream_t s) {
    if (!slab.base || !slab.d_ovf_cnt) return cudaErrorInvalidValue;
    uint32_t used = 0u;
    cudaError_t e = cudaMemcpyAsync(&used, slab.d_ovf_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    slab.ovf_used = used;
    if (used > slab.ovf_cap) return cudaErrorMemoryAllocation;
    return cudaSuccess;
}

inline void fp8x_slab_free(Fp8xSlab& slab) {
    if (slab.base) cudaFree(slab.base);
    slab = Fp8xSlab{};
}

// ----------------------------------------------------------------------------
// Public API: Fused FP8X GEMV (BF16-out, F32-out, Grouped wo_a, Explicit Split-K)
// ----------------------------------------------------------------------------
inline cudaError_t fp8x_gemm_bf16_out(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8xMat& w, __nv_bfloat16* y, int M,
        float* f32_scratch, size_t f32_cap, cudaStream_t s,
        const int32_t* skip_start_pos = nullptr, int skip_max_sp = -1) {
    return detail::dispatch_gemm_impl<__nv_bfloat16>(
        act_fp8, act_scale, w, y, M, f32_scratch, f32_cap, s,
        0, 0, skip_start_pos, skip_max_sp);
}

inline cudaError_t fp8x_gemm_f32_out(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8xMat& w, float* y, int M,
        float* f32_scratch, size_t f32_cap, cudaStream_t s,
        const int32_t* skip_start_pos = nullptr, int skip_max_sp = -1) {
    return detail::dispatch_gemm_impl<float>(
        act_fp8, act_scale, w, y, M, f32_scratch, f32_cap, s,
        0, 0, skip_start_pos, skip_max_sp);
}

inline cudaError_t fp8x_grouped_woa_bf16_out(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8xMat& w, __nv_bfloat16* y, int M, int g_local,
        float* f32_scratch, size_t f32_cap, cudaStream_t s) {
    return detail::dispatch_gemm_impl<__nv_bfloat16>(
        act_fp8, act_scale, w, y, M, f32_scratch, f32_cap, s,
        g_local, 0, nullptr, -1);
}

// Explicit inter-CTA Split-K over f32_scratch (grid_sk >= 1; KT=128).
inline cudaError_t fp8x_gemm_bf16_out_splitk(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8xMat& w, __nv_bfloat16* y, int M, int grid_sk,
        float* f32_scratch, size_t f32_cap, cudaStream_t s,
        int g_local = 0) {
    return detail::dispatch_gemm_impl<__nv_bfloat16>(
        act_fp8, act_scale, w, y, M, f32_scratch, f32_cap, s,
        g_local, grid_sk, nullptr, -1);
}

inline cudaError_t fp8x_gemm_f32_out_splitk(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8xMat& w, float* y, int M, int grid_sk,
        float* f32_scratch, size_t f32_cap, cudaStream_t s,
        int g_local = 0) {
    return detail::dispatch_gemm_impl<float>(
        act_fp8, act_scale, w, y, M, f32_scratch, f32_cap, s,
        g_local, grid_sk, nullptr, -1);
}

} // namespace v2_fp8x
