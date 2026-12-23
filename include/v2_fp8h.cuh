#pragma once
// ============================================================================
// ALDRISE DSV41 V2 — Wave 66: FP8H-P2144 Lossless Warp-Decoded FP8 Weight Codec
// Isolated drop-in header: `wave66_fp8_huff/v2_fp8h.cuh`
//
// Format overview (100% bit-exact lossless E4M3 weight compression, ~6.73 b/w):
//   Per-matrix adaptive 7-exponent codebook `lut7` (7 x 4b = 28b packed in 1 u32
//   kernel argument -> 0 B VRAM overhead, auto-selected by 1-CTA strided sample):
//     Codebook prefix code on 4-bit exponent e = (byte >> 3) & 0xF:
//       rank 0 (p1=0, p0=0)                   -> 2 bits  (~31%)
//       rank 1 (p1=0, p0=1)                   -> 2 bits  (~24.5%)
//       rank 2 (p1=1, p0=0, b1=0)             -> 3 bits  (~16%)
//       rank 3 (p1=1, p0=0, b1=1)             -> 3 bits  (~14%)
//       rank 4 (p1=1, p0=1, b1=0, b2=0)       -> 4 bits  (~7%)
//       rank 5 (p1=1, p0=1, b1=0, b2=1)       -> 4 bits  (~3.5%)
//       rank 6 (p1=1, p0=1, b1=1, b2=0)       -> 4 bits  (~1.8%)
//       other  (p1=1, p0=1, b1=1, b2=1 + e4)  -> 8 bits  (~2.6%, verbatim 4b e)
//
//   Split-plane layout (SK-independent, 0 overflow pool, 0 tile SMEM, 0 syncwarp):
//     - KT=128 (cols % 128 == 0, 8x128 = 1024 weights/tile):
//         * base[tile] (768 B = 192 u32 = 24 x 32B sectors, 100% aligned):
//             words   0..127 (512 B): 4-bit sign+mantissa (uint4/lane, MMA order)
//             words 128..191 (256 B): p0, p1 base planes  (uint2/lane)
//         * grp_desc[tile/4] (uint2 = 8 B / 4 tiles = 2 B/tile):
//             .x = base u32 offset in tail buffer
//             .y = 4 x uint8_t per-tile tail lengths in u32 words (0..255 = 0..1020B,
//                  covers 100% adversarial worst-case 768B tail!)
//         * tail (4B-aligned self-describing packed bitstream, ~88 B/tile typical):
//             [b1 bits (popc(p1))] [b2 bits (popc(p1&p0))] [esc 4b nibbles]
//             Offsets of b1/b2 derived directly from warp_scan(__popc(p1), __popc(p1&p0))
//             and scattered branchlessly via Warren parallel-prefix pdep32!
//     - KT=64 (cols % 128 == 64, e.g. TP4 shared_w2 K=576, 8x64 = 512 weights/tile):
//         * base[tile] (384 B = 96 u32 = 12 x 32B sectors, 100% aligned):
//             words  0..63 (256 B): 4-bit sign+mantissa (uint2/lane, MMA order)
//             words 64..95 (128 B): p0 (lo16) | p1 (hi16) (uint32_t/lane)
//         * grp_desc[tile/4] (2 B/tile) + tail (~44 B/tile, pdep16 4-stage!)
//
//   Guarantees:
//     - 100% lossless round-trip (0 byte diffs on arbitrary inputs incl. random/all-esc)
//     - 0-ULP bit-exact parity vs production aldrise_dsv41::Fp8GemmWorkspace (M=1..64)
//     - STACK:0, LOCAL:0 across all kernels (sm_121a GB10)
//     - Single-pass zero-scratch GPU slab encoder (~16-25 ms for 40L / 248 mats)
// ============================================================================

#include <cuda_runtime.h>
#include "v2_direct_tx.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace v2_fp8h {

static constexpr int    BASE128_U32     = 192; // 768 B = 24 x 32B sectors (512B sm + 256B p01)
static constexpr int    BASE128_BYTES   = BASE128_U32 * 4;
static constexpr int    BASE64_U32      = 96;  // 384 B = 12 x 32B sectors (256B sm + 128B p01)
static constexpr int    BASE64_BYTES    = BASE64_U32 * 4;
static constexpr int    TAIL128_MAX_U32 = 192; // worst-case 100%-escape: 128B+128B+512B = 768B
static constexpr int    TAIL64_MAX_U32  = 96;  // worst-case 100%-escape:  64B+ 64B+256B = 384B
static constexpr int    TAIL_GUARD_U32  = 16;  // 64B zero guard for branchless funnelshift pairs
static constexpr size_t ALIGN_BYTES     = 256;

inline bool fp8h_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W66_FP8H");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

inline bool fp8h_sa_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W69_FP8H_SA");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

inline bool fp8h_evict_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W69_FP8H_EVICT");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

// Wave 73-r19/r21 (Cut A): Multi-column 1-barrier triple-buffered SMEM-A + ldmatrix.x4
// dense attention GEMMs (0 = off [default], 1 = FP8H SMEM-A BN=64, 2 = Raw FP8 SMEM-A BN=64).
inline int w73_dense_smema_mode() {
    static const int mode = []() {
        const char* e = std::getenv("DSV41_W73_DENSE_SMEMA");
        return (e && *e) ? std::max(0, std::min(2, std::atoi(e))) : 0;
    }();
    return mode;
}

inline int w73_dense_smema_min_m() {
    static const int lim = []() {
        const char* e = std::getenv("DSV41_W73_DENSE_SMEMA_MIN_M");
        return (e && *e) ? std::max(1, std::min(64, std::atoi(e))) : 17;
    }();
    return lim;
}

// Wave 73-r27: optional lower M threshold for large-K dense projections (K>=4096:
// wqkv_a K=5120 & wo_a K=4096) where raw SMEM-A + WOA_FUSE_Q beats FP8H even at M=1..8
// while wq_b (K=1280) & wo_b (K=2048) keep 6.73 b/w FP8H below SMEMA_MIN_M=9. 0-ULP exact.
inline int w73_dense_smema_largek_min_m() {
    static const int lim = []() {
        const char* e = std::getenv("DSV41_W73_DENSE_SMEMA_LARGEK_MIN_M");
        return (e && *e) ? std::max(0, std::min(64, std::atoi(e))) : 0;
    }();
    return lim;
}

inline int w73_dense_smema_gsk() {
    static const int g = []() {
        const char* e = std::getenv("DSV41_W73_DENSE_SMEMA_GSK");
        return (e && *e) ? std::max(0, std::min(8, std::atoi(e))) : 0;
    }();
    return g;
}

// Wave 73-r30 (Cut 2): 48-SM wave-balanced 2-phase Stream-K for Raw FP8 SMEM-A
// (wqkv_a, wq_b, wo_a, wo_b at M=1..64; eliminates 1.33x-1.71x tail wave stalls!).
// 0 = off (default), 1 = 3*SMs (144 CTAs on GB10), 2 = 2*SMs (96 CTAs), 3 = 4*SMs (192 CTAs),
// 4..1024 = explicit CTA count G.
inline int w73_dense_smema_streamk_mode() {
    static const int m = []() {
        const char* e = std::getenv("DSV41_W73_DENSE_SMEMA_STREAMK");
        return (e && *e) ? std::max(0, std::min(1024, std::atoi(e))) : 0;
    }();
    return m;
}
// Wave 73-r34 (Cut B): Stream-K extensions bitmask (default 0):
//   bit 0 (1): unlock shallow-K wq_b (K=1280, n_tiles_k>=8; kills 128-on-48 1.33x tail on GB10)
//   bit 1 (2): unlock OutT=float single-group (shared_w13 1152x5120 -> kills 18-CTA gsk=4 1.50x tail)
//   bit 2 (4): prefer MaxShared carveout on Stream-K SMEM-A (locks 3 CTAs/SM at BM=48 19.5 KiB!)
inline int w73_dense_smema_streamk_ext() {
    static const int m = []() {
        const char* e = std::getenv("DSV41_W73_STREAMK_EXT");
        return (e && *e) ? std::max(0, std::atoi(e)) : 0;
    }();
    return m;
}
// Wave 73-r36 (Cut 1): High-SK FP8H-P2144 schedules for M=9..16 (HI=true):
//   wo_b (K=2048): SK=4,NS=4 -> SK=16,NS=1 (+15.3%, 0 spills, 0-ULP)
//   wo_a (K=4096): SK=8,NS=4 -> SK=16,NS=2 (+16.2%, 0 spills, 0-ULP)
//   wqkv_a/wq_b:   honor evict_first W_HINT=2 on HI=true.
inline bool w73_fp8h_hi_sk16_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W73_FP8H_HI_SK16");
        return e && *e && std::atoi(e) != 0;
    }();
    return on;
}
// Wave 73-r36 (Cut 1b): Optional per-matrix max M to keep wq_b (K=1280, NSTEPS=1)
// on 6.6 b/w FP8H even when DENSE_SMEMA=2 is active for other projections (default 0 = off).
inline int w73_wqb_fp8h_max_m() {
    static const int lim = []() {
        const char* e = std::getenv("DSV41_W73_WQB_FP8H_MAX_M");
        return (e && *e) ? std::max(0, std::min(64, std::atoi(e))) : 0;
    }();
    return lim;
}
// Wave 73-r42: Fast FP8H P2144 path inside fp8h_grouped_woa_fp8_out for K==4096, M<=16
// (default 0 = off; 1.72x faster than FP8H SMEM-A at M=1..8 and unlocks LARGEK_MIN_M=9
// to recover 6.6 b/w FP8H DRAM savings on wqkv_a + wo_a + shared_w13; 0-BIT exact).
inline bool w73_fp8h_woa_p2144_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_W73_FP8H_WOA_P2144");
        return e && *e && std::atoi(e) != 0;
    }();
    return on;
}

// ----------------------------------------------------------------------------
// Core Matrix & Single-Slab Descriptors
// ----------------------------------------------------------------------------
struct Fp8hMat {
    const uint32_t* base      = nullptr; // [n_tiles * base_u32], 256B-aligned
    const uint2*    grp       = nullptr; // [(n_tiles + 3) / 4] group descriptors, 256B-aligned
    const uint32_t* tail      = nullptr; // Tail bitstream base (matrix-local or slab-shared)
    const uint32_t* d_lut7    = nullptr; // Optional device lut7 pointer (used by encode; host lut7 cached below)
    const uint8_t*  scale     = nullptr; // UE8M0 [ceil(rows/32), ceil(cols/32)] (borrowed)
    uint32_t lut7      = 0u;             // 7 x 4-bit top exponent codebook in bits [0..27]
    int rows           = 0;              // Total output rows (= groups * Ng for grouped wo_a)
    int cols           = 0;              // Input K per group (divisible by 128 or 64)
    int n_tiles_n      = 0;              // rows / 8
    int n_tiles_k      = 0;              // cols / kt
    size_t bytes       = 0;              // Actual compressed payload (base + grp + tail)
    size_t tail_words  = 0;              // Actual tail uint32_t words (standalone encode)
    int ld_scale       = 0;              // Scale row pitch in bytes (0 => cols / 32)
    int groups         = 1;              // 1 for dense GEMM, g_local (2..8) for grouped wo_a
    int kt             = 128;            // 128 or 64
    bool owns_mem      = false;          // True if `base` owns single cudaMalloc [base|grp|tail]

    __host__ __device__ bool valid() const {
        return base != nullptr && grp != nullptr && tail != nullptr && scale != nullptr &&
               rows > 0 && cols > 0 && n_tiles_n > 0 && n_tiles_k > 0 &&
               (kt == 128 || kt == 64);
    }
};

struct Fp8hSlab {
    uint8_t*  base            = nullptr; // Single contiguous cudaMalloc for all layers
    size_t    total_bytes     = 0;
    size_t    base_cap        = 0;       // Aligned byte capacity for base planes
    size_t    base_used       = 0;       // Bump cursor in base region (ALIGN_BYTES-aligned)
    size_t    grp_cap         = 0;       // Aligned byte capacity for group descriptors
    size_t    grp_used        = 0;       // Bump cursor in grp region (ALIGN_BYTES-aligned)
    uint32_t* tail_base       = nullptr; // Shared tail pool at base + base_cap + grp_cap
    uint32_t* d_tail_cursor   = nullptr; // Device atomic uint32_t tail word cursor
    uint32_t* d_lut7_buf      = nullptr; // Device lut7 array [lut7_cap] (1 u32 per mat)
    uint32_t  tail_cap_u32    = 0;       // Usable tail capacity in u32 (excl. TAIL_GUARD_U32)
    uint32_t  tail_used_u32   = 0;       // Populated on fp8h_slab_finalize()
    int       lut7_cap        = 0;
    int       mat_count       = 0;
};

// ----------------------------------------------------------------------------
// Host Sizing Helpers
// ----------------------------------------------------------------------------
__host__ __device__ inline size_t fp8h_align_up(size_t n, size_t a = ALIGN_BYTES) {
    return (n + (a - 1)) & ~(a - 1);
}

__host__ __device__ inline int fp8h_tile_kt(int cols) {
    if (cols > 0 && (cols % 128) == 0) return 128;
    if (cols > 0 && (cols % 64)  == 0) return 64;
    return 0;
}

__host__ __device__ inline bool fp8h_shape_supported(int rows, int cols, int groups = 1) {
    if (rows <= 0 || cols <= 0 || groups <= 0 || (rows % groups) != 0) return false;
    const int ng = rows / groups;
    return (ng % 8) == 0 && (rows % 32) == 0 && fp8h_tile_kt(cols) != 0;
}

__host__ __device__ inline size_t fp8h_num_tiles(int rows, int cols) {
    const int kt = fp8h_tile_kt(cols);
    if (kt == 0 || rows <= 0 || (rows % 8) != 0) return 0;
    return size_t(rows / 8) * size_t(cols / kt);
}

__host__ __device__ inline size_t fp8h_base_bytes(int rows, int cols) {
    const int kt = fp8h_tile_kt(cols);
    if (kt == 0 || rows <= 0 || (rows % 8) != 0) return 0;
    return fp8h_num_tiles(rows, cols) * size_t(kt == 128 ? BASE128_BYTES : BASE64_BYTES);
}

__host__ __device__ inline size_t fp8h_grp_bytes(int rows, int cols) {
    const size_t nt = fp8h_num_tiles(rows, cols);
    return ((nt + 3) / 4) * sizeof(uint2);
}

__host__ __device__ inline size_t fp8h_tail_max_u32(int rows, int cols) {
    const int kt = fp8h_tile_kt(cols);
    if (kt == 0) return 0;
    return fp8h_num_tiles(rows, cols) * size_t(kt == 128 ? TAIL128_MAX_U32 : TAIL64_MAX_U32);
}

// Reusable scratch bytes for standalone fp8h_encode_mat() (covers 100%-adversarial worst case).
inline size_t fp8h_encode_scratch_bytes(int rows, int cols) {
    const size_t bb = fp8h_align_up(fp8h_base_bytes(rows, cols));
    const size_t gb = fp8h_align_up(fp8h_grp_bytes(rows, cols));
    const size_t tb = fp8h_align_up((fp8h_tail_max_u32(rows, cols) + TAIL_GUARD_U32) * sizeof(uint32_t));
    return ALIGN_BYTES + bb + gb + tb; // first 256B holds [cursor, lut7]
}

// ----------------------------------------------------------------------------
// Device Primitives (100% branchless pdep32/pdep16 + PRMT 8-entry LUT)
// ----------------------------------------------------------------------------
namespace detail {

struct Frag8 { uint4 lo, hi; };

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

__device__ __forceinline__ void make_lut_words(uint32_t lut7, uint32_t& lut_lo, uint32_t& lut_hi) {
    lut_lo = (((lut7 >>  0) & 0xFu) <<  3) |
             (((lut7 >>  4) & 0xFu) << 11) |
             (((lut7 >>  8) & 0xFu) << 19) |
             (((lut7 >> 12) & 0xFu) << 27);
    lut_hi = (((lut7 >> 16) & 0xFu) <<  3) |
             (((lut7 >> 20) & 0xFu) << 11) |
             (((lut7 >> 24) & 0xFu) << 19); // slot 7 stays 0 for escape OR-in
}

// Hacker's Delight expand (PDEP) for 32-bit masks (5 parallel-prefix stages, 0 branches, 0 SMEM)
__device__ __forceinline__ uint32_t pdep32_hd(uint32_t x, uint32_t m) {
    uint32_t mv0, mv1, mv2, mv3, mv4;
    const uint32_t m0 = m;
    uint32_t mk = ~m << 1;

    uint32_t mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp ^= mp << 16;
    mv0 = mp & m; m = (m ^ mv0) | (mv0 >> 1); mk &= ~mp;

    mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp ^= mp << 16;
    mv1 = mp & m; m = (m ^ mv1) | (mv1 >> 2); mk &= ~mp;

    mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp ^= mp << 16;
    mv2 = mp & m; m = (m ^ mv2) | (mv2 >> 4); mk &= ~mp;

    mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp ^= mp << 16;
    mv3 = mp & m; m = (m ^ mv3) | (mv3 >> 8); mk &= ~mp;

    mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp ^= mp << 16;
    mv4 = mp & m;

    x = (x & ~mv4) | ((x << 16) & mv4);
    x = (x & ~mv3) | ((x <<  8) & mv3);
    x = (x & ~mv2) | ((x <<  4) & mv2);
    x = (x & ~mv1) | ((x <<  2) & mv1);
    x = (x & ~mv0) | ((x <<  1) & mv0);
    return x & m0;
}

// 16-bit PDEP for KT=64 (4 parallel-prefix stages -> 20% fewer ops!)
__device__ __forceinline__ uint32_t pdep16_hd(uint32_t x, uint32_t m) {
    m &= 0xFFFFu;
    const uint32_t m0 = m;
    uint32_t mk = (~m << 1) & 0xFFFFu;
    uint32_t mv0, mv1, mv2, mv3;

    uint32_t mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp &= 0xFFFFu;
    mv0 = mp & m; m = (m ^ mv0) | (mv0 >> 1); mk &= ~mp;

    mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp &= 0xFFFFu;
    mv1 = mp & m; m = (m ^ mv1) | (mv1 >> 2); mk &= ~mp;

    mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp &= 0xFFFFu;
    mv2 = mp & m; m = (m ^ mv2) | (mv2 >> 4); mk &= ~mp;

    mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp &= 0xFFFFu;
    mv3 = mp & m;

    x = (x & ~mv3) | ((x << 8) & mv3);
    x = (x & ~mv2) | ((x << 4) & mv2);
    x = (x & ~mv1) | ((x << 2) & mv1);
    x = (x & ~mv0) | ((x << 1) & mv0);
    return x & m0;
}

// Zero-carry 4-bit scatter + single PRMT (__byte_perm) 8-entry LUT lookup
__device__ __forceinline__ uint32_t expand_lut8_x4(
        uint32_t lut_lo, uint32_t lut_hi, uint32_t m0, uint32_t m1, uint32_t m2) {
    const uint32_t w0 = (((m0 & 0xFu) * 0x01020408u) & 0x08080808u) >> 3;
    const uint32_t w1 = (((m1 & 0xFu) * 0x01020408u) & 0x08080808u) >> 2;
    const uint32_t w2 = (((m2 & 0xFu) * 0x01020408u) & 0x08080808u) >> 1;
    const uint32_t w  = w0 | w1 | w2;
    const uint32_t s  = (w & 0x00070007u) | ((w & 0x07000700u) >> 4);
    const uint32_t sel = (s & 0xFFu) | ((s >> 8) & 0xFF00u);
    return __byte_perm(lut_lo, lut_hi, sel);
}

// Branchless unaligned 32-bit / 4-bit readers (safe with TAIL_GUARD_U32 zero guard)
__device__ __forceinline__ uint32_t read_bits32(const uint32_t* base, int bit_off) {
    const int wi = bit_off >> 5;
    return __funnelshift_r(__ldg(base + wi), __ldg(base + wi + 1), uint32_t(bit_off & 31));
}

__device__ __forceinline__ uint32_t read_nib4(const uint32_t* base, int bit_off) {
    return read_bits32(base, bit_off) & 0xFu;
}

__device__ __forceinline__ void smem_put_bits(uint32_t* st, int bit_pos, uint32_t val, int nbits) {
    if (nbits <= 0) return;
    if (nbits < 32) val &= (1u << nbits) - 1u;
    const int wi = bit_pos >> 5;
    const int sh = bit_pos & 31;
    atomicOr(&st[wi], val << sh);
    if (sh > 0 && sh + nbits > 32) {
        atomicOr(&st[wi + 1], val >> (32 - sh));
    }
}

__device__ __forceinline__ void warp_scan_exc2(
        int n1, int n2, int lane, int& o1, int& t1, int& o2, int& t2) {
    uint32_t s = uint32_t(n1) | (uint32_t(n2) << 16);
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t u = __shfl_up_sync(0xffffffffu, s, o);
        if (lane >= o) s += u;
    }
    const uint32_t tot = __shfl_sync(0xffffffffu, s, 31);
    t1 = int(tot & 0xFFFFu);
    t2 = int(tot >> 16);
    o1 = int(s & 0xFFFFu) - n1;
    o2 = int(s >> 16) - n2;
}

__device__ __forceinline__ int warp_scan_exc(int v, int lane, int& total) {
    int s = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, s, o);
        if (lane >= o) s += u;
    }
    total = __shfl_sync(0xffffffffu, s, 31);
    return s - v;
}

template <int W_HINT>
__device__ __forceinline__ uint4 load_v4_stream(const uint32_t* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
    if constexpr (W_HINT == 2) {
        uint64_t pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    } else if constexpr (W_HINT == 1) {
        asm volatile("ld.global.cs.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    }
#else
    v = __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
    return v;
}

template <int W_HINT>
__device__ __forceinline__ uint2 load_v2_stream(const uint32_t* ptr) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
    if constexpr (W_HINT == 2) {
        uint64_t pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    } else if constexpr (W_HINT == 1) {
        asm volatile("ld.global.cs.nc.L2::256B.v2.u32 {%0,%1}, [%2];"
            : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
            : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    }
#else
    v = __ldcs(reinterpret_cast<const uint2*>(ptr));
#endif
    return v;
}

template <int W_HINT>
__device__ __forceinline__ uint32_t load_u32_stream(const uint32_t* ptr) {
    return __ldcs(ptr);
}

__device__ __forceinline__ Frag8 load_v8_stream_raw(const uint32_t* ptr) {
    Frag8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w) : "l"(ptr));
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

// Inline helper: decode 1 8x128 FP8H-P2144 tile directly into registers b0[4], b4[4]
__device__ __forceinline__ void decode_tile_k128(
        uint4 sm_v, uint2 p01, uint2 gd, int tile_sub,
        const uint32_t* __restrict__ tail_u32,
        uint32_t lut_lo, uint32_t lut_hi, int lane,
        uint32_t b0_out[4], uint32_t b4_out[4]) {
    const uint32_t p0 = p01.x, p1 = p01.y;
    const uint32_t m2 = p1 & p0;
    const uint32_t lens = gd.y;
    const uint32_t w_off = gd.x + (tile_sub > 0 ? (lens & 0xFFu) : 0u)
                                + (tile_sub > 1 ? ((lens >> 8) & 0xFFu) : 0u)
                                + (tile_sub > 2 ? ((lens >> 16) & 0xFFu) : 0u);
    const uint32_t* tp = tail_u32 + w_off;

    int o1, t1, o2, t2, tot_e;
    warp_scan_exc2(__popc(p1), __popc(m2), lane, o1, t1, o2, t2);
    const uint32_t b1 = pdep32_hd(read_bits32(tp, o1), p1);
    const uint32_t b2 = pdep32_hd(read_bits32(tp, t1 + o2), m2);
    uint32_t esc_mask = m2 & b1 & b2;
    const int off_e = warp_scan_exc(__popc(esc_mask), lane, tot_e);

    const uint32_t idx0 = (m2 & b2) | (~m2 & ((p1 & b1) | (~p1 & p0)));
    const uint32_t idx1 = (m2 & b1) | (~m2 & p1);
    const uint32_t idx2 = m2;

    const uint32_t sm_a[4] = {sm_v.x, sm_v.y, sm_v.z, sm_v.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t b0s, b4s;
        unpack_sm8(sm_a[j], b0s, b4s);
        b0_out[j] = b0s | expand_lut8_x4(lut_lo, lut_hi, idx0 >> (j * 8),     idx1 >> (j * 8),     idx2 >> (j * 8));
        b4_out[j] = b4s | expand_lut8_x4(lut_lo, lut_hi, idx0 >> (j * 8 + 4), idx1 >> (j * 8 + 4), idx2 >> (j * 8 + 4));
    }
    if (esc_mask) {
        int epos = t1 + t2 + off_e * 4;
        while (esc_mask) {
            const int k = __ffs(esc_mask) - 1;
            esc_mask &= esc_mask - 1;
            const uint32_t re = read_nib4(tp, epos) << ((k & 3) * 8 + 3);
            epos += 4;
            const int j = k >> 3;
            if (k & 4) {
                if (j == 0) b4_out[0] |= re;
                else if (j == 1) b4_out[1] |= re;
                else if (j == 2) b4_out[2] |= re;
                else b4_out[3] |= re;
            } else {
                if (j == 0) b0_out[0] |= re;
                else if (j == 1) b0_out[1] |= re;
                else if (j == 2) b0_out[2] |= re;
                else b0_out[3] |= re;
            }
        }
    }
}

// Inline helper: decode 1 8x64 FP8H-P2144 tile directly into registers b0[2], b4[2]
__device__ __forceinline__ void decode_tile_k64(
        uint2 sm_v, uint32_t p01, uint2 gd, int tile_sub,
        const uint32_t* __restrict__ tail_u32,
        uint32_t lut_lo, uint32_t lut_hi, int lane,
        uint32_t b0_out[2], uint32_t b4_out[2]) {
    const uint32_t p0 = p01 & 0xFFFFu;
    const uint32_t p1 = p01 >> 16;
    const uint32_t m2 = p1 & p0;
    const uint32_t lens = gd.y;
    const uint32_t w_off = gd.x + (tile_sub > 0 ? (lens & 0xFFu) : 0u)
                                + (tile_sub > 1 ? ((lens >> 8) & 0xFFu) : 0u)
                                + (tile_sub > 2 ? ((lens >> 16) & 0xFFu) : 0u);
    const uint32_t* tp = tail_u32 + w_off;

    int o1, t1, o2, t2, tot_e;
    warp_scan_exc2(__popc(p1), __popc(m2), lane, o1, t1, o2, t2);
    const uint32_t b1 = pdep16_hd(read_bits32(tp, o1), p1);
    const uint32_t b2 = pdep16_hd(read_bits32(tp, t1 + o2), m2);
    uint32_t esc_mask = m2 & b1 & b2;
    const int off_e = warp_scan_exc(__popc(esc_mask), lane, tot_e);

    const uint32_t idx0 = (m2 & b2) | (~m2 & ((p1 & b1) | (~p1 & p0)));
    const uint32_t idx1 = (m2 & b1) | (~m2 & p1);
    const uint32_t idx2 = m2;

    const uint32_t sm_a[2] = {sm_v.x, sm_v.y};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t b0s, b4s;
        unpack_sm8(sm_a[j], b0s, b4s);
        b0_out[j] = b0s | expand_lut8_x4(lut_lo, lut_hi, idx0 >> (j * 8),     idx1 >> (j * 8),     idx2 >> (j * 8));
        b4_out[j] = b4s | expand_lut8_x4(lut_lo, lut_hi, idx0 >> (j * 8 + 4), idx1 >> (j * 8 + 4), idx2 >> (j * 8 + 4));
    }
    if (esc_mask) {
        int epos = t1 + t2 + off_e * 4;
        while (esc_mask) {
            const int k = __ffs(esc_mask) - 1;
            esc_mask &= esc_mask - 1;
            const uint32_t re = read_nib4(tp, epos) << ((k & 3) * 8 + 3);
            epos += 4;
            if (k & 4) {
                if (k & 8) b4_out[1] |= re;
                else       b4_out[0] |= re;
            } else {
                if (k & 8) b0_out[1] |= re;
                else       b0_out[0] |= re;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 1-CTA Strided Exponent Histogram Sampler -> optimal lut7 (0 host sync!)
// Samples 64 evenly distributed rows x up to 1024 cols (~64 KB) per matrix.
// Guarantee: all 7 entries of lut7 are strictly distinct values in [0..15].
// ----------------------------------------------------------------------------
static __global__ void sample_lut7_kernel(
        const uint8_t* __restrict__ B, int rows, int cols, int ldb,
        uint32_t* __restrict__ d_lut7) {
    __shared__ uint32_t s_hist[8][16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    if (tid < 128) s_hist[tid >> 4][tid & 15] = 0u;
    __syncthreads();

    const int r_samples = rows < 64 ? rows : 64;
    const int c_u32 = cols >> 2;
    const int c_step = (c_u32 > 256) ? (c_u32 / 256) : 1;
    const int c_per_row = (c_u32 + c_step - 1) / c_step;
    const int n_work = r_samples * c_per_row;

    uint32_t* wh = s_hist[warp];
    for (int idx = tid; idx < n_work; idx += blockDim.x) {
        const int ri = idx / c_per_row;
        const int ci = idx - ri * c_per_row;
        const int row = (rows <= 64) ? ri : int((size_t(ri) * size_t(rows - 1)) / 63u);
        const int col = ci * c_step * 4;
        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(B + size_t(row) * ldb + col));
        atomicAdd(&wh[(w >>  3) & 0xFu], 1u);
        atomicAdd(&wh[(w >> 11) & 0xFu], 1u);
        atomicAdd(&wh[(w >> 19) & 0xFu], 1u);
        atomicAdd(&wh[(w >> 27) & 0xFu], 1u);
    }
    __syncthreads();

    if (tid < 16) {
        uint32_t sum = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_hist[w][tid];
        s_hist[0][tid] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        int ord[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) ord[i] = i;
        for (int i = 0; i < 7; ++i) {
            int best = i;
            for (int j = i + 1; j < 16; ++j) {
                const uint32_t hj = s_hist[0][ord[j]], hb = s_hist[0][ord[best]];
                if (hj > hb || (hj == hb && ord[j] > ord[best])) best = j;
            }
            const int tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
        }
        uint32_t lut7 = 0u;
        #pragma unroll
        for (int i = 0; i < 7; ++i) lut7 |= uint32_t(ord[i]) << (i * 4);
        *d_lut7 = lut7;
    }
}

__device__ __forceinline__ int lut7_rank(uint32_t lut7, uint32_t e) {
    if (e == ((lut7 >>  0) & 0xFu)) return 0;
    if (e == ((lut7 >>  4) & 0xFu)) return 1;
    if (e == ((lut7 >>  8) & 0xFu)) return 2;
    if (e == ((lut7 >> 12) & 0xFu)) return 3;
    if (e == ((lut7 >> 16) & 0xFu)) return 4;
    if (e == ((lut7 >> 20) & 0xFu)) return 5;
    if (e == ((lut7 >> 24) & 0xFu)) return 6;
    return 7;
}

// ----------------------------------------------------------------------------
// Single-Pass GPU Encoders (4 warps = 1 grp_desc group per CTA, 0 scratch!)
// ----------------------------------------------------------------------------
static __global__ void encode_p2144_k128_kernel(
        const uint8_t* __restrict__ B, int ldb,
        int n_tiles_n, int n_tiles_k,
        const uint32_t* __restrict__ d_lut7,
        uint32_t* __restrict__ base_u32,
        uint2* __restrict__ grp_u2,
        uint32_t* __restrict__ tail_u32,
        uint32_t* __restrict__ d_tail_cursor,
        uint32_t tail_cap_u32) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5; // 0..3
    const size_t grp_idx = size_t(blockIdx.x);
    const size_t total_tiles = size_t(n_tiles_n) * size_t(n_tiles_k);
    const size_t tile_idx = grp_idx * 4u + size_t(warp);
    const bool valid = (tile_idx < total_tiles);

    __shared__ uint32_t s_nw[4];
    __shared__ uint32_t s_off_w[4];
    __shared__ uint32_t s_base_w;
    __shared__ uint32_t s_tail[4][TAIL128_MAX_U32];

    uint32_t my_b1 = 0u, my_b2 = 0u;
    uint32_t esc0 = 0u, esc1 = 0u, esc2 = 0u, esc3 = 0u;
    int nb1 = 0, nb2 = 0, ne = 0;
    int o1 = 0, t1 = 0, o2 = 0, t2 = 0, off_e = 0, te = 0;
    int n_words = 0;

    if (valid) {
        const uint32_t lut7 = __ldg(d_lut7);
        const int col_blk = int(tile_idx / size_t(n_tiles_k));
        const int kt      = int(tile_idx - size_t(col_blk) * size_t(n_tiles_k));
        const int r = lane >> 2, t = lane & 3;
        const uint8_t* row_p = B + size_t(col_blk * 8 + r) * size_t(ldb) + size_t(kt) * 128;

        const Frag8 raw = load_v8_stream_raw(reinterpret_cast<const uint32_t*>(row_p + t * 32));
        unsigned b_lo[4] = {raw.lo.x, raw.lo.y, raw.lo.z, raw.lo.w};
        unsigned b_hi[4] = {raw.hi.x, raw.hi.y, raw.hi.z, raw.hi.w};
        transpose4x4(b_lo, t);
        transpose4x4(b_hi, t);

        uint32_t sm_arr[4];
        uint32_t p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t b0 = b_lo[j], b4 = b_hi[j];
            sm_arr[j] = pack_sm8(b0, b4);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t byte = (((k < 4) ? b0 : b4) >> ((k & 3) * 8)) & 0xFFu;
                const uint32_t e = (byte >> 3) & 0xFu;
                const int rke = lut7_rank(lut7, e);
                const uint32_t bp = 1u << (j * 8 + k);
                if (rke == 0) {
                } else if (rke == 1) {
                    p0 |= bp;
                } else if (rke == 2) {
                    p1 |= bp; nb1++;
                } else if (rke == 3) {
                    p1 |= bp; my_b1 |= 1u << nb1; nb1++;
                } else if (rke == 4) {
                    p1 |= bp; p0 |= bp; nb1++; nb2++;
                } else if (rke == 5) {
                    p1 |= bp; p0 |= bp; my_b2 |= 1u << nb2; nb1++; nb2++;
                } else if (rke == 6) {
                    p1 |= bp; p0 |= bp; my_b1 |= 1u << nb1; nb1++; nb2++;
                } else {
                    p1 |= bp; p0 |= bp; my_b1 |= 1u << nb1; my_b2 |= 1u << nb2;
                    nb1++; nb2++;
                    const uint32_t nib = e << ((ne & 7) * 4);
                    const int ew = ne >> 3;
                    if (ew == 0) esc0 |= nib;
                    else if (ew == 1) esc1 |= nib;
                    else if (ew == 2) esc2 |= nib;
                    else esc3 |= nib;
                    ne++;
                }
            }
        }
        uint32_t* tb = base_u32 + tile_idx * size_t(BASE128_U32);
        *reinterpret_cast<uint4*>(tb + lane * 4) = make_uint4(sm_arr[0], sm_arr[1], sm_arr[2], sm_arr[3]);
        *reinterpret_cast<uint2*>(tb + 128 + lane * 2) = make_uint2(p0, p1);

        warp_scan_exc2(nb1, nb2, lane, o1, t1, o2, t2);
        off_e = warp_scan_exc(ne, lane, te);
        n_words = (t1 + t2 + te * 4 + 31) >> 5;
    }

    if (lane == 0) s_nw[warp] = uint32_t(n_words);
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t w0 = s_nw[0], w1 = s_nw[1], w2 = s_nw[2], w3 = s_nw[3];
        const uint32_t tot_w = w0 + w1 + w2 + w3;
        const uint32_t bw = tot_w > 0u ? atomicAdd(d_tail_cursor, tot_w) : 0u;
        s_base_w = bw;
        s_off_w[0] = 0u;
        s_off_w[1] = w0;
        s_off_w[2] = w0 + w1;
        s_off_w[3] = w0 + w1 + w2;
        grp_u2[grp_idx] = make_uint2(bw, w0 | (w1 << 8) | (w2 << 16) | (w3 << 24));
    }
    __syncthreads();

    if (valid && n_words > 0) {
        const uint32_t dst_off = s_base_w + s_off_w[warp];
        if (dst_off + uint32_t(n_words) <= tail_cap_u32) {
            for (int i = lane; i < n_words; i += 32) s_tail[warp][i] = 0u;
            __syncwarp();
            smem_put_bits(s_tail[warp], o1, my_b1, nb1);
            smem_put_bits(s_tail[warp], t1 + o2, my_b2, nb2);
            int rem = ne * 4, epos = t1 + t2 + off_e * 4;
            if (rem > 0) { const int tk = rem > 32 ? 32 : rem; smem_put_bits(s_tail[warp], epos, esc0, tk); epos += tk; rem -= tk; }
            if (rem > 0) { const int tk = rem > 32 ? 32 : rem; smem_put_bits(s_tail[warp], epos, esc1, tk); epos += tk; rem -= tk; }
            if (rem > 0) { const int tk = rem > 32 ? 32 : rem; smem_put_bits(s_tail[warp], epos, esc2, tk); epos += tk; rem -= tk; }
            if (rem > 0) { smem_put_bits(s_tail[warp], epos, esc3, rem); }
            __syncwarp();
            for (int i = lane; i < n_words; i += 32) {
                tail_u32[size_t(dst_off) + i] = s_tail[warp][i];
            }
        }
    }
}

static __global__ void encode_p2144_k64_kernel(
        const uint8_t* __restrict__ B, int ldb,
        int n_tiles_n, int n_tiles_k,
        const uint32_t* __restrict__ d_lut7,
        uint32_t* __restrict__ base_u32,
        uint2* __restrict__ grp_u2,
        uint32_t* __restrict__ tail_u32,
        uint32_t* __restrict__ d_tail_cursor,
        uint32_t tail_cap_u32) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t grp_idx = size_t(blockIdx.x);
    const size_t total_tiles = size_t(n_tiles_n) * size_t(n_tiles_k);
    const size_t tile_idx = grp_idx * 4u + size_t(warp);
    const bool valid = (tile_idx < total_tiles);

    __shared__ uint32_t s_nw[4];
    __shared__ uint32_t s_off_w[4];
    __shared__ uint32_t s_base_w;
    __shared__ uint32_t s_tail[4][TAIL64_MAX_U32];

    uint32_t my_b1 = 0u, my_b2 = 0u;
    uint32_t esc0_64 = 0u, esc1_64 = 0u;
    int nb1 = 0, nb2 = 0, ne = 0;
    int o1 = 0, t1 = 0, o2 = 0, t2 = 0, off_e = 0, te = 0;
    int n_words = 0;

    if (valid) {
        const uint32_t lut7 = __ldg(d_lut7);
        const int col_blk = int(tile_idx / size_t(n_tiles_k));
        const int kt      = int(tile_idx - size_t(col_blk) * size_t(n_tiles_k));
        const int r = lane >> 2, t = lane & 3;
        const uint8_t* row_p = B + size_t(col_blk * 8 + r) * size_t(ldb) + size_t(kt) * 64;

        const uint4 raw = load_v4_stream<0>(reinterpret_cast<const uint32_t*>(row_p + t * 16));
        unsigned a4[4] = {raw.x, raw.y, raw.z, raw.w};
        transpose4x4(a4, t);

        uint32_t sm_arr[2];
        uint32_t p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t b0 = a4[j * 2], b4 = a4[j * 2 + 1];
            sm_arr[j] = pack_sm8(b0, b4);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t byte = (((k < 4) ? b0 : b4) >> ((k & 3) * 8)) & 0xFFu;
                const uint32_t e = (byte >> 3) & 0xFu;
                const int rke = lut7_rank(lut7, e);
                const uint32_t bp = 1u << (j * 8 + k);
                if (rke == 0) {
                } else if (rke == 1) {
                    p0 |= bp;
                } else if (rke == 2) {
                    p1 |= bp; nb1++;
                } else if (rke == 3) {
                    p1 |= bp; my_b1 |= 1u << nb1; nb1++;
                } else if (rke == 4) {
                    p1 |= bp; p0 |= bp; nb1++; nb2++;
                } else if (rke == 5) {
                    p1 |= bp; p0 |= bp; my_b2 |= 1u << nb2; nb1++; nb2++;
                } else if (rke == 6) {
                    p1 |= bp; p0 |= bp; my_b1 |= 1u << nb1; nb1++; nb2++;
                } else {
                    p1 |= bp; p0 |= bp; my_b1 |= 1u << nb1; my_b2 |= 1u << nb2;
                    nb1++; nb2++;
                    const uint32_t nib = e << ((ne & 7) * 4);
                    if (ne < 8) esc0_64 |= nib;
                    else        esc1_64 |= nib;
                    ne++;
                }
            }
        }
        uint32_t* tb = base_u32 + tile_idx * size_t(BASE64_U32);
        *reinterpret_cast<uint2*>(tb + lane * 2) = make_uint2(sm_arr[0], sm_arr[1]);
        tb[64 + lane] = p0 | (p1 << 16);

        warp_scan_exc2(nb1, nb2, lane, o1, t1, o2, t2);
        off_e = warp_scan_exc(ne, lane, te);
        n_words = (t1 + t2 + te * 4 + 31) >> 5;
    }

    if (lane == 0) s_nw[warp] = uint32_t(n_words);
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t w0 = s_nw[0], w1 = s_nw[1], w2 = s_nw[2], w3 = s_nw[3];
        const uint32_t tot_w = w0 + w1 + w2 + w3;
        const uint32_t bw = tot_w > 0u ? atomicAdd(d_tail_cursor, tot_w) : 0u;
        s_base_w = bw;
        s_off_w[0] = 0u;
        s_off_w[1] = w0;
        s_off_w[2] = w0 + w1;
        s_off_w[3] = w0 + w1 + w2;
        grp_u2[grp_idx] = make_uint2(bw, w0 | (w1 << 8) | (w2 << 16) | (w3 << 24));
    }
    __syncthreads();

    if (valid && n_words > 0) {
        const uint32_t dst_off = s_base_w + s_off_w[warp];
        if (dst_off + uint32_t(n_words) <= tail_cap_u32) {
            for (int i = lane; i < n_words; i += 32) s_tail[warp][i] = 0u;
            __syncwarp();
            smem_put_bits(s_tail[warp], o1, my_b1, nb1);
            smem_put_bits(s_tail[warp], t1 + o2, my_b2, nb2);
            int rem = ne * 4, epos = t1 + t2 + off_e * 4;
            if (rem > 0) { const int tk = rem > 32 ? 32 : rem; smem_put_bits(s_tail[warp], epos, esc0_64, tk); epos += tk; rem -= tk; }
            if (rem > 0) { smem_put_bits(s_tail[warp], epos, esc1_64, rem); }
            __syncwarp();
            for (int i = lane; i < n_words; i += 32) {
                tail_u32[size_t(dst_off) + i] = s_tail[warp][i];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Round-Trip Lossless Verification Decoders (8 warps/CTA, 1 warp/tile)
// ----------------------------------------------------------------------------
static __global__ void decode_p2144_k128_kernel(
        const uint32_t* __restrict__ base_u32,
        const uint2* __restrict__ grp_u2,
        const uint32_t* __restrict__ tail_u32,
        const uint32_t* __restrict__ d_lut7,
        uint32_t lut7_val,
        uint8_t* __restrict__ B_out, int ldb,
        int n_tiles_n, int n_tiles_k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t tile_idx = size_t(blockIdx.x) * 8u + size_t(warp);
    const size_t total_tiles = size_t(n_tiles_n) * size_t(n_tiles_k);
    if (tile_idx >= total_tiles) return;

    const uint32_t lut7 = d_lut7 ? __ldg(d_lut7) : lut7_val;
    uint32_t lut_lo, lut_hi;
    make_lut_words(lut7, lut_lo, lut_hi);

    const uint32_t* tb = base_u32 + tile_idx * size_t(BASE128_U32);
    const uint4 sm_v = load_v4_stream<0>(tb + lane * 4);
    const uint2 p01  = load_v2_stream<0>(tb + 128 + lane * 2);
    const uint2 gd   = __ldg(grp_u2 + (tile_idx >> 2));

    uint32_t b0[4], b4[4];
    decode_tile_k128(sm_v, p01, gd, int(tile_idx & 3u), tail_u32, lut_lo, lut_hi, lane, b0, b4);

    const int col_blk = int(tile_idx / size_t(n_tiles_k));
    const int kt      = int(tile_idx - size_t(col_blk) * size_t(n_tiles_k));
    const int r = lane >> 2, t = lane & 3;
    uint8_t* row_p = B_out + size_t(col_blk * 8 + r) * size_t(ldb) + size_t(kt) * 128 + t * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<uint32_t*>(row_p + j * 32)      = b0[j];
        *reinterpret_cast<uint32_t*>(row_p + j * 32 + 16) = b4[j];
    }
}

static __global__ void decode_p2144_k64_kernel(
        const uint32_t* __restrict__ base_u32,
        const uint2* __restrict__ grp_u2,
        const uint32_t* __restrict__ tail_u32,
        const uint32_t* __restrict__ d_lut7,
        uint32_t lut7_val,
        uint8_t* __restrict__ B_out, int ldb,
        int n_tiles_n, int n_tiles_k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t tile_idx = size_t(blockIdx.x) * 8u + size_t(warp);
    const size_t total_tiles = size_t(n_tiles_n) * size_t(n_tiles_k);
    if (tile_idx >= total_tiles) return;

    const uint32_t lut7 = d_lut7 ? __ldg(d_lut7) : lut7_val;
    uint32_t lut_lo, lut_hi;
    make_lut_words(lut7, lut_lo, lut_hi);

    const uint32_t* tb = base_u32 + tile_idx * size_t(BASE64_U32);
    const uint2 sm_v  = load_v2_stream<0>(tb + lane * 2);
    const uint32_t p01 = load_u32_stream<0>(tb + 64 + lane);
    const uint2 gd    = __ldg(grp_u2 + (tile_idx >> 2));

    uint32_t b0[2], b4[2];
    decode_tile_k64(sm_v, p01, gd, int(tile_idx & 3u), tail_u32, lut_lo, lut_hi, lane, b0, b4);

    const int col_blk = int(tile_idx / size_t(n_tiles_k));
    const int kt      = int(tile_idx - size_t(col_blk) * size_t(n_tiles_k));
    const int r = lane >> 2, t = lane & 3;
    uint8_t* row_p = B_out + size_t(col_blk * 8 + r) * size_t(ldb) + size_t(kt) * 64 + t * 4;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        *reinterpret_cast<uint32_t*>(row_p + j * 32)      = b0[j];
        *reinterpret_cast<uint32_t*>(row_p + j * 32 + 16) = b4[j];
    }
}

// ----------------------------------------------------------------------------
// Fused Production GEMV Kernel 1: FP8H-P2144 (KT=128, Intra-CTA Split-K)
// ZERO tile SMEM, ZERO __syncwarp(), 0 spills (LOCAL:0, STACK:0), 0-ULP!
// NO-PIPE + occupancy-tuned __launch_bounds__ keeps REG=39..61 (30-48 warps/SM)!
// ----------------------------------------------------------------------------
template <typename OutT, int SK, int NSTEPS, int W_HINT, bool HI, bool DirectTx = false>
__global__ __launch_bounds__(SK * 32,
    (SK >= 20) ? 2 :
    (SK >= 16) ? (HI ? 2 : (NSTEPS == 1 ? 3 : 2)) :
    (SK == 12) ? (HI ? 3 : 2) :
    (SK == 10) ? (NSTEPS == 1 ? (HI ? 3 : 4) : 3) :
    (SK == 8)  ? 3 :
    (SK == 6)  ? (HI ? 4 : 5) :
                 4)
void fp8h_p2144_gemv_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ base_u32,
        const uint2* __restrict__ grp_u2,
        const uint32_t* __restrict__ tail_u32,
        uint32_t lut7,
        const uint8_t* __restrict__ sB,
        OutT* __restrict__ C,
        int M, int Ng, int K, int groups, int ldsb,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp,
        aldrise_dsv41::DecodeDirectTx dtx = {}) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 128;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = blockIdx.y;
    const int col_blk = blockIdx.x;
    const int col = col_blk * 8;
    if (col >= Ng) return;

    uint32_t lut_lo, lut_hi;
    make_lut_words(lut7, lut_lo, lut_hi);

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

    const int start = t * 32;
    const size_t tile0 = size_t(global_col_blk) * size_t(n_tiles_k) + size_t(warp) * NSTEPS;

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll 1
    for (int s = 0; s < NSTEPS; ++s) {
        const size_t ti = tile0 + size_t(s);
        const uint4 sm_c = load_v4_stream<W_HINT>(base_u32 + ti * size_t(BASE128_U32) + lane * 4);
        const uint2 p_c  = load_v2_stream<W_HINT>(base_u32 + ti * size_t(BASE128_U32) + 128 + lane * 2);
        const uint2 gd_c = __ldg(grp_u2 + (ti >> 2));
        const unsigned swc = __ldg(reinterpret_cast<const unsigned*>(sBp + s * 4));
        const int aoff = s * KT;
        const Frag8 xc0 = load_v8_act(Ap0 + start + aoff);
        Frag8 xc1{};
        if constexpr (HI) xc1 = load_v8_act(Ap1 + start + aoff);
        const unsigned sxc0 = __ldg(reinterpret_cast<const unsigned*>(sAp0 + s * 4));
        const unsigned sxc1 = HI ? __ldg(reinterpret_cast<const unsigned*>(sAp1 + s * 4)) : 0u;

        uint32_t b0[4], b4[4];
        decode_tile_k128(sm_c, p_c, gd_c, int(ti & 3u), tail_u32, lut_lo, lut_hi, lane, b0, b4);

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
            mma_mxfp8_m16n8k32(
                c0, c1, c2, c3,
                a_lo[j], HI ? h_lo[j] : 0u, a_hi[j], HI ? h_hi[j] : 0u,
                b0[j], b4[j],
                unsigned(uint8_t(sx_row >> (8 * j))),
                unsigned(uint8_t(swc >> (8 * j))));
        }
    }

    using PType = std::conditional_t<HI, float4, float2>;
    __shared__ PType partial[SK > 1 ? SK : 1][32];
    if constexpr (SK > 1) {
        if constexpr (HI) partial[warp][lane] = make_float4(c0, c1, c2, c3);
        else              partial[warp][lane] = make_float2(c0, c1);
        __syncthreads();
        if (warp != 0) return;
        c0 = c1 = c2 = c3 = 0.f;
        #pragma unroll
        for (int sk = 0; sk < SK; ++sk) {
            const auto p = partial[sk][lane];
            c0 += p.x; c1 += p.y;
            if constexpr (HI) { c2 += p.z; c3 += p.w; }
        }
    }
    if constexpr (DirectTx) {
        static_assert(std::is_same_v<OutT, __nv_bfloat16>, "DirectTx requires BF16 output");
        uint32_t dtx_seq = 0u;
        if (lane == 0) dtx_seq = aldrise_dsv41::dtx_next_seq(dtx);
        dtx_seq = __shfl_sync(0xffffffffu, dtx_seq, 0);
        __nv_bfloat16* tx_dst = aldrise_dsv41::dtx_tx_for_seq(dtx, dtx_seq);
        __nv_bfloat16* Cbase = tx_dst + size_t(g) * Ng + col + t * 2;
        if (r < M) aldrise_dsv41::dtx_store_bf16x2_cs(Cbase + size_t(r) * ldc, c0, c1);
        if constexpr (HI) {
            if (r + 8 < M) aldrise_dsv41::dtx_store_bf16x2_cs(Cbase + size_t(r + 8) * ldc, c2, c3);
        }
        __syncwarp();
        if (lane == 0) aldrise_dsv41::dtx_last_cta_doorbell(dtx, dtx_seq);
        return;
    }
    OutT* Cbase = C + size_t(g) * Ng + col + t * 2;
    if (r < M) store_pair(Cbase + size_t(r) * ldc, c0, c1);
    if constexpr (HI) {
        if (r + 8 < M) store_pair(Cbase + size_t(r + 8) * ldc, c2, c3);
    }
}

// ----------------------------------------------------------------------------
// Fused Production GEMM Kernel 1b: FP8H-P2144 Multi-Panel (M=17..64)
// Decodes each 8x128 tile ONCE into 8 regs (b0[4], b4[4]) across TILES=2..4 panels!
// ----------------------------------------------------------------------------
template <typename OutT, int SK, int NSTEPS, int W_HINT, int TILES, bool HALF_LAST, bool SINGLE_GRP>
__global__ __launch_bounds__(SK * 32,
    (TILES == 2)
        ? ((SINGLE_GRP && SK >= 10 && HALF_LAST) ? 4 : ((SINGLE_GRP && SK == 5) ? 8 : ((SK >= 10) ? 2 : ((SK == 8) ? 3 : ((SK == 6) ? 3 : ((SK >= 5) ? 4 : 5))))))
        : ((TILES == 3 && SINGLE_GRP && SK == 10 && HALF_LAST) ? 2 : ((TILES == 4 && SK == 4) ? 3 : ((SK <= 4) ? 4 : ((SK <= 8) ? 2 : 1)))))
void fp8h_p2144_gemm_m64_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ base_u32,
        const uint2* __restrict__ grp_u2,
        const uint32_t* __restrict__ tail_u32,
        uint32_t lut7,
        const uint8_t* __restrict__ sB,
        OutT* __restrict__ C,
        int M, int Ng, int K, int groups_arg, int ldsb,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 128;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = SINGLE_GRP ? 0 : int(blockIdx.y);
    const int groups = SINGLE_GRP ? 1 : groups_arg;
    const int col_blk = blockIdx.x;
    const int col = col_blk * 8;
    if (col >= Ng) return;

    const int n_tiles_k = SK * NSTEPS;
    const uint32_t tile0 = uint32_t(SINGLE_GRP ? int(blockIdx.x) : (g * (Ng >> 3) + int(blockIdx.x))) * uint32_t(n_tiles_k) + uint32_t(warp * NSTEPS);
    const int k0 = warp * (NSTEPS * KT);
    const int lda = SINGLE_GRP ? K : (K * groups);
    const int ldc = SINGLE_GRP ? Ng : (Ng * groups);
    const int start = t * 32;

    constexpr bool USE_SMEM_B = (SINGLE_GRP && HALF_LAST &&
        ((TILES == 2 && SK == 5) || (TILES == 3 && SK == 10)));
    union SmemM64 {
        uint32_t b[USE_SMEM_B ? SK : 1][8][32];
        float4   partial[SK > 1 ? SK : 1][32];
    };
    __shared__ __align__(16) SmemM64 smem;

    float c0[TILES], c1[TILES], c2[TILES], c3[TILES];
    #pragma unroll
    for (int q = 0; q < TILES; ++q) { c0[q] = 0.f; c1[q] = 0.f; c2[q] = 0.f; c3[q] = 0.f; }

    #pragma unroll 1
    for (int s = 0; s < NSTEPS; ++s) {
        const uint32_t ti = tile0 + uint32_t(s);
        const uint4 sm_c = load_v4_stream<W_HINT>(base_u32 + size_t(ti) * size_t(BASE128_U32) + lane * 4);
        const uint2 p_c  = load_v2_stream<W_HINT>(base_u32 + size_t(ti) * size_t(BASE128_U32) + 128 + lane * 2);
        const uint2 gd_c = __ldg(grp_u2 + (ti >> 2));
        const int sb_col = SINGLE_GRP ? (int(blockIdx.x) * 8) : (g * Ng + int(blockIdx.x) * 8);
        const unsigned swc = __ldg(reinterpret_cast<const unsigned*>(
            sB + size_t(sb_col >> 5) * ldsb + (k0 >> 5) + s * 4));
        uint32_t lut_lo, lut_hi;
        make_lut_words(lut7, lut_lo, lut_hi);
        uint32_t b0[4], b4[4];
        decode_tile_k128(sm_c, p_c, gd_c, int(ti & 3u), tail_u32, lut_lo, lut_hi, lane, b0, b4);

        if constexpr (USE_SMEM_B) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                smem.b[warp][j * 2 + 0][lane] = b0[j];
                smem.b[warp][j * 2 + 1][lane] = b4[j];
            }
            __syncwarp();
        }

        const int gk0 = SINGLE_GRP ? k0 : (g * K + k0);
        const int aoff = gk0 + s * KT + start;
        const int soff = (gk0 >> 5) + s * 4;
        #pragma unroll
        for (int q = 0; q < TILES; ++q) {
            const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
            const int rq = q * 16 + r;
            const int row0 = (rq < M) ? rq : 0;
            const int row1 = (has_hi && (rq + 8 < M)) ? (rq + 8) : row0;
            const Frag8 xc0 = load_v8_act(A + size_t(row0) * lda + aoff);
            Frag8 xc1{};
            if (has_hi) xc1 = load_v8_act(A + size_t(row1) * lda + aoff);
            const unsigned sxc0 = __ldg(reinterpret_cast<const unsigned*>(sA + size_t(row0) * (lda >> 5) + soff));
            const unsigned sxc1 = has_hi ? __ldg(reinterpret_cast<const unsigned*>(sA + size_t(row1) * (lda >> 5) + soff)) : 0u;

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
                const uint32_t wb0 = USE_SMEM_B ? smem.b[warp][j * 2 + 0][lane] : b0[j];
                const uint32_t wb4 = USE_SMEM_B ? smem.b[warp][j * 2 + 1][lane] : b4[j];
                mma_mxfp8_m16n8k32(
                    c0[q], c1[q], c2[q], c3[q],
                    a_lo[j], has_hi ? h_lo[j] : 0u, a_hi[j], has_hi ? h_hi[j] : 0u,
                    wb0, wb4,
                    unsigned(uint8_t(sx_row >> (8 * j))),
                    unsigned(uint8_t(swc >> (8 * j))));
            }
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
            if (has_hi && (rq + 8 < M)) store_pair(Cbase + size_t(rq + 8) * ldc, r2, r3);
        }
    }
}

// Wave 69-A: SMEM-accumulator multi-panel FP8H GEMM (M=21..48, 0-ULP exact).
// Eliminates the TILES=3 REG:160 occupancy cliff (drops to REG:62..72, STACK:0, LOCAL:0).
template <typename OutT, int SK, int NSTEPS, int W_HINT, int TILES, bool HALF_LAST, bool SINGLE_GRP, int MIN_BLK>
__global__ __launch_bounds__(SK * 32, MIN_BLK)
void fp8h_p2144_gemm_m64_sa_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ base_u32,
        const uint2* __restrict__ grp_u2,
        const uint32_t* __restrict__ tail_u32,
        uint32_t lut7,
        const uint8_t* __restrict__ sB,
        OutT* __restrict__ C,
        int M, int Ng, int K, int groups_arg, int ldsb,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 128;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = SINGLE_GRP ? 0 : int(blockIdx.y);
    const int groups = SINGLE_GRP ? 1 : groups_arg;
    const int col = int(blockIdx.x) * 8;
    if (col >= Ng) return;

    const int n_tiles_k = SK * NSTEPS;
    const uint32_t tile0 = uint32_t(SINGLE_GRP ? int(blockIdx.x) : (g * (Ng >> 3) + int(blockIdx.x))) * uint32_t(n_tiles_k) + uint32_t(warp * NSTEPS);
    const int k0 = warp * (NSTEPS * KT);
    const int lda = SINGLE_GRP ? K : (K * groups);
    const int ldc = SINGLE_GRP ? Ng : (Ng * groups);
    const int start = t * 32;

    __shared__ __align__(16) float4 s_acc[SK][TILES][32];
    __shared__ __align__(16) uint32_t s_b[SK][8][32];
    #pragma unroll
    for (int q = 0; q < TILES; ++q) s_acc[warp][q][lane] = make_float4(0.f, 0.f, 0.f, 0.f);

    uint32_t lut_lo, lut_hi;
    make_lut_words(lut7, lut_lo, lut_hi);
    const int sb_col = SINGLE_GRP ? col : (g * Ng + col);
    const int gk0 = SINGLE_GRP ? k0 : (g * K + k0);

    #pragma unroll 1
    for (int s = 0; s < NSTEPS; ++s) {
        const uint32_t ti = tile0 + uint32_t(s);
        const uint4 sm_c = load_v4_stream<W_HINT>(base_u32 + size_t(ti) * size_t(BASE128_U32) + lane * 4);
        const uint2 p_c  = load_v2_stream<W_HINT>(base_u32 + size_t(ti) * size_t(BASE128_U32) + 128 + lane * 2);
        const uint2 gd_c = __ldg(grp_u2 + (ti >> 2));
        const unsigned swc = __ldg(reinterpret_cast<const unsigned*>(
            sB + size_t(sb_col >> 5) * ldsb + (k0 >> 5) + s * 4));
        uint32_t b0[4], b4[4];
        decode_tile_k128(sm_c, p_c, gd_c, int(ti & 3u), tail_u32, lut_lo, lut_hi, lane, b0, b4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_b[warp][j * 2 + 0][lane] = b0[j];
            s_b[warp][j * 2 + 1][lane] = b4[j];
        }
        __syncwarp();
        const int aoff = gk0 + s * KT + start;
        const int soff = (gk0 >> 5) + s * 4;
        #pragma unroll 1
        for (int q = 0; q < TILES; ++q) {
            const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
            const int rq = q * 16 + r;
            const int row0 = (rq < M) ? rq : 0;
            const int row1 = (has_hi && (rq + 8 < M)) ? (rq + 8) : row0;
            const Frag8 xc0 = load_v8_act(A + size_t(row0) * lda + aoff);
            Frag8 xc1{};
            if (has_hi) xc1 = load_v8_act(A + size_t(row1) * lda + aoff);
            const unsigned sxc0 = __ldg(reinterpret_cast<const unsigned*>(sA + size_t(row0) * (lda >> 5) + soff));
            const unsigned sxc1 = has_hi ? __ldg(reinterpret_cast<const unsigned*>(sA + size_t(row1) * (lda >> 5) + soff)) : 0u;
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
            float4 acc = s_acc[warp][q][lane];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                mma_mxfp8_m16n8k32(
                    acc.x, acc.y, acc.z, acc.w,
                    a_lo[j], has_hi ? h_lo[j] : 0u, a_hi[j], has_hi ? h_hi[j] : 0u,
                    s_b[warp][j * 2 + 0][lane], s_b[warp][j * 2 + 1][lane],
                    unsigned(uint8_t(sx_row >> (8 * j))),
                    unsigned(uint8_t(swc >> (8 * j))));
            }
            s_acc[warp][q][lane] = acc;
        }
    }
    __syncthreads();
    if (warp == 0) {
        OutT* Cbase = C + size_t(g) * Ng + col + t * 2;
        #pragma unroll
        for (int q = 0; q < TILES; ++q) {
            const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int sk = 0; sk < SK; ++sk) {
                const float4 p = s_acc[sk][q][lane];
                sum.x += p.x; sum.y += p.y;
                if (has_hi) { sum.z += p.z; sum.w += p.w; }
            }
            const int rq = q * 16 + r;
            if (rq < M) store_pair(Cbase + size_t(rq) * ldc, sum.x, sum.y);
            if (has_hi && (rq + 8 < M)) store_pair(Cbase + size_t(rq + 8) * ldc, sum.z, sum.w);
        }
    }
}

// ----------------------------------------------------------------------------
// Fused Production GEMV / GEMM Kernels 2 & 2b: FP8H-P2144 (KT=64, WP=4, SK=1)
// ----------------------------------------------------------------------------
template <typename OutT, int WP, int W_HINT, bool HI>
__global__ __launch_bounds__(WP * 32, 6)
void fp8h_p2144_k64_gemv_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ base_u32,
        const uint2* __restrict__ grp_u2,
        const uint32_t* __restrict__ tail_u32,
        uint32_t lut7,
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

    uint32_t lut_lo, lut_hi;
    make_lut_words(lut7, lut_lo, lut_hi);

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

    const int start = t * 16;
    const size_t tile0 = size_t(global_col_blk) * size_t(n_tiles_k);

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll 1
    for (int s = 0; s < n_tiles_k; ++s) {
        const size_t ti = tile0 + size_t(s);
        const uint2 sm_c = load_v2_stream<W_HINT>(base_u32 + ti * size_t(BASE64_U32) + lane * 2);
        const uint32_t p_c = load_u32_stream<W_HINT>(base_u32 + ti * size_t(BASE64_U32) + 64 + lane);
        const uint2 gd_c = __ldg(grp_u2 + (ti >> 2));
        const uint16_t swc = __ldg(reinterpret_cast<const uint16_t*>(sBp + s * 2));
        const int aoff = s * KT;
        const uint4 xc0 = load_v4_act(Ap0 + start + aoff);
        uint4 xc1{};
        if constexpr (HI) xc1 = load_v4_act(Ap1 + start + aoff);
        const uint16_t sxc0 = __ldg(reinterpret_cast<const uint16_t*>(sAp0 + s * 2));
        const uint16_t sxc1 = HI ? __ldg(reinterpret_cast<const uint16_t*>(sAp1 + s * 2)) : uint16_t(0);

        uint32_t b0[2], b4[2];
        decode_tile_k64(sm_c, p_c, gd_c, int(ti & 3u), tail_u32, lut_lo, lut_hi, lane, b0, b4);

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
            mma_mxfp8_m16n8k32(
                c0, c1, c2, c3,
                a4[j * 2], HI ? h4[j * 2] : 0u, a4[j * 2 + 1], HI ? h4[j * 2 + 1] : 0u,
                b0[j], b4[j],
                unsigned(uint8_t(sx_row >> (8 * j))),
                unsigned(uint8_t(unsigned(swc) >> (8 * j))));
        }
    }

    OutT* Cbase = C + size_t(g) * Ng + col + t * 2;
    if (r < M) store_pair(Cbase + size_t(r) * ldc, c0, c1);
    if constexpr (HI) {
        if (r + 8 < M) store_pair(Cbase + size_t(r + 8) * ldc, c2, c3);
    }
}

template <typename OutT, int WP, int W_HINT, int TILES, bool HALF_LAST>
__global__ __launch_bounds__(WP * 32, (TILES == 2) ? 8 : ((TILES == 3) ? 6 : 4))
void fp8h_p2144_k64_gemm_m64_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ base_u32,
        const uint2* __restrict__ grp_u2,
        const uint32_t* __restrict__ tail_u32,
        uint32_t lut7,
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

    uint32_t lut_lo, lut_hi;
    make_lut_words(lut7, lut_lo, lut_hi);

    const int n_tiles_k = K >> 6;
    const int global_col_blk = g * (Ng >> 3) + col_blk;
    const int lda = K * groups;
    const int ldc = Ng * groups;
    const int ldsa = lda >> 5;
    const int a_gk0 = g * K;
    const int s_gk0 = a_gk0 >> 5;
    const uint8_t* sBp = sB + size_t((g * Ng + col) / 32) * ldsb;

    const int start = t * 16;
    const size_t tile0 = size_t(global_col_blk) * size_t(n_tiles_k);

    float c0[TILES], c1[TILES], c2[TILES], c3[TILES];
    #pragma unroll
    for (int q = 0; q < TILES; ++q) { c0[q] = 0.f; c1[q] = 0.f; c2[q] = 0.f; c3[q] = 0.f; }

    #pragma unroll 1
    for (int s = 0; s < n_tiles_k; ++s) {
        const size_t ti = tile0 + size_t(s);
        const uint2 sm_c = load_v2_stream<W_HINT>(base_u32 + ti * size_t(BASE64_U32) + lane * 2);
        const uint32_t p_c = load_u32_stream<W_HINT>(base_u32 + ti * size_t(BASE64_U32) + 64 + lane);
        const uint2 gd_c = __ldg(grp_u2 + (ti >> 2));
        const uint16_t swc = __ldg(reinterpret_cast<const uint16_t*>(sBp + s * 2));
        uint32_t b0[2], b4[2];
        decode_tile_k64(sm_c, p_c, gd_c, int(ti & 3u), tail_u32, lut_lo, lut_hi, lane, b0, b4);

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
        }
    }

    OutT* Cbase = C + size_t(g) * Ng + col + t * 2;
    #pragma unroll
    for (int q = 0; q < TILES; ++q) {
        const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
        const int rq = q * 16 + r;
        if (rq < M) store_pair(Cbase + size_t(rq) * ldc, c0[q], c1[q]);
        if (has_hi && (rq + 8 < M)) store_pair(Cbase + size_t(rq + 8) * ldc, c2[q], c3[q]);
    }
}

// ----------------------------------------------------------------------------
// General & Inter-CTA Split-K Kernel (1 warp/CTA, arbitrary K % 128 == 0)
// ----------------------------------------------------------------------------
template <typename OutT, int W_HINT, bool HI>
__global__ void fp8h_p2144_splitk_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ base_u32,
        const uint2* __restrict__ grp_u2,
        const uint32_t* __restrict__ tail_u32,
        uint32_t lut7,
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
        uint32_t lut_lo, lut_hi;
        make_lut_words(lut7, lut_lo, lut_hi);

        const uint8_t* Ap0  = A  + size_t(row0) * lda + size_t(g) * K + k0;
        const uint8_t* sAp0 = sA + (size_t(row0) * lda + size_t(g) * K + k0) / 32;
        const uint8_t* Ap1  = A  + size_t(row1) * lda + size_t(g) * K + k0;
        const uint8_t* sAp1 = sA + (size_t(row1) * lda + size_t(g) * K + k0) / 32;
        const uint8_t* sBp  = sB + size_t((g * Ng + col) / 32) * ldsb + k0 / 32;

        const int start = t * 32;
        const size_t tile0 = size_t(global_col_blk) * size_t(n_tiles_k) + size_t(kt_begin);

        #pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const size_t ti = tile0 + size_t(s);
            const uint4 sm_c = load_v4_stream<W_HINT>(base_u32 + ti * size_t(BASE128_U32) + lane * 4);
            const uint2 p_c  = load_v2_stream<W_HINT>(base_u32 + ti * size_t(BASE128_U32) + 128 + lane * 2);
            const uint2 gd_c = __ldg(grp_u2 + (ti >> 2));
            const unsigned swc = __ldg(reinterpret_cast<const unsigned*>(sBp + s * 4));
            const int aoff = s * KT;
            const Frag8 xc0 = load_v8_act(Ap0 + start + aoff);
            Frag8 xc1{};
            if constexpr (HI) xc1 = load_v8_act(Ap1 + start + aoff);
            const unsigned sxc0 = __ldg(reinterpret_cast<const unsigned*>(sAp0 + s * 4));
            const unsigned sxc1 = HI ? __ldg(reinterpret_cast<const unsigned*>(sAp1 + s * 4)) : 0u;

            uint32_t b0[4], b4[4];
            decode_tile_k128(sm_c, p_c, gd_c, int(ti & 3u), tail_u32, lut_lo, lut_hi, lane, b0, b4);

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
                mma_mxfp8_m16n8k32(
                    c0, c1, c2, c3,
                    a_lo[j], HI ? h_lo[j] : 0u, a_hi[j], HI ? h_hi[j] : 0u,
                    b0[j], b4[j],
                    unsigned(uint8_t(sx_row >> (8 * j))),
                    unsigned(uint8_t(swc >> (8 * j))));
            }
        }
    }

    OutT* Cbase = C + size_t(sk) * split_stride + size_t(g) * Ng + col + t * 2;
    if (r < M) store_pair(Cbase + size_t(r) * ldc, c0, c1);
    if constexpr (HI) {
        if (r + 8 < M) store_pair(Cbase + size_t(r + 8) * ldc, c2, c3);
    }
}

template <typename OutT>
__global__ void fp8h_reduce_splitk_kernel(
        const float* __restrict__ partials, OutT* __restrict__ dst,
        size_t stride, int grid_sk,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    float acc = 0.f;
    for (int sk = 0; sk < grid_sk; ++sk) acc += partials[size_t(sk) * stride + i];
    if constexpr (std::is_same_v<OutT, float>) dst[i] = acc;
    else dst[i] = __float2bfloat16_rn(acc);
}

// ----------------------------------------------------------------------------
// Wave 73-r19 (Cut A): Multi-Column SMEM-A + ldmatrix.x4 FP8H GEMM (BN = WN*8)
// Eliminates the 4x-8x L2 activation reload & transpose4x4/SMEM-bounce ALU
// bottleneck of BN=8 m64_sa_kernel (0-ULP exact, STACK:0, LOCAL:0 on sm_121a).
// ----------------------------------------------------------------------------
__device__ __forceinline__ int smema_swz128(int r, int c16) {
    return r * 128 + ((c16 ^ (r & 7)) << 4);
}
__device__ __forceinline__ uint32_t smema_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void smema_cp_async_16(uint32_t dst_smem, const void* src_gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src_gmem) : "memory");
}
__device__ __forceinline__ void smema_ldmatrix_x4(
        uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_addr));
}

template <typename OutT, int WN, int TILES, bool HALF_LAST, bool SINGLE_GRP,
          int W_HINT, int MIN_BLK, bool DirectTx = false>
__global__ __launch_bounds__(WN * 32, MIN_BLK)
void fp8h_w73_smema_kernel(
        const uint8_t* __restrict__ A, const uint8_t* __restrict__ sA,
        const uint32_t* __restrict__ base_u32,
        const uint2* __restrict__ grp_u2,
        const uint32_t* __restrict__ tail_u32,
        uint32_t lut7,
        const uint8_t* __restrict__ sB,
        OutT* __restrict__ C,
        int M, int Ng, int K, int groups_arg, int ldsb,
        int grid_sk, size_t split_stride,
        const int32_t* __restrict__ skip_start_pos, int skip_max_sp,
        aldrise_dsv41::DecodeDirectTx dtx = {}) {
    if (skip_start_pos && *skip_start_pos <= skip_max_sp) return;
    constexpr int KT = 128;
    constexpr int BM = TILES * 16 - (HALF_LAST ? 8 : 0);
    constexpr int NT_THREADS = WN * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int r = lane >> 2, t = lane & 3;
    const int g = SINGLE_GRP ? 0 : int(blockIdx.y);
    const int groups = SINGLE_GRP ? 1 : groups_arg;
    const int sk = DirectTx ? 0 : int(blockIdx.z);

    const int col_blk = int(blockIdx.x) * WN + warp;
    const int col = col_blk * 8;
    const bool col_valid = (col < Ng);

    const int n_tiles_k = K >> 7;
    const int kt_begin = (!DirectTx && grid_sk > 1) ? ((sk * n_tiles_k) / grid_sk) : 0;
    const int kt_end   = (!DirectTx && grid_sk > 1) ? (((sk + 1) * n_tiles_k) / grid_sk) : n_tiles_k;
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
            smema_cp_async_16(smema_smem_u32(&sA_buf[buf][smema_swz128(row, c16)]),
                              A + size_t(row_safe) * lda + k_off + (c16 << 4));
        }
        if (tid < BM) {
            const int row_safe = (tid < M) ? tid : 0;
            sAs_buf[buf][tid] = __ldg(reinterpret_cast<const uint32_t*>(
                sA + size_t(row_safe) * ldsa + sk_off));
        }
    };

    const uint32_t tile0 = uint32_t(SINGLE_GRP ? col_blk : (g * (Ng >> 3) + col_blk)) * uint32_t(n_tiles_k) + uint32_t(kt_begin);
    const int sb_col = SINGLE_GRP ? col : (g * Ng + col);
    uint32_t lut_lo, lut_hi;
    make_lut_words(lut7, lut_lo, lut_hi);

    // Wave 73-r21: 1-barrier triple-buffered SMEM-A + 1-step software-pipelined
    // base/grp/scale prefetch + pre-barrier decode_tile_k128 (0-ULP exact, STACK:0).
    stage_a(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    uint4 sm_cur{}; uint2 p_cur{}, gd_cur{}; unsigned swc_cur = 0u;
    if (col_valid) {
        sm_cur  = load_v4_stream<W_HINT>(base_u32 + size_t(tile0) * size_t(BASE128_U32) + lane * 4);
        p_cur   = load_v2_stream<W_HINT>(base_u32 + size_t(tile0) * size_t(BASE128_U32) + 128 + lane * 2);
        gd_cur  = __ldg(grp_u2 + (tile0 >> 2));
        swc_cur = __ldg(reinterpret_cast<const unsigned*>(sB + size_t(sb_col >> 5) * ldsb + kt_begin * 4));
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
        const uint32_t ti = tile0 + uint32_t(s);
        uint4 sm_nxt{}; uint2 p_nxt{}, gd_nxt{}; unsigned swc_nxt = 0u;
        if (s + 1 < n_steps) {
            stage_a(s + 1, nxt_buf);
            asm volatile("cp.async.commit_group;" ::: "memory");
            if (col_valid) {
                const uint32_t tin = ti + 1u;
                sm_nxt  = load_v4_stream<W_HINT>(base_u32 + size_t(tin) * size_t(BASE128_U32) + lane * 4);
                p_nxt   = load_v2_stream<W_HINT>(base_u32 + size_t(tin) * size_t(BASE128_U32) + 128 + lane * 2);
                gd_nxt  = __ldg(grp_u2 + (tin >> 2));
                swc_nxt = __ldg(reinterpret_cast<const unsigned*>(sB + size_t(sb_col >> 5) * ldsb + (kt_begin + s + 1) * 4));
            }
        }

        uint32_t b0[4], b4[4];
        if (col_valid) {
            decode_tile_k128(sm_cur, p_cur, gd_cur, int(ti & 3u), tail_u32, lut_lo, lut_hi, lane, b0, b4);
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
                    smema_ldmatrix_x4(a0, a1, a2, a3, smema_smem_u32(&sA_buf[buf][smema_swz128(sm_r, c16)]));
                    mma_mxfp8_m16n8k32(
                        c0[q], c1[q], c2[q], c3[q],
                        a0, has_hi ? a1 : 0u, a2, has_hi ? a3 : 0u,
                        b0[j], b4[j],
                        unsigned(uint8_t(sx_row >> (8 * j))),
                        unsigned(uint8_t(swc_cur >> (8 * j))));
                }
            }
        }
        sm_cur = sm_nxt; p_cur = p_nxt; gd_cur = gd_nxt; swc_cur = swc_nxt;
        buf = nxt_buf;
    }

    if constexpr (DirectTx) {
        static_assert(std::is_same_v<OutT, __nv_bfloat16>, "DirectTx requires BF16 output");
        if (tid == 0) sh_dtx_seq = aldrise_dsv41::dtx_next_seq(dtx);
        __syncthreads();
        const uint32_t dtx_seq = sh_dtx_seq;
        if (col_valid) {
            __nv_bfloat16* tx_dst = aldrise_dsv41::dtx_tx_for_seq(dtx, dtx_seq);
            __nv_bfloat16* Cbase = tx_dst + size_t(g) * Ng + col + t * 2;
            #pragma unroll
            for (int q = 0; q < TILES; ++q) {
                const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
                const int rq = q * 16 + r;
                if (rq < M) aldrise_dsv41::dtx_store_bf16x2_cs(Cbase + size_t(rq) * ldc, c0[q], c1[q]);
                if (has_hi && (rq + 8 < M))
                    aldrise_dsv41::dtx_store_bf16x2_cs(Cbase + size_t(rq + 8) * ldc, c2[q], c3[q]);
            }
        }
        __syncthreads();
        if (tid == 0) aldrise_dsv41::dtx_last_cta_doorbell(dtx, dtx_seq);
        return;
    }

    if (!col_valid) return;
    OutT* Cbase = C + size_t(sk) * split_stride + size_t(g) * Ng + col + t * 2;
    #pragma unroll
    for (int q = 0; q < TILES; ++q) {
        const bool has_hi = !(HALF_LAST && (q + 1 == TILES));
        const int rq = q * 16 + r;
        if (rq < M) store_pair(Cbase + size_t(rq) * ldc, c0[q], c1[q]);
        if (has_hi && (rq + 8 < M)) store_pair(Cbase + size_t(rq + 8) * ldc, c2[q], c3[q]);
    }
}

// 0-ULP fused split-K FP32 reduction + BF16 rounding + block-32 MXFP8 quant
// (exact bit-for-bit match to fp8h_reduce_splitk_kernel<bf16> + quantize_act_kernel).
static __global__ void fp8h_reduce_splitk_to_fp8_kernel(
        const float* __restrict__ partials,
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale,
        int M, int totalN, int grid_sk) {
    const int ng = totalN >> 5;
    const size_t total_wg = size_t(M) * size_t(ng);
    const size_t wg = size_t(blockIdx.x) * size_t(blockDim.x >> 5) + size_t(threadIdx.x >> 5);
    if (wg >= total_wg) return;
    const int lane = threadIdx.x & 31;
    const int row = int(wg / size_t(ng));
    const int kb  = int(wg - size_t(row) * size_t(ng));
    const int col = (kb << 5) + lane;
    const size_t stride = size_t(M) * size_t(totalN);
    const size_t idx = size_t(row) * size_t(totalN) + size_t(col);

    float acc = partials[idx];
    for (int sk = 1; sk < grid_sk; ++sk) acc += partials[size_t(sk) * stride + idx];
    // Preserve exact BF16 grid rounding between wo_a and wo_b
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
    out_fp8[idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) out_scale[size_t(row) * size_t(ng) + size_t(kb)] = ue;
}

inline int choose_smema_gsk(int n_cta_n, int n_tiles_k, int M, size_t stride,
                            float* f32_scratch, size_t f32_cap) {
    if (!f32_scratch || stride == 0 || f32_cap < stride) return 1;
    const int forced = w73_dense_smema_gsk();
    if (forced == 1) return 1;
    if (forced > 1) {
        for (int g = forced; g >= 2; --g) {
            if ((n_tiles_k % g) == 0 && (n_tiles_k / g) >= 2 && size_t(g) * stride <= f32_cap)
                return g;
        }
        return 1;
    }
    // Wave 73-r21: For M<=16 (B=1/C=4), F32 split-K partials are tiny (<26 MB/step),
    // so target 128 CTAs to saturate 48 SMs x 3 CTAs/SM. For M>=17 (C=8 M=20..64),
    // F32 partial bounce scales as 2*g*M*N*4B (up to 420 MB/step!), while >=56 CTAs
    // already saturate GB10's 48 SMs / 245 GB/s DRAM -> gsk=1 on wo_b(80) & wq_b(128),
    // gsk=2 on wo_a(64) & wqkv_a(56), cutting ~303 MB DRAM traffic + 40 reduce launches!
    const int target_ctas = (M <= 16) ? 128 : 56;
    if (n_cta_n >= target_ctas) return 1;
    for (int g : {2, 4, 5, 8}) {
        if (n_cta_n * g >= target_ctas && (n_tiles_k % g) == 0 && (n_tiles_k / g) >= 4 &&
            size_t(g) * stride <= f32_cap)
            return g;
    }
    for (int g : {4, 2}) {
        if ((n_tiles_k % g) == 0 && (n_tiles_k / g) >= 4 && size_t(g) * stride <= f32_cap)
            return g;
    }
    return 1;
}

template <typename OutT, bool SingleGrp, int W_HINT>
inline cudaError_t launch_fp8h_w73_smema_shape(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8hMat& w, OutT* y, int M, int Ng, int K, int groups, int ldsb,
        int gsk, size_t stride, cudaStream_t s,
        const int32_t* skip_start_pos, int skip_max_sp) {
    constexpr int WN = 8;
    const dim3 grid(Ng / (WN * 8), groups, gsk);
    auto run = [&](auto ttag, auto htag) -> cudaError_t {
        constexpr int T = decltype(ttag)::value;
        constexpr bool H = decltype(htag)::value;
        constexpr int MIN_BLK = (T == 1) ? 4 : ((T <= 3) ? 3 : 2);
        fp8h_w73_smema_kernel<OutT, WN, T, H, SingleGrp, W_HINT, MIN_BLK, false>
            <<<grid, WN * 32, 0, s>>>(
                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                M, Ng, K, groups, ldsb, gsk, stride, skip_start_pos, skip_max_sp);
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

inline cudaError_t launch_encode_raw(
        const uint8_t* raw_w, int rows, int cols, int ld,
        uint32_t* d_lut7, uint32_t* dst_base, uint2* dst_grp,
        uint32_t* dst_tail, uint32_t* d_tail_cursor, uint32_t tail_cap_u32,
        cudaStream_t s) {
    const int kt = fp8h_tile_kt(cols);
    if (kt == 0 || (rows % 8) != 0) return cudaErrorInvalidValue;
    const int n_tiles_n = rows / 8;
    const int n_tiles_k = cols / kt;
    const size_t total_tiles = size_t(n_tiles_n) * size_t(n_tiles_k);
    const int ldb = ld > 0 ? ld : cols;

    sample_lut7_kernel<<<1, 256, 0, s>>>(raw_w, rows, cols, ldb, d_lut7);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    const int n_grps = int((total_tiles + 3) / 4);
    if (kt == 128) {
        encode_p2144_k128_kernel<<<n_grps, 128, 0, s>>>(
            raw_w, ldb, n_tiles_n, n_tiles_k, d_lut7,
            dst_base, dst_grp, dst_tail, d_tail_cursor, tail_cap_u32);
    } else {
        encode_p2144_k64_kernel<<<n_grps, 128, 0, s>>>(
            raw_w, ldb, n_tiles_n, n_tiles_k, d_lut7,
            dst_base, dst_grp, dst_tail, d_tail_cursor, tail_cap_u32);
    }
    return cudaGetLastError();
}

template <typename OutT>
inline cudaError_t dispatch_gemm_impl(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8hMat& w, OutT* y, int M,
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

    // Wave 73-r19/r21 (Cut A): opt-in 1-barrier triple-buffered WN=8 SMEM-A + ldmatrix.x4 FP8H path
    if (w73_dense_smema_mode() == 1 && M >= w73_dense_smema_min_m() && M <= 64 &&
        force_grid_sk == 0 && w.kt == 128 && (Ng & 63) == 0) {
        const size_t stride = size_t(M) * size_t(w.rows);
        const int n_cta_n = (Ng >> 6) * groups;
        const int gsk = choose_smema_gsk(n_cta_n, w.n_tiles_k, M, stride, f32_scratch, f32_cap);
        const bool ef = fp8h_evict_enabled();
        if (gsk == 1) {
            if (groups == 1) {
                return ef
                    ? launch_fp8h_w73_smema_shape<OutT, true, 2>(
                          act_fp8, act_scale, w, y, M, Ng, K, 1, ldsb, 1, 0, s, skip_start_pos, skip_max_sp)
                    : launch_fp8h_w73_smema_shape<OutT, true, 1>(
                          act_fp8, act_scale, w, y, M, Ng, K, 1, ldsb, 1, 0, s, skip_start_pos, skip_max_sp);
            } else {
                return ef
                    ? launch_fp8h_w73_smema_shape<OutT, false, 2>(
                          act_fp8, act_scale, w, y, M, Ng, K, groups, ldsb, 1, 0, s, skip_start_pos, skip_max_sp)
                    : launch_fp8h_w73_smema_shape<OutT, false, 1>(
                          act_fp8, act_scale, w, y, M, Ng, K, groups, ldsb, 1, 0, s, skip_start_pos, skip_max_sp);
            }
        }
        cudaError_t e = (groups == 1)
            ? (ef ? launch_fp8h_w73_smema_shape<float, true, 2>(
                        act_fp8, act_scale, w, f32_scratch, M, Ng, K, 1, ldsb, gsk, stride, s, skip_start_pos, skip_max_sp)
                  : launch_fp8h_w73_smema_shape<float, true, 1>(
                        act_fp8, act_scale, w, f32_scratch, M, Ng, K, 1, ldsb, gsk, stride, s, skip_start_pos, skip_max_sp))
            : (ef ? launch_fp8h_w73_smema_shape<float, false, 2>(
                        act_fp8, act_scale, w, f32_scratch, M, Ng, K, groups, ldsb, gsk, stride, s, skip_start_pos, skip_max_sp)
                  : launch_fp8h_w73_smema_shape<float, false, 1>(
                        act_fp8, act_scale, w, f32_scratch, M, Ng, K, groups, ldsb, gsk, stride, s, skip_start_pos, skip_max_sp));
        if (e != cudaSuccess) return e;
        fp8h_reduce_splitk_kernel<OutT><<<int((stride + 255) / 256), 256, 0, s>>>(
            f32_scratch, y, stride, gsk, skip_start_pos, skip_max_sp);
        return cudaGetLastError();
    }

    // Multi-panel M = 17..64 (0-ULP exact with W54 SK schedules!)
    if (M > 16) {
        if (force_grid_sk > 0) return cudaErrorInvalidValue;
        auto dispatch_m64 = [&](auto ttag, auto htag) -> cudaError_t {
            constexpr int T = decltype(ttag)::value;
            constexpr bool H = decltype(htag)::value;
            if (w.kt == 64) {
                if (groups == 1 && K == 576) {
                    const dim3 grid((Ng / 8 + 3) / 4, 1);
                    fp8h_p2144_k64_gemm_m64_kernel<OutT, 4, 1, T, H><<<grid, 4 * 32, 0, s>>>(
                        act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                        M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    return cudaGetLastError();
                }
                return cudaErrorInvalidValue;
            }
            const dim3 grid(Ng / 8, groups);
            const bool use_sa = fp8h_sa_enabled();
            const bool use_ef = fp8h_evict_enabled();
            if (groups == 1) {
                if (K == 5120) {
                    if constexpr (T == 4)
                        fp8h_p2144_gemm_m64_kernel<OutT, 4, 10, 1, T, H, true><<<grid, 4 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else if (use_sa && (T == 2 && !H || T == 3))
                        if (use_ef)
                            fp8h_p2144_gemm_m64_sa_kernel<OutT, 10, 4, 2, T, H, true, 3><<<grid, 10 * 32, 0, s>>>(
                                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                                M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                        else
                            fp8h_p2144_gemm_m64_sa_kernel<OutT, 10, 4, 1, T, H, true, 3><<<grid, 10 * 32, 0, s>>>(
                                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                                M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else
                        fp8h_p2144_gemm_m64_kernel<OutT, 10, 4, 1, T, H, true><<<grid, 10 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    return cudaGetLastError();
                }
                if (K == 1280) {
                    if constexpr (T == 4)
                        fp8h_p2144_gemm_m64_kernel<OutT, 2, 5, 0, T, H, true><<<grid, 2 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else if (use_sa && T == 3)
                        fp8h_p2144_gemm_m64_sa_kernel<OutT, 5, 2, 0, T, H, true, 5><<<grid, 5 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else
                        fp8h_p2144_gemm_m64_kernel<OutT, 5, 2, 0, T, H, true><<<grid, 5 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    return cudaGetLastError();
                }
                if (K == 2048) {
                    if constexpr (T == 4)
                        fp8h_p2144_gemm_m64_kernel<OutT, 2, 8, 1, T, H, true><<<grid, 2 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else if (use_sa && (T == 3 || !H)) {
                        if (use_ef && T == 3 && !H)
                            fp8h_p2144_gemm_m64_sa_kernel<OutT, 4, 4, 2, T, H, true, 5><<<grid, 4 * 32, 0, s>>>(
                                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                                M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                        else
                            fp8h_p2144_gemm_m64_sa_kernel<OutT, 4, 4, 1, T, H, true, 5><<<grid, 4 * 32, 0, s>>>(
                                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                                M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    } else
                        fp8h_p2144_gemm_m64_kernel<OutT, 4, 4, 1, T, H, true><<<grid, 4 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    return cudaGetLastError();
                }
                if (K == 3072) {
                    if constexpr (T == 4)
                        fp8h_p2144_gemm_m64_kernel<OutT, 4, 6, 1, T, H, true><<<grid, 4 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else if (use_sa && T == 3)
                        fp8h_p2144_gemm_m64_sa_kernel<OutT, 6, 4, 1, T, H, true, 4><<<grid, 6 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    else
                        fp8h_p2144_gemm_m64_kernel<OutT, 6, 4, 1, T, H, true><<<grid, 6 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                    return cudaGetLastError();
                }
                return cudaErrorInvalidValue;
            }
            if (K == 4096 && groups >= 2 && groups <= 8) {
                if constexpr (T == 4)
                    fp8h_p2144_gemm_m64_kernel<OutT, 4, 8, 1, T, H, false><<<grid, 4 * 32, 0, s>>>(
                        act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                        M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
                else if (use_sa && (T == 3 || (T == 2 && !H)))
                    if (use_ef)
                        fp8h_p2144_gemm_m64_sa_kernel<OutT, 8, 4, 2, T, H, false, 3><<<grid, 8 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
                    else
                        fp8h_p2144_gemm_m64_sa_kernel<OutT, 8, 4, 1, T, H, false, 3><<<grid, 8 * 32, 0, s>>>(
                            act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                            M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
                else
                    fp8h_p2144_gemm_m64_kernel<OutT, 8, 4, 1, T, H, false><<<grid, 8 * 32, 0, s>>>(
                        act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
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

    // KT=64 path (e.g., TP4 shared_w2 [5120, 576]): WP=4, SK=1
    if (w.kt == 64) {
        const dim3 grid((Ng / 8 + 3) / 4, groups);
        if (!is_hi) {
            fp8h_p2144_k64_gemv_kernel<OutT, 4, 1, false><<<grid, 4 * 32, 0, s>>>(
                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
        } else {
            fp8h_p2144_k64_gemv_kernel<OutT, 4, 1, true><<<grid, 4 * 32, 0, s>>>(
                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
        }
        return cudaGetLastError();
    }

    auto run_inter_cta_splitk = [&](int gsk) -> cudaError_t {
        const size_t stride = size_t(M) * size_t(w.rows);
        if (gsk <= 1) {
            const dim3 grid(Ng / 8, groups, 1);
            if (!is_hi) {
                fp8h_p2144_splitk_kernel<OutT, 1, false><<<grid, 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, groups, ldsb, 1, 0, skip_start_pos, skip_max_sp);
            } else {
                fp8h_p2144_splitk_kernel<OutT, 1, true><<<grid, 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, groups, ldsb, 1, 0, skip_start_pos, skip_max_sp);
            }
            return cudaGetLastError();
        }
        if (!f32_scratch || f32_cap < size_t(gsk) * stride) return cudaErrorInvalidValue;
        const dim3 grid(Ng / 8, groups, gsk);
        if (!is_hi) {
            fp8h_p2144_splitk_kernel<float, 1, false><<<grid, 32, 0, s>>>(
                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, f32_scratch,
                M, Ng, K, groups, ldsb, gsk, stride, skip_start_pos, skip_max_sp);
        } else {
            fp8h_p2144_splitk_kernel<float, 1, true><<<grid, 32, 0, s>>>(
                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, f32_scratch,
                M, Ng, K, groups, ldsb, gsk, stride, skip_start_pos, skip_max_sp);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        fp8h_reduce_splitk_kernel<OutT><<<int((stride + 255) / 256), 256, 0, s>>>(
            f32_scratch, y, stride, gsk, skip_start_pos, skip_max_sp);
        return cudaGetLastError();
    };

    if (force_grid_sk > 0) {
        return run_inter_cta_splitk(std::min(force_grid_sk, w.n_tiles_k));
    }

    // Wave 66 / Wave 73-r36: W55 high-SK schedules unified for M<=8 and M=9..16 (HI=true);
    // DSV41_W73_FP8H_HI_SK16=1 upgrades HI=true wo_b (SK=4->16,NS=1) & wo_a (SK=8->16,NS=2).
    const dim3 grid(Ng / 8, groups);
    const bool hi_sk16 = w73_fp8h_hi_sk16_enabled();
    const bool ef_on   = fp8h_evict_enabled();
    if (groups == 1) {
        if (K == 5120) {
            if (!is_hi) {
                if (ef_on)
                    fp8h_p2144_gemv_kernel<OutT, 20, 2, 2, false><<<grid, 20 * 32, 0, s>>>(
                        act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                        M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                else
                    fp8h_p2144_gemv_kernel<OutT, 20, 2, 1, false><<<grid, 20 * 32, 0, s>>>(
                        act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                        M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            } else if (hi_sk16 && ef_on) {
                fp8h_p2144_gemv_kernel<OutT, 10, 4, 2, true><<<grid, 10 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            } else {
                fp8h_p2144_gemv_kernel<OutT, 10, 4, 1, true><<<grid, 10 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            }
            return cudaGetLastError();
        }
        if (K == 1280) {
            if (!is_hi)
                fp8h_p2144_gemv_kernel<OutT, 10, 1, 0, false><<<grid, 10 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            else if (hi_sk16 && ef_on)
                fp8h_p2144_gemv_kernel<OutT, 10, 1, 2, true><<<grid, 10 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            else
                fp8h_p2144_gemv_kernel<OutT, 10, 1, 1, true><<<grid, 10 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            return cudaGetLastError();
        }
        if (K == 2048) {
            if (!is_hi)
                fp8h_p2144_gemv_kernel<OutT, 16, 1, 1, false><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            else if (hi_sk16) {
                if (ef_on)
                    fp8h_p2144_gemv_kernel<OutT, 16, 1, 2, true><<<grid, 16 * 32, 0, s>>>(
                        act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                        M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
                else
                    fp8h_p2144_gemv_kernel<OutT, 16, 1, 1, true><<<grid, 16 * 32, 0, s>>>(
                        act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                        M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            } else
                fp8h_p2144_gemv_kernel<OutT, 4, 4, 1, true><<<grid, 4 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            return cudaGetLastError();
        }
        if (K == 3072) {
            if (!is_hi)
                fp8h_p2144_gemv_kernel<OutT, 12, 2, 1, false><<<grid, 12 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            else
                fp8h_p2144_gemv_kernel<OutT, 6, 4, 1, true><<<grid, 6 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            return cudaGetLastError();
        }
        if (K == 768) {
            if (!is_hi)
                fp8h_p2144_gemv_kernel<OutT, 6, 1, 1, false><<<grid, 6 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            else
                fp8h_p2144_gemv_kernel<OutT, 6, 1, 1, true><<<grid, 6 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            return cudaGetLastError();
        }
        if (K == 8192) {
            if (!is_hi)
                fp8h_p2144_gemv_kernel<OutT, 16, 4, 1, false><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            else
                fp8h_p2144_gemv_kernel<OutT, 16, 4, 1, true><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, 1, ldsb, skip_start_pos, skip_max_sp);
            return cudaGetLastError();
        }
    } else if (K == 4096) {
        if (!is_hi) {
            if (ef_on)
                fp8h_p2144_gemv_kernel<OutT, 16, 2, 2, false><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
            else
                fp8h_p2144_gemv_kernel<OutT, 16, 2, 1, false><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
        } else if (hi_sk16) {
            if (ef_on)
                fp8h_p2144_gemv_kernel<OutT, 16, 2, 2, true><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
            else
                fp8h_p2144_gemv_kernel<OutT, 16, 2, 1, true><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                    M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
        } else {
            fp8h_p2144_gemv_kernel<OutT, 8, 4, 1, true><<<grid, 8 * 32, 0, s>>>(
                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, y,
                M, Ng, K, groups, ldsb, skip_start_pos, skip_max_sp);
        }
        return cudaGetLastError();
    }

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
inline void fp8h_free_mat(Fp8hMat& m) {
    if (m.owns_mem && m.base) {
        cudaFree(const_cast<uint32_t*>(m.base));
    }
    m = Fp8hMat{};
}

inline cudaError_t fp8h_encode_mat(
        const uint8_t* raw_w, const uint8_t* raw_scale,
        int rows, int cols, Fp8hMat& out, void* scratch, cudaStream_t s,
        int ld = 0, int ld_scale = 0, int groups = 1) {
    out = Fp8hMat{};
    if (!raw_w || !raw_scale || !fp8h_shape_supported(rows, cols, groups))
        return cudaErrorInvalidValue;

    const int kt = fp8h_tile_kt(cols);
    const int n_tiles_n = rows / 8;
    const int n_tiles_k = cols / kt;
    const size_t base_bytes   = fp8h_base_bytes(rows, cols);
    const size_t base_aligned = fp8h_align_up(base_bytes);
    const size_t grp_bytes    = fp8h_grp_bytes(rows, cols);
    const size_t grp_aligned  = fp8h_align_up(grp_bytes);
    const size_t tail_cap_u32 = fp8h_tail_max_u32(rows, cols);

    uint8_t* tmp_base = static_cast<uint8_t*>(scratch);
    bool own_scratch = false;
    if (!tmp_base) {
        cudaError_t e = cudaMalloc(&tmp_base, fp8h_encode_scratch_bytes(rows, cols));
        if (e != cudaSuccess) return e;
        own_scratch = true;
    }
    auto cleanup = [&]() { if (own_scratch && tmp_base) cudaFree(tmp_base); };

    uint32_t* d_hdr  = reinterpret_cast<uint32_t*>(tmp_base); // [0]=tail_cursor, [1]=lut7
    uint32_t* d_base = reinterpret_cast<uint32_t*>(tmp_base + ALIGN_BYTES);
    uint2*    d_grp  = reinterpret_cast<uint2*>(tmp_base + ALIGN_BYTES + base_aligned);
    uint32_t* d_tail = reinterpret_cast<uint32_t*>(tmp_base + ALIGN_BYTES + base_aligned + grp_aligned);

    cudaError_t e = cudaMemsetAsync(d_hdr, 0, 2 * sizeof(uint32_t), s);
    if (e != cudaSuccess) { cleanup(); return e; }

    e = detail::launch_encode_raw(
        raw_w, rows, cols, ld, d_hdr + 1, d_base, d_grp, d_tail, d_hdr, uint32_t(tail_cap_u32), s);
    if (e != cudaSuccess) { cleanup(); return e; }

    uint32_t h_hdr[2] = {0u, 0u};
    e = cudaMemcpyAsync(h_hdr, d_hdr, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) { cleanup(); return e; }

    const size_t tail_words = size_t(h_hdr[0]);
    const uint32_t lut7     = h_hdr[1];
    if (tail_words > tail_cap_u32) { cleanup(); return cudaErrorMemoryAllocation; }

    const size_t tail_bytes = tail_words * sizeof(uint32_t);
    const size_t tail_alloc = (tail_words + TAIL_GUARD_U32) * sizeof(uint32_t);
    const size_t total_alloc = base_aligned + grp_aligned + tail_alloc;

    uint8_t* final_buf = nullptr;
    e = cudaMalloc(&final_buf, total_alloc);
    if (e != cudaSuccess) { cleanup(); return e; }

    e = cudaMemcpyAsync(final_buf, d_base, base_bytes, cudaMemcpyDeviceToDevice, s);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(final_buf + base_aligned, d_grp, grp_bytes, cudaMemcpyDeviceToDevice, s);
    if (e == cudaSuccess && tail_bytes > 0)
        e = cudaMemcpyAsync(final_buf + base_aligned + grp_aligned, d_tail, tail_bytes, cudaMemcpyDeviceToDevice, s);
    if (e == cudaSuccess)
        e = cudaMemsetAsync(final_buf + base_aligned + grp_aligned + tail_bytes, 0, TAIL_GUARD_U32 * sizeof(uint32_t), s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    cleanup();
    if (e != cudaSuccess) { cudaFree(final_buf); return e; }

    out.base       = reinterpret_cast<const uint32_t*>(final_buf);
    out.grp        = reinterpret_cast<const uint2*>(final_buf + base_aligned);
    out.tail       = reinterpret_cast<const uint32_t*>(final_buf + base_aligned + grp_aligned);
    out.d_lut7     = nullptr;
    out.scale      = raw_scale;
    out.lut7       = lut7;
    out.rows       = rows;
    out.cols       = cols;
    out.n_tiles_n  = n_tiles_n;
    out.n_tiles_k  = n_tiles_k;
    out.bytes      = base_bytes + grp_bytes + tail_bytes;
    out.tail_words = tail_words;
    out.ld_scale   = ld_scale;
    out.groups     = groups;
    out.kt         = kt;
    out.owns_mem   = true;
    return cudaSuccess;
}

inline cudaError_t fp8h_decode_mat(
        const Fp8hMat& m, uint8_t* dst_raw_w, cudaStream_t s, int ld = 0) {
    if (!m.valid() || !dst_raw_w) return cudaErrorInvalidValue;
    const size_t total_tiles = size_t(m.n_tiles_n) * size_t(m.n_tiles_k);
    const int ldb = ld > 0 ? ld : m.cols;
    const int grid = int((total_tiles + 7) / 8);
    if (m.kt == 128) {
        detail::decode_p2144_k128_kernel<<<grid, 256, 0, s>>>(
            m.base, m.grp, m.tail, m.d_lut7, m.lut7, dst_raw_w, ldb, m.n_tiles_n, m.n_tiles_k);
    } else {
        detail::decode_p2144_k64_kernel<<<grid, 256, 0, s>>>(
            m.base, m.grp, m.tail, m.d_lut7, m.lut7, dst_raw_w, ldb, m.n_tiles_n, m.n_tiles_k);
    }
    return cudaGetLastError();
}

// ----------------------------------------------------------------------------
// Public API: Single-Slab Multi-Matrix Async Boot Encoder (1 cudaMalloc, 0 syncs)
// ----------------------------------------------------------------------------
inline cudaError_t fp8h_slab_alloc(
        Fp8hSlab& slab, size_t total_base_bytes_aligned, size_t total_grp_bytes_aligned,
        size_t total_raw_bytes, int max_mats, cudaStream_t s, int tail_reserve_pct = 13) {
    slab = Fp8hSlab{};
    if (total_base_bytes_aligned == 0 || total_grp_bytes_aligned == 0 || max_mats <= 0)
        return cudaErrorInvalidValue;

    const size_t base_cap = fp8h_align_up(total_base_bytes_aligned);
    const size_t grp_cap  = fp8h_align_up(total_grp_bytes_aligned);
    const size_t tail_reserve_bytes = fp8h_align_up(
        std::max<size_t>(4096, (total_raw_bytes * size_t(std::max(1, tail_reserve_pct)) + 99u) / 100u));
    const uint32_t tail_cap_u32 = uint32_t(tail_reserve_bytes / sizeof(uint32_t));
    const size_t tail_alloc_bytes = fp8h_align_up(tail_reserve_bytes + size_t(TAIL_GUARD_U32) * sizeof(uint32_t));
    const size_t meta_bytes = fp8h_align_up((1 + size_t(max_mats)) * sizeof(uint32_t));
    const size_t total_bytes = base_cap + grp_cap + tail_alloc_bytes + meta_bytes;

    uint8_t* mem = nullptr;
    cudaError_t e = cudaMalloc(&mem, total_bytes);
    if (e != cudaSuccess) return e;

    uint32_t* tail_base = reinterpret_cast<uint32_t*>(mem + base_cap + grp_cap);
    uint32_t* meta      = reinterpret_cast<uint32_t*>(mem + base_cap + grp_cap + tail_alloc_bytes);
    e = cudaMemsetAsync(meta, 0, sizeof(uint32_t), s);
    if (e == cudaSuccess)
        e = cudaMemsetAsync(tail_base + tail_cap_u32, 0, TAIL_GUARD_U32 * sizeof(uint32_t), s);
    if (e != cudaSuccess) { cudaFree(mem); return e; }

    slab.base          = mem;
    slab.total_bytes   = total_bytes;
    slab.base_cap      = base_cap;
    slab.base_used     = 0;
    slab.grp_cap       = grp_cap;
    slab.grp_used      = 0;
    slab.tail_base     = tail_base;
    slab.d_tail_cursor = meta;
    slab.d_lut7_buf    = meta + 1;
    slab.tail_cap_u32  = tail_cap_u32;
    slab.tail_used_u32 = 0;
    slab.lut7_cap      = max_mats;
    slab.mat_count     = 0;
    return cudaSuccess;
}

inline cudaError_t fp8h_slab_encode_mat(
        Fp8hSlab& slab, const uint8_t* raw_w, const uint8_t* raw_scale,
        int rows, int cols, Fp8hMat& out, cudaStream_t s,
        int ld = 0, int ld_scale = 0, int groups = 1) {
    out = Fp8hMat{};
    if (!slab.base || !raw_w || !raw_scale || !fp8h_shape_supported(rows, cols, groups))
        return cudaErrorInvalidValue;
    if (slab.mat_count >= slab.lut7_cap) return cudaErrorMemoryAllocation;

    const int kt = fp8h_tile_kt(cols);
    const size_t bb = fp8h_base_bytes(rows, cols), bstep = fp8h_align_up(bb);
    const size_t gb = fp8h_grp_bytes(rows, cols),  gstep = fp8h_align_up(gb);
    if (slab.base_used + bstep > slab.base_cap || slab.grp_used + gstep > slab.grp_cap)
        return cudaErrorMemoryAllocation;

    uint32_t* dst_base = reinterpret_cast<uint32_t*>(slab.base + slab.base_used);
    uint2*    dst_grp  = reinterpret_cast<uint2*>(slab.base + slab.base_cap + slab.grp_used);
    uint32_t* d_lut7   = slab.d_lut7_buf + slab.mat_count;

    cudaError_t e = detail::launch_encode_raw(
        raw_w, rows, cols, ld, d_lut7, dst_base, dst_grp,
        slab.tail_base, slab.d_tail_cursor, slab.tail_cap_u32, s);
    if (e != cudaSuccess) return e;

    slab.base_used += bstep;
    slab.grp_used  += gstep;
    slab.mat_count += 1;

    out.base      = dst_base;
    out.grp       = dst_grp;
    out.tail      = slab.tail_base;
    out.d_lut7    = d_lut7; // populated to host `out.lut7` on fp8h_slab_finalize()
    out.scale     = raw_scale;
    out.lut7      = 0u;
    out.rows      = rows;
    out.cols      = cols;
    out.n_tiles_n = rows / 8;
    out.n_tiles_k = cols / kt;
    out.bytes     = bb + gb;
    out.ld_scale  = ld_scale;
    out.groups    = groups;
    out.kt        = kt;
    out.owns_mem  = false;
    return cudaSuccess;
}

// Single sync after encoding all matrices: copies tail_used & all lut7 values to host descriptors.
inline cudaError_t fp8h_slab_finalize(Fp8hSlab& slab, Fp8hMat* mats, int n_mats, cudaStream_t s) {
    if (!slab.base || !slab.d_tail_cursor || n_mats != slab.mat_count) return cudaErrorInvalidValue;
    uint32_t used = 0u;
    cudaError_t e = cudaMemcpyAsync(&used, slab.d_tail_cursor, sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    uint32_t h_lut[512];
    const bool stack_ok = (n_mats <= 512);
    uint32_t* dst_lut = stack_ok ? h_lut : new uint32_t[n_mats];
    e = cudaMemcpyAsync(dst_lut, slab.d_lut7_buf, size_t(n_mats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) {
        slab.tail_used_u32 = used;
        for (int i = 0; i < n_mats; ++i) mats[i].lut7 = dst_lut[i];
        // Zero guard right after actual tail_used as well
        if (used <= slab.tail_cap_u32) {
            e = cudaMemsetAsync(slab.tail_base + used, 0, TAIL_GUARD_U32 * sizeof(uint32_t), s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        } else {
            e = cudaErrorMemoryAllocation;
        }
    }
    if (!stack_ok) delete[] dst_lut;
    return e;
}

inline void fp8h_slab_free(Fp8hSlab& slab) {
    if (slab.base) cudaFree(slab.base);
    slab = Fp8hSlab{};
}

// ----------------------------------------------------------------------------
// Public API: Fused FP8H-P2144 GEMV/GEMM (BF16-out, F32-out, Grouped wo_a, Split-K)
// ----------------------------------------------------------------------------
inline cudaError_t fp8h_gemm_bf16_out(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8hMat& w, __nv_bfloat16* y, int M,
        float* f32_scratch, size_t f32_cap, cudaStream_t s,
        const int32_t* skip_start_pos = nullptr, int skip_max_sp = -1) {
    return detail::dispatch_gemm_impl<__nv_bfloat16>(
        act_fp8, act_scale, w, y, M, f32_scratch, f32_cap, s,
        0, 0, skip_start_pos, skip_max_sp);
}

// Wave 73-r15 / r19 (Cut 2 + Cut A): Parity-Known Direct-TX + Last-CTA Doorbell for wo_b
// (M = 1..16 via BN=8 640 CTAs; or M >= SMEMA_MIN_M && M <= 32 via SMEM-A BN=32 160 CTAs).
inline cudaError_t fp8h_gemm_bf16_direct_tx(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8hMat& w, int M,
        const aldrise_dsv41::DecodeDirectTx& dtx, cudaStream_t s) {
    if (!act_fp8 || !act_scale || !w.valid() || !dtx.active() ||
        M < 1 || M > 32 || w.groups != 1 || w.cols != 2048 ||
        w.rows != 5120 || w.kt != 128)
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(act_fp8) & 31u) != 0 ||
        (reinterpret_cast<uintptr_t>(act_scale) & 3u) != 0)
        return cudaErrorInvalidValue;
    const int ldsb = w.ld_scale > 0 ? w.ld_scale : (w.cols / 32);
    if (w73_dense_smema_mode() == 1 && M >= w73_dense_smema_min_m()) {
        if (dtx.total_ctas != uint32_t(w.rows / 64)) return cudaErrorInvalidValue;
        const dim3 grid(w.rows / 64, 1, 1);
        auto run_dtx = [&](auto ttag, auto htag) -> cudaError_t {
            constexpr int T = decltype(ttag)::value;
            constexpr bool H = decltype(htag)::value;
            constexpr int MIN_BLK = (T == 1) ? 4 : 3;
            if (fp8h_evict_enabled())
                detail::fp8h_w73_smema_kernel<__nv_bfloat16, 8, T, H, true, 2, MIN_BLK, true>
                    <<<grid, 8 * 32, 0, s>>>(
                        act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, nullptr,
                        M, w.rows, w.cols, 1, ldsb, 1, 0, nullptr, -1, dtx);
            else
                detail::fp8h_w73_smema_kernel<__nv_bfloat16, 8, T, H, true, 1, MIN_BLK, true>
                    <<<grid, 8 * 32, 0, s>>>(
                        act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, nullptr,
                        M, w.rows, w.cols, 1, ldsb, 1, 0, nullptr, -1, dtx);
            return cudaGetLastError();
        };
        if (M <= 8)       return run_dtx(std::integral_constant<int, 1>{}, std::true_type{});
        else if (M <= 16) return run_dtx(std::integral_constant<int, 1>{}, std::false_type{});
        else if (M <= 24) return run_dtx(std::integral_constant<int, 2>{}, std::true_type{});
        else              return run_dtx(std::integral_constant<int, 2>{}, std::false_type{});
    }
    if (M > 16 || dtx.total_ctas != uint32_t(w.rows / 8)) return cudaErrorInvalidValue;
    const dim3 grid(w.rows / 8, 1);
    if (M <= 8) {
        detail::fp8h_p2144_gemv_kernel<__nv_bfloat16, 16, 1, 1, false, true>
            <<<grid, 16 * 32, 0, s>>>(
                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, nullptr,
                M, w.rows, w.cols, 1, ldsb, nullptr, -1, dtx);
    } else if (w73_fp8h_hi_sk16_enabled()) {
        if (fp8h_evict_enabled())
            detail::fp8h_p2144_gemv_kernel<__nv_bfloat16, 16, 1, 2, true, true>
                <<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, nullptr,
                    M, w.rows, w.cols, 1, ldsb, nullptr, -1, dtx);
        else
            detail::fp8h_p2144_gemv_kernel<__nv_bfloat16, 16, 1, 1, true, true>
                <<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, nullptr,
                    M, w.rows, w.cols, 1, ldsb, nullptr, -1, dtx);
    } else {
        detail::fp8h_p2144_gemv_kernel<__nv_bfloat16, 4, 4, 1, true, true>
            <<<grid, 4 * 32, 0, s>>>(
                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, nullptr,
                M, w.rows, w.cols, 1, ldsb, nullptr, -1, dtx);
    }
    return cudaGetLastError();
}

// Wave 73-r19 (Cut A): Fused FP8H SMEM-A grouped wo_a -> direct MXFP8 (fp8 + UE8M0)
// via L2-resident split-K partial reduction + BF16-rounded block-32 quant epilogue.
inline cudaError_t fp8h_grouped_woa_fp8_out(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8hMat& w, uint8_t* out_fp8, uint8_t* out_scale,
        int M, int g_local, float* f32_scratch, size_t f32_cap, cudaStream_t s) {
    if (!act_fp8 || !act_scale || !out_fp8 || !out_scale || !f32_scratch ||
        !w.valid() || M < 1 || M > 64 || g_local <= 0 || (w.rows % g_local) != 0 ||
        w.kt != 128)
        return cudaErrorInvalidValue;
    const int Ng = w.rows / g_local;
    const int K  = w.cols;
    if ((Ng & 63) != 0 || (reinterpret_cast<uintptr_t>(act_fp8) & 31u) != 0 ||
        (reinterpret_cast<uintptr_t>(act_scale) & 3u) != 0)
        return cudaErrorInvalidValue;
    const size_t stride = size_t(M) * size_t(w.rows);
    if (f32_cap < stride) return cudaErrorInvalidValue;
    const int ldsb = w.ld_scale > 0 ? w.ld_scale : (K / 32);
    const bool ef = fp8h_evict_enabled();
    if (w73_fp8h_woa_p2144_enabled() && K == 4096 && g_local >= 2 && g_local <= 8 && M <= 16) {
        const dim3 grid(Ng / 8, g_local);
        const bool is_hi   = (M > 8);
        const bool hi_sk16 = w73_fp8h_hi_sk16_enabled();
        if (!is_hi) {
            if (ef)
                detail::fp8h_p2144_gemv_kernel<float, 16, 2, 2, false><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, f32_scratch,
                    M, Ng, K, g_local, ldsb, nullptr, -1);
            else
                detail::fp8h_p2144_gemv_kernel<float, 16, 2, 1, false><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, f32_scratch,
                    M, Ng, K, g_local, ldsb, nullptr, -1);
        } else if (hi_sk16) {
            if (ef)
                detail::fp8h_p2144_gemv_kernel<float, 16, 2, 2, true><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, f32_scratch,
                    M, Ng, K, g_local, ldsb, nullptr, -1);
            else
                detail::fp8h_p2144_gemv_kernel<float, 16, 2, 1, true><<<grid, 16 * 32, 0, s>>>(
                    act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, f32_scratch,
                    M, Ng, K, g_local, ldsb, nullptr, -1);
        } else {
            detail::fp8h_p2144_gemv_kernel<float, 8, 4, 1, true><<<grid, 8 * 32, 0, s>>>(
                act_fp8, act_scale, w.base, w.grp, w.tail, w.lut7, w.scale, f32_scratch,
                M, Ng, K, g_local, ldsb, nullptr, -1);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        const size_t total_wg = size_t(M) * size_t(w.rows >> 5);
        detail::fp8h_reduce_splitk_to_fp8_kernel<<<int((total_wg + 7) / 8), 256, 0, s>>>(
            f32_scratch, out_fp8, out_scale, M, w.rows, 1);
        return cudaGetLastError();
    }
    const int n_cta_n = (Ng >> 6) * g_local;
    const int gsk = detail::choose_smema_gsk(n_cta_n, w.n_tiles_k, M, stride, f32_scratch, f32_cap);
    cudaError_t e = (g_local == 1)
        ? (ef ? detail::launch_fp8h_w73_smema_shape<float, true, 2>(
                    act_fp8, act_scale, w, f32_scratch, M, Ng, K, 1, ldsb, gsk, stride, s, nullptr, -1)
              : detail::launch_fp8h_w73_smema_shape<float, true, 1>(
                    act_fp8, act_scale, w, f32_scratch, M, Ng, K, 1, ldsb, gsk, stride, s, nullptr, -1))
        : (ef ? detail::launch_fp8h_w73_smema_shape<float, false, 2>(
                    act_fp8, act_scale, w, f32_scratch, M, Ng, K, g_local, ldsb, gsk, stride, s, nullptr, -1)
              : detail::launch_fp8h_w73_smema_shape<float, false, 1>(
                    act_fp8, act_scale, w, f32_scratch, M, Ng, K, g_local, ldsb, gsk, stride, s, nullptr, -1));
    if (e != cudaSuccess) return e;
    const size_t total_wg = size_t(M) * size_t(w.rows >> 5);
    detail::fp8h_reduce_splitk_to_fp8_kernel<<<int((total_wg + 7) / 8), 256, 0, s>>>(
        f32_scratch, out_fp8, out_scale, M, w.rows, gsk);
    return cudaGetLastError();
}

inline cudaError_t fp8h_gemm_f32_out(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8hMat& w, float* y, int M,
        float* f32_scratch, size_t f32_cap, cudaStream_t s,
        const int32_t* skip_start_pos = nullptr, int skip_max_sp = -1) {
    return detail::dispatch_gemm_impl<float>(
        act_fp8, act_scale, w, y, M, f32_scratch, f32_cap, s,
        0, 0, skip_start_pos, skip_max_sp);
}

inline cudaError_t fp8h_grouped_woa_bf16_out(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8hMat& w, __nv_bfloat16* y, int M, int g_local,
        float* f32_scratch, size_t f32_cap, cudaStream_t s) {
    return detail::dispatch_gemm_impl<__nv_bfloat16>(
        act_fp8, act_scale, w, y, M, f32_scratch, f32_cap, s,
        g_local, 0, nullptr, -1);
}

inline cudaError_t fp8h_gemm_bf16_out_splitk(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8hMat& w, __nv_bfloat16* y, int M, int grid_sk,
        float* f32_scratch, size_t f32_cap, cudaStream_t s,
        int g_local = 0) {
    return detail::dispatch_gemm_impl<__nv_bfloat16>(
        act_fp8, act_scale, w, y, M, f32_scratch, f32_cap, s,
        g_local, grid_sk, nullptr, -1);
}

inline cudaError_t fp8h_gemm_f32_out_splitk(
        const uint8_t* act_fp8, const uint8_t* act_scale,
        const Fp8hMat& w, float* y, int M, int grid_sk,
        float* f32_scratch, size_t f32_cap, cudaStream_t s,
        int g_local = 0) {
    return detail::dispatch_gemm_impl<float>(
        act_fp8, act_scale, w, y, M, f32_scratch, f32_cap, s,
        g_local, grid_sk, nullptr, -1);
}

} // namespace v2_fp8h
