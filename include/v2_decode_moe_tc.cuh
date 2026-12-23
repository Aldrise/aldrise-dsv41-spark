#pragma once
// ============================================================================
// Wave 43B (W43B-TC-MOE-C8): Hybrid Blackwell sm_121a Tensor-Core Grouped
// MXFP4xMXFP8 Decode MoE (M = 8..64) for ALDRISE DSV41.
//
// Per-expert dynamic split (device-side, 100% CUDA-Graph-capture safe):
//   * Cold experts (count <  T_tc): existing scalar CSF v2_decode_moe.cuh
//     kernels (weights read once, zero MMA padding waste).
//   * Hot  experts (count >= T_tc): small-M m16n8k32 block-scaled MMA tiles
//     (BN_I=64 gate+up fused SwiGLU -> MXFP8 y/ys; BN_OUT=64 W2 FP32 pair out)
//     using the exact v2 packed weight layout [E][K/128][N][64 B] and the
//     exact Codec UE8M0 scale tables. Each hot expert's weights are streamed
//     from DRAM exactly once across ALL rows of that expert (BM=32 covers up
//     to 32 rows in a single weight pass; BM=16 re-streams for count > 16).
//
// MMA: mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32
//      .row.col.f32.e4m3.e4m3.f32.ue8m0  (proven on GB10 sm_121a).
//      Native MXFP4 e2m1 weights are expanded bit-exactly to e4m3 in
//      registers (2 PRMT ops / 4 weights); activations are the native
//      block-32 E4M3 + UE8M0 MXFP8 tensors. This is mathematically identical
//      to e4m3 x e2m1 at native FP8 activation precision.
//
// Accumulation contract (matches scalar CSF FP32 semantics):
//   gate_up: cold scalar writes y/ys at global sorted pair slots; hot TC
//            writes the same y/ys layout (SwiGLU + route + BF16 round + block32
//            UE8M0 quantization identical to scalar quant()).
//   down:    cold scalar writes FP32 cold_out[M, H]; hot TC writes FP32
//            hot_out[pair*6+j slot, H]; epilogue sums cold_out + hot pairs
//            (fixed token-route order) + shared, then rounds once to BF16.
// ============================================================================
#include "v2_decode_moe.cuh"
#include "v2_pdl.cuh"
#include "v2_decode_plan.cuh"
#include "v2_direct_tx.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace v2_decode_moe_tc {
using namespace v2_moe;
using namespace v2_moe::decode;

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = unsigned long long;
using bf16 = __nv_bfloat16;

// ----------------------------------------------------------------------------
// Hybrid plan
// ----------------------------------------------------------------------------
struct HybridPlan {
    // Full sorted token[]/route[] arrays are kept in cold.* for ALL m*K pairs.
    // cold.groups[]/order[]/tile_count contain ONLY cold experts (each <= 7
    // rows so the scalar path never splits one expert into multiple tiles).
    Plan cold;
    int active_m; // Wave 66: live row count (<= m); padded rows active_m..m-1 skipped
    int hot_count;
    int hot_expert[E];
    int hot_begin[E];
    int hot_count_rows[E];
    // Token route ordinal -> sorted pair slot, and per-pair hot marker.
    int tok_slot[MaxM * TopK];
    u8 slot_hot[MaxPairs];
};

#ifndef DSV41_NO_TC_MOE_KERNELS_DEF

// One block, 512 threads, device-only (graph-capture safe). T_tc runtime.
// Wave 45: parallel two-level warp scans for expert positions + hot/cold
// compaction (replaces the serial thread-0 E=384 loop; identical output).
__global__ void k_build_hybrid_plan(HybridPlan* __restrict__ hp,
                                   const aldrise_dsv41::v2_decode_plan_detail::Route48* __restrict__ routes,
                                   int m, int t_tc,
                                   const int* __restrict__ d_active_rows = nullptr) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    __shared__ int counts[E];
    __shared__ int cursor[E];
    __shared__ int wpos[16], whot[16], wcold[16];
    __shared__ int s_hot, s_cold;
    if (tid < E) counts[tid] = 0;
    if (tid == 0) { s_hot = 0; s_cold = 0; }
    __syncthreads();
    // Wave 66: In-Graph Verify-Truncation MoE Masking (skip unused rows act_m..m-1
    // so they add 0 unique routed experts and 0 hot-tile rows; bit-exact on 0..act_m-1).
    const int act_m = d_active_rows ? max(1, min(m, *d_active_rows)) : m;
    const int pairs = act_m * TopK;
    for (int p = tid; p < pairs; p += blockDim.x) {
        const int t = p / TopK, j = p - t * TopK;
        const int e = routes[t].ids[j];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    const int c = (tid < E) ? counts[tid] : 0;
    const int vh = (tid < E && c >= t_tc) ? 1 : 0;
    const int vc = (tid < E && c > 0 && c < t_tc) ? 1 : 0;
    int sp = c, sh = vh, sc = vc;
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
        int wp = (lane < 16) ? wpos[lane] : 0;
        int wh = (lane < 16) ? whot[lane] : 0;
        int wc = (lane < 16) ? wcold[lane] : 0;
        const int op = wp, oh = wh, oc = wc;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int ap = __shfl_up_sync(0xffffffffu, wp, off);
            const int ah = __shfl_up_sync(0xffffffffu, wh, off);
            const int ac = __shfl_up_sync(0xffffffffu, wc, off);
            if (lane >= off) { wp += ap; wh += ah; wc += ac; }
        }
        if (lane < 16) { wpos[lane] = wp - op; whot[lane] = wh - oh; wcold[lane] = wc - oc; }
        if (lane == 15) { s_hot = wh; s_cold = wc; }
    }
    __syncthreads();
    if (tid < E) {
        const int pe = wpos[warp] + (sp - c);
        const int he = whot[warp] + (sh - vh);
        const int ce = wcold[warp] + (sc - vc);
        cursor[tid] = pe;
        if (c > 0) {
            if (c >= t_tc) {
                hp->hot_expert[he] = tid;
                hp->hot_begin[he] = pe;
                hp->hot_count_rows[he] = c;
            } else {
                hp->cold.groups[ce].expert = tid;
                hp->cold.groups[ce].begin = pe;
                hp->cold.groups[ce].count = c;
                hp->cold.groups[ce].reserved = 0;
                hp->cold.order[ce] = ce;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        hp->active_m = act_m;
        hp->hot_count = s_hot;
        hp->cold.tile_count = s_cold;
        hp->cold.active = s_cold;
        hp->cold.max_tile_rows = 8;
    }
    for (int p = tid; p < pairs; p += blockDim.x) {
        const int t = p / TopK, j = p - t * TopK;
        const int e = routes[t].ids[j];
        if (e >= 0 && e < E) {
            const int slot = atomicAdd(&cursor[e], 1);
            hp->cold.token[slot] = t;
            hp->cold.route[slot] = routes[t].w[j];
            hp->tok_slot[t * TopK + j] = slot;
            hp->slot_hot[slot] = (counts[e] >= t_tc) ? 1 : 0;
        }
    }
}

inline cudaError_t launch_build_hybrid_plan(HybridPlan* plan,
                                            const aldrise_dsv41::v2_decode_plan_detail::Route48* routes,
                                            int m, int t_tc, cudaStream_t s,
                                            const int* d_active_rows = nullptr) {
    if (!plan || !routes || m < 1 || m > MaxM || t_tc < 2 || t_tc > 8)
        return cudaErrorInvalidValue;
    k_build_hybrid_plan<<<1, 512, 0, s>>>(plan, routes, m, t_tc, d_active_rows);
    return cudaGetLastError();
}

// ----------------------------------------------------------------------------
// Parameters
// ----------------------------------------------------------------------------
struct DecodeRedAsync {
    bf16* tx_s0 = nullptr;
    bf16* tx_s1 = nullptr;
    u32* band_ready = nullptr;
    u32* band_cnt = nullptr;
    const u32* seq_ptr = nullptr;
    const u32* token_ptr = nullptr;
    const u32* dflag_seq = nullptr;
    int active = 0;
    int mode = 0; // 1..3: Direct-TX; 4..7: r38 L2-Band-Copy; 8..9: r40 Banded Owner-AG
    int rank = -1; // TP rank (0..3); skips self-shard copy in Banded Owner-AG
};

struct TcParams {
    const u8* w1_packed = nullptr; // [E][H/128][I][64 B]
    const u8* w3_packed = nullptr; // [E][H/128][I][64 B]
    const u8* w2_packed = nullptr; // [E][I/128][H][64 B] + [E][H][32 B] tail
    ScaleTable z13{};              // per expert Codec<N13>
    ScaleTable z2{};               // per expert Codec<N2>
    const HybridPlan* plan = nullptr;
    const u8* x = nullptr;         // [M, H] E4M3
    const u8* xs = nullptr;        // [M, H/32] UE8M0
    u8* y = nullptr;               // [M*K, I] E4M3 scratch (sorted pair slots)
    u8* ys = nullptr;              // [M*K, I/32] UE8M0 scratch
    const float* shared = nullptr; // [M, H] nullable
    bf16* out = nullptr;           // [M, H]
    float* cold_out = nullptr;     // [M, H] FP32
    float* hot_out = nullptr;      // [M*K, H] FP32 (indexed by sorted slot)
    int m = 0;
    int pdl = 0;
    DecodeRedAsync redasync{};
    aldrise_dsv41::DecodeDirectTx dtx{};
};

namespace detail_tc {

// Exact e2m1x4 -> e4m3x4 expansion (proven 2-PRMT form, matches
// dsv41_aldrise.cuh cvt_e2m1x4_to_e4m3x4 bit-for-bit for all 16 nibbles).
__device__ __forceinline__ u32 expand_e2m1x4(u32 x) {
    const u32 mag = __byte_perm(0x3c383000u, 0x4c484440u, x & 0x7777u);
    const u32 signs = __byte_perm(0x80008000u, 0x80008000u, x >> 3);
    return mag | signs;
}

__device__ __forceinline__ void mma_bs(
    float& d0, float& d1, float& d2, float& d3,
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1,
    u32 sa, u32 sb, int byte_id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
        "%14, {%15,%16}, %17, {%18,%19};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sa), "h"((u16)byte_id), "h"((u16)0),
          "r"(sb), "h"((u16)byte_id), "h"((u16)0));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sa; (void)sb; (void)byte_id;
#endif
}

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, u64) {
    // NOTE: sm_121a (GB10) traps on cp.async.cg...L2::cache_hint (validated:
    // probe_cp2 -> illegal instruction). Plain .cg cp.async is proven safe.
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ u64 pol_keep() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ u64 pol_stream() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ u16 ld_u16(const u8* p) {
    return *reinterpret_cast<const u16*>(p);
}
__device__ __forceinline__ u32 ld_u32(const u8* p) {
    return *reinterpret_cast<const u32*>(p);
}
__device__ __forceinline__ float bf_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float swiglu_route(float g, float u, float route) {
    g = fminf(bf_round(g), 10.f);
    u = fmaxf(-10.f, fminf(bf_round(u), 10.f));
    return bf_round((g / (1.f + expf(-g))) * u * route);
}

constexpr int SB_STRIDE = 80; // 64 B row padded to 80 B: conflict-free reads

__device__ __forceinline__ void ld_v8_ef_tc(const void* p, u32 (&v)[8]) {
    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
                   "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
                 : "l"(p));
}
__device__ __forceinline__ uint4 ld_v4_ef_tc(const void* p, u64 pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}

} // namespace detail_tc

// Wave 52-A: opt-in toggle for evict_first v8.u32 streaming TC MoE + SMEM cold W2.
inline bool w52_moe_fast() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W52_MOE_FAST");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// Swap AB for <=8 sorted slots. Eight warps cover 128 weight rows
// (64 gate + 64 up, or 128 down). Each lane feeds A scale row g or
// g+8 according to t parity and B scale token g, irrespective of t.
template<bool Down>
__device__ __forceinline__ void bm8_body(TcParams p) {
    using namespace detail_tc;
    constexpr int N = Down ? H : I, D = Down ? I : H;
    constexpr int BN = Down ? 128 : 64, Tasks = N / BN;
    constexpr int Steps = (D + 127) / 128;
    __shared__ __align__(128) u8 weight[2][128 * SB_STRIDE];
    __shared__ __align__(128) u8 act[2][8 * 128];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const HybridPlan* hp = p.plan;
    const int tasks = hp->hot_count * Tasks;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        const int hi = task / Tasks, n0 = (task % Tasks) * BN;
        const int count = hp->hot_count_rows[hi];
        if (count > 8) continue; // handled by the disjoint BM16 launch
        const int begin = hp->hot_begin[hi], e = hp->hot_expert[hi];
        const auto table = Down ? p.z2 : p.z13;
        const int channel = n0 + (warp * 16) % BN;
        const int scale_row = channel + g + (t & 1) * 8 + (!Down && warp >= 4 ? I : 0);
        Codec<D / 32> codec(table.data + size_t(e) * table.stride, scale_row);
        const int scale_slot = begin + (g < count ? g : 0);
        const int token = Down ? scale_slot : hp->cold.token[scale_slot];
        const u8* sx = (Down ? p.ys : p.xs) + token * (D / 32);
        const int row = (tid >> 3) & 7;
        const int slot = begin + (row < count ? row : 0);
        const int ar = Down ? slot : hp->cold.token[slot];
        const u8* ax = (Down ? p.y : p.x) + ar * D;

        auto stage = [&](int k) {
            const int buf = k & 1;
            if (Down && k == 4) {
                const size_t off = size_t(E) * H * 256 + (size_t(e) * H + n0) * 32;
                cp_async16(smem_u32(weight[buf] + (tid >> 1) * SB_STRIDE + (tid & 1) * 16),
                           p.w2_packed + off + tid * 16, 0);
                if (tid < 64 && (tid & 7) < 4)
                    cp_async16(smem_u32(act[buf] + row * 128 + ((tid & 7) ^ row) * 16),
                               ax + 512 + (tid & 7) * 16, 0);
            } else {
                const size_t off = ((size_t(e) * (D / 128) + k) * N + n0) * 64 + tid * 16;
                u8* dst = weight[buf] + (tid >> 2) * SB_STRIDE + (tid & 3) * 16;
                cp_async16(smem_u32(dst), (Down ? p.w2_packed : p.w1_packed) + off, 0);
                cp_async16(smem_u32(dst + 64 * SB_STRIDE),
                           Down ? p.w2_packed + off + 64 * 64 : p.w3_packed + off, 0);
                if (tid < 64)
                    cp_async16(smem_u32(act[buf] + row * 128 + ((tid & 7) ^ row) * 16),
                               ax + k * 128 + (tid & 7) * 16, 0);
            }
            cp_commit();
        };

        float acc[4] = {};
        stage(0);
#pragma unroll 1
        for (int k = 0; k < Steps; ++k) {
            if (k + 1 < Steps) {
                stage(k + 1);
                cp_wait<1>();
            } else cp_wait<0>();
            __syncthreads();
            if (!(k & 7)) codec.load(k >> 3);
            const int b0 = k * 4;
            u32 sa = codec.get(b0) | (codec.get(b0 + 1) << 8);
            if (!Down || k < 4) sa |= (codec.get(b0 + 2) << 16) | (codec.get(b0 + 3) << 24);
            // W2 scales have 18 B pitch. Never read a u32 at an odd row.
            u32 sb;
            if constexpr (Down) {
                sb = ld_u16(sx + b0);
                if (k < 4) sb |= u32(ld_u16(sx + b0 + 2)) << 16;
            } else sb = ld_u32(sx + b0);
            const u8* w0 = weight[k & 1] + (warp * 16 + g) * SB_STRIDE + 2 * t;
            const u8* w1 = w0 + 8 * SB_STRIDE;
            const u8* x = act[k & 1] + g * 128 + 4 * t;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (Down && k == 4 && b >= 2) break;
                const int off = b * 16;
                mma_bs(acc[0], acc[1], acc[2], acc[3],
                       expand_e2m1x4(ld_u16(w0 + off)), expand_e2m1x4(ld_u16(w1 + off)),
                       expand_e2m1x4(ld_u16(w0 + off + 8)), expand_e2m1x4(ld_u16(w1 + off + 8)),
                       ld_u32(x + ((2 * b) ^ g) * 16), ld_u32(x + ((2 * b + 1) ^ g) * 16),
                       sa, sb, b);
            }
            __syncthreads();
        }
        // C[g + 8*h, 2*t + j] is channel-major. Retire the weight
        // buffers before exchanging gate/up and transposing for quant.
        if constexpr (Down) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = 2 * t + j;
                if (r < count) {
                    float* out = p.hot_out + (begin + r) * H + channel + g;
                    out[0] = acc[j];
                    out[8] = acc[2 + j];
                }
            }
        } else {
            auto up = reinterpret_cast<float4*>(weight[0]);
            auto values = reinterpret_cast<float*>(weight[1]);
            if (warp >= 4) up[tid - 128] = make_float4(acc[0], acc[1], acc[2], acc[3]);
            __syncthreads();
            if (warp < 4) {
                const float4 u = up[tid];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r = 2 * t + j;
                    if (r < count) {
                        const float route = hp->cold.route[begin + r];
                        float* v = values + r * 68 + warp * 16 + g;
                        v[0] = swiglu_route(acc[j], j ? u.y : u.x, route);
                        v[8] = swiglu_route(acc[2 + j], j ? u.w : u.z, route);
                    }
                }
            }
            __syncthreads();
            for (int i = warp; i < count * 2; i += 8) {
                const int r = i >> 1, col = (i & 1) * 32 + lane;
                const float v = values[r * 68 + col];
                float mag = fabsf(v);
#pragma unroll
                for (int d = 16; d; d >>= 1)
                    mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, d));
                const u32 bits = __float_as_uint(fmaxf(mag, 1.e-4f) * (1.f / 448.f));
                const unsigned ex = min(254u, (bits + 0x7fffffu) >> 23);
                p.y[(begin + r) * I + n0 + col] =
                    __nv_cvt_float_to_fp8(v / scale(ex), __NV_SATFINITE, __NV_E4M3);
                if (!lane) p.ys[(begin + r) * N2 + n0 / 32 + (i & 1)] = u8(ex);
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256, 2) void gate_up_tc_bm8_kernel(TcParams p) {
    bm8_body<false>(p);
}
__global__ __launch_bounds__(256, 2) void down_tc_bm8_kernel(TcParams p) {
    bm8_body<true>(p);
}

// ----------------------------------------------------------------------------
// Hot W13 kernel: one task = (hot expert, 64 I channels) -> gate+up + SwiGLU
// + MXFP8 block-32 quant. All rows of the expert are processed in one weight
// pass for BM=32 (count <= 32). 8 warps x 8 I channels = 64 gate + 64 up.
// ----------------------------------------------------------------------------
template <int BM, bool LargeOnly = false>
__global__ __launch_bounds__(256, 2) void gate_up_tc_kernel(TcParams p) {
    using namespace detail_tc;
    static_assert(BM == 16 || BM == 32, "BM");
    constexpr int NT = BM / 16;
    constexpr int BN_I = 64;
    constexpr int I_BLOCKS = I / BN_I; // 9
    constexpr int K_BLOCKS = H / 128;  // 40
    constexpr int B_ROWS = 2 * BN_I;   // 128 (0..63 gate, 64..127 up)
    constexpr int B_BYTES = B_ROWS * SB_STRIDE;

    __shared__ __align__(128) u8 sB[2][B_BYTES];
    __shared__ __align__(128) u8 sA[2][BM * 128];
    __shared__ __align__(128) float sY[BM * BN_I];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const u64 pkeep = 0;
    const u64 pstream = 0;
    const HybridPlan* hp = p.plan;
    const int total_tasks = hp->hot_count * I_BLOCKS;
    const short lane_row_par = (short)(t & 1);

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int hi = task / I_BLOCKS;
        const int ib = task - hi * I_BLOCKS;
        const int e = hp->hot_expert[hi];
        const int begin = hp->hot_begin[hi];
        const int cnt = hp->hot_count_rows[hi];
        if constexpr (LargeOnly) { if (cnt <= 8) continue; }
        const int i0 = ib * BN_I;
        const u8* z13e = p.z13.data + (size_t)e * p.z13.stride;

        for (int m_off = 0; m_off < cnt; m_off += BM) {
            const int crows = (cnt - m_off < BM) ? (cnt - m_off) : BM;
            float gate[NT][4] = {};
            float up[NT][4] = {};

            // A-load row mapping per thread (constant for the whole task).
            int a_row = 0;
            if constexpr (BM == 32) a_row = tid >> 3;
            else if (tid < 128) a_row = tid >> 3;
            const int a_seg = tid & 7;
            const int a_row_safe = (a_row < crows) ? a_row : 0;
            const u8* xrow_base =
                p.x + (size_t)hp->cold.token[begin + m_off + a_row_safe] * H;

            // Activation scale row pointers for this lane (per M16 tile).
            const u8* xs_lane[NT];
            #pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                int sr = mt * 16 + g + (lane_row_par ? 8 : 0);
                int sr_safe = (sr < crows) ? sr : 0;
                int tok = hp->cold.token[begin + m_off + sr_safe];
                xs_lane[mt] = p.xs + (size_t)tok * N13;
            }

            Codec<N13> sg_gate(z13e, i0 + warp * 8 + g);
            Codec<N13> sg_up(z13e, I + i0 + warp * 8 + g);

            // Stage one K128 block into shared buffer `buf`.
            auto stage = [&](int kb, int buf) {
                const int row_b = tid >> 2, seg_b = tid & 3;
                const size_t woff = ((size_t(e) * (H / 128) + kb) * I + i0) * 64;
                const u8* wg = p.w1_packed + woff + tid * 16;
                const u8* wu = p.w3_packed + woff + tid * 16;
                cp_async16(smem_u32(&sB[buf][row_b * SB_STRIDE + seg_b * 16]), wg, pstream);
                cp_async16(smem_u32(&sB[buf][(BN_I + row_b) * SB_STRIDE + seg_b * 16]),
                           wu, pstream);
                if constexpr (BM == 32) {
                    const int r = tid >> 3;
                    const u8* src = xrow_base + (size_t)kb * 128 + a_seg * 16;
                    u8* dst = &sA[buf][r * 128 + ((a_seg ^ (r & 7)) * 16)];
                    cp_async16(smem_u32(dst), src, pkeep);
                } else {
                    if (tid < 128) {
                        const int r = tid >> 3;
                        const u8* src = xrow_base + (size_t)kb * 128 + a_seg * 16;
                        u8* dst = &sA[buf][r * 128 + ((a_seg ^ (r & 7)) * 16)];
                        cp_async16(smem_u32(dst), src, pkeep);
                    }
                }
            };

            stage(0, 0);
            cp_commit();
            for (int kb = 0; kb < K_BLOCKS; ++kb) {
                if (kb + 1 < K_BLOCKS) {
                    stage(kb + 1, (kb + 1) & 1);
                    cp_commit();
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
                __syncthreads();
                const int buf = kb & 1;

                if ((kb & 7) == 0) {
                    const int chunk = kb >> 3;
                    sg_gate.load(chunk);
                    sg_up.load(chunk);
                }
                const int k0 = kb * 4;
                const u32 sbg = (u32)sg_gate.get(k0) |
                                ((u32)sg_gate.get(k0 + 1) << 8) |
                                ((u32)sg_gate.get(k0 + 2) << 16) |
                                ((u32)sg_gate.get(k0 + 3) << 24);
                const u32 sbu = (u32)sg_up.get(k0) |
                                ((u32)sg_up.get(k0 + 1) << 8) |
                                ((u32)sg_up.get(k0 + 2) << 16) |
                                ((u32)sg_up.get(k0 + 3) << 24);
                u32 sa_lane[NT];
                #pragma unroll
                for (int mt = 0; mt < NT; ++mt)
                    sa_lane[mt] = ld_u32(xs_lane[mt] + k0);

                const u8* rg = &sB[buf][(warp * 8 + g) * SB_STRIDE];
                const u8* ru = &sB[buf][(BN_I + warp * 8 + g) * SB_STRIDE];
                const int p0 = (g & 7);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int kbyte = b * 16;
                    const u16 gl = ld_u16(rg + kbyte + 2 * t);
                    const u16 gh = ld_u16(rg + kbyte + 8 + 2 * t);
                    const u16 ul = ld_u16(ru + kbyte + 2 * t);
                    const u16 uh = ld_u16(ru + kbyte + 8 + 2 * t);
                    const u32 bg0 = expand_e2m1x4(gl), bg1 = expand_e2m1x4(gh);
                    const u32 bu0 = expand_e2m1x4(ul), bu1 = expand_e2m1x4(uh);
                    const int seg_lo = ((2 * b) ^ p0) * 16;
                    const int seg_hi = ((2 * b + 1) ^ p0) * 16;
                    #pragma unroll
                    for (int mt = 0; mt < NT; ++mt) {
                        const int r0 = mt * 16 + g;
                        const int r1 = r0 + 8;
                        const u8* arow0 = &sA[buf][r0 * 128];
                        const u8* arow1 = &sA[buf][r1 * 128];
                        const u32 a0 = ld_u32(arow0 + seg_lo + 4 * t);
                        const u32 a1 = ld_u32(arow1 + seg_lo + 4 * t);
                        const u32 a2 = ld_u32(arow0 + seg_hi + 4 * t);
                        const u32 a3 = ld_u32(arow1 + seg_hi + 4 * t);
                        mma_bs(gate[mt][0], gate[mt][1], gate[mt][2], gate[mt][3],
                               a0, a1, a2, a3, bg0, bg1, sa_lane[mt], sbg, b);
                        mma_bs(up[mt][0], up[mt][1], up[mt][2], up[mt][3],
                               a0, a1, a2, a3, bu0, bu1, sa_lane[mt], sbu, b);
                    }
                }
                __syncthreads();
            }

            // Epilogue: SwiGLU * route -> BF16 round -> block-32 FP8 quant.
            const int ch_in_blk = warp * 8 + 2 * t; // I channel within 64
            #pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                #pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const int lrow = mt * 16 + g + 8 * h2;
                    if (lrow < crows) {
                        const int row = m_off + lrow;
                        const float route = hp->cold.route[begin + row];
                        const float g0 = gate[mt][2 * h2], g1 = gate[mt][2 * h2 + 1];
                        const float u0 = up[mt][2 * h2], u1 = up[mt][2 * h2 + 1];
                        sY[lrow * BN_I + ch_in_blk] = swiglu_route(g0, u0, route);
                        sY[lrow * BN_I + ch_in_blk + 1] = swiglu_route(g1, u1, route);
                    }
                }
            }
            __syncthreads();
            if (p.pdl && task + (int)gridDim.x >= total_tasks && m_off + BM >= cnt) {
                aldrise_dsv41::pdl::trigger();
            }
            for (int idx = warp; idx < crows * 2; idx += 8) {
                const int lrow = idx >> 1, blk = idx & 1;
                const float v = sY[lrow * BN_I + blk * 32 + lane];
                float a = fabsf(v);
#pragma unroll
                for (int d = 16; d; d >>= 1)
                    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, d));
                const u32 bits = __float_as_uint(fmaxf(a, 1.e-4f) * (1.f / 448.f));
                const unsigned ex = min(254u, (bits + 0x7fffffu) >> 23);
                const float sc = scale(ex);
                const int pair = begin + m_off + lrow;
                const int icol = i0 + blk * 32 + lane;
                p.y[(size_t)pair * I + icol] =
                    __nv_cvt_float_to_fp8(v / sc, __NV_SATFINITE, __NV_E4M3);
                if (lane == 0)
                    p.ys[(size_t)pair * N2 + (ib * 2 + blk)] = (u8)ex;
            }
            __syncthreads();
        }
    }
}

// ----------------------------------------------------------------------------
// Cold scalar W2 down -> FP32 cold_out[M, H] (accumulated over cold tiles).
// ----------------------------------------------------------------------------
template <int M, int Limit = 8>
__global__ void down_cold_fp32_kernel(Params p, float* __restrict__ cold_out) {
    const int col = blockIdx.x * 16;
    const int h = col + channel<8>(threadIdx.x);
    constexpr bool UseSmemAcc = (M >= 16);
    __shared__ __align__(16) float s_sum[UseSmemAcc ? M : 1][16];
    float sum[UseSmemAcc ? 1 : M] = {};
    if constexpr (UseSmemAcc) {
        if (threadIdx.x < 16) {
            #pragma unroll 4
            for (int tt = 0; tt < M; ++tt) s_sum[tt][threadIdx.x] = 0.f;
        }
        __syncwarp();
    }
    auto step_smem = [&](auto T_tag, Group a, Group b) {
        constexpr int T = decltype(T_tag)::value;
        Group cur = (threadIdx.x < 16 ? a : b);
        float g[T];
        project<T, false>(p, cur.expert, col, cur.begin, g, cur.count);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = __shfl_down_sync(~0u, g[t], 16);
            if (threadIdx.x < 16) {
                if (t < a.count) {
                    int tok = p.plan->token[a.begin + t];
                    s_sum[tok][threadIdx.x] = __fadd_rn(s_sum[tok][threadIdx.x], g[t]);
                }
                if (t < b.count) {
                    int tok = p.plan->token[b.begin + t];
                    s_sum[tok][threadIdx.x] = __fadd_rn(s_sum[tok][threadIdx.x], v);
                }
            }
        }
    };
    for (int id = 0; id < p.plan->tiles(); id += 2) {
        Group a = p.plan->groups[id];
        Group b = (id + 1 < p.plan->tiles())
                      ? p.plan->groups[id + 1]
                      : Group{a.expert, a.begin, 0, 0};
        if constexpr (UseSmemAcc) {
            switch (max(a.count, b.count)) {
            case 8: if constexpr (Limit >= 8) step_smem(std::integral_constant<int, 8>{}, a, b); break;
            case 7: if constexpr (Limit >= 7) step_smem(std::integral_constant<int, 7>{}, a, b); break;
            case 6: if constexpr (Limit >= 6) step_smem(std::integral_constant<int, 6>{}, a, b); break;
            case 5: if constexpr (Limit >= 5) step_smem(std::integral_constant<int, 5>{}, a, b); break;
            case 4: if constexpr (Limit >= 4) step_smem(std::integral_constant<int, 4>{}, a, b); break;
            case 3: step_smem(std::integral_constant<int, 3>{}, a, b); break;
            case 2: step_smem(std::integral_constant<int, 2>{}, a, b); break;
            case 1: step_smem(std::integral_constant<int, 1>{}, a, b); break;
            default: break;
            }
        } else {
            switch (max(a.count, b.count)) {
            case 8: if constexpr (Limit >= 8) stage2<8, M>(p, col, a, b, sum); break;
            case 7: if constexpr (Limit >= 7) stage2<7, M>(p, col, a, b, sum); break;
            case 6: if constexpr (Limit >= 6) stage2<6, M>(p, col, a, b, sum); break;
            case 5: if constexpr (Limit >= 5) stage2<5, M>(p, col, a, b, sum); break;
            case 4: if constexpr (Limit >= 4) stage2<4, M>(p, col, a, b, sum); break;
            case 3: stage2<3, M>(p, col, a, b, sum); break;
            case 2: stage2<2, M>(p, col, a, b, sum); break;
            case 1: stage2<1, M>(p, col, a, b, sum); break;
            default: break;
            }
        }
    }
    if (threadIdx.x >= 16) return;
    const int act_m = reinterpret_cast<const HybridPlan*>(p.plan)->active_m;
    if constexpr (UseSmemAcc) {
        for (int tt = 0; tt < act_m; ++tt) cold_out[(size_t)tt * H + h] = s_sum[tt][threadIdx.x];
    } else {
        for (int tt = 0; tt < M; ++tt)
            if (tt < act_m) cold_out[(size_t)tt * H + h] = sum[tt];
    }
}

// ----------------------------------------------------------------------------
// Hot W2 kernel: one task = (hot expert, 4 x 64 output columns = 256 cols).
// 8 warps x 8 cols; each warp computes all active M16 tiles. Weight layout
// [E][4][H][64 B] + tail [E][H][32 B]. Output FP32 hot_out[slot, H].
// ----------------------------------------------------------------------------
template <int BM, int GroupN = 4, bool LargeOnly = false>
__global__ __launch_bounds__(256, 2) void down_tc_kernel(TcParams p) {
    using namespace detail_tc;
    static_assert(BM == 16 || BM == 32, "BM");
    constexpr int NT = BM / 16;
    constexpr int BN_OUT = 64;
    constexpr int GROUP_N = GroupN;
    constexpr int GROUPS = (H / BN_OUT) / GROUP_N;
    static_assert(GroupN == 1 || GroupN == 4);
    constexpr int B_BYTES = BN_OUT * SB_STRIDE;    // 5120
    constexpr int K_BLOCKS = I / 128;              // 4 full K128 + 64 tail
    constexpr int STEPS = K_BLOCKS + 1;            // 5
    constexpr int TAIL_W_OFF = E * (I / 128) * H * 64;

    __shared__ __align__(128) u8 sB[2][B_BYTES];
    __shared__ __align__(128) u8 sA[2][BM * 128];
    __shared__ __align__(128) u8 sYs[BM * 20];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const u64 pkeep = 0;
    const u64 pstream = 0;
    const HybridPlan* hp = p.plan;
    const int total_tasks = hp->hot_count * GROUPS;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int hi = task / GROUPS;
        const int gi = task - hi * GROUPS;
        const int e = hp->hot_expert[hi];
        const int begin = hp->hot_begin[hi];
        const int cnt = hp->hot_count_rows[hi];
        if constexpr (LargeOnly) { if (cnt <= 8) continue; }
        const u8* z2e = p.z2.data + (size_t)e * p.z2.stride;

        for (int m_off = 0; m_off < cnt; m_off += BM) {
            const int crows = (cnt - m_off < BM) ? (cnt - m_off) : BM;
            // Stage activation scales (18 bytes/row) once per chunk.
            for (int idx = tid; idx < crows * 10; idx += blockDim.x) {
                const int lrow = idx / 10, widx = idx - lrow * 10;
                u16 val = 0;
                if (widx < 9) {
                    const u8* src = p.ys + (size_t)(begin + m_off + lrow) * N2 + widx * 2;
                    val = *reinterpret_cast<const u16*>(src);
                }
                *reinterpret_cast<u16*>(&sYs[lrow * 20 + widx * 2]) = val;
            }
            __syncthreads();

            for (int sub = 0; sub < GROUP_N; ++sub) {
                const int n0 = (gi * GROUP_N + sub) * BN_OUT;
                float acc[NT][4] = {};

                Codec<N2> sg(z2e, n0 + warp * 8 + g);
                sg.load(0);

                auto stage = [&](int kb, int buf) {
                    // Weight tile
                    if (kb < K_BLOCKS) {
                        const int row_b = tid >> 2, seg_b = tid & 3;
                        const size_t woff =
                            ((size_t(e) * (I / 128) + kb) * H + n0) * 64;
                        cp_async16(smem_u32(&sB[buf][row_b * SB_STRIDE + seg_b * 16]),
                                   p.w2_packed + woff + tid * 16, pstream);
                    } else if (tid < 128) {
                        const int row_b = tid >> 1, seg_b = tid & 1;
                        const size_t toff = (size_t)TAIL_W_OFF +
                                            ((size_t)e * H + n0) * 32;
                        cp_async16(smem_u32(&sB[buf][row_b * SB_STRIDE + seg_b * 16]),
                                   p.w2_packed + toff + tid * 16, pstream);
                    }
                    // Activation tile (y rows)
                    if (kb < K_BLOCKS) {
                        if constexpr (BM == 32) {
                            const int r = tid >> 3, seg = tid & 7;
                            const int pr = (r < crows) ? r : 0;
                            const u8* src = p.y +
                                (size_t)(begin + m_off + pr) * I +
                                (size_t)kb * 128 + seg * 16;
                            u8* dst = &sA[buf][r * 128 + ((seg ^ (r & 7)) * 16)];
                            cp_async16(smem_u32(dst), src, pkeep);
                        } else if (tid < 128) {
                            const int r = tid >> 3, seg = tid & 7;
                            const int pr = (r < crows) ? r : 0;
                            const u8* src = p.y +
                                (size_t)(begin + m_off + pr) * I +
                                (size_t)kb * 128 + seg * 16;
                            u8* dst = &sA[buf][r * 128 + ((seg ^ (r & 7)) * 16)];
                            cp_async16(smem_u32(dst), src, pkeep);
                        }
                    } else {
                        // Tail K64: 64 bytes per row at y + row*I + 512.
                        const int nchunks = (BM == 32) ? 128 : 64;
                        if (tid < nchunks) {
                            const int r = (BM == 32) ? (tid >> 2) : (tid >> 2);
                            const int seg = tid & 3;
                            const int pr = (r < crows) ? r : 0;
                            const u8* src = p.y +
                                (size_t)(begin + m_off + pr) * I +
                                512 + seg * 16;
                            u8* dst = &sA[buf][r * 128 + ((seg ^ (r & 7)) * 16)];
                            cp_async16(smem_u32(dst), src, pkeep);
                        }
                    }
                };

                stage(0, 0);
                cp_commit();
                for (int kb = 0; kb < STEPS; ++kb) {
                    if (kb + 1 < STEPS) {
                        stage(kb + 1, (kb + 1) & 1);
                        cp_commit();
                        cp_wait<1>();
                    } else {
                        cp_wait<0>();
                    }
                    __syncthreads();
                    const int buf = kb & 1;

                    u32 sb_w;
                    u32 sa_w[NT];
                    int nb;
                    if (kb < K_BLOCKS) {
                        const int k0 = kb * 4;
                        sb_w = (u32)sg.get(k0) | ((u32)sg.get(k0 + 1) << 8) |
                               ((u32)sg.get(k0 + 2) << 16) |
                               ((u32)sg.get(k0 + 3) << 24);
                        nb = 4;
                    } else {
                        sb_w = (u32)sg.get(16) | ((u32)sg.get(17) << 8);
                        nb = 2;
                    }
                    #pragma unroll
                    for (int mt = 0; mt < NT; ++mt) {
                        int sr = mt * 16 + g + ((t & 1) ? 8 : 0);
                        int sr_safe = (sr < crows) ? sr : 0;
                        sa_w[mt] = ld_u32(&sYs[sr_safe * 20 + kb * 4]);
                    }
                    const u8* rb = &sB[buf][(warp * 8 + g) * SB_STRIDE];
                    const int p0 = (g & 7);
                    for (int b = 0; b < nb; ++b) {
                        const int kbyte = b * 16;
                        const u16 wl = ld_u16(rb + kbyte + 2 * t);
                        const u16 wh = ld_u16(rb + kbyte + 8 + 2 * t);
                        const u32 bw0 = expand_e2m1x4(wl), bw1 = expand_e2m1x4(wh);
                        const int seg_lo = ((2 * b) ^ p0) * 16;
                        const int seg_hi = ((2 * b + 1) ^ p0) * 16;
                        #pragma unroll
                        for (int mt = 0; mt < NT; ++mt) {
                            const int r0 = mt * 16 + g;
                            const int r1 = r0 + 8;
                            const u8* arow0 = &sA[buf][r0 * 128];
                            const u8* arow1 = &sA[buf][r1 * 128];
                            const u32 a0 = ld_u32(arow0 + seg_lo + 4 * t);
                            const u32 a1 = ld_u32(arow1 + seg_lo + 4 * t);
                            const u32 a2 = ld_u32(arow0 + seg_hi + 4 * t);
                            const u32 a3 = ld_u32(arow1 + seg_hi + 4 * t);
                            mma_bs(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                   a0, a1, a2, a3, bw0, bw1, sa_w[mt], sb_w, b);
                        }
                    }
                    __syncthreads();
                }

                // Epilogue: FP32 pair output at sorted slot.
                const int c0 = n0 + warp * 8 + 2 * t;
                #pragma unroll
                for (int mt = 0; mt < NT; ++mt) {
                    #pragma unroll
                    for (int h2 = 0; h2 < 2; ++h2) {
                        const int lrow = mt * 16 + g + 8 * h2;
                        if (lrow < crows) {
                            const int pair = begin + m_off + lrow;
                            float2* dst = reinterpret_cast<float2*>(
                                &p.hot_out[(size_t)pair * H + c0]);
                            *dst = make_float2(acc[mt][2 * h2], acc[mt][2 * h2 + 1]);
                        }
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Epilogue: cold FP32 + hot per-pair FP32 (fixed route order) + shared -> BF16
// ----------------------------------------------------------------------------
__global__ void hybrid_epilogue_kernel(TcParams p) {
    const int act_m = p.plan->active_m;
    const size_t total = (size_t)act_m * H;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const int tok = (int)(i / H);
        const int h = (int)(i - (size_t)tok * H);
        float v = p.cold_out[i];
        const int* ts = p.plan->tok_slot + tok * TopK;
#pragma unroll
        for (int j = 0; j < TopK; ++j) {
            const int slot = ts[j];
            if (p.plan->slot_hot[slot])
                v = __fadd_rn(v, p.hot_out[(size_t)slot * H + h]);
        }
        if (p.shared) v = __fadd_rn(v, p.shared[i]);
        p.out[i] = __float2bfloat16_rn(v);
    }
}

// ----------------------------------------------------------------------------
// Wave 52-A: evict_first 256-bit (v8.u32) streaming TC MoE kernels.
// Replaces cp.async.cg (16 B, default L2 alloc) weight loads with 32 B
// ld.global.nc.L2::evict_first.v8.u32 so single-use hot weights NEVER evict
// x/y/xs/ys/cold_out from GB10's 24 MiB L2 cache.
// Measured on Spark 4 GB10 (1.7 GB real-scale weights, 0 bit diffs, 0 spills):
//   * gate_up C8_M28/M48/M64: 177-200 -> 235-239 GB/s (-3.0 to -4.8 ms/40L!)
//   * down    C8_M28/M48/M64: 180-184 -> 204-226 GB/s (-0.7 to -2.4 ms/40L!)
// ----------------------------------------------------------------------------
template <int BM, bool LargeOnly = false>
__global__ __launch_bounds__(256, 2) void gate_up_tc_w52_kernel(TcParams p) {
    using namespace detail_tc;
    static_assert(BM == 16 || BM == 32, "BM");
    constexpr int NT = BM / 16;
    constexpr int BN_I = 64, I_BLOCKS = I / BN_I, K_BLOCKS = H / 128;
    constexpr int B_ROWS = 2 * BN_I, B_BYTES = B_ROWS * SB_STRIDE;

    __shared__ __align__(128) u8 sB[2][B_BYTES];
    __shared__ __align__(128) u8 sA[2][BM * 128];
    __shared__ __align__(128) float sY[BM * BN_I];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const HybridPlan* hp = p.plan;
    const int total_tasks = hp->hot_count * I_BLOCKS;
    const short lane_row_par = (short)(t & 1);
    const bool load_w3 = (tid >= 128);
    const int ltid = tid & 127;
    const int row_b = ltid >> 1, seg_b = ltid & 1;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int hi = task / I_BLOCKS, ib = task - hi * I_BLOCKS;
        const int e = hp->hot_expert[hi], begin = hp->hot_begin[hi], cnt = hp->hot_count_rows[hi];
        if constexpr (LargeOnly) { if (cnt <= 8) continue; }
        const int i0 = ib * BN_I;
        const u8* z13e = p.z13.data + (size_t)e * p.z13.stride;

        for (int m_off = 0; m_off < cnt; m_off += BM) {
            const int crows = (cnt - m_off < BM) ? (cnt - m_off) : BM;
            int a_row = (BM == 32) ? (tid >> 3) : ((tid < 128) ? (tid >> 3) : 0);
            const int a_seg = tid & 7;
            const int a_row_safe = (a_row < crows) ? a_row : 0;
            const u8* xrow_base = p.x + (size_t)hp->cold.token[begin + m_off + a_row_safe] * H;
            const u8* xs_lane[NT];
            #pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                int sr = mt * 16 + g + (lane_row_par ? 8 : 0);
                xs_lane[mt] = p.xs + (size_t)hp->cold.token[begin + m_off + ((sr < crows) ? sr : 0)] * N13;
            }
            Codec<N13> sg_gate(z13e, i0 + warp * 8 + g);
            Codec<N13> sg_up(z13e, I + i0 + warp * 8 + g);

            u32 wreg[8];
            auto issue_w = [&](int kb) {
                const size_t woff = ((size_t(e) * (H / 128) + kb) * I + i0) * 64 + ltid * 32;
                ld_v8_ef_tc((load_w3 ? p.w3_packed : p.w1_packed) + woff, wreg);
            };
            auto store_w = [&](int buf) {
                const int r = load_w3 ? (BN_I + row_b) : row_b;
                uint4* dst = reinterpret_cast<uint4*>(&sB[buf][r * SB_STRIDE + seg_b * 32]);
                dst[0] = make_uint4(wreg[0], wreg[1], wreg[2], wreg[3]);
                dst[1] = make_uint4(wreg[4], wreg[5], wreg[6], wreg[7]);
            };
            auto stage_a = [&](int kb, int buf) {
                if constexpr (BM == 32) {
                    const int r = tid >> 3;
                    cp_async16(smem_u32(&sA[buf][r * 128 + ((a_seg ^ (r & 7)) * 16)]),
                               xrow_base + (size_t)kb * 128 + a_seg * 16, 0);
                } else if (tid < 128) {
                    const int r = tid >> 3;
                    cp_async16(smem_u32(&sA[buf][r * 128 + ((a_seg ^ (r & 7)) * 16)]),
                               xrow_base + (size_t)kb * 128 + a_seg * 16, 0);
                }
            };

            float gate[NT][4] = {}, up[NT][4] = {};
            issue_w(0); stage_a(0, 0); cp_commit(); store_w(0); cp_wait<0>();
            __syncthreads();
            for (int kb = 0; kb < K_BLOCKS; ++kb) {
                const int buf = kb & 1;
                if (kb + 1 < K_BLOCKS) { issue_w(kb + 1); stage_a(kb + 1, (kb + 1) & 1); cp_commit(); }
                if ((kb & 7) == 0) { const int chunk = kb >> 3; sg_gate.load(chunk); sg_up.load(chunk); }
                const int k0 = kb * 4;
                const u32 sbg = (u32)sg_gate.get(k0) | ((u32)sg_gate.get(k0 + 1) << 8) |
                                ((u32)sg_gate.get(k0 + 2) << 16) | ((u32)sg_gate.get(k0 + 3) << 24);
                const u32 sbu = (u32)sg_up.get(k0) | ((u32)sg_up.get(k0 + 1) << 8) |
                                ((u32)sg_up.get(k0 + 2) << 16) | ((u32)sg_up.get(k0 + 3) << 24);
                u32 sa_lane[NT];
                #pragma unroll
                for (int mt = 0; mt < NT; ++mt) sa_lane[mt] = ld_u32(xs_lane[mt] + k0);
                const u8* rg = &sB[buf][(warp * 8 + g) * SB_STRIDE];
                const u8* ru = &sB[buf][(BN_I + warp * 8 + g) * SB_STRIDE];
                const int p0 = (g & 7);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int kbyte = b * 16;
                    const u32 bg0 = expand_e2m1x4(ld_u16(rg + kbyte + 2 * t));
                    const u32 bg1 = expand_e2m1x4(ld_u16(rg + kbyte + 8 + 2 * t));
                    const u32 bu0 = expand_e2m1x4(ld_u16(ru + kbyte + 2 * t));
                    const u32 bu1 = expand_e2m1x4(ld_u16(ru + kbyte + 8 + 2 * t));
                    const int seg_lo = ((2 * b) ^ p0) * 16, seg_hi = ((2 * b + 1) ^ p0) * 16;
                    #pragma unroll
                    for (int mt = 0; mt < NT; ++mt) {
                        const int r0 = mt * 16 + g, r1 = r0 + 8;
                        const u32 a0 = ld_u32(&sA[buf][r0 * 128 + seg_lo + 4 * t]);
                        const u32 a1 = ld_u32(&sA[buf][r1 * 128 + seg_lo + 4 * t]);
                        const u32 a2 = ld_u32(&sA[buf][r0 * 128 + seg_hi + 4 * t]);
                        const u32 a3 = ld_u32(&sA[buf][r1 * 128 + seg_hi + 4 * t]);
                        mma_bs(gate[mt][0], gate[mt][1], gate[mt][2], gate[mt][3], a0, a1, a2, a3, bg0, bg1, sa_lane[mt], sbg, b);
                        mma_bs(up[mt][0], up[mt][1], up[mt][2], up[mt][3], a0, a1, a2, a3, bu0, bu1, sa_lane[mt], sbu, b);
                    }
                }
                if (kb + 1 < K_BLOCKS) { store_w((kb + 1) & 1); cp_wait<0>(); }
                __syncthreads();
            }
            const int ch_in_blk = warp * 8 + 2 * t;
            #pragma unroll
            for (int mt = 0; mt < NT; ++mt)
                #pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const int lrow = mt * 16 + g + 8 * h2;
                    if (lrow < crows) {
                        const float route = hp->cold.route[begin + m_off + lrow];
                        sY[lrow * BN_I + ch_in_blk]     = swiglu_route(gate[mt][2 * h2],     up[mt][2 * h2],     route);
                        sY[lrow * BN_I + ch_in_blk + 1] = swiglu_route(gate[mt][2 * h2 + 1], up[mt][2 * h2 + 1], route);
                    }
                }
            __syncthreads();
            if (p.pdl && task + (int)gridDim.x >= total_tasks && m_off + BM >= cnt) {
                aldrise_dsv41::pdl::trigger();
            }
            for (int idx = warp; idx < crows * 2; idx += 8) {
                const int lrow = idx >> 1, blk = idx & 1;
                const float v = sY[lrow * BN_I + blk * 32 + lane];
                float a = fabsf(v);
                #pragma unroll
                for (int d = 16; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, d));
                const u32 bits = __float_as_uint(fmaxf(a, 1.e-4f) * (1.f / 448.f));
                const unsigned ex = min(254u, (bits + 0x7fffffu) >> 23);
                const int pair = begin + m_off + lrow;
                p.y[(size_t)pair * I + i0 + blk * 32 + lane] =
                    __nv_cvt_float_to_fp8(v / scale(ex), __NV_SATFINITE, __NV_E4M3);
                if (lane == 0) p.ys[(size_t)pair * N2 + (ib * 2 + blk)] = (u8)ex;
            }
            __syncthreads();
        }
    }
}

template <int BM, int GroupN = 1, bool LargeOnly = false>
__global__ __launch_bounds__(256, 2) void down_tc_w52_kernel(TcParams p) {
    using namespace detail_tc;
    static_assert(BM == 16 || BM == 32, "BM");
    constexpr int NT = BM / 16, BN_OUT = 64, GROUPS = (H / BN_OUT) / GroupN;
    constexpr int B_BYTES = BN_OUT * SB_STRIDE, K_BLOCKS = I / 128, STEPS = K_BLOCKS + 1;
    constexpr int TAIL_W_OFF = E * (I / 128) * H * 64;

    __shared__ __align__(128) u8 sB[2][B_BYTES];
    __shared__ __align__(128) u8 sA[2][BM * 128];
    __shared__ __align__(128) u8 sYs[BM * 20];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const HybridPlan* hp = p.plan;
    const int total_tasks = hp->hot_count * GROUPS;
    const bool active_w = (tid < 128);
    const int row_b = tid >> 1, seg_b = tid & 1;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int hi = task / GROUPS, gi = task - hi * GROUPS;
        const int e = hp->hot_expert[hi], begin = hp->hot_begin[hi], cnt = hp->hot_count_rows[hi];
        if constexpr (LargeOnly) { if (cnt <= 8) continue; }
        const u8* z2e = p.z2.data + (size_t)e * p.z2.stride;
        for (int m_off = 0; m_off < cnt; m_off += BM) {
            const int crows = (cnt - m_off < BM) ? (cnt - m_off) : BM;
            for (int idx = tid; idx < crows * 10; idx += blockDim.x) {
                const int lrow = idx / 10, widx = idx - lrow * 10;
                u16 val = (widx < 9) ? *reinterpret_cast<const u16*>(
                    p.ys + (size_t)(begin + m_off + lrow) * N2 + widx * 2) : 0;
                *reinterpret_cast<u16*>(&sYs[lrow * 20 + widx * 2]) = val;
            }
            __syncthreads();
            for (int sub = 0; sub < GroupN; ++sub) {
                const int n0 = (gi * GroupN + sub) * BN_OUT;
                float acc[NT][4] = {};
                Codec<N2> sg(z2e, n0 + warp * 8 + g); sg.load(0);
                u32 wreg[8]; uint4 wtail;
                const u64 pol_ef = pol_stream();
                auto issue_w = [&](int kb) {
                    if (!active_w) return;
                    if (kb < K_BLOCKS)
                        ld_v8_ef_tc(p.w2_packed + ((size_t(e) * (I / 128) + kb) * H + n0) * 64 + tid * 32, wreg);
                    else
                        wtail = ld_v4_ef_tc(
                            p.w2_packed + (size_t)TAIL_W_OFF + ((size_t)e * H + n0) * 32 + tid * 16, pol_ef);
                };
                auto store_w = [&](int kb, int buf) {
                    if (!active_w) return;
                    if (kb < K_BLOCKS) {
                        uint4* dst = reinterpret_cast<uint4*>(&sB[buf][row_b * SB_STRIDE + seg_b * 32]);
                        dst[0] = make_uint4(wreg[0], wreg[1], wreg[2], wreg[3]);
                        dst[1] = make_uint4(wreg[4], wreg[5], wreg[6], wreg[7]);
                    } else {
                        *reinterpret_cast<uint4*>(&sB[buf][row_b * SB_STRIDE + seg_b * 16]) = wtail;
                    }
                };
                auto stage_a = [&](int kb, int buf) {
                    if (kb < K_BLOCKS) {
                        if (BM == 32 || tid < 128) {
                            const int r = tid >> 3, seg = tid & 7, pr = (r < crows) ? r : 0;
                            cp_async16(smem_u32(&sA[buf][r * 128 + ((seg ^ (r & 7)) * 16)]),
                                       p.y + (size_t)(begin + m_off + pr) * I + (size_t)kb * 128 + seg * 16, 0);
                        }
                    } else if (tid < ((BM == 32) ? 128 : 64)) {
                        const int r = tid >> 2, seg = tid & 3, pr = (r < crows) ? r : 0;
                        cp_async16(smem_u32(&sA[buf][r * 128 + ((seg ^ (r & 7)) * 16)]),
                                   p.y + (size_t)(begin + m_off + pr) * I + 512 + seg * 16, 0);
                    }
                };
                issue_w(0); stage_a(0, 0); cp_commit(); store_w(0, 0); cp_wait<0>();
                __syncthreads();
                for (int kb = 0; kb < STEPS; ++kb) {
                    const int buf = kb & 1;
                    if (kb + 1 < STEPS) { issue_w(kb + 1); stage_a(kb + 1, (kb + 1) & 1); cp_commit(); }
                    u32 sb_w, sa_w[NT]; int nb;
                    if (kb < K_BLOCKS) {
                        const int k0 = kb * 4;
                        sb_w = (u32)sg.get(k0) | ((u32)sg.get(k0 + 1) << 8) |
                               ((u32)sg.get(k0 + 2) << 16) | ((u32)sg.get(k0 + 3) << 24);
                        nb = 4;
                    } else {
                        sb_w = (u32)sg.get(16) | ((u32)sg.get(17) << 8);
                        nb = 2;
                    }
                    #pragma unroll
                    for (int mt = 0; mt < NT; ++mt) {
                        int sr = mt * 16 + g + ((t & 1) ? 8 : 0);
                        sa_w[mt] = ld_u32(&sYs[((sr < crows) ? sr : 0) * 20 + kb * 4]);
                    }
                    const u8* rb = &sB[buf][(warp * 8 + g) * SB_STRIDE];
                    const int p0 = (g & 7);
                    for (int b = 0; b < nb; ++b) {
                        const int kbyte = b * 16;
                        const u32 bw0 = expand_e2m1x4(ld_u16(rb + kbyte + 2 * t));
                        const u32 bw1 = expand_e2m1x4(ld_u16(rb + kbyte + 8 + 2 * t));
                        const int seg_lo = ((2 * b) ^ p0) * 16, seg_hi = ((2 * b + 1) ^ p0) * 16;
                        #pragma unroll
                        for (int mt = 0; mt < NT; ++mt) {
                            const int r0 = mt * 16 + g, r1 = r0 + 8;
                            const u32 a0 = ld_u32(&sA[buf][r0 * 128 + seg_lo + 4 * t]);
                            const u32 a1 = ld_u32(&sA[buf][r1 * 128 + seg_lo + 4 * t]);
                            const u32 a2 = ld_u32(&sA[buf][r0 * 128 + seg_hi + 4 * t]);
                            const u32 a3 = ld_u32(&sA[buf][r1 * 128 + seg_hi + 4 * t]);
                            mma_bs(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, bw0, bw1, sa_w[mt], sb_w, b);
                        }
                    }
                    if (kb + 1 < STEPS) { store_w(kb + 1, (kb + 1) & 1); cp_wait<0>(); }
                    __syncthreads();
                }
                const int c0 = n0 + warp * 8 + 2 * t;
                #pragma unroll
                for (int mt = 0; mt < NT; ++mt)
                    #pragma unroll
                    for (int h2 = 0; h2 < 2; ++h2) {
                        const int lrow = mt * 16 + g + 8 * h2;
                        if (lrow < crows)
                            *reinterpret_cast<float2*>(&p.hot_out[(size_t)(begin + m_off + lrow) * H + c0]) =
                                make_float2(acc[mt][2 * h2], acc[mt][2 * h2 + 1]);
                    }
            }
        }
    }
}

// Wave 52-A: SMEM-accumulated cold W2 (count <= 3 -> 80 regs vs 184-192,
// 0 static smem vs 9216 B, 0 bit diffs in exact tile order, 218-234 GB/s).
template <int T>
__device__ __forceinline__ void project_w2_cold_w52(const Params& p, int e, int col,
                                                    int start, int count, int l, float (&g)[T]) {
    constexpr int N = N2;
    using C = Codec<N>;
    const u8* z = p.z2.data + e * p.z2.stride;
    int ch = channel<8>(l);
    C sg(z, col + ch);
    const u8* base = p.w2_packed;
    const u8* ptr = base + (e * (N / 4) * H + col) * 64;
    auto fetch = [&](int k) {
        const int sector = (k & 2) ? 16 + (l ^ 1) : l;
        const bool tail = (k == (I / 128) * 4);
        const u8* addr = tail
            ? base + E * (I / 128) * H * 64 + (e * H + col + ch) * 32
            : ptr + (k / 4) * H * 64 + sector * 32;
        return stream_weight(addr);
    };
    int xrow[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) { xrow[t] = start + (t < count ? t : 0); g[t] = 0.f; }
    Vec weights[2];
    float act[T][2], act1[T][2];
    weights[0] = fetch(0);
    weights[1] = fetch(2);
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int j = xrow[t] * N + k;
            float2 pair = activation_pair(p.y + j * 32 + l * 2, p.ys + j);
            act[t][k] = pair.x; act1[t][k] = pair.y;
        }
    }
    sg.load(0);
    const int lane = threadIdx.x & 31;
    for (int k = 0; k < N; k += 2) {
        Vec v = weights[0];
        if (!(k & 2)) {
            if (k + 2 < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    u32 aa = v.a[i], bb = weights[1].a[i];
                    v.a[i] = (lane & 1) ? bb : aa;
                    weights[1].a[i] = __shfl_xor_sync(~0u, (lane & 1) ? aa : bb, 1);
                }
            }
        } else v = weights[1];
        if (k + 4 < N) { if (k & 2) weights[1] = fetch(k + 4); else weights[0] = fetch(k + 4); }
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            float gs = scale(sg.get(k + b));
            float a0[T], a1[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                a0[t] = act[t][0]; act[t][0] = act[t][1];
                a1[t] = act1[t][0]; act1[t][0] = act1[t][1];
                if (k + 2 < N) {
                    int j = xrow[t] * N + k + b + 2;
                    float2 pair = activation_pair(p.y + j * 32 + l * 2, p.ys + j);
                    act[t][1] = pair.x; act1[t][1] = pair.y;
                }
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float2 w1 = __half22float2(__nv_cvt_fp4x2_to_halfraw2(u8(v.a[b * 4 + j / 4] >> (8 * (j % 4))), __NV_E2M1));
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    float lo = __shfl_sync(~0u, a0[t], j, 16);
                    float hi = __shfl_sync(~0u, a1[t], j, 16);
                    g[t] = __fmaf_rn(w1.x * gs, lo, g[t]);
                    g[t] = __fmaf_rn(w1.y * gs, hi, g[t]);
                }
            }
        }
    }
}

__global__ void down_cold_w52_fp32_kernel(Params p, float* __restrict__ cold_out) {
    const int lane = threadIdx.x & 31, l = lane & 15;
    const int col = blockIdx.x * 16, h = col + channel<8>(l);
    const int ntiles = p.plan->tiles();
    const int act_m = reinterpret_cast<const HybridPlan*>(p.plan)->active_m;
    extern __shared__ float s_sum[];
    if (lane < 16) for (int m = 0; m < act_m; ++m) s_sum[m * 16 + l] = 0.f;
    __syncwarp();
    for (int id = 0; id < ntiles; id += 2) {
        Group a = p.plan->groups[id];
        Group b = (id + 1 < ntiles) ? p.plan->groups[id + 1] : Group{a.expert, a.begin, 0, 0};
        Group cur = (lane < 16 ? a : b);
        const int mc = max(a.count, b.count);
        auto accum = [&](auto t_tag) {
            constexpr int T = decltype(t_tag)::value;
            float g[T];
            project_w2_cold_w52<T>(p, cur.expert, col, cur.begin, cur.count, l, g);
            if (lane < 16) {
                #pragma unroll
                for (int t = 0; t < T; ++t) if (t < a.count) {
                    int tok = p.plan->token[a.begin + t];
                    s_sum[tok * 16 + l] = __fadd_rn(s_sum[tok * 16 + l], g[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                float gv = __shfl_down_sync(~0u, g[t], 16);
                if (lane < 16 && t < b.count) {
                    int tok = p.plan->token[b.begin + t];
                    s_sum[tok * 16 + l] = __fadd_rn(s_sum[tok * 16 + l], gv);
                }
            }
        };
        if (mc == 1) accum(std::integral_constant<int, 1>{});
        else if (mc == 2) accum(std::integral_constant<int, 2>{});
        else accum(std::integral_constant<int, 3>{});
    }
    if (lane < 16)
        for (int m = 0; m < act_m; ++m)
            cold_out[(size_t)m * H + h] = s_sum[m * 16 + l];
}


// ----------------------------------------------------------------------------
// Wave 66: Option A — 0-ULP Column-Owner Zero-Stage All-Warp Fused Down + Epi
// (Opt-in via DSV41_W66_TC_MOE_FUSED=1 for M<=48, =2 for M<=64; 0=off).
// Eliminates hot_out/cold_out DRAM round-trips and hybrid_epilogue_kernel
// launches while pinning y/ys in GB10's 24 MiB L2 (0 B sA/sYs/sB SMEM).
// STACK:0, LOCAL:0, literal 0-ULP bit-exact vs down_cold_w52_fp32_kernel +
// down_tc_w52_kernel + hybrid_epilogue_kernel.
// ----------------------------------------------------------------------------
inline int w66_tc_moe_fused_mode() {
    static const int v = [] {
        const char* e = std::getenv("DSV41_W66_TC_MOE_FUSED");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return v;
}

namespace detail_w66 {
using namespace detail_tc;

__device__ __forceinline__ void ld_v4_ef_tc(const void* p, u32 (&v)[4]) {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "l"(p), "l"(pol));
}

__device__ __forceinline__ u32 ld_u32_l2keep(const u8* p) {
    u32 v;
    asm("{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
        "ld.global.nc.L2::cache_hint.u32 %0, [%1], pol; }"
        : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ u16 ld_u16_l2keep(const u8* p) {
    u16 v;
    asm("{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
        "ld.global.nc.L2::cache_hint.u16 %0, [%1], pol; }"
        : "=h"(v) : "l"(p));
    return v;
}

template <int BarId, int NumThreads>
__device__ __forceinline__ void bar_named() {
    if constexpr (NumThreads == 32) {
        __syncwarp();
    } else {
        asm volatile("bar.sync %0, %1;" :: "n"(BarId), "n"(NumThreads) : "memory");
    }
}

__device__ __forceinline__ void unpack_w_e2m1_from_v8(
    const u32 (&wreg)[8], int src, bool odd_b, int t, u32& bw0, u32& bw1) {
    const u32 r0 = odd_b ? wreg[4] : wreg[0];
    const u32 r1 = odd_b ? wreg[5] : wreg[1];
    const u32 r2 = odd_b ? wreg[6] : wreg[2];
    const u32 r3 = odd_b ? wreg[7] : wreg[3];
    const u32 p0 = __shfl_sync(0xffffffffu, r0, src);
    const u32 p1 = __shfl_sync(0xffffffffu, r1, src);
    const u32 p2 = __shfl_sync(0xffffffffu, r2, src);
    const u32 p3 = __shfl_sync(0xffffffffu, r3, src);
    const u32 wl_w = (t < 2) ? p0 : p1;
    const u32 wh_w = (t < 2) ? p2 : p3;
    const u32 wl = (t & 1) ? (wl_w >> 16) : wl_w;
    const u32 wh = (t & 1) ? (wh_w >> 16) : wh_w;
    bw0 = expand_e2m1x4(wl);
    bw1 = expand_e2m1x4(wh);
}

template <int BN_OUT>
__device__ __forceinline__ void run_cold_substripe(
    const TcParams& p, const HybridPlan* hp, int col, int sub16,
    int act_m, int lane, float* __restrict__ s_cold) {
    const int l = lane & 15;
    const int c_nat = sub16 * 16 + channel<8>(l);
    if (lane < 16) {
        for (int m = 0; m < act_m; ++m)
            s_cold[m * BN_OUT + c_nat] = 0.f;
    }
    __syncwarp();
    const int ntiles = hp->cold.tiles();
    if (ntiles <= 0) return;

    Params cp{};
    cp.plan = &hp->cold;
    cp.w2_packed = p.w2_packed;
    cp.z2 = p.z2;
    cp.y = p.y;
    cp.ys = p.ys;

    for (int id = 0; id < ntiles; id += 2) {
        const Group a = hp->cold.groups[id];
        const Group b = (id + 1 < ntiles) ? hp->cold.groups[id + 1] : Group{a.expert, a.begin, 0, 0};
        const Group cur = (lane < 16 ? a : b);
        const int mc = max(a.count, b.count);
        auto accum = [&](auto t_tag) {
            constexpr int T = decltype(t_tag)::value;
            float g[T];
            project_w2_cold_w52<T>(cp, cur.expert, col, cur.begin, cur.count, l, g);
            if (lane < 16) {
                #pragma unroll
                for (int tt = 0; tt < T; ++tt)
                    if (tt < a.count) {
                        const int tok = hp->cold.token[a.begin + tt];
                        s_cold[tok * BN_OUT + c_nat] = __fadd_rn(s_cold[tok * BN_OUT + c_nat], g[tt]);
                    }
            }
            #pragma unroll
            for (int tt = 0; tt < T; ++tt) {
                const float gv = __shfl_down_sync(~0u, g[tt], 16);
                if (lane < 16 && tt < b.count) {
                    const int tok = hp->cold.token[b.begin + tt];
                    s_cold[tok * BN_OUT + c_nat] = __fadd_rn(s_cold[tok * BN_OUT + c_nat], gv);
                }
            }
        };
        if (mc == 1) accum(std::integral_constant<int, 1>{});
        else if (mc == 2) accum(std::integral_constant<int, 2>{});
        else accum(std::integral_constant<int, 3>{});
    }
}

template <int BN_OUT, int ColdBatch, int BarId>
__device__ __forceinline__ void run_cold_substripe_batched(
    const TcParams& p, const HybridPlan* hp, int col, int sub16,
    int act_m, int cw, int lane, float* __restrict__ s_cold,
    float* __restrict__ s_tmp) {
    const int l = lane & 15;
    const int c_nat = sub16 * 16 + channel<8>(l);
    if (cw == 0 && lane < 16) {
        for (int m = 0; m < act_m; ++m)
            s_cold[m * BN_OUT + c_nat] = 0.f;
    }
    const int ntiles = hp->cold.tiles();
    if (ntiles <= 0) return;

    Params cp{};
    cp.plan = &hp->cold;
    cp.w2_packed = p.w2_packed;
    cp.z2 = p.z2;
    cp.y = p.y;
    cp.ys = p.ys;

    const int step = 2 * ColdBatch;
    for (int id = 0; id < ntiles; id += step) {
        const int my_id = id + 2 * cw;
        if (my_id < ntiles) {
            const Group a = hp->cold.groups[my_id];
            const Group b = (my_id + 1 < ntiles) ? hp->cold.groups[my_id + 1]
                                                 : Group{a.expert, a.begin, 0, 0};
            const Group cur = (lane < 16 ? a : b);
            const int mc = max(a.count, b.count);
            auto store_tmp = [&](auto t_tag) {
                constexpr int T = decltype(t_tag)::value;
                float g[T];
                project_w2_cold_w52<T>(cp, cur.expert, col, cur.begin, cur.count, l, g);
                if (lane < 16) {
                    #pragma unroll
                    for (int tt = 0; tt < T; ++tt)
                        if (tt < a.count) s_tmp[(cw * 6 + tt) * 16 + l] = g[tt];
                }
                #pragma unroll
                for (int tt = 0; tt < T; ++tt) {
                    const float gv = __shfl_down_sync(~0u, g[tt], 16);
                    if (lane < 16 && tt < b.count)
                        s_tmp[(cw * 6 + 3 + tt) * 16 + l] = gv;
                }
            };
            if (mc == 1) store_tmp(std::integral_constant<int, 1>{});
            else if (mc == 2) store_tmp(std::integral_constant<int, 2>{});
            else store_tmp(std::integral_constant<int, 3>{});
        }
        bar_named<BarId, ColdBatch * 32>();
        if (cw == 0 && lane < 16) {
            #pragma unroll
            for (int w = 0; w < ColdBatch; ++w) {
                const int wid = id + 2 * w;
                if (wid >= ntiles) break;
                const Group a = hp->cold.groups[wid];
                for (int tt = 0; tt < a.count; ++tt) {
                    const int tok = hp->cold.token[a.begin + tt];
                    s_cold[tok * BN_OUT + c_nat] =
                        __fadd_rn(s_cold[tok * BN_OUT + c_nat], s_tmp[(w * 6 + tt) * 16 + l]);
                }
                if (wid + 1 < ntiles) {
                    const Group b = hp->cold.groups[wid + 1];
                    for (int tt = 0; tt < b.count; ++tt) {
                        const int tok = hp->cold.token[b.begin + tt];
                        s_cold[tok * BN_OUT + c_nat] =
                            __fadd_rn(s_cold[tok * BN_OUT + c_nat], s_tmp[(w * 6 + 3 + tt) * 16 + l]);
                    }
                }
            }
        }
        if (id + step < ntiles) bar_named<BarId, ColdBatch * 32>();
    }
}

template <int BN_OUT, int NT>
__device__ __forceinline__ void run_hot_chunk_zs_v8(
    const TcParams& p, int e, int begin, int m_off, int crows,
    int n_warp, int c_off, int lane, const u8* z2e, float* __restrict__ s_hot) {
    constexpr int K_BLOCKS = I / 128;
    constexpr int STEPS = K_BLOCKS + 1;
    constexpr size_t TAIL_W_OFF = size_t(E) * (I / 128) * H * 64;

    const int g = lane >> 2, t = lane & 3;
    Codec<N2> sg0(z2e, n_warp + g);
    Codec<N2> sg1(z2e, n_warp + 8 + g);
    sg0.load(0);
    sg1.load(0);

    const u8* y_r0[NT];
    const u8* y_r1[NT];
    const u8* ys_sr[NT];
    #pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const int sr = mt * 16 + g + ((t & 1) ? 8 : 0);
        y_r0[mt] = p.y + (size_t)(begin + m_off + ((r0 < crows) ? r0 : 0)) * I;
        y_r1[mt] = p.y + (size_t)(begin + m_off + ((r1 < crows) ? r1 : 0)) * I;
        ys_sr[mt] = p.ys + (size_t)(begin + m_off + ((sr < crows) ? sr : 0)) * N2;
    }

    u32 w0[8], w1[8];
    auto issue_w = [&](int kb, u32 (&dst)[8]) {
        if (kb < K_BLOCKS) {
            ld_v8_ef_tc(p.w2_packed + ((size_t(e) * K_BLOCKS + kb) * H + n_warp) * 64 + lane * 32, dst);
        } else {
            u32 tmp[4];
            ld_v4_ef_tc(p.w2_packed + TAIL_W_OFF + ((size_t)e * H + n_warp) * 32 + lane * 16, tmp);
            dst[0] = tmp[0]; dst[1] = tmp[1]; dst[2] = tmp[2]; dst[3] = tmp[3];
        }
    };

    float acc[NT][2][4] = {};
    issue_w(0, w0);

    auto do_step = [&](auto kb_tag, const u32 (&wcur)[8], u32 (&wnxt)[8]) {
        constexpr int kb = decltype(kb_tag)::value;
        if constexpr (kb + 1 < STEPS) issue_w(kb + 1, wnxt);
        u32 sb0, sb1, sa_w[NT];
        if constexpr (kb < K_BLOCKS) {
            constexpr int k0 = kb * 4;
            sb0 = (u32)sg0.get(k0) | ((u32)sg0.get(k0 + 1) << 8) |
                  ((u32)sg0.get(k0 + 2) << 16) | ((u32)sg0.get(k0 + 3) << 24);
            sb1 = (u32)sg1.get(k0) | ((u32)sg1.get(k0 + 1) << 8) |
                  ((u32)sg1.get(k0 + 2) << 16) | ((u32)sg1.get(k0 + 3) << 24);
            #pragma unroll
            for (int mt = 0; mt < NT; ++mt)
                sa_w[mt] = (u32)ld_u16_l2keep(ys_sr[mt] + k0) |
                           ((u32)ld_u16_l2keep(ys_sr[mt] + k0 + 2) << 16);
        } else {
            sb0 = (u32)sg0.get(16) | ((u32)sg0.get(17) << 8);
            sb1 = (u32)sg1.get(16) | ((u32)sg1.get(17) << 8);
            #pragma unroll
            for (int mt = 0; mt < NT; ++mt)
                sa_w[mt] = (u32)ld_u16_l2keep(ys_sr[mt] + 16);
        }
        constexpr int NB = (kb < K_BLOCKS) ? 4 : 2;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int src0 = (kb < K_BLOCKS) ? ((g << 1) | (b >> 1)) : ((g << 1) | b);
            const int src1 = (kb < K_BLOCKS) ? (((8 + g) << 1) | (b >> 1)) : (((8 + g) << 1) | b);
            const bool odd_b = (kb < K_BLOCKS) ? ((b & 1) != 0) : false;
            u32 bw0_n0, bw1_n0, bw0_n1, bw1_n1;
            unpack_w_e2m1_from_v8(wcur, src0, odd_b, t, bw0_n0, bw1_n0);
            unpack_w_e2m1_from_v8(wcur, src1, odd_b, t, bw0_n1, bw1_n1);
            const int k_off = kb * 128 + b * 32 + 4 * t;
            #pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                const u32 a0 = ld_u32_l2keep(y_r0[mt] + k_off);
                const u32 a1 = ld_u32_l2keep(y_r1[mt] + k_off);
                const u32 a2 = ld_u32_l2keep(y_r0[mt] + k_off + 16);
                const u32 a3 = ld_u32_l2keep(y_r1[mt] + k_off + 16);
                mma_bs(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                       a0, a1, a2, a3, bw0_n0, bw1_n0, sa_w[mt], sb0, b);
                mma_bs(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                       a0, a1, a2, a3, bw0_n1, bw1_n1, sa_w[mt], sb1, b);
            }
        }
    };
    do_step(std::integral_constant<int, 0>{}, w0, w1);
    do_step(std::integral_constant<int, 1>{}, w1, w0);
    do_step(std::integral_constant<int, 2>{}, w0, w1);
    do_step(std::integral_constant<int, 3>{}, w1, w0);
    do_step(std::integral_constant<int, 4>{}, w0, w1);

    const int c0 = c_off + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < NT; ++mt)
        #pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
            const int lrow = mt * 16 + g + 8 * h2;
            if (lrow < crows) {
                const int pair = begin + m_off + lrow;
                *reinterpret_cast<float2*>(&s_hot[pair * BN_OUT + c0]) =
                    make_float2(acc[mt][0][2 * h2], acc[mt][0][2 * h2 + 1]);
                *reinterpret_cast<float2*>(&s_hot[pair * BN_OUT + c0 + 8]) =
                    make_float2(acc[mt][1][2 * h2], acc[mt][1][2 * h2 + 1]);
            }
        }
}

template <int BN_OUT, int NumThreads>
__device__ __forceinline__ void run_fused_epilogue(
    const TcParams& p, const HybridPlan* hp, int n0, int act_m,
    int tid, const float* __restrict__ s_cold, const float* __restrict__ s_hot) {
    constexpr int VEC4_PER_ROW = BN_OUT / 4;
    const int total_vecs = act_m * VEC4_PER_ROW;
    const bool has_shared = (p.shared != nullptr);
    const bool ra_on = (p.redasync.active != 0);
    const bool dtx_on = (!ra_on && p.dtx.active());
    constexpr int CTAS_PER_BAND = 1280 / BN_OUT; // 40 (BN_OUT=32) or 80 (BN_OUT=16)
    bf16* ra_band_dst = nullptr;
    int ra_col_base = 0;
    __shared__ u32 sh_dtx_seq;
    bf16* dtx_dst = nullptr;
    u32 dtx_seq = 0u;
    if (ra_on) {
        if (tid == 0) {
            u32 seq_v = 0u;
            if (p.redasync.dflag_seq) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(seq_v) : "l"(p.redasync.dflag_seq) : "memory");
            } else {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                             : "=r"(seq_v) : "l"(p.redasync.seq_ptr) : "memory");
            }
            sh_dtx_seq = seq_v;
        }
        if constexpr (NumThreads > 32) __syncthreads();
        else __syncwarp();
        dtx_seq = sh_dtx_seq;
        bf16* tx_buf = (dtx_seq & 1u) ? p.redasync.tx_s1 : p.redasync.tx_s0;
        const int band = blockIdx.x / CTAS_PER_BAND;
        ra_band_dst = tx_buf + (size_t)band * (size_t)p.m * 1280u;
        ra_col_base = n0 - band * 1280;
    } else if (dtx_on) {
        if (tid == 0) sh_dtx_seq = aldrise_dsv41::dtx_next_seq(p.dtx);
        if constexpr (NumThreads > 32) __syncthreads();
        else __syncwarp();
        dtx_seq = sh_dtx_seq;
        dtx_dst = aldrise_dsv41::dtx_tx_for_seq(p.dtx, dtx_seq);
    }
    for (int idx = tid; idx < total_vecs; idx += NumThreads) {
        const int tok = idx / VEC4_PER_ROW;
        const int c = (idx - tok * VEC4_PER_ROW) * 4;
        float4 v = *reinterpret_cast<const float4*>(&s_cold[tok * BN_OUT + c]);
        const int* ts = hp->tok_slot + tok * TopK;
        #pragma unroll
        for (int j = 0; j < TopK; ++j) {
            const int slot = ts[j];
            if (hp->slot_hot[slot]) {
                const float4 h4 = *reinterpret_cast<const float4*>(&s_hot[slot * BN_OUT + c]);
                v.x = __fadd_rn(v.x, h4.x);
                v.y = __fadd_rn(v.y, h4.y);
                v.z = __fadd_rn(v.z, h4.z);
                v.w = __fadd_rn(v.w, h4.w);
            }
        }
        const size_t out_off = (size_t)tok * H + n0 + c;
        if (has_shared) {
            const float4 sh4 = *reinterpret_cast<const float4*>(p.shared + out_off);
            v.x = __fadd_rn(v.x, sh4.x);
            v.y = __fadd_rn(v.y, sh4.y);
            v.z = __fadd_rn(v.z, sh4.z);
            v.w = __fadd_rn(v.w, sh4.w);
        }
        const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(v.x, v.y));
        const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(v.z, v.w));
        uint2 packed;
        packed.x = *reinterpret_cast<const u32*>(&b01);
        packed.y = *reinterpret_cast<const u32*>(&b23);
        if (ra_on) {
            bf16* dst = ra_band_dst + (size_t)tok * 1280u + (ra_col_base + c);
            asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                         :: "l"(dst), "r"(packed.x), "r"(packed.y) : "memory");
        } else if (dtx_on) {
            bf16* dst = dtx_dst + out_off;
            asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                         :: "l"(dst), "r"(packed.x), "r"(packed.y) : "memory");
        } else {
            *reinterpret_cast<uint2*>(p.out + out_off) = packed;
        }
    }
    if (ra_on) {
        if constexpr (NumThreads > 32) __syncthreads();
        else __syncwarp();
        if (tid == 0) {
            const int band = blockIdx.x / CTAS_PER_BAND;
            __threadfence_system();
            u32 prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(p.redasync.band_cnt + band) : "memory");
            if (prev + 1u == u32(CTAS_PER_BAND)) {
                asm volatile("st.release.gpu.global.u32 [%0], 0;"
                             :: "l"(p.redasync.band_cnt + band) : "memory");
                const u32 tok_v = dtx_seq ? dtx_seq : 1u;
                asm volatile("st.release.sys.global.u32 [%0], %1;"
                             :: "l"(p.redasync.band_ready + band), "r"(tok_v) : "memory");
            }
        }
    } else if (dtx_on) {
        if constexpr (NumThreads > 32) __syncthreads();
        else __syncwarp();
        if (tid == 0) aldrise_dsv41::dtx_last_cta_doorbell(p.dtx, dtx_seq);
    }
}

inline size_t fused_zs_smem_bytes(int m, int bn_out, int w_per_sub) {
    const int n_sub = bn_out / 16;
    size_t off = (size_t)m * (1 + TopK) * bn_out * sizeof(float);
    if (w_per_sub > 1) {
        off = (off + 127u) & ~size_t(127u);
        off += (size_t)n_sub * w_per_sub * 6 * 16 * sizeof(float);
    }
    return (off + 127u) & ~size_t(127u);
}

} // namespace detail_w66

template <int BN_OUT, int WPerSub, bool UseBM32>
__global__ void down_fused_w66_zs_kernel(TcParams p) {
    using namespace detail_w66;
    static_assert(BN_OUT == 32 || BN_OUT == 16, "BN_OUT");
    static_assert(WPerSub >= 1 && WPerSub <= 8, "WPerSub");
    constexpr int N_SUB = BN_OUT / 16;
    constexpr int TOTAL_THREADS = N_SUB * WPerSub * 32;

    extern __shared__ __align__(128) u8 smem_raw[];
    float* s_cold = reinterpret_cast<float*>(smem_raw);
    float* s_hot = s_cold + p.m * BN_OUT;
    float* s_tmp = nullptr;
    if constexpr (WPerSub > 1) {
        size_t off = (size_t)p.m * (1 + TopK) * BN_OUT * sizeof(float);
        off = (off + 127u) & ~size_t(127u);
        s_tmp = reinterpret_cast<float*>(smem_raw + off);
    }

    const HybridPlan* hp = p.plan;
    const int n0 = blockIdx.x * BN_OUT;
    const int act_m = hp->active_m;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub16 = (N_SUB == 1) ? 0 : (warp / WPerSub);
    const int cw = (N_SUB == 1) ? warp : (warp - sub16 * WPerSub);
    const int c_off = sub16 * 16;
    const int n_warp = n0 + c_off;

    if constexpr (WPerSub == 1) {
        run_cold_substripe<BN_OUT>(p, hp, n_warp, sub16, act_m, lane, s_cold);
    } else if constexpr (N_SUB == 1) {
        run_cold_substripe_batched<BN_OUT, WPerSub, 2>(
            p, hp, n_warp, 0, act_m, cw, lane, s_cold, s_tmp);
    } else if (sub16 == 0) {
        run_cold_substripe_batched<BN_OUT, WPerSub, 2>(
            p, hp, n_warp, 0, act_m, cw, lane, s_cold, s_tmp);
    } else {
        run_cold_substripe_batched<BN_OUT, WPerSub, 3>(
            p, hp, n_warp, 1, act_m, cw, lane, s_cold, s_tmp + WPerSub * 6 * 16);
    }

    if (p.pdl) aldrise_dsv41::pdl::wait();
    const int hot_count = hp->hot_count;
    for (int hi = cw; hi < hot_count; hi += WPerSub) {
        const int e = hp->hot_expert[hi], begin = hp->hot_begin[hi];
        const int cnt = hp->hot_count_rows[hi];
        const u8* z2e = p.z2.data + (size_t)e * p.z2.stride;
        for (int m_off = 0; m_off < cnt; ) {
            const int rem = cnt - m_off;
            if constexpr (UseBM32) {
                if (rem > 16) {
                    run_hot_chunk_zs_v8<BN_OUT, 2>(
                        p, e, begin, m_off, (rem < 32) ? rem : 32, n_warp, c_off, lane, z2e, s_hot);
                    m_off += 32;
                    continue;
                }
            }
            run_hot_chunk_zs_v8<BN_OUT, 1>(
                p, e, begin, m_off, (rem < 16) ? rem : 16, n_warp, c_off, lane, z2e, s_hot);
            m_off += 16;
        }
    }

    if constexpr (TOTAL_THREADS > 32) __syncthreads();
    run_fused_epilogue<BN_OUT, TOTAL_THREADS>(p, hp, n0, act_m, tid, s_cold, s_hot);
}

// Wave 73-r38 (Cut 1A): Persistent Band-Ordered L2-Copy-and-Fence down_fused_w66_zs (M=17..48).
// Writes normal GPU DRAM p.out (ZERO Direct-TX C2C traffic during MoE compute!) and uses
// GPU-scope __threadfence() + atomicAdd(band_cnt[band], 1). ONLY 1 Last CTA per 1280-col
// band copies M*1280 BF16 from L2 p.out -> tx_for(seq) and issues ONE __threadfence_system()
// + band_ready[band] = tok (4 C2C fences/L vs 160 in legacy Direct-TX!). 0-ULP exact, 0 spills.
template <int BN_OUT, int WPerSub, bool UseBM32>
__global__ void down_fused_w66_zs_bandov_kernel(TcParams p) {
    using namespace detail_w66;
    static_assert(BN_OUT == 32 || BN_OUT == 16, "BN_OUT");
    static_assert(WPerSub >= 1 && WPerSub <= 8, "WPerSub");
    constexpr int N_SUB = BN_OUT / 16;
    constexpr int TOTAL_THREADS = N_SUB * WPerSub * 32;
    constexpr int TOTAL_TILES = H / BN_OUT;
    constexpr int CTAS_PER_BAND = 1280 / BN_OUT;

    extern __shared__ __align__(128) u8 smem_raw[];
    float* s_cold = reinterpret_cast<float*>(smem_raw);
    float* s_hot = s_cold + p.m * BN_OUT;
    float* s_tmp = nullptr;
    if constexpr (WPerSub > 1) {
        size_t off = (size_t)p.m * (1 + TopK) * BN_OUT * sizeof(float);
        off = (off + 127u) & ~size_t(127u);
        s_tmp = reinterpret_cast<float*>(smem_raw + off);
    }

    const HybridPlan* hp = p.plan;
    const int act_m = hp->active_m;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub16 = (N_SUB == 1) ? 0 : (warp / WPerSub);
    const int cw = (N_SUB == 1) ? warp : (warp - sub16 * WPerSub);
    const int c_off = sub16 * 16;

    __shared__ u32 s_tile;
    __shared__ int s_last_band;

    #pragma unroll 1
    for (;;) {
        if (tid == 0) s_tile = atomicAdd(p.redasync.band_cnt + 4, 1u);
        __syncthreads();
        const u32 tile = s_tile;
        if (tile >= u32(TOTAL_TILES)) break;

        const int n0 = int(tile) * BN_OUT;
        const int n_warp = n0 + c_off;

        if constexpr (WPerSub == 1) {
            run_cold_substripe<BN_OUT>(p, hp, n_warp, sub16, act_m, lane, s_cold);
        } else if constexpr (N_SUB == 1) {
            run_cold_substripe_batched<BN_OUT, WPerSub, 2>(
                p, hp, n_warp, 0, act_m, cw, lane, s_cold, s_tmp);
        } else if (sub16 == 0) {
            run_cold_substripe_batched<BN_OUT, WPerSub, 2>(
                p, hp, n_warp, 0, act_m, cw, lane, s_cold, s_tmp);
        } else {
            run_cold_substripe_batched<BN_OUT, WPerSub, 3>(
                p, hp, n_warp, 1, act_m, cw, lane, s_cold, s_tmp + WPerSub * 6 * 16);
        }

        if (p.pdl) aldrise_dsv41::pdl::wait();
        const int hot_count = hp->hot_count;
        for (int hi = cw; hi < hot_count; hi += WPerSub) {
            const int e = hp->hot_expert[hi], begin = hp->hot_begin[hi];
            const int cnt = hp->hot_count_rows[hi];
            const u8* z2e = p.z2.data + (size_t)e * p.z2.stride;
            for (int m_off = 0; m_off < cnt; ) {
                const int rem = cnt - m_off;
                if constexpr (UseBM32) {
                    if (rem > 16) {
                        run_hot_chunk_zs_v8<BN_OUT, 2>(
                            p, e, begin, m_off, (rem < 32) ? rem : 32, n_warp, c_off, lane, z2e, s_hot);
                        m_off += 32;
                        continue;
                    }
                }
                run_hot_chunk_zs_v8<BN_OUT, 1>(
                    p, e, begin, m_off, (rem < 16) ? rem : 16, n_warp, c_off, lane, z2e, s_hot);
                m_off += 16;
            }
        }
        if constexpr (TOTAL_THREADS > 32) __syncthreads();

        constexpr int VEC4_PER_ROW = BN_OUT / 4;
        const int total_vecs = act_m * VEC4_PER_ROW;
        const bool has_shared = (p.shared != nullptr);
        for (int idx = tid; idx < total_vecs; idx += TOTAL_THREADS) {
            const int tok = idx / VEC4_PER_ROW;
            const int c = (idx - tok * VEC4_PER_ROW) * 4;
            float4 v = *reinterpret_cast<const float4*>(&s_cold[tok * BN_OUT + c]);
            const int* ts = hp->tok_slot + tok * TopK;
            #pragma unroll
            for (int j = 0; j < TopK; ++j) {
                const int slot = ts[j];
                if (hp->slot_hot[slot]) {
                    const float4 h4 = *reinterpret_cast<const float4*>(&s_hot[slot * BN_OUT + c]);
                    v.x = __fadd_rn(v.x, h4.x); v.y = __fadd_rn(v.y, h4.y);
                    v.z = __fadd_rn(v.z, h4.z); v.w = __fadd_rn(v.w, h4.w);
                }
            }
            const size_t out_off = (size_t)tok * H + n0 + c;
            if (has_shared) {
                const float4 sh4 = *reinterpret_cast<const float4*>(p.shared + out_off);
                v.x = __fadd_rn(v.x, sh4.x); v.y = __fadd_rn(v.y, sh4.y);
                v.z = __fadd_rn(v.z, sh4.z); v.w = __fadd_rn(v.w, sh4.w);
            }
            const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(v.x, v.y));
            const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(v.z, v.w));
            uint2 packed;
            packed.x = *reinterpret_cast<const u32*>(&b01);
            packed.y = *reinterpret_cast<const u32*>(&b23);
            *reinterpret_cast<uint2*>(p.out + out_off) = packed;
        }
        __syncthreads();

        const int band = int(tile) / CTAS_PER_BAND;
        if (tid == 0) {
            __threadfence();
            u32 prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(p.redasync.band_cnt + band) : "memory");
            s_last_band = (prev + 1u == u32(CTAS_PER_BAND)) ? 1 : 0;
        }
        __syncthreads();

        if (s_last_band) {
            u32 seq_v = 0u;
            if (p.redasync.dflag_seq) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(seq_v) : "l"(p.redasync.dflag_seq) : "memory");
            } else {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                             : "=r"(seq_v) : "l"(p.redasync.seq_ptr) : "memory");
            }
            bf16* tx_buf = (seq_v & 1u) ? p.redasync.tx_s1 : p.redasync.tx_s0;
            constexpr u32 vecs_per_row = 1280u / 8u;
            const u32 total_bvecs = u32(act_m) * vecs_per_row;
            const uint4* src_base = reinterpret_cast<const uint4*>(p.out + band * 1280);
            if (p.redasync.mode >= 8) {
                // Wave 73-r40 Banded Owner-AG: lay out [owner_r][band][lr][1280] for
                // remote owners only (self shard is read directly from p.out in decode_owner).
                const u32 rows_per_rank = u32(p.m) >> 2;
                const size_t stride_u4 = size_t(rows_per_rank) * (H / 8u);
                const size_t band_u4 = size_t(rows_per_rank) * vecs_per_row;
                uint4* tx_u4 = reinterpret_cast<uint4*>(tx_buf);
                const int my_rank = p.redasync.rank;
                for (u32 v = tid; v < total_bvecs; v += TOTAL_THREADS) {
                    const u32 gr = v / vecs_per_row;
                    const u32 cb = v - gr * vecs_per_row;
                    const u32 owner_r = gr / rows_per_rank;
                    if (int(owner_r) == my_rank) continue;
                    const u32 lr = gr - owner_r * rows_per_rank;
                    const size_t dst_idx = size_t(owner_r) * stride_u4 + size_t(band) * band_u4 +
                                           size_t(lr) * vecs_per_row + cb;
                    __stcs(tx_u4 + dst_idx, __ldcg(src_base + size_t(gr) * (H / 8u) + cb));
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(tx_buf + size_t(band) * size_t(p.m) * 1280u);
                for (u32 v = tid; v < total_bvecs; v += TOTAL_THREADS) {
                    const u32 r = v / vecs_per_row;
                    const u32 c = v - r * vecs_per_row;
                    __stcs(dst + v, __ldcg(src_base + size_t(r) * (H / 8) + c));
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                const u32 tok_v = seq_v ? seq_v : 1u;
                asm volatile("st.release.sys.global.u32 [%0], %1;"
                             :: "l"(p.redasync.band_ready + band), "r"(tok_v) : "memory");
            }
            __syncthreads();
        }
    }
}

template <int BN_OUT, int WPerSub, bool UseBM32>
inline cudaError_t launch_down_fused_w66_zs_bandov_cfg(const TcParams& p, cudaStream_t s) {
    constexpr int TOTAL_THREADS = (BN_OUT / 16) * WPerSub * 32;
    const size_t smem = detail_w66::fused_zs_smem_bytes(p.m, BN_OUT, WPerSub);
    static size_t configured = 49152;
    if (smem > configured) {
        cudaError_t ae = cudaFuncSetAttribute(
            down_fused_w66_zs_bandov_kernel<BN_OUT, WPerSub, UseBM32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (ae != cudaSuccess) return ae;
        configured = smem;
    }
    const int grid = (p.redasync.mode == 5 || p.redasync.mode == 9) ? (H / BN_OUT) : 96;
    down_fused_w66_zs_bandov_kernel<BN_OUT, WPerSub, UseBM32><<<grid, TOTAL_THREADS, smem, s>>>(p);
    return cudaGetLastError();
}

template <int BN_OUT, int WPerSub, bool UseBM32>
inline cudaError_t launch_down_fused_w66_zs_cfg(const TcParams& p, cudaStream_t s) {
    constexpr int TOTAL_THREADS = (BN_OUT / 16) * WPerSub * 32;
    const size_t smem = detail_w66::fused_zs_smem_bytes(p.m, BN_OUT, WPerSub);
    static size_t configured = 49152;
    if (smem > configured) {
        cudaError_t ae = cudaFuncSetAttribute(
            down_fused_w66_zs_kernel<BN_OUT, WPerSub, UseBM32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (ae != cudaSuccess) return ae;
        configured = smem;
    }
    if (p.pdl) {
        return aldrise_dsv41::pdl::launch(
            dim3(H / BN_OUT), dim3(TOTAL_THREADS), smem, s,
            down_fused_w66_zs_kernel<BN_OUT, WPerSub, UseBM32>, p);
    }
    down_fused_w66_zs_kernel<BN_OUT, WPerSub, UseBM32><<<H / BN_OUT, TOTAL_THREADS, smem, s>>>(p);
    return cudaGetLastError();
}

inline cudaError_t launch_down_fused_w66_zs(const TcParams& p, cudaStream_t s) {
    if (p.redasync.active && p.redasync.mode >= 4) {
        if (p.m <= 24) return launch_down_fused_w66_zs_bandov_cfg<32, 2, true>(p, s);
        if (p.m <= 48) return launch_down_fused_w66_zs_bandov_cfg<32, 4, true>(p, s);
        return launch_down_fused_w66_zs_bandov_cfg<32, 8, false>(p, s);
    }
    if (p.m <= 24) return launch_down_fused_w66_zs_cfg<32, 2, true>(p, s);
    if (p.m <= 48) return launch_down_fused_w66_zs_cfg<32, 4, true>(p, s);
    return launch_down_fused_w66_zs_cfg<32, 8, false>(p, s);
}

// ----------------------------------------------------------------------------
// Launchers
// ----------------------------------------------------------------------------
template <int BM>
inline cudaError_t launch_hot_gate_up(const TcParams& p, cudaStream_t s, int grid = 96) {
    if (!p.plan || !p.w1_packed || !p.w3_packed || !p.z13.data || !p.x || !p.xs ||
        !p.y || !p.ys)
        return cudaErrorInvalidValue;
    if (w52_moe_fast()) {
        const int g52 = (grid == 96) ? 192 : grid;
        if constexpr (BM == 8) {
            gate_up_tc_bm8_kernel<<<grid, 256, 0, s>>>(p);
            auto err = cudaGetLastError();
            if (err != cudaSuccess || p.m <= 8) return err;
            gate_up_tc_w52_kernel<16, true><<<g52, 256, 0, s>>>(p);
        } else gate_up_tc_w52_kernel<BM><<<g52, 256, 0, s>>>(p);
        return cudaGetLastError();
    }
    if constexpr (BM == 8) {
        gate_up_tc_bm8_kernel<<<grid, 256, 0, s>>>(p);
        auto err = cudaGetLastError();
        if (err != cudaSuccess || p.m <= 8) return err;
        gate_up_tc_kernel<16, true><<<grid, 256, 0, s>>>(p);
    } else gate_up_tc_kernel<BM><<<grid, 256, 0, s>>>(p);
    return cudaGetLastError();
}

template <int BM>
inline cudaError_t launch_hot_down(const TcParams& p, cudaStream_t s, int grid = 96) {
    if (!p.plan || !p.w2_packed || !p.z2.data || !p.y || !p.ys || !p.hot_out)
        return cudaErrorInvalidValue;
    if (w52_moe_fast()) {
        if constexpr (BM == 8) {
            down_tc_bm8_kernel<<<grid, 256, 0, s>>>(p);
            auto err = cudaGetLastError();
            if (err != cudaSuccess || p.m <= 8) return err;
            down_tc_w52_kernel<16, 1, true><<<grid, 256, 0, s>>>(p);
        } else down_tc_w52_kernel<BM, 1><<<grid, 256, 0, s>>>(p);
        return cudaGetLastError();
    }
    // Finer tasks balance the last wave without changing a dot product.
    static const bool fine = [] {
        const char* v = std::getenv("DSV41_W48_TC_W2_FINE");
        return v && v[0] == '1' && !v[1];
    }();
    if constexpr (BM == 8) {
        down_tc_bm8_kernel<<<grid, 256, 0, s>>>(p);
        auto err = cudaGetLastError();
        if (err != cudaSuccess || p.m <= 8) return err;
        if (fine) down_tc_kernel<16, 1, true><<<grid, 256, 0, s>>>(p);
        else down_tc_kernel<16, 4, true><<<grid, 256, 0, s>>>(p);
    } else if (fine) down_tc_kernel<BM, 1><<<grid, 256, 0, s>>>(p);
    else down_tc_kernel<BM><<<grid, 256, 0, s>>>(p);
    return cudaGetLastError();
}

template <int M>
inline cudaError_t launch_down_cold_fp32_cfg(Params cp, float* cold_out, cudaStream_t s) {
    down_cold_fp32_kernel<M><<<H / 16, 32, 0, s>>>(cp, cold_out);
    return cudaGetLastError();
}

inline cudaError_t launch_down_cold_fp32(Params cp, float* cold_out, cudaStream_t s) {
    if (cp.m < 1 || cp.m > 64 || !cold_out) return cudaErrorInvalidValue;
    cp.pf_dist = 0;
    cp.pdl = 0;
    if (cp.m <= 8) {
        switch (cp.m) {
        case 1: return launch_down_cold_fp32_cfg<1>(cp, cold_out, s);
        case 2: return launch_down_cold_fp32_cfg<2>(cp, cold_out, s);
        case 3: return launch_down_cold_fp32_cfg<3>(cp, cold_out, s);
        case 4: return launch_down_cold_fp32_cfg<4>(cp, cold_out, s);
        case 5: return launch_down_cold_fp32_cfg<5>(cp, cold_out, s);
        case 6: return launch_down_cold_fp32_cfg<6>(cp, cold_out, s);
        case 7: return launch_down_cold_fp32_cfg<7>(cp, cold_out, s);
        default: return launch_down_cold_fp32_cfg<8>(cp, cold_out, s);
        }
    }
    if (cp.m <= 16) return launch_down_cold_fp32_cfg<16>(cp, cold_out, s);
    if (cp.m <= 24) return launch_down_cold_fp32_cfg<24>(cp, cold_out, s);
    if (cp.m <= 32) return launch_down_cold_fp32_cfg<32>(cp, cold_out, s);
    if (cp.m <= 48) return launch_down_cold_fp32_cfg<48>(cp, cold_out, s);
    return launch_down_cold_fp32_cfg<64>(cp, cold_out, s);
}

inline Params make_cold_params(const TcParams& p, bool gate_up) {
    Params cp{};
    cp.plan = &p.plan->cold;
    cp.m = p.m;
    cp.x = p.x;
    cp.xs = p.xs;
    cp.y = p.y;
    cp.ys = p.ys;
    cp.z13 = p.z13;
    cp.z2 = p.z2;
    if (gate_up) {
        cp.w1_packed = p.w1_packed;
        cp.w3_packed = p.w3_packed;
    } else {
        cp.w2_packed = p.w2_packed;
    }
    cp.pf_dist = 0;
    cp.pdl = 0;
    return cp;
}

// Keep the engine's BM32 control until the dynamic policy is enabled.
// The explicit numerical BM knob takes priority over both opt-in defaults.
inline int tc_tile_size(int bm, int rows) {
    static const int policy = [] {
        const char* v = std::getenv("DSV41_DEC_TC_MOE_BM");
        if (v && *v) {
            const int n = std::atoi(v);
            if (n == 8 || n == 16 || n == 32) return n;
        }
        v = std::getenv("DSV41_W50_TC_BM8");
        if (v && v[0] == '1' && !v[1]) return 8;
        v = std::getenv("DSV41_W50_TC_AUTO");
        return v && v[0] == '1' && !v[1] ? -1 : 0;
    }();
    static const int bm16_max_m = [] {
        const char* v = std::getenv("DSV41_W73_TC_BM16_MAX_M");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    // Wave 73-r15: explicit DSV41_W73_TC_BM16_MAX_M overrides global BM=32 for low-M
    // (e.g. M=9..16 B=1 Structured) while keeping BM=32 intact for C=8 (M>=24).
    if (bm16_max_m > 0 && rows <= bm16_max_m) return 16;
    if (policy > 0) return policy;
    if (policy < 0 && rows <= 28 && bm == 32) return 16;
    return bm;
}

inline bool w70_tc_gu_2stream_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DSV41_W70_TC_GU_2STREAM");
        if (e && *e) return std::atoi(e) != 0;
        return true;
    }();
    return on;
}

inline int w70_tc_gu_2stream_min_m() {
    static const int v = [] {
        const char* e = std::getenv("DSV41_W70_TC_GU_2STREAM_MIN_M");
        return (e && *e) ? std::atoi(e) : 17;
    }();
    return v;
}

// Phase 1: cold scalar W13 + hot TC W13 (same y/ys layout, disjoint experts).
// Wave 70: symmetric 2-stream overlap (cold on s, hot on hot_stream) when
// DSV41_W70_TC_GU_2STREAM=1 and M >= min_m (default 17). Disjoint expert slots
// write independent y[slot, 576B] and 1B ys[slot*18 + blk] entries (0-ULP).
inline cudaError_t launch_v2_decode_moe_tc_gate_up(const TcParams& p, int bm,
                                                   cudaStream_t s, bool cold3 = false,
                                                   cudaStream_t hot_stream = nullptr,
                                                   cudaEvent_t ev_fork = nullptr,
                                                   cudaEvent_t ev_done = nullptr) {
    bm = tc_tile_size(bm, p.m);
    if (p.m < 1 || p.m > MaxM || (bm != 8 && bm != 16 && bm != 32)) return cudaErrorInvalidValue;
    Params cp = make_cold_params(p, true);
    if (w70_tc_gu_2stream_enabled() && p.m >= w70_tc_gu_2stream_min_m() &&
        hot_stream && ev_fork && ev_done) {
        cudaError_t e = cudaEventRecord(ev_fork, s);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(hot_stream, ev_fork, 0);
        if (e != cudaSuccess) return e;
        e = launch_v2_decode_moe_gate_up(cp, s, cold3);
        if (e != cudaSuccess) return e;
        e = bm == 8 ? launch_hot_gate_up<8>(p, hot_stream) :
            bm == 16 ? launch_hot_gate_up<16>(p, hot_stream) : launch_hot_gate_up<32>(p, hot_stream);
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(ev_done, hot_stream);
        if (e != cudaSuccess) return e;
        return cudaStreamWaitEvent(s, ev_done, 0);
    }
    cudaError_t e = launch_v2_decode_moe_gate_up(cp, s, cold3);
    if (e != cudaSuccess) return e;
    if (bm == 8) return launch_hot_gate_up<8>(p, s);
    return bm == 16 ? launch_hot_gate_up<16>(p, s) : launch_hot_gate_up<32>(p, s);
}

inline bool w67_tc_2stream_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DSV41_W67_TC_2STREAM");
        if (e && *e) return std::atoi(e) != 0;
        return true;
    }();
    return on;
}

inline int w67_tc_2stream_min_m() {
    static const int v = [] {
        const char* e = std::getenv("DSV41_W67_TC_2STREAM_MIN_M");
        return (e && *e) ? std::atoi(e) : 49;
    }();
    return v;
}

// Phase 2: cold scalar W2 -> FP32, hot TC W2 -> FP32 pair, epilogue -> BF16.
// Wave 67-A: when hot_stream/ev_fork/ev_done are supplied and M >= min_m (default 48),
// overlaps down_cold_w52_fp32_kernel (on s) with down_tc_w52_kernel<32,1> (on hot_stream)
// with explicit fork+join events (CUDA-graph safe, 0 byte diffs, -2.5..-5.3 ms/40L at M=56..64).
inline cudaError_t launch_v2_decode_moe_tc_down(const TcParams& p, int bm,
                                                cudaStream_t s, bool cold3 = false,
                                                cudaStream_t hot_stream = nullptr,
                                                cudaEvent_t ev_fork = nullptr,
                                                cudaEvent_t ev_done = nullptr) {
    bm = tc_tile_size(bm, p.m);
    if (p.m < 1 || p.m > 64 || (bm != 8 && bm != 16 && bm != 32)) return cudaErrorInvalidValue;
    if (!p.redasync.active && !p.dtx.active() && w67_tc_2stream_enabled() && p.m >= w67_tc_2stream_min_m() &&
        bm == 32 && w52_moe_fast() && cold3 &&
        p.cold_out && p.hot_out && hot_stream && ev_fork && ev_done) {
        Params cp = make_cold_params(p, false);
        cudaError_t e = cudaEventRecord(ev_fork, s);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(hot_stream, ev_fork, 0);
        if (e != cudaSuccess) return e;
        down_cold_w52_fp32_kernel<<<H / 16, 32, (size_t)p.m * 16 * sizeof(float), s>>>(cp, p.cold_out);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = launch_hot_down<32>(p, hot_stream);
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(ev_done, hot_stream);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(s, ev_done, 0);
        if (e != cudaSuccess) return e;
        const int threads = 256;
        int blocks = (int)(((size_t)p.m * H + threads - 1) / threads);
        if (blocks > 2048) blocks = 2048;
        if (blocks < 1) blocks = 1;
        hybrid_epilogue_kernel<<<blocks, threads, 0, s>>>(p);
        return cudaGetLastError();
    }
    const int w66_mode = w66_tc_moe_fused_mode();
    if (w66_mode > 0 && w52_moe_fast() && cold3 && p.m >= 9 &&
        p.m <= (w66_mode >= 2 ? 64 : 48) &&
        !(uintptr_t(p.out) & 7u) && (!p.shared || !(uintptr_t(p.shared) & 15u))) {
        return launch_down_fused_w66_zs(p, s);
    }
    if (!p.cold_out || !p.hot_out) return cudaErrorInvalidValue;
    Params cp = make_cold_params(p, false);
    cudaError_t e;
    if (w52_moe_fast() && cold3) {
        down_cold_w52_fp32_kernel<<<H / 16, 32, (size_t)p.m * 16 * sizeof(float), s>>>(cp, p.cold_out);
        e = cudaGetLastError();
    } else if (cold3 && p.m > 16 && p.m <= 32) {
        if (p.m <= 24) down_cold_fp32_kernel<24, 3><<<H / 16, 32, 0, s>>>(cp, p.cold_out);
        else down_cold_fp32_kernel<32, 3><<<H / 16, 32, 0, s>>>(cp, p.cold_out);
        e = cudaGetLastError();
    } else {
        e = launch_down_cold_fp32(cp, p.cold_out, s);
    }
    if (e != cudaSuccess) return e;
    e = bm == 8 ? launch_hot_down<8>(p, s) :
        bm == 16 ? launch_hot_down<16>(p, s) : launch_hot_down<32>(p, s);
    if (e != cudaSuccess) return e;
    const int threads = 256;
    int blocks = (int)(((size_t)p.m * H + threads - 1) / threads);
    if (blocks > 2048) blocks = 2048;
    if (blocks < 1) blocks = 1;
    hybrid_epilogue_kernel<<<blocks, threads, 0, s>>>(p);
    return cudaGetLastError();
}

// Full layer: plan build + gate_up + down + epilogue (all stream-ordered,
// zero host synchronizations -> CUDA capture safe).
inline cudaError_t launch_v2_decode_moe_tc_layer(
    const TcParams& p, const aldrise_dsv41::v2_decode_plan_detail::Route48* routes, int t_tc,
    int bm, cudaStream_t s) {
    if (!p.plan) return cudaErrorInvalidValue;
    cudaError_t e = launch_build_hybrid_plan(const_cast<HybridPlan*>(p.plan),
                                             routes, p.m, t_tc, s);
    if (e != cudaSuccess) return e;
    e = launch_v2_decode_moe_tc_gate_up(p, bm, s);
    if (e != cudaSuccess) return e;
    return launch_v2_decode_moe_tc_down(p, bm, s);
}

// Workspace byte requirements for the two FP32 accumulation buffers.
inline size_t cold_out_bytes(int m) { return (size_t)m * H * sizeof(float); }
inline size_t hot_out_bytes(int m) { return (size_t)m * TopK * H * sizeof(float); }

#endif // !DSV41_NO_TC_MOE_KERNELS_DEF

} // namespace v2_decode_moe_tc
