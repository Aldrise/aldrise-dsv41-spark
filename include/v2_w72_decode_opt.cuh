#pragma once
// ============================================================================
// ALDRISE Engine DSV41 V2 — Wave 72 Decode C=8 / C=4 / B=1 Lossless Optimizers
// ============================================================================
// Target: 4x DGX Spark GB10 (sm_121a, Grace ARMv9, TP=4)
// Contract: 100% STRICT LOSSLESS (DEC_FP4=0, FP4_MODE=0, exact BF16 lm_head,
//           unmodified stock weights, 0 quality loss, 0 host sync in-graph).
//
// Components:
//   1. In-Graph Verify-Truncation MoE Masking (0 host sync, 0 extra graphs):
//        - in_graph_verify_trunc_mask_kernel<TOPK> (fixed-width [B*(K+1), TOPK])
//        - in_graph_verify_trunc_mask_route48_kernel (fixed-width Route48)
//        - in_graph_verify_trunc_mask_packed_route48_kernel (packed / tree-safe)
//        - Exact IEEE-754 RN host mirror compute_vtrunc_effective_k_host()
//   2. Grace ARMv9 Thread Utilization Clamp:
//        - set_thread_uclamp_min(uint32_t util_min = 1024) via SYS_sched_setattr
//        - apply_env_thread_uclamp_min() (DSV41_W72_UCLAMP_MIN, default 1024)
//   3. Exact Wide-Batch (M=1..64, C=8 verify) Certified lm_head Screening:
//        - w72_l2_screen_wide_kernel<R, MBLK, WithGumbel> (2x fewer P16/R16 reads,
//          supports greedy T=0, T>0 Coupled Gumbel-Max, and certified [lb, ub])
//        - w72_l2_export_tau_top1_kernel + w72_l2_collect_global_kernel
//          (cross-TP global threshold tightening for L2LmHead)
//        - w72_l2_verify_mma_ef_kernel<MTILES> (single-pass M<=64 exact BF16
//          MMA refinement with ld.global.nc.L2::evict_first streaming weight loads)
//        - w72_cert_int8_screen_kernel<MBLK> (exact CertINT8 [lb, ub] interval
//          screening via __dp4a + outward rounding for M=1..64)
//        - w72_cert_topk_threshold_kernel + w72_cert_topk_collect_kernel
//          (exact 4-pass 8-bit radix-select certified Top-K screening for T>0)
//   4. PDL Preload-Before-Wait & L2::evict_first PTX Helpers for TC MoE.
// ============================================================================

#include "dsv41_aldrise.cuh"
#include "shared_gumbel.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cmath>

#if defined(__linux__)
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/types.h>
#endif

namespace aldrise_dsv41 {
namespace w72_dec {

using BF = __nv_bfloat16;

// Binary-compatible alias for v2_decode_plan_detail::Route48 and MoeRoute.
struct alignas(8) W72Route48 {
    int32_t ids[6];
    float   w[6];
};
static_assert(sizeof(W72Route48) == 48, "W72Route48 ABI must match Route48/MoeRoute");

// ============================================================================
// 0. Low-Level sm_121a Streaming Load & PDL Helpers (for TC MoE / lm_head)
// ============================================================================

__device__ __forceinline__ void ld_v8_evict_first(const void* ptr, uint32_t (&v)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
                   "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
                 : "l"(ptr));
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldcs(p);
    const uint4 b = __ldcs(p + 1);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
#endif
}

__device__ __forceinline__ unsigned long long make_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_v4_evict_first_pol(const void* ptr, unsigned long long pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint4 ld_v4_evict_first(const void* ptr) {
    return ld_v4_evict_first_pol(ptr, make_evict_first_policy());
}

__device__ __forceinline__ void prefetch_l2_evict_normal(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

inline bool w72_pdl_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_PDL");
        return !v || std::atoi(v) != 0;
    }();
    return on;
}

template <typename... KArgs, typename... Args>
inline cudaError_t pdl_launch(dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                              void (*kernel)(KArgs...), Args... args) {
    if (!w72_pdl_enabled()) {
        kernel<<<grid, block, smem, stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

// ============================================================================
// 1. In-Graph Verify-Truncation MoE Masking (0 host sync, 100% lossless)
// ============================================================================
// Losslessness proof:
//   For slot b with rows 0..K (row 0 = anchor, rows 1..K = drafts 0..K-1):
//     S_0 = 1.0 (anchor always kept).
//     S_r = prod_{j=0}^{r-1} p_draft[b, j]  for r = 1..K.
//   Let eff_k = max { m in [0..K] : S_r >= tau for all 1 <= r <= m }.
//   - Kept rows r in [0..eff_k] are 100% UNMASKED in every MoE layer, and due
//     to causal lower-triangular attention, rows [0..eff_k] never depend on
//     any masked tail row r' > eff_k.
//   - Masked tail rows r' in [eff_k+1..K] have their routed expert IDs
//     overwritten with row eff_k's expert IDs, so MoE expert dedup loads ZERO
//     extra unique experts for dead tail rows (and every tok_slot stays valid).
//   - The verifier caps sp.valid_drafts = min(sp.valid_drafts, effective_k[b]),
//     so verify_tree_slot ONLY reads top1_rows[0..eff_k] and NEVER accepts or
//     commits any row > eff_k. Output distribution is 100% mathematically
//     identical (0-ULP, 0 quality loss) for both T=0 and T>0!

inline float w72_vtrunc_tau() {
    static const float tau = []() {
        const char* e = std::getenv("DSV41_W72_VTRUNC_TAU");
        if (!e || !*e) return 0.12f;
        const float v = float(std::atof(e));
        return (v <= 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
    }();
    return tau;
}

__host__ __device__ __forceinline__ float clamp_prob01(float p) {
    if (!(p > 0.0f)) return 0.0f; // handles NaN and <= 0
    return (p > 1.0f) ? 1.0f : p;
}

// Host mirror matching GPU __fmul_rn bit-for-bit (0 extra D2H needed if host
// already holds p_draft; GPU also writes d_effective_k for device-only flows).
inline void compute_vtrunc_effective_k_host(const float* p_draft, int B, int K,
                                            float tau, int32_t* effective_k) {
    if (!effective_k || B <= 0) return;
    if (tau <= 0.0f || K <= 0 || !p_draft) {
        for (int b = 0; b < B; ++b) effective_k[b] = (K > 0) ? K : 0;
        return;
    }
    for (int b = 0; b < B; ++b) {
        float surv = 1.0f;
        int eff_k = 0;
        const float* pb = p_draft + b * K;
        for (int k = 0; k < K; ++k) {
            surv = surv * clamp_prob01(pb[k]);
            if (surv < tau) break;
            eff_k = k + 1;
        }
        effective_k[b] = eff_k;
    }
}

// Fixed-width verify CUDA graphs (B=1..8, K=1..12, M = B*(K+1)):
//   p_draft:     [B, K] draft step probabilities (row-major)
//   topk_ids:    [B*(K+1), TOPK] router expert IDs (modified in-place for tail)
//   effective_k: [B] output kept draft count per batch slot (nullable)
template <int TOPK = 8>
__global__ __launch_bounds__(256)
void in_graph_verify_trunc_mask_kernel(const float* __restrict__ p_draft,
                                       int32_t* __restrict__ topk_ids,
                                       int32_t* __restrict__ effective_k,
                                       int B, int K, float tau) {
    static_assert(TOPK >= 1 && TOPK <= 32, "TOPK must fit in one warp");
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int stride_rows = K + 1;

    for (int b = warp; b < B; b += total_warps) {
        int eff_k = K;
        if (tau > 0.0f && K > 0 && p_draft) {
            if (lane == 0) {
                float surv = 1.0f;
                eff_k = 0;
                const float* pb = p_draft + b * K;
                for (int k = 0; k < K; ++k) {
                    surv = __fmul_rn(surv, clamp_prob01(pb[k]));
                    if (surv < tau) break;
                    eff_k = k + 1;
                }
            }
            eff_k = __shfl_sync(0xffffffffu, eff_k, 0);
        }
        if (lane == 0 && effective_k) effective_k[b] = eff_k;

        if (eff_k < K && lane < TOPK) {
            const int base_row = b * stride_rows;
            const int32_t kept_id = topk_ids[(base_row + eff_k) * TOPK + lane];
            for (int r = eff_k + 1; r <= K; ++r) {
                topk_ids[(base_row + r) * TOPK + lane] = kept_id;
            }
        }
    }
}

inline cudaError_t launch_in_graph_verify_trunc_mask(
    const float* p_draft, int32_t* topk_ids, int32_t* effective_k,
    int B, int K, float tau, cudaStream_t stream, int topk = 8) {
    if (!topk_ids || B <= 0 || K < 0) return cudaErrorInvalidValue;
    const int blocks = (B + 7) / 8;
    if (topk == 6) {
        in_graph_verify_trunc_mask_kernel<6><<<blocks, 256, 0, stream>>>(
            p_draft, topk_ids, effective_k, B, K, tau);
    } else if (topk == 8) {
        in_graph_verify_trunc_mask_kernel<8><<<blocks, 256, 0, stream>>>(
            p_draft, topk_ids, effective_k, B, K, tau);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// DSV41 native Route48 fixed-width verify truncation (6 experts/row).
// Overwrites cut tail rows' ids[0..5] with row eff_k's ids[0..5] (zero extra
// unique experts in k_build_hybrid_plan / k_v2_build_decode_plan).
__global__ __launch_bounds__(256)
void in_graph_verify_trunc_mask_route48_kernel(const float* __restrict__ p_draft,
                                               W72Route48* __restrict__ routes,
                                               int32_t* __restrict__ effective_k,
                                               int B, int K, float tau,
                                               int zero_masked_weights = 0) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int stride_rows = K + 1;

    for (int b = warp; b < B; b += total_warps) {
        int eff_k = K;
        if (tau > 0.0f && K > 0 && p_draft) {
            if (lane == 0) {
                float surv = 1.0f;
                eff_k = 0;
                const float* pb = p_draft + b * K;
                for (int k = 0; k < K; ++k) {
                    surv = __fmul_rn(surv, clamp_prob01(pb[k]));
                    if (surv < tau) break;
                    eff_k = k + 1;
                }
            }
            eff_k = __shfl_sync(0xffffffffu, eff_k, 0);
        }
        if (lane == 0 && effective_k) effective_k[b] = eff_k;

        if (eff_k < K && lane < 6) {
            const int base_row = b * stride_rows;
            const int32_t kept_id = routes[base_row + eff_k].ids[lane];
            for (int r = eff_k + 1; r <= K; ++r) {
                routes[base_row + r].ids[lane] = kept_id;
                if (zero_masked_weights) routes[base_row + r].w[lane] = 0.0f;
            }
        }
    }
}

// Variable-width / Tree-safe packed batch Route48 truncation (B=1..8, M<=64).
// Takes per-row cumulative survival row_surv[M] (S_0 = 1.0; for tree node r,
// S_r = S_parent[r] * p_r, monotonically non-increasing along every path).
// Any row r with row_surv[r] < tau has its ids[0..5] overwritten with its
// slot's last kept row (guaranteed >= 0 because anchor r=0 has S_0=1.0).
// Outputs per-slot effective_k[b] (contiguous prefix) and keep_mask[b] (bitmask
// of kept local rows for general tree verifiers).
__global__ __launch_bounds__(256)
void in_graph_verify_trunc_mask_packed_route48_kernel(
    const float* __restrict__ row_surv,
    const int32_t* __restrict__ slot_offsets,
    const int32_t* __restrict__ slot_rows,
    W72Route48* __restrict__ routes,
    int32_t* __restrict__ effective_k,
    uint32_t* __restrict__ keep_mask_out,
    int B, float tau, int zero_masked_weights = 0) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;

    for (int b = warp; b < B; b += total_warps) {
        const int off = slot_offsets[b];
        const int n_rows = slot_rows[b];
        if (n_rows <= 0) continue;

        uint32_t k_mask = 1u; // anchor row 0 is always kept
        int last_kept = 0;
        int contig_eff_k = 0;
        if (lane == 0) {
            bool prefix_open = true;
            for (int r = 1; r < n_rows; ++r) {
                const bool keep = (tau <= 0.0f) || !row_surv ||
                                  (row_surv[off + r] >= tau);
                if (keep) {
                    if (r < 32) k_mask |= (1u << r);
                    last_kept = r;
                    if (prefix_open) contig_eff_k = r;
                } else {
                    prefix_open = false;
                }
            }
            if (effective_k) effective_k[b] = contig_eff_k;
            if (keep_mask_out) keep_mask_out[b] = k_mask;
        }
        k_mask = __shfl_sync(0xffffffffu, k_mask, 0);
        last_kept = __shfl_sync(0xffffffffu, last_kept, 0);

        if (lane < 6) {
            const int32_t kept_id = routes[off + last_kept].ids[lane];
            for (int r = 1; r < n_rows; ++r) {
                const bool keep = (r < 32) ? ((k_mask >> r) & 1u) != 0u : true;
                if (!keep) {
                    routes[off + r].ids[lane] = kept_id;
                    if (zero_masked_weights) routes[off + r].w[lane] = 0.0f;
                }
            }
        }
    }
}

// ============================================================================
// 2. Grace ARMv9 Thread uclamp_min=1024 Helper (SYS_sched_setattr)
// ============================================================================
// Pins minimum scheduler utilization on Grace ARMv9 (EAS + schedutil) without
// altering SCHED_OTHER / SCHED_FIFO policy. Graceful no-op if unprivileged.

struct W72SchedAttr {
    uint32_t size;
    uint32_t sched_policy;
    uint64_t sched_flags;
    int32_t  sched_nice;
    uint32_t sched_priority;
    uint64_t sched_runtime;
    uint64_t sched_deadline;
    uint64_t sched_period;
    uint32_t sched_util_min;
    uint32_t sched_util_max;
};
static_assert(sizeof(W72SchedAttr) == 56, "Linux sched_attr ABI size must be 56 bytes");

inline int set_thread_uclamp_min_tid(int tid, uint32_t util_min = 1024u) {
#if defined(__linux__) && defined(SYS_sched_setattr)
    if (util_min > 1024u) util_min = 1024u;
    W72SchedAttr attr{};
    attr.size = static_cast<uint32_t>(sizeof(W72SchedAttr));
    // SCHED_FLAG_KEEP_POLICY (0x08) | SCHED_FLAG_KEEP_PARAMS (0x10) |
    // SCHED_FLAG_UTIL_CLAMP_MIN (0x20)
    attr.sched_flags = 0x08ull | 0x10ull | 0x20ull;
    attr.sched_util_min = util_min;
    if (::syscall(SYS_sched_setattr, static_cast<pid_t>(tid), &attr, 0u) == 0) {
        return 0;
    }
    return -errno; // graceful no-op fallback on EPERM / ENOSYS / EINVAL
#else
    (void)tid;
    (void)util_min;
    return -ENOSYS;
#endif
}

inline int set_thread_uclamp_min(uint32_t util_min = 1024u) {
    return set_thread_uclamp_min_tid(0, util_min);
}

inline uint32_t w72_uclamp_min_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* e = std::getenv("DSV41_W72_UCLAMP_MIN");
        if (!e || !*e) return 1024u;
        const int v = std::atoi(e);
        if (v <= 0) return 0u;
        return (v > 1024) ? 1024u : static_cast<uint32_t>(v);
    }();
    return val;
}

inline int apply_env_thread_uclamp_min() {
    const uint32_t u = w72_uclamp_min_env();
    return (u > 0u) ? set_thread_uclamp_min(u) : 0;
}

// ============================================================================
// 3. Exact Wide-Batch (M=1..64, C=8 verify) Certified lm_head Screening
// ============================================================================
// Solves three gaps in v2_l2_lmhead.cuh & sample_head_filtered for M=32..64:
//   (A) Wide MBLK=16 PCA/L2 screen (2x fewer P16/R16 reads at M=40..64) with
//       optional certified lower bound `lkey` AND optional T>0 Coupled Gumbel.
//   (B) Cross-TP global threshold tightening for L2LmHead (allmax across 4
//       TP ranks before k_collect cuts non-winning ranks' candidates ~4x).
//   (C) Single-pass M<=64 (MTILES=1..4) exact BF16 MMA refinement using
//       ld.global.nc.L2::evict_first.v4.u32 on W (zero L2 thrash, bit-exact).
//   (D) Exact CertINT8 [lb, ub] interval screener (__dp4a) + 4-pass exact
//       8-bit radix-select Top-K (K<=64) certified screener for T>0 filtered!

constexpr int W72_LM_K        = HIDDEN_DIM; // 5120
constexpr int W72_LM_MAX_M    = 64;
constexpr int W72_LM_MAX_SEGS = 32;
constexpr float W72_EPS_MMA   = 0x1p-11f;

struct GumbelRowMeta {
    uint64_t seed;
    uint32_t pos_plus1;
    float    temperature;
};

__device__ __forceinline__ uint32_t w72_f32_ord(float f) {
    const uint32_t v = __float_as_uint(f);
    return (v & 0x80000000u) ? ~v : (v ^ 0x80000000u);
}

__device__ __forceinline__ float w72_ord_to_f32(uint32_t u) {
    const uint32_t v = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(v);
}

__device__ __forceinline__ uint32_t w72_ub_key(float f) {
    if (isnan(f)) return 0xffffffffu;
    if (isinf(f)) return (f > 0.0f) ? 0xffffffffu : 0u;
    return w72_f32_ord(f);
}

__device__ __forceinline__ uint32_t w72_lb_key(float f) {
    if (isnan(f)) return 0u;
    if (isinf(f)) return (f > 0.0f) ? 0xffffffffu : 0u;
    return w72_f32_ord(f);
}

// ----------------------------------------------------------------------------
// 3A. Wide-Batch MBLK=16 PCA/L2 Screen (Greedy T=0 or Coupled Gumbel T>0)
//     Optionally emits certified lower-bound keys lkey[M, rows] for Top-K.
// ----------------------------------------------------------------------------
template <int R, int MBLK = 16, bool WithGumbel = false>
__global__ __launch_bounds__(256, 2)
void w72_l2_screen_wide_kernel(const __half* __restrict__ P16soa,
                               const __half* __restrict__ R16,
                               const float4* __restrict__ rowScal,
                               const float* __restrict__ Uproj,
                               const float* __restrict__ xseg,
                               const float4* __restrict__ tokScal,
                               const GumbelRowMeta* __restrict__ gmeta,
                               uint32_t* __restrict__ ukey,
                               uint32_t* __restrict__ lkey,
                               unsigned long long* __restrict__ seed_top,
                               int rows, int valid, int m_tot, int S,
                               int vocab_offset) {
    static_assert(MBLK == 8 || MBLK == 16, "MBLK must be 8 or 16");
    __shared__ float  su[MBLK][R];
    __shared__ float  sx[MBLK][W72_LM_MAX_SEGS];
    __shared__ float4 st[MBLK];
    __shared__ uint64_t sg_seed[WithGumbel ? MBLK : 1];
    __shared__ uint32_t sg_pos[WithGumbel ? MBLK : 1];
    __shared__ float    sg_temp[WithGumbel ? MBLK : 1];

    const int tid = threadIdx.x;
    const int v = blockIdx.x * 256 + tid;
    const bool active = (v < valid);
    const int vs = active ? v : (valid - 1);
    const float4 rs = rowScal[vs];
    const uint32_t gid = static_cast<uint32_t>(vocab_offset + vs);

    for (int m0 = 0; m0 < m_tot; m0 += MBLK) {
        const int cm = min(MBLK, m_tot - m0);
        for (int idx = tid; idx < MBLK * R; idx += 256) {
            const int ci = idx / R;
            const int j = idx - ci * R;
            su[ci][j] = (ci < cm) ? Uproj[static_cast<size_t>(m0 + ci) * R + j] : 0.0f;
        }
        for (int idx = tid; idx < MBLK * S; idx += 256) {
            const int ci = idx / S;
            const int s = idx - ci * S;
            sx[ci][s] = (ci < cm) ? xseg[static_cast<size_t>(m0 + ci) * S + s] : 0.0f;
        }
        if (tid < MBLK) {
            st[tid] = (tid < cm) ? tokScal[m0 + tid] : make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (WithGumbel) {
                if (tid < cm && gmeta) {
                    sg_seed[tid] = gmeta[m0 + tid].seed;
                    sg_pos[tid]  = gmeta[m0 + tid].pos_plus1;
                    sg_temp[tid] = gmeta[m0 + tid].temperature;
                } else {
                    sg_seed[tid] = 0ull;
                    sg_pos[tid]  = 0u;
                    sg_temp[tid] = 0.0f;
                }
            }
        }
        __syncthreads();

        float yhat[MBLK];
        float rad[MBLK];
        #pragma unroll
        for (int ci = 0; ci < MBLK; ++ci) {
            yhat[ci] = 0.0f;
            rad[ci] = 0.0f;
        }

        #pragma unroll 2
        for (int j = 0; j < R; ++j) {
            const float p = __half2float(P16soa[static_cast<size_t>(j) * rows + vs]);
            #pragma unroll
            for (int ci = 0; ci < MBLK; ++ci) {
                yhat[ci] = __fmaf_rn(p, su[ci][j], yhat[ci]);
            }
        }

        #pragma unroll 1
        for (int s = 0; s < S; ++s) {
            const float rr = __half2float(R16[static_cast<size_t>(s) * rows + vs]);
            #pragma unroll
            for (int ci = 0; ci < MBLK; ++ci) {
                rad[ci] = __fmaf_ru(rr, sx[ci][s], rad[ci]);
            }
        }

        #pragma unroll
        for (int ci = 0; ci < MBLK; ++ci) {
            if (ci < cm) {
                const float4 ts = st[ci];
                float r = rad[ci];
                r = __fmaf_ru(rs.x, ts.x, r);
                r = __fmaf_ru(rs.y, ts.y, r);
                r = __fmaf_ru(rs.z, ts.z, r);
                r = __fmaf_ru(rs.w, ts.w, r);
                r = __fadd_ru(r, 0x1p-40f);

                float y = yhat[ci];
                float ub = __fadd_ru(y, r);
                float lb = __fsub_rd(y, r);

                if constexpr (WithGumbel) {
                    const float T = sg_temp[ci];
                    if (T > 0.0f) {
                        const float ghi = coupled::noise_f32_hi(sg_seed[ci], sg_pos[ci], gid);
                        const float g_add_hi = __fmul_ru(T, ghi);
                        ub = __fadd_ru(ub, g_add_hi);
                        y  = __fmaf_rn(T, coupled::noise_f32(sg_seed[ci], sg_pos[ci], gid), y);
                    }
                }

                if (active) {
                    const size_t idx = static_cast<size_t>(m0 + ci) * rows + vs;
                    ukey[idx] = w72_ub_key(ub);
                    if (lkey) lkey[idx] = w72_lb_key(lb);
                }

                unsigned long long key = 0ull;
                if (active && isfinite(y)) {
                    key = (static_cast<unsigned long long>(w72_f32_ord(y)) << 32) |
                          static_cast<unsigned long long>(0xffffffffu - static_cast<uint32_t>(vs));
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const unsigned long long o = __shfl_xor_sync(0xffffffffu, key, off);
                    key = (key > o) ? key : o;
                }
                if ((tid & 31) == 0 && key != 0ull) {
                    atomicMax(&seed_top[m0 + ci], key);
                }
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 3B. Cross-TP Global Threshold Tightening Helpers for L2LmHead
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64)
void w72_l2_export_tau_top1_kernel(const uint32_t* __restrict__ tau_key,
                                   const int32_t* __restrict__ seed_row,
                                   Top1Pair* __restrict__ local_lower,
                                   int m_tot, int vocab_offset) {
    const int m = threadIdx.x;
    if (m >= m_tot) return;
    const uint32_t k = tau_key[m];
    const float logit = (k == 0u) ? -CUDART_INF_F
                      : (k == 0xffffffffu ? CUDART_INF_F : w72_ord_to_f32(k));
    const int sr = seed_row ? seed_row[m] : 0;
    local_lower[m] = Top1Pair{logit, vocab_offset + (sr >= 0 ? sr : 0)};
}

__global__ __launch_bounds__(256)
void w72_l2_collect_global_kernel(const uint32_t* __restrict__ ukey,
                                  const uint32_t* __restrict__ local_tau_key,
                                  const Top1Pair* __restrict__ global_lower,
                                  const int32_t* __restrict__ seed_row,
                                  int32_t* __restrict__ ids,
                                  int32_t* __restrict__ count,
                                  int rows, int valid, int m_tot) {
    __shared__ uint32_t s_tau[W72_LM_MAX_M];
    __shared__ int32_t  s_seed[W72_LM_MAX_M];
    const int tid = threadIdx.x;
    if (tid < m_tot) {
        uint32_t t = local_tau_key ? local_tau_key[tid] : 0u;
        if (global_lower) {
            const float gl = global_lower[tid].logit;
            if (!isnan(gl)) {
                const uint32_t gk = isinf(gl)
                    ? ((gl > 0.0f) ? 0xffffffffu : 0u)
                    : w72_f32_ord(gl);
                if (gk > t) t = gk;
            }
        }
        s_tau[tid] = t;
        s_seed[tid] = seed_row ? seed_row[tid] : -1;
    }
    __syncthreads();

    const int v = blockIdx.x * 256 + tid;
    const int lane = tid & 31;
    bool take = false;
    if (v < valid) {
        for (int m = 0; m < m_tot; ++m) {
            take |= (ukey[static_cast<size_t>(m) * rows + v] >= s_tau[m]);
            take |= (v == s_seed[m]);
        }
    }
    const uint32_t mask = __ballot_sync(0xffffffffu, take);
    int pos = 0;
    if (lane == 0 && mask) pos = atomicAdd(count, __popc(mask));
    pos = __shfl_sync(0xffffffffu, pos, 0);
    if (take) ids[pos + __popc(mask & ((1u << lane) - 1u))] = v;
}

// ----------------------------------------------------------------------------
// 3C. Single-Pass M<=64 (MTILES=1..4) Streaming Exact BF16 MMA Refinement
//     Bit-identical MMA K-order to bf16_head_mma_top1_kernel / L2LmHead::k_verify,
//     using ld.global.nc.L2::evict_first.v4.u32 on W so candidate scans never
//     evict activations/KV/MoE buffers from GB10's 24 MiB L2 cache.
// ----------------------------------------------------------------------------
template <int MTILES>
__global__ __launch_bounds__(256)
void w72_l2_verify_mma_ef_kernel(const BF* __restrict__ A,
                                 const BF* __restrict__ B,
                                 Top1Pair* __restrict__ partials,
                                 int M, int N, int valid,
                                 int num_blocks, int vocab_offset,
                                 const int32_t* __restrict__ ids,
                                 const int32_t* __restrict__ count) {
    static_assert(MTILES >= 1 && MTILES <= 4, "MTILES in 1..4 covers M=1..64");
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, t4 = lane & 3;
    const int nbase = blockIdx.x * 64;
    constexpr int ntiles = W72_LM_K / 64;

    const int candidates = count ? *count : 0;
    const bool gather = (ids != nullptr) && (candidates > 0) && (candidates < (valid >> 1));
    const int limit = gather ? candidates : valid;
    if (nbase >= limit) {
        if (tid < M) {
            partials[static_cast<size_t>(tid) * num_blocks + blockIdx.x] =
                Top1Pair{-CUDART_INF_F, vocab_offset};
        }
        return;
    }

    auto row_id = [&](int i) -> int { return (gather && i < limit) ? ids[i] : i; };
    constexpr int S_ROW_U4 = 9;
    constexpr int S_ROW_BF16 = S_ROW_U4 * 8;
    __shared__ __align__(16) uint4 sA_u4[2][MTILES][16 * S_ROW_U4];
    __shared__ __align__(16) uint4 sB_u4[2][64 * S_ROW_U4];

    const int a_row = tid >> 3, a_ck = tid & 7;
    const int b_row0 = tid >> 3, b_ck0 = tid & 7;
    const int b_row1 = (tid + 256) >> 3, b_ck1 = (tid + 256) & 7;
    const int sB_row = warp * 8 + group;
    const int gr0 = row_id(nbase + b_row0);
    const int gr1 = row_id(nbase + b_row1);

    float d[MTILES][4];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) d[mt][q] = 0.0f;
    }

    auto load_a = [&](int kt, uint4 out[MTILES]) {
        if (tid < 128) {
            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                const int tok = mt * 16 + a_row;
                out[mt] = (tok < M)
                    ? __ldg(reinterpret_cast<const uint4*>(
                          A + static_cast<size_t>(tok) * W72_LM_K + kt * 64 + a_ck * 8))
                    : make_uint4(0, 0, 0, 0);
            }
        }
    };
    const unsigned long long pol_ef = make_evict_first_policy();
    auto load_b = [&](int kt, uint4& v0, uint4& v1) {
        v0 = (gr0 >= 0 && gr0 < N)
            ? ld_v4_evict_first_pol(B + static_cast<size_t>(gr0) * W72_LM_K + kt * 64 + b_ck0 * 8, pol_ef)
            : make_uint4(0, 0, 0, 0);
        v1 = (gr1 >= 0 && gr1 < N)
            ? ld_v4_evict_first_pol(B + static_cast<size_t>(gr1) * W72_LM_K + kt * 64 + b_ck1 * 8, pol_ef)
            : make_uint4(0, 0, 0, 0);
    };

    uint4 curA[MTILES], curB0, curB1;
    load_a(0, curA);
    load_b(0, curB0, curB1);
    if (tid < 128) {
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt)
            sA_u4[0][mt][a_row * S_ROW_U4 + a_ck] = curA[mt];
    }
    sB_u4[0][b_row0 * S_ROW_U4 + b_ck0] = curB0;
    sB_u4[0][b_row1 * S_ROW_U4 + b_ck1] = curB1;
    __syncthreads();

    int buf = 0;
    for (int kt = 0; kt < ntiles; ++kt) {
        const bool has_next = (kt + 1 < ntiles);
        uint4 nxtA[MTILES], nxtB0, nxtB1;
        if (has_next) {
            load_a(kt + 1, nxtA);
            load_b(kt + 1, nxtB0, nxtB1);
        }
        const BF* sB = reinterpret_cast<const BF*>(sB_u4[buf]);
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int koff = ks + t4 * 2;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff + 8);
            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                const BF* sA = reinterpret_cast<const BF*>(sA_u4[buf][mt]);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff + 8);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff + 8);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[mt][0]), "+f"(d[mt][1]), "+f"(d[mt][2]), "+f"(d[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        if (has_next) {
            if (tid < 128) {
                #pragma unroll
                for (int mt = 0; mt < MTILES; ++mt)
                    sA_u4[buf ^ 1][mt][a_row * S_ROW_U4 + a_ck] = nxtA[mt];
            }
            sB_u4[buf ^ 1][b_row0 * S_ROW_U4 + b_ck0] = nxtB0;
            sB_u4[buf ^ 1][b_row1 * S_ROW_U4 + b_ck1] = nxtB1;
        }
        __syncthreads();
        buf ^= 1;
    }

    const int lim = (limit < N) ? limit : N;
    __shared__ float s_wval[16][8];
    __shared__ int   s_widx[16][8];
    const int col0 = nbase + warp * 8 + t4 * 2;
    const int col1 = col0 + 1;
    const int id0 = row_id(col0), id1 = row_id(col1);

    for (int mt = 0; mt < MTILES; ++mt) {
        const int tok_base = mt * 16;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int rloc = group + half * 8;
            const bool row_ok = (tok_base + rloc) < M;
            const int c0i = half * 2, c1i = half * 2 + 1;
            float bv = (row_ok && col0 < lim) ? d[mt][c0i] : -3.402823466e+38F;
            int bi   = (row_ok && col0 < lim) ? id0 : 0;
            if (row_ok && col1 < lim &&
                (d[mt][c1i] > bv || (d[mt][c1i] == bv && id1 < bi))) {
                bv = d[mt][c1i];
                bi = id1;
            }
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (t4 == 0) { s_wval[rloc][warp] = bv; s_widx[rloc][warp] = bi; }
        }
        __syncthreads();
        if (tid < 128) {
            const int r = tid >> 3, w = tid & 7;
            const int tok = tok_base + r;
            float bv = (tok < M) ? s_wval[r][w] : -3.402823466e+38F;
            int bi   = (tok < M) ? s_widx[r][w] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (tok < M && w == 0) {
                partials[static_cast<size_t>(tok) * num_blocks + blockIdx.x] =
                    Top1Pair{bv, vocab_offset + bi};
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 3D. Exact Wide-Batch CertINT8 Interval Screener (M=1..64, __dp4a + RU/RD)
//     For each vocab row v and token m:
//       w_meta[v] = (w_scale, w_rad, w_norm, 0) where w_rad >= ||w_v - w_scale*q_v||_2
//       x_meta[m] = (x_scale, x_rad, x_norm, 0) where x_rad >= ||x_m - x_scale*qx_m||_2
//     Produces certified [lb_key, ub_key] guaranteeing:
//       w72_ord_to_f32(lkey) <= exact_mma_logit(w_v, x_m) <= w72_ord_to_f32(ukey).
// ----------------------------------------------------------------------------
template <int MBLK = 16>
__global__ __launch_bounds__(256, 2)
void w72_cert_int8_screen_kernel(const int32_t* __restrict__ Wq_p4, // [V, K/4] row-major packed int8x4
                                 const float4* __restrict__ w_meta, // [V]: (w_scale, w_rad, w_norm, 0)
                                 const int32_t* __restrict__ Xq_p4, // [M, K/4] row-major packed int8x4
                                 const float4* __restrict__ x_meta, // [M]: (x_scale, x_rad, x_norm, 0)
                                 uint32_t* __restrict__ ukey,       // [M, rows]
                                 uint32_t* __restrict__ lkey,       // [M, rows] (nullable)
                                 int rows, int valid, int m_tot) {
    static_assert(MBLK == 8 || MBLK == 16, "MBLK must be 8 or 16");
    constexpr int KP4 = W72_LM_K / 4; // 1280 int32 words = 5120 int8
    constexpr int KT  = 64;           // 64 int32 words = 256 int8 per tile (20 tiles)
    static_assert(KP4 % KT == 0, "KP4 must be divisible by KT");

    __shared__ int32_t sX[MBLK][KT];
    __shared__ float4  sXm[MBLK];

    const int tid = threadIdx.x;
    const int v = blockIdx.x * 256 + tid;
    const bool active = (v < valid);
    const int vs = active ? v : (valid - 1);
    const float4 wm = w_meta[vs];
    const int32_t* wrow = Wq_p4 + static_cast<size_t>(vs) * KP4;
    const unsigned long long pol = make_evict_first_policy();

    for (int m0 = 0; m0 < m_tot; m0 += MBLK) {
        const int cm = min(MBLK, m_tot - m0);
        if (tid < MBLK) {
            sXm[tid] = (tid < cm) ? x_meta[m0 + tid] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        int32_t acc[MBLK];
        #pragma unroll
        for (int ci = 0; ci < MBLK; ++ci) acc[ci] = 0;

        #pragma unroll 1
        for (int k0 = 0; k0 < KP4; k0 += KT) {
            for (int idx = tid; idx < MBLK * KT; idx += 256) {
                const int ci = idx / KT;
                const int kk = idx - ci * KT;
                sX[ci][kk] = (ci < cm)
                    ? Xq_p4[static_cast<size_t>(m0 + ci) * KP4 + k0 + kk]
                    : 0;
            }
            __syncthreads();

            #pragma unroll 1
            for (int kk = 0; kk < KT; kk += 4) {
                const uint4 w4 = ld_v4_evict_first_pol(wrow + k0 + kk, pol);
                const int32_t w0 = static_cast<int32_t>(w4.x);
                const int32_t w1 = static_cast<int32_t>(w4.y);
                const int32_t w2 = static_cast<int32_t>(w4.z);
                const int32_t w3 = static_cast<int32_t>(w4.w);
                #pragma unroll
                for (int ci = 0; ci < MBLK; ++ci) {
                    int32_t a = acc[ci];
                    a = __dp4a(w0, sX[ci][kk + 0], a);
                    a = __dp4a(w1, sX[ci][kk + 1], a);
                    a = __dp4a(w2, sX[ci][kk + 2], a);
                    a = __dp4a(w3, sX[ci][kk + 3], a);
                    acc[ci] = a;
                }
            }
            __syncthreads();
        }

        if (active) {
            #pragma unroll
            for (int ci = 0; ci < MBLK; ++ci) {
                if (ci < cm) {
                    const float4 xm = sXm[ci];
                    const float sc = __fmul_rn(wm.x, xm.x);
                    const float yhat = __fmul_rn(sc, __int2float_rn(acc[ci]));
                    // Outward certified radius:
                    //   w_rad*x_norm + w_norm*x_rad + w_rad*x_rad (covered in x_rad/w_rad)
                    //   + eps_mma * w_norm * x_norm + int32->fp32 rounding (2^-22 * |yhat|)
                    float rad = __fmul_ru(wm.y, xm.z);
                    rad = __fmaf_ru(wm.z, xm.y, rad);
                    rad = __fmaf_ru(wm.y, xm.y, rad);
                    rad = __fmaf_ru(__fmul_ru(W72_EPS_MMA, wm.z), xm.z, rad);
                    rad = __fmaf_ru(0x1p-22f, fabsf(yhat), rad);
                    rad = __fadd_ru(rad, 0x1p-30f);

                    const size_t out_idx = static_cast<size_t>(m0 + ci) * rows + vs;
                    ukey[out_idx] = w72_ub_key(__fadd_ru(yhat, rad));
                    if (lkey) lkey[out_idx] = w72_lb_key(__fsub_rd(yhat, rad));
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3E. Exact 4-Pass 8-Bit Radix-Select Certified Top-K Threshold & Collector
//     100% lossless for T>0 Top-K (and Top-K + Top-P) across M=1..64!
//     Grid: <<<m_tot, 256>>>. Finds exact K_m-th largest certified lower bound
//     tau_key[m] in lkey[m, 0..valid-1]; any v with ukey[m, v] < tau_key[m] is
//     provably strictly outside Top-K_m and safely pruned.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void w72_cert_topk_threshold_kernel(const uint32_t* __restrict__ lkey,
                                    const int32_t* __restrict__ top_ks,
                                    uint32_t* __restrict__ tau_key,
                                    int rows, int valid, int m_tot) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= m_tot) return;

    const int raw_k = top_ks ? top_ks[m] : 1;
    const int k_req = (raw_k < 1) ? 1 : ((raw_k > valid) ? valid : raw_k);
    const uint32_t* row_l = lkey + static_cast<size_t>(m) * rows;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int32_t  s_rem;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = k_req;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t mask = s_mask;
        for (int v = tid; v < valid; v += 256) {
            const uint32_t key = row_l[v];
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int32_t cnt = static_cast<int32_t>(hist[b]);
                if (rem <= cnt) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_rem = rem;
            s_prefix = prefix | (chosen << shift);
            s_mask = mask | (0xffu << shift);
        }
        __syncthreads();
    }

    if (tid == 0) tau_key[m] = s_prefix;
}

__global__ __launch_bounds__(256)
void w72_cert_topk_collect_kernel(const uint32_t* __restrict__ ukey,
                                  const uint32_t* __restrict__ tau_key,
                                  int32_t* __restrict__ ids,
                                  int32_t* __restrict__ count,
                                  int rows, int valid, int m_tot) {
    __shared__ uint32_t s_tau[W72_LM_MAX_M];
    const int tid = threadIdx.x;
    if (tid < m_tot) s_tau[tid] = tau_key[tid];
    __syncthreads();

    const int v = blockIdx.x * 256 + tid;
    const int lane = tid & 31;
    bool take = false;
    if (v < valid) {
        for (int m = 0; m < m_tot; ++m) {
            take |= (ukey[static_cast<size_t>(m) * rows + v] >= s_tau[m]);
        }
    }
    const uint32_t mask = __ballot_sync(0xffffffffu, take);
    int pos = 0;
    if (lane == 0 && mask) pos = atomicAdd(count, __popc(mask));
    pos = __shfl_sync(0xffffffffu, pos, 0);
    if (take) ids[pos + __popc(mask & ((1u << lane) - 1u))] = v;
}

} // namespace w72_dec
} // namespace aldrise_dsv41
