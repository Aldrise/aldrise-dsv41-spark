// ============================================================================
// ALDRISE DSV41 V2 — Wave 37A: DSpark16 MXFP4 4-Specialist Drafter Pool (GB10)
// ============================================================================
#include "v2_dspark16_pool.cuh"

#include <cuda_fp16.h>
#include <cuda_fp4.h>

#include <cmath>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <memory>
#include <mutex>

#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

namespace aldrise_dsv41 {
namespace dspark16_impl {

// ----------------------------------------------------------------------------
// Constants & compile-time geometry
// ----------------------------------------------------------------------------
constexpr int kH = 1536;
constexpr int kLayers = 4;
constexpr int kHQ = 12;
constexpr int kHKV = 4;
constexpr int kHD = 128;
constexpr int kFFN = 4096;
constexpr int kTap = 15360;
constexpr int kTapSlices = 3;
constexpr int kTapSlice = 5120;
constexpr int kEmb = 5120;
constexpr int kBlock = 16;
constexpr int kDraft = 15;
constexpr int kRing = 256;
constexpr int kMaxBatchCap = 16;
constexpr int kMaxGroups = 4;
constexpr float kEps = 1e-6f;
constexpr float kInvSqrtD = 0.08838834764831845f;

__constant__ float c_rope_inv_freq[64];

struct MatW {
    uint8_t* w = nullptr;
    uint8_t* s = nullptr;
    int rows = 0;
    int cols = 0;
};

struct LayerW {
    MatW qkv;     // [2560, 1536] fused Q|K|V
    MatW o;       // [1536, 1536]
    MatW gate_up; // [8192, 1536] fused gate|up
    MatW down;    // [1536, 4096]
    __nv_bfloat16* input_ln = nullptr;
    __nv_bfloat16* post_ln = nullptr;
    __nv_bfloat16* q_norm = nullptr;
    __nv_bfloat16* k_norm = nullptr;
};

struct Specialist {
    bool loaded = false;
    int domain_id = -1;
    int head_vocab = 32768;
    MatW tap_proj;
    MatW embed_proj;
    MatW lm_head;
    LayerW layer[kLayers];
    int32_t* shortlist = nullptr;
    __nv_bfloat16* tap_slice_norm = nullptr;
    __nv_bfloat16* tap_rms = nullptr;
    __nv_bfloat16* block_mask_embed = nullptr;
    __nv_bfloat16* norm = nullptr;
    std::vector<void*> allocs;

    void* alloc(size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        allocs.push_back(p);
        return p;
    }
    void free_all() {
        for (void* p : allocs) if (p) cudaFree(p);
        allocs.clear();
        loaded = false;
    }
};

struct BankState {
    int first_pos = 0;
    int anchor_pos = -1;
    int kv_ready_hi = -1;
    int active_spec = -1;
    bool empty = true;
};

struct KernelArgs {
    int slot_bank[kMaxBatchCap];
    int slot_anchor[kMaxBatchCap];
    int slot_first[kMaxBatchCap];
    int grp_slot[kMaxGroups][kMaxBatchCap];
    int grp_n[kMaxGroups];
    int n_slots;
    int32_t* out_tok;
    int32_t* out_top2;
    float* out_conf;
    float* logits_out;
};

struct Workspace {
    int max_batch = 0;
    int max_q = 0;
    int max_mhead = 0;
    int max_gridn = 0;
    // Draft buffers
    float* h = nullptr;
    __half* xin = nullptr;
    float* qkv = nullptr;
    __half* qbuf = nullptr;
    __half* kblk = nullptr;
    __half* vblk = nullptr;
    __half* attn = nullptr;
    __half* mx = nullptr;
    float* gate_up = nullptr;
    __half* act = nullptr;
    __half* outh = nullptr;
    float* split = nullptr;
    float* pv = nullptr;
    int32_t* pi = nullptr;
    // Seeding temp buffers
    __half* s_tap = nullptr;
    __half* s_emb = nullptr;
    float* s_tapped = nullptr;
    float* s_embout = nullptr;
    float* s_kv = nullptr;
    __half* s_xin = nullptr;
    // Bank rings
    __nv_bfloat16* ring_taps = nullptr;
    int32_t* ring_tok = nullptr;
    float* ring_xa = nullptr;
    __half* ring_k = nullptr;
    __half* ring_v = nullptr;
    // Device args
    KernelArgs* d_args = nullptr;
    std::vector<void*> allocs;

    void* alloc(size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        allocs.push_back(p);
        return p;
    }
    void free_all() {
        for (void* p : allocs) if (p) cudaFree(p);
        allocs.clear();
    }
};

// ----------------------------------------------------------------------------
// Device helpers
// ----------------------------------------------------------------------------
__device__ __forceinline__ float ue8m0_to_f(uint8_t u) {
    return __uint_as_float(uint32_t(u) << 23);
}

__device__ __forceinline__ uint32_t cvt_fp4x2_to_h2_bits(uint8_t by) {
    uint32_t h;
    asm("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(h) : "h"(uint16_t(by)));
    return h;
}

__device__ __forceinline__ void deq_w32(uint32_t w, uint32_t out[4]) {
    asm(
        "{ .reg .b8 a, b, c, d;\n"
        "  mov.b32 {a, b, c, d}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, a;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, c;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, d; }\n"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]) : "r"(w));
}

__device__ __forceinline__ uint32_t hmul2_bits(uint32_t a, __half2 s) {
    __half2 ha;
    memcpy(&ha, &a, 4);
    __half2 r = __hmul2(ha, s);
    uint32_t b;
    memcpy(&b, &r, 4);
    return b;
}

__device__ __forceinline__ void deq_16_mul_scale(uint32_t lo, uint32_t hi, __half2 s2, uint32_t out[8]) {
    uint32_t t[8];
    deq_w32(lo, &t[0]);
    deq_w32(hi, &t[4]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = hmul2_bits(t[i], s2);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

struct Top2 {
    float v1;
    int i1;
    float v2;
    int i2;
};

__device__ __forceinline__ Top2 top2_empty() {
    Top2 t;
    t.v1 = -INFINITY;
    t.i1 = -1;
    t.v2 = -INFINITY;
    t.i2 = -1;
    return t;
}

__device__ __forceinline__ void top2_insert(Top2& t, float v, int idx) {
    if (idx < 0 || !isfinite(v)) return;
    if (v > t.v1) {
        t.v2 = t.v1;
        t.i2 = t.i1;
        t.v1 = v;
        t.i1 = idx;
    } else if (v > t.v2) {
        t.v2 = v;
        t.i2 = idx;
    }
}

__device__ __forceinline__ Top2 top2_merge(Top2 a, Top2 b) {
    top2_insert(a, b.v1, b.i1);
    top2_insert(a, b.v2, b.i2);
    return a;
}

// ----------------------------------------------------------------------------
// Tensor-core MXFP4 GEMM (A = tokens fp16, B = weights E2M1+UE8M0 dequant)
// ----------------------------------------------------------------------------
template <int MWARPS, int MT, int NWARPS, int NT, int BK>
__global__ void k_gemm_tc(const __half* __restrict__ x, int ldx,
                          const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                          int M, int N, int K, int kb_num,
                          float* __restrict__ y, int ldy,
                          const float* __restrict__ residual, int epi_add) {
    constexpr int BM = 16 * MWARPS * MT;
    constexpr int BN = 8 * NWARPS * NT;
    constexpr int THREADS = 32 * MWARPS * NWARPS;

    __shared__ __align__(128) __half xs[BM][BK];
    __shared__ __align__(128) __half wsh[BN][BK];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / NWARPS;
    const int wn = warp % NWARPS;
    const int m0 = int(blockIdx.y) * BM;
    const int n0 = int(blockIdx.x) * BN;
    const int w_row_bytes = K >> 1;
    const int s_row_bytes = K >> 5;
    const int kb_base = int(blockIdx.z) * kb_num;

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = 0.f;
            acc[mt][nt][1] = 0.f;
            acc[mt][nt][2] = 0.f;
            acc[mt][nt][3] = 0.f;
        }

    constexpr int WCH_PER_ROW = BK / 16; // 8B chunks (16 elems)
    constexpr int XCH_PER_ROW = BK / 8;  // 16B chunks (8 half)
    const int n_wchunks = BN * WCH_PER_ROW;
    const int n_xchunks = BM * XCH_PER_ROW;
    const int lane_g = lane >> 2;
    const int lane_q = lane & 3;

    for (int kbi = 0; kbi < kb_num; ++kbi) {
        const int k0 = (kb_base + kbi) * BK;

        for (int idx = tid; idx < n_wchunks; idx += THREADS) {
            const int r = idx / WCH_PER_ROW;
            const int c = idx - r * WCH_PER_ROW;
            const int nrow = n0 + r;
            uint2 packed = make_uint2(0, 0);
            uint8_t se = 0;
            if (nrow < N) {
                const uint8_t* wp = w + (size_t)nrow * w_row_bytes + (k0 >> 1) + c * 8;
                packed = *reinterpret_cast<const uint2*>(wp);
                se = __ldg(ws + (size_t)nrow * s_row_bytes + (k0 >> 5) + (c >> 1));
            }
            const float sf = ue8m0_to_f(se);
            const __half hs = __float2half_rn(sf);
            const __half2 s2 = __half2half2(hs);
            uint32_t outv[8];
            deq_16_mul_scale(packed.x, packed.y, s2, outv);
            const int col_chunk = c * 2;
            const int sw_r = r & 7;
            const int cc0 = col_chunk ^ sw_r;
            const int cc1 = (col_chunk + 1) ^ sw_r;
            *reinterpret_cast<uint4*>(&wsh[r][cc0 * 8]) = make_uint4(outv[0], outv[1], outv[2], outv[3]);
            *reinterpret_cast<uint4*>(&wsh[r][cc1 * 8]) = make_uint4(outv[4], outv[5], outv[6], outv[7]);
        }

        for (int idx = tid; idx < n_xchunks; idx += THREADS) {
            const int r = idx / XCH_PER_ROW;
            const int c = idx - r * XCH_PER_ROW;
            const int mrow = m0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (mrow < M) {
                const __half* src = x + (size_t)mrow * ldx + k0 + c * 8;
                v = *reinterpret_cast<const uint4*>(src);
            }
            const int cd = c ^ (r & 7);
            *reinterpret_cast<uint4*>(&xs[r][cd * 8]) = v;
        }
        __syncthreads();

        #pragma unroll
        for (int k16 = 0; k16 < BK / 16; ++k16) {
            uint32_t afrag[MT][4];
            uint32_t bfrag[NT][2];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int arow = (wm * MT + mt) * 16 + (lane & 15);
                const int achunk = (k16 * 2 + (lane >> 4)) ^ (arow & 7);
                unsigned addr = (unsigned)__cvta_generic_to_shared(&xs[arow][achunk * 8]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(afrag[mt][0]), "=r"(afrag[mt][1]),
                               "=r"(afrag[mt][2]), "=r"(afrag[mt][3])
                             : "r"(addr));
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int brow = (wn * NT + nt) * 8 + (lane & 7);
                const int bchunk = (k16 * 2 + ((lane >> 3) & 1)) ^ (brow & 7);
                unsigned addr = (unsigned)__cvta_generic_to_shared(&wsh[brow][bchunk * 8]);
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(bfrag[nt][0]), "=r"(bfrag[nt][1])
                             : "r"(addr));
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    asm(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]),
                          "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                        : "r"(afrag[mt][0]), "r"(afrag[mt][1]),
                          "r"(afrag[mt][2]), "r"(afrag[mt][3]),
                          "r"(bfrag[nt][0]), "r"(bfrag[nt][1]));
                }
            }
        }
        __syncthreads();
    }

    if (epi_add == 2) {
        __half* yh = reinterpret_cast<__half*>(y);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int row_g = m0 + (wm * MT + mt) * 16 + lane_g;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col0 = n0 + (wn * NT + nt) * 8 + 2 * lane_q;
                if (col0 + 1 >= N) continue;
                const int col_pair = col0 >> 1;
                const int rows[2] = {row_g, row_g + 8};
                const float g0 = acc[mt][nt][0], u0 = acc[mt][nt][1];
                const float g1 = acc[mt][nt][2], u1 = acc[mt][nt][3];
                const float gv[2] = {g0, g1};
                const float uv[2] = {u0, u1};
                #pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int row = rows[rr];
                    if (row >= M) continue;
                    const float g = gv[rr];
                    const float yv = (g / (1.0f + expf(-g))) * uv[rr];
                    yh[(size_t)row * ldy + col_pair] = __float2half_rn(yv);
                }
            }
        }
        return;
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int row_g = m0 + (wm * MT + mt) * 16 + lane_g;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col0 = n0 + (wn * NT + nt) * 8 + 2 * lane_q;
            const int rows[2] = {row_g, row_g + 8};
            const float vals[4] = {acc[mt][nt][0], acc[mt][nt][1],
                                   acc[mt][nt][2], acc[mt][nt][3]};
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = rows[rr];
                if (row >= M) continue;
                #pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int col = col0 + cc;
                    if (col >= N) continue;
                    float v = vals[rr * 2 + cc];
                    if (epi_add == 1) v += residual[(size_t)row * ldy + col];
                    y[(size_t)blockIdx.z * (size_t)M * ldy + (size_t)row * ldy + col] = v;
                }
            }
        }
    }
}

template <int MW, int MT, int NW, int NT, int BK>
inline cudaError_t launch_gemm_cfg(const __half* x, int ldx,
                                   const uint8_t* w, const uint8_t* ws,
                                   int M, int N, int K, int kb_num, int split_k,
                                   float* y, int ldy,
                                   const float* residual, int epi_add,
                                   cudaStream_t stream) {
    constexpr int BM = 16 * MW * MT;
    constexpr int BN = 8 * NW * NT;
    constexpr int THREADS = 32 * MW * NW;
    dim3 grid((unsigned)((N + BN - 1) / BN), (unsigned)((M + BM - 1) / BM), (unsigned)split_k);
    k_gemm_tc<MW, MT, NW, NT, BK><<<grid, THREADS, 0, stream>>>(
        x, ldx, w, ws, M, N, K, kb_num, y, ldy, residual, epi_add);
    return cudaGetLastError();
}

__global__ void k_splitk_reduce(const float* __restrict__ part, int split_k,
                                int M, int N, float* __restrict__ y, int ldy,
                                const float* __restrict__ residual, int epi_add) {
    const int total = M * N;
    for (int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
         idx < total; idx += int(gridDim.x) * int(blockDim.x)) {
        const int m = idx / N;
        const int n = idx - m * N;
        float v = 0.f;
        for (int p = 0; p < split_k; ++p)
            v += part[(size_t)p * total + idx];
        if (epi_add) v += residual[(size_t)m * ldy + n];
        y[(size_t)m * ldy + n] = v;
    }
}

inline cudaError_t gemm_tc(const __half* x, int ldx,
                           const uint8_t* w, const uint8_t* ws,
                           int M, int N, int K,
                           float* y, int ldy,
                           const float* residual, int epi_add,
                           float* split_buf, cudaStream_t stream) {
    if (!x || !w || !ws || !y || M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0)
        return cudaErrorInvalidValue;
    const int bk_use = (M > 64 && N >= 8192) ? 64 : 128;
    if ((K % bk_use) != 0) return cudaErrorInvalidValue;
    int split_k = 1;
    if (split_buf) {
        const int kblocks = K / bk_use;
        int gridx = 0;
        if (M <= 16) gridx = (N + 63) / 64;
        else gridx = (N + 63) / 64;
        if (gridx < 64) {
            if ((kblocks % 4) == 0) split_k = 4;
            else if ((kblocks % 2) == 0) split_k = 2;
        }
        if (epi_add == 2) split_k = 1;
        if (split_k > 1 && (size_t)split_k * M * N > (size_t)4 * 256 * 2560)
            split_k = 1;
    }
    const int kb_total = K / bk_use;
    const int kb_num = kb_total / split_k;
    float* dst = (split_k > 1) ? split_buf : y;
    const int dst_ldy = (split_k > 1) ? N : ldy;
    const float* res = (split_k > 1) ? nullptr : residual;
    const int epi = (split_k > 1) ? 0 : epi_add;
    cudaError_t e = cudaSuccess;
    if (M <= 16) {
        e = launch_gemm_cfg<1, 1, 8, 1, 128>(x, ldx, w, ws, M, N, K, kb_num, split_k, dst, dst_ldy, res, epi, stream);
    } else if (M <= 64) {
        if (bk_use == 64)
            e = launch_gemm_cfg<2, 2, 4, 2, 64>(x, ldx, w, ws, M, N, K, kb_num, split_k, dst, dst_ldy, res, epi, stream);
        else
            e = launch_gemm_cfg<2, 2, 4, 2, 128>(x, ldx, w, ws, M, N, K, kb_num, split_k, dst, dst_ldy, res, epi, stream);
    } else {
        if (bk_use == 64)
            e = launch_gemm_cfg<2, 4, 4, 2, 64>(x, ldx, w, ws, M, N, K, kb_num, split_k, dst, dst_ldy, res, epi, stream);
        else
            e = launch_gemm_cfg<2, 4, 4, 2, 128>(x, ldx, w, ws, M, N, K, kb_num, split_k, dst, dst_ldy, res, epi, stream);
    }
    if (e != cudaSuccess) return e;
    if (split_k > 1) {
        const int total = M * N;
        k_splitk_reduce<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(
            split_buf, split_k, M, N, y, ldy, residual, epi_add);
        e = cudaGetLastError();
    }
    return e;
}

// ----------------------------------------------------------------------------
// Fused LM head: GEMM + per-CTA top-2 partial reduction (+ debug logits output)
// ----------------------------------------------------------------------------
template <int MWARPS, int MT, int NWARPS, int NT, int BK>
__global__ void k_gemm_head_tc(const __half* __restrict__ x, int ldx,
                               const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                               int M, int N, int K,
                               const KernelArgs* __restrict__ args, int gid, int group_slots,
                               const int32_t* __restrict__ shortlist, int head_vocab,
                               int partial_mstride,
                               float* __restrict__ part_val, int32_t* __restrict__ part_idx) {
    constexpr int BM = 16 * MWARPS * MT;
    constexpr int BN = 8 * NWARPS * NT;
    constexpr int THREADS = 32 * MWARPS * NWARPS;
    constexpr int WARPS = MWARPS * NWARPS;

    struct XW { __half xs[BM][BK]; __half wsh[BN][BK]; };
    struct Scratch {
        float v1[WARPS][BM];
        float v2[WARPS][BM];
        int32_t i1[WARPS][BM];
        int32_t i2[WARPS][BM];
    };
    __shared__ __align__(128) union { XW xw; Scratch sc; } shu;
    #define xs shu.xw.xs
    #define wsh shu.xw.wsh
    #define sh_v1 shu.sc.v1
    #define sh_v2 shu.sc.v2
    #define sh_i1 shu.sc.i1
    #define sh_i2 shu.sc.i2

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / NWARPS;
    const int wn = warp % NWARPS;
    const int m0 = int(blockIdx.y) * BM;
    const int n0 = int(blockIdx.x) * BN;
    const int nb = K / BK;
    const int w_row_bytes = K >> 1;
    const int s_row_bytes = K >> 5;

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = 0.f;
            acc[mt][nt][1] = 0.f;
            acc[mt][nt][2] = 0.f;
            acc[mt][nt][3] = 0.f;
        }

    constexpr int WCH_PER_ROW = BK / 16;
    constexpr int XCH_PER_ROW = BK / 8;
    const int n_wchunks = BN * WCH_PER_ROW;
    const int n_xchunks = BM * XCH_PER_ROW;
    const int lane_g = lane >> 2;
    const int lane_q = lane & 3;

    for (int kb = 0; kb < nb; ++kb) {
        const int k0 = kb * BK;
        for (int idx = tid; idx < n_wchunks; idx += THREADS) {
            const int r = idx / WCH_PER_ROW;
            const int c = idx - r * WCH_PER_ROW;
            const int nrow = n0 + r;
            uint2 packed = make_uint2(0, 0);
            uint8_t se = 0;
            if (nrow < N) {
                const uint8_t* wp = w + (size_t)nrow * w_row_bytes + (k0 >> 1) + c * 8;
                packed = *reinterpret_cast<const uint2*>(wp);
                se = __ldg(ws + (size_t)nrow * s_row_bytes + (k0 >> 5) + (c >> 1));
            }
            const __half hs = __float2half_rn(ue8m0_to_f(se));
            const __half2 s2 = __half2half2(hs);
            uint32_t outv[8];
            deq_16_mul_scale(packed.x, packed.y, s2, outv);
            const int col_chunk = c * 2;
            const int sw_r = r & 7;
            const int cc0 = col_chunk ^ sw_r;
            const int cc1 = (col_chunk + 1) ^ sw_r;
            *reinterpret_cast<uint4*>(&wsh[r][cc0 * 8]) = make_uint4(outv[0], outv[1], outv[2], outv[3]);
            *reinterpret_cast<uint4*>(&wsh[r][cc1 * 8]) = make_uint4(outv[4], outv[5], outv[6], outv[7]);
        }
        for (int idx = tid; idx < n_xchunks; idx += THREADS) {
            const int r = idx / XCH_PER_ROW;
            const int c = idx - r * XCH_PER_ROW;
            const int mrow = m0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (mrow < M) {
                const __half* src = x + (size_t)mrow * ldx + k0 + c * 8;
                v = *reinterpret_cast<const uint4*>(src);
            }
            const int cd = c ^ (r & 7);
            *reinterpret_cast<uint4*>(&xs[r][cd * 8]) = v;
        }
        __syncthreads();

        #pragma unroll
        for (int k16 = 0; k16 < BK / 16; ++k16) {
            uint32_t afrag[MT][4];
            uint32_t bfrag[NT][2];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int arow = (wm * MT + mt) * 16 + (lane & 15);
                const int achunk = (k16 * 2 + (lane >> 4)) ^ (arow & 7);
                unsigned addr = (unsigned)__cvta_generic_to_shared(&xs[arow][achunk * 8]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(afrag[mt][0]), "=r"(afrag[mt][1]),
                               "=r"(afrag[mt][2]), "=r"(afrag[mt][3])
                             : "r"(addr));
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int brow = (wn * NT + nt) * 8 + (lane & 7);
                const int bchunk = (k16 * 2 + ((lane >> 3) & 1)) ^ (brow & 7);
                unsigned addr = (unsigned)__cvta_generic_to_shared(&wsh[brow][bchunk * 8]);
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(bfrag[nt][0]), "=r"(bfrag[nt][1])
                             : "r"(addr));
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    asm(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]),
                          "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                        : "r"(afrag[mt][0]), "r"(afrag[mt][1]),
                          "r"(afrag[mt][2]), "r"(afrag[mt][3]),
                          "r"(bfrag[nt][0]), "r"(bfrag[nt][1]));
                }
            }
        }
        __syncthreads();
    }

    float* logits_out = (args != nullptr) ? args->logits_out : nullptr;
    Top2 loc[MT][2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        loc[mt][0] = top2_empty();
        loc[mt][1] = top2_empty();
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int base_row = m0 + (wm * MT + mt) * 16;
        const int row0 = base_row + lane_g;
        const int row1 = row0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col0 = n0 + (wn * NT + nt) * 8 + 2 * lane_q;
            if (col0 < N) {
                top2_insert(loc[mt][0], acc[mt][nt][0], col0);
                top2_insert(loc[mt][0], acc[mt][nt][1], col0 + 1);
                top2_insert(loc[mt][1], acc[mt][nt][2], col0);
                top2_insert(loc[mt][1], acc[mt][nt][3], col0 + 1);
            }
            if (logits_out && row0 < M) {
                const int ls0 = row0 / kDraft;
                const int j0 = row0 - ls0 * kDraft;
                const int gs0 = args->grp_slot[gid][ls0];
                if (col0 < N)
                    logits_out[(size_t)(gs0 * kDraft + j0) * head_vocab + col0] = acc[mt][nt][0];
                if (col0 + 1 < N)
                    logits_out[(size_t)(gs0 * kDraft + j0) * head_vocab + col0 + 1] = acc[mt][nt][1];
            }
            if (logits_out && row1 < M) {
                const int ls1 = row1 / kDraft;
                const int j1 = row1 - ls1 * kDraft;
                const int gs1 = args->grp_slot[gid][ls1];
                if (col0 < N)
                    logits_out[(size_t)(gs1 * kDraft + j1) * head_vocab + col0] = acc[mt][nt][2];
                if (col0 + 1 < N)
                    logits_out[(size_t)(gs1 * kDraft + j1) * head_vocab + col0 + 1] = acc[mt][nt][3];
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            Top2 t = loc[mt][rh];
            #pragma unroll
            for (int xor_mask = 1; xor_mask <= 2; xor_mask <<= 1) {
                Top2 o;
                o.v1 = __shfl_xor_sync(0xffffffffu, t.v1, xor_mask);
                o.i1 = __shfl_xor_sync(0xffffffffu, t.i1, xor_mask);
                o.v2 = __shfl_xor_sync(0xffffffffu, t.v2, xor_mask);
                o.i2 = __shfl_xor_sync(0xffffffffu, t.i2, xor_mask);
                t = top2_merge(t, o);
            }
            loc[mt][rh] = t;
        }
    }

    if (lane_q == 0) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r0 = (wm * MT + mt) * 16 + lane_g;
            const int r1 = r0 + 8;
            sh_v1[warp][r0] = loc[mt][0].v1;
            sh_i1[warp][r0] = loc[mt][0].i1;
            sh_v2[warp][r0] = loc[mt][0].v2;
            sh_i2[warp][r0] = loc[mt][0].i2;
            sh_v1[warp][r1] = loc[mt][1].v1;
            sh_i1[warp][r1] = loc[mt][1].i1;
            sh_v2[warp][r1] = loc[mt][1].v2;
            sh_i2[warp][r1] = loc[mt][1].i2;
        }
    }
    __syncthreads();

    for (int r = tid; r < BM; r += THREADS) {
        const int gm = m0 + r;
        if (gm >= M) continue;
        const int row_wm = r / (16 * MT);
        Top2 t = top2_empty();
        #pragma unroll
        for (int wn_i = 0; wn_i < NWARPS; ++wn_i) {
            const int w = row_wm * NWARPS + wn_i;
            Top2 o;
            o.v1 = sh_v1[w][r];
            o.i1 = sh_i1[w][r];
            o.v2 = sh_v2[w][r];
            o.i2 = sh_i2[w][r];
            t = top2_merge(t, o);
        }
        const size_t off = (size_t)(int(blockIdx.x) * partial_mstride + gm) * 2;
        part_val[off] = t.v1;
        part_val[off + 1] = t.v2;
        part_idx[off] = t.i1;
        part_idx[off + 1] = t.i2;
    }
    #undef xs
    #undef wsh
    #undef sh_v1
    #undef sh_v2
    #undef sh_i1
    #undef sh_i2
}

__device__ __forceinline__ Top2 top2_merge_shfl(Top2 t, int mask) {
    Top2 o;
    o.v1 = __shfl_xor_sync(0xffffffffu, t.v1, mask);
    o.i1 = __shfl_xor_sync(0xffffffffu, t.i1, mask);
    o.v2 = __shfl_xor_sync(0xffffffffu, t.v2, mask);
    o.i2 = __shfl_xor_sync(0xffffffffu, t.i2, mask);
    return top2_merge(t, o);
}

__global__ void k_head_finalize(int Mhead, int gridN, int partial_mstride,
                                const float* __restrict__ part_val,
                                const int32_t* __restrict__ part_idx,
                                const KernelArgs* __restrict__ args,
                                int gid, int group_slots,
                                const int32_t* __restrict__ shortlist) {
    const int m = int(blockIdx.x);
    if (m >= Mhead) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    Top2 t = top2_empty();
    for (int p = tid; p < gridN; p += blockDim.x) {
        const size_t off = (size_t)(p * partial_mstride + m) * 2;
        const float v0 = part_val[off];
        const float v1 = part_val[off + 1];
        const int i0 = part_idx[off];
        const int i1 = part_idx[off + 1];
        top2_insert(t, v0, i0);
        top2_insert(t, v1, i1);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) t = top2_merge_shfl(t, mask);

    __shared__ float sv1[8];
    __shared__ float sv2[8];
    __shared__ int32_t si1[8];
    __shared__ int32_t si2[8];
    if (lane == 0) {
        sv1[warp] = t.v1;
        si1[warp] = t.i1;
        sv2[warp] = t.v2;
        si2[warp] = t.i2;
    }
    __syncthreads();
    if (tid == 0) {
        Top2 all = top2_empty();
        for (int w = 0; w < 8; ++w) {
            Top2 o;
            o.v1 = sv1[w];
            o.i1 = si1[w];
            o.v2 = sv2[w];
            o.i2 = si2[w];
            all = top2_merge(all, o);
        }
        const int ls = m / kDraft;
        const int j = m - ls * kDraft;
        const int gs = args->grp_slot[gid][ls];
        const size_t outidx = (size_t)gs * kDraft + j;
        const int32_t tok = (all.i1 >= 0) ? shortlist[all.i1] : -1;
        const int32_t tok2 = (all.i2 >= 0) ? shortlist[all.i2] : tok;
        if (args->out_tok) args->out_tok[outidx] = tok;
        if (args->out_top2) args->out_top2[outidx] = tok2;
        if (args->out_conf) args->out_conf[outidx] = (all.i2 >= 0) ? (all.v1 - all.v2) : 1e30f;
    }
}

template <int MW, int MT, int NW, int NT, int BK>
inline cudaError_t launch_head_cfg(const __half* x, const Specialist& sp,
                                   const KernelArgs* d_args, int gid, int group_slots,
                                   int partial_mstride,
                                   float* part_val, int32_t* part_idx,
                                   cudaStream_t stream) {
    const int M = kDraft * group_slots;
    const int N = sp.head_vocab;
    const int K = kH;
    constexpr int BM = 16 * MW * MT;
    constexpr int BN = 8 * NW * NT;
    constexpr int THREADS = 32 * MW * NW;
    const int gridN = (N + BN - 1) / BN;
    dim3 grid((unsigned)gridN, (unsigned)((M + BM - 1) / BM), 1);
    k_gemm_head_tc<MW, MT, NW, NT, BK><<<grid, THREADS, 0, stream>>>(
        x, kH, sp.lm_head.w, sp.lm_head.s, M, N, K,
        d_args, gid, group_slots, sp.shortlist, sp.head_vocab,
        partial_mstride, part_val, part_idx);
    return cudaGetLastError();
}

inline cudaError_t launch_head_gemm(const __half* x, const Specialist& sp,
                                    const KernelArgs* d_args, int gid, int group_slots,
                                    int partial_mstride,
                                    float* part_val, int32_t* part_idx,
                                    cudaStream_t stream) {
    const int M = kDraft * group_slots;
    if (M <= 16)
        return launch_head_cfg<1, 1, 8, 1, 128>(x, sp, d_args, gid, group_slots, partial_mstride, part_val, part_idx, stream);
    if (M <= 64)
        return launch_head_cfg<2, 2, 4, 2, 128>(x, sp, d_args, gid, group_slots, partial_mstride, part_val, part_idx, stream);
    return launch_head_cfg<2, 4, 4, 2, 64>(x, sp, d_args, gid, group_slots, partial_mstride, part_val, part_idx, stream);
}

// ----------------------------------------------------------------------------
// Seeding / context KV kernels
// ----------------------------------------------------------------------------
__global__ void k_copy_ring_rows(__nv_bfloat16* __restrict__ ring_taps,
                                 int32_t* __restrict__ ring_tok,
                                 int bank, int start_pos,
                                 const __nv_bfloat16* __restrict__ taps,
                                 const int32_t* __restrict__ tok,
                                 int n_rows) {
    const int r = int(blockIdx.x);
    if (r >= n_rows) return;
    const int slot = (start_pos + r) & (kRing - 1);
    const size_t dst_base = ((size_t)bank * kRing + slot) * kTap;
    const size_t src_base = (size_t)r * kTap;
    constexpr int kChunks = kTap / 8;
    for (int c = threadIdx.x; c < kChunks; c += blockDim.x) {
        reinterpret_cast<uint4*>(ring_taps + dst_base)[c] =
            reinterpret_cast<const uint4*>(taps + src_base)[c];
    }
    if (threadIdx.x == 0) {
        ring_tok[(size_t)bank * kRing + slot] = tok[r];
    }
}

__global__ void k_tap_slice_norm(const __nv_bfloat16* __restrict__ ring_taps,
                                 const __nv_bfloat16* __restrict__ slice_weight,
                                 __half* __restrict__ out,
                                 int bank, int lo_pos, int rows) {
    const int r = int(blockIdx.x);
    const int s = int(blockIdx.y);
    if (r >= rows) return;
    const int slot = (lo_pos + r) & (kRing - 1);
    const __nv_bfloat16* src = ring_taps + (((size_t)bank * kRing + slot) * kTap) + (size_t)s * kTapSlice;
    const __nv_bfloat16* wt = slice_weight + (size_t)s * kTapSlice;
    const int tid = threadIdx.x;
    float ss = 0.f;
    for (int d = tid; d < kTapSlice; d += blockDim.x) {
        const float v = __bfloat162float(src[d]);
        ss += v * v;
    }
    __shared__ float sw[32];
    ss = warp_sum(ss);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    float total = 0.f;
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sw[0] = v;
    }
    __syncthreads();
    total = sw[0];
    const float inv = rsqrtf(total / float(kTapSlice) + kEps);
    __half* dst = out + (size_t)r * kTap + (size_t)s * kTapSlice;
    for (int d = tid; d < kTapSlice; d += blockDim.x) {
        const float y = __bfloat162float(src[d]) * inv * __bfloat162float(wt[d]);
        dst[d] = __float2half_rn(y);
    }
}

__global__ void k_gather_embed_half(const __nv_bfloat16* __restrict__ stock_embed,
                                    const int32_t* __restrict__ ring_tok,
                                    __half* __restrict__ out,
                                    int bank, int lo_pos, int rows) {
    const int r = int(blockIdx.x);
    if (r >= rows) return;
    const int slot = (lo_pos + r) & (kRing - 1);
    const int32_t tok = ring_tok[(size_t)bank * kRing + slot];
    const __nv_bfloat16* src = stock_embed + (size_t)tok * kEmb;
    __half* dst = out + (size_t)r * kEmb;
    for (int d = threadIdx.x; d < kEmb; d += blockDim.x) {
        dst[d] = __float2half_rn(__bfloat162float(src[d]));
    }
}

__global__ void k_finish_anchor(const float* __restrict__ tapped,
                                const float* __restrict__ emb_out,
                                const __nv_bfloat16* __restrict__ tap_rms,
                                float* __restrict__ ring_xa,
                                int bank, int lo_pos, int rows) {
    const int r = int(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* src = tapped + (size_t)r * kH;
    float ss = 0.f;
    for (int d = tid; d < kH; d += blockDim.x) {
        const float v = src[d];
        ss += v * v;
    }
    __shared__ float sw[32];
    ss = warp_sum(ss);
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sw[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(sw[0] / float(kH) + kEps);
    const int slot = (lo_pos + r) & (kRing - 1);
    float* dst = ring_xa + ((size_t)bank * kRing + slot) * kH;
    const float* eb = emb_out + (size_t)r * kH;
    for (int d = tid; d < kH; d += blockDim.x) {
        const float y = src[d] * inv * __bfloat162float(tap_rms[d]);
        dst[d] = y + eb[d];
    }
}

__global__ void k_rmsnorm_f32_to_half(const float* __restrict__ src,
                                      int src_row_pitch,
                                      const __nv_bfloat16* __restrict__ weight,
                                      __half* __restrict__ dst,
                                      int dst_row_pitch,
                                      int rows, int dim, float eps,
                                      int wrap_mask, int pos0) {
    const int r = int(blockIdx.x);
    if (r >= rows) return;
    const int s = (wrap_mask >= 0) ? ((pos0 + r) & wrap_mask) : r;
    const float* sp = src + (size_t)s * src_row_pitch;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.f;
    for (int d = tid; d < dim; d += blockDim.x) {
        const float v = sp[d];
        ss += v * v;
    }
    __shared__ float sw[32];
    ss = warp_sum(ss);
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sw[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(sw[0] / float(dim) + eps);
    __half* dp = dst + (size_t)r * dst_row_pitch;
    for (int d = tid; d < dim; d += blockDim.x) {
        const float y = sp[d] * inv * __bfloat162float(weight[d]);
        dp[d] = __float2half_rn(y);
    }
}

__global__ void k_ctx_kv_rope_store(const float* __restrict__ kv_out,
                                    const __nv_bfloat16* __restrict__ k_norm,
                                    __half* __restrict__ ring_k,
                                    __half* __restrict__ ring_v,
                                    int bank, int layer, int lo_pos, int rows) {
    const int r = int(blockIdx.x);
    const int kh = int(blockIdx.y);
    if (r >= rows) return;
    const int tid = threadIdx.x; // 0..127
    const int pos = lo_pos + r;
    const int slot = pos & (kRing - 1);
    const float* krow = kv_out + (size_t)r * 1024 + (size_t)kh * kHD;
    const float* vrow = kv_out + (size_t)r * 1024 + 512 + (size_t)kh * kHD;
    const float kf = krow[tid];
    __shared__ float sw[4];
    float ss = warp_sum(kf * kf);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    const float total = sw[0] + sw[1] + sw[2] + sw[3];
    const float inv = rsqrtf(total / float(kHD) + kEps);
    const float kv = kf * inv * __bfloat162float(k_norm[tid]);
    const float partner = __shfl_xor_sync(0xffffffffu, kv, 1);
    const int pair = tid >> 1;
    const float ang = float(pos) * c_rope_inv_freq[pair];
    const float c = cosf(ang);
    const float s = sinf(ang);
    float outv;
    if ((tid & 1) == 0) outv = kv * c - partner * s;
    else outv = partner * s + kv * c;
    const size_t base = ((((size_t)bank * kLayers + layer) * kHKV + kh) * kRing + slot) * kHD;
    ring_k[base + tid] = __float2half_rn(outv);
    ring_v[base + tid] = __float2half_rn(vrow[tid]);
}

// ----------------------------------------------------------------------------
// Draft kernels
// ----------------------------------------------------------------------------
__global__ void k_build_h(const KernelArgs* __restrict__ args, int gid, int group_slots,
                          const float* __restrict__ ring_xa,
                          const __nv_bfloat16* __restrict__ block_mask_embed,
                          float* __restrict__ h) {
    const int row = int(blockIdx.x);
    const int Qg = group_slots * kBlock;
    if (row >= Qg) return;
    const int l = row >> 4;
    const int j = row & 15;
    const int s = args->grp_slot[gid][l];
    const int bank = args->slot_bank[s];
    const int anchor = args->slot_anchor[s];
    float* dst = h + (size_t)row * kH;
    if (j == 0) {
        const float* src = ring_xa + (((size_t)bank * kRing + (anchor & (kRing - 1))) * kH);
        for (int d = threadIdx.x; d < kH; d += blockDim.x) dst[d] = src[d];
    } else {
        const __nv_bfloat16* src = block_mask_embed + (size_t)(j - 1) * kH;
        for (int d = threadIdx.x; d < kH; d += blockDim.x)
            dst[d] = __bfloat162float(src[d]);
    }
}

__global__ void k_post_qkv_rope(const float* __restrict__ qkv,
                                const __nv_bfloat16* __restrict__ q_norm,
                                const __nv_bfloat16* __restrict__ k_norm,
                                __half* __restrict__ qbuf,
                                __half* __restrict__ kblk,
                                __half* __restrict__ vblk,
                                const KernelArgs* __restrict__ args,
                                int gid, int group_slots, int Qg) {
    const int row = int(blockIdx.x);
    if (row >= Qg) return;
    const int l = row >> 4;
    const int j = row & 15;
    const int s = args->grp_slot[gid][l];
    const int anchor = args->slot_anchor[s];
    const int pos = anchor + j;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* src = qkv + (size_t)row * 2560;

    for (int task = warp; task < 20; task += 8) {
        if (task < 12) {
            const int hq = task;
            const float* sp = src + hq * kHD + lane * 4;
            float v0 = sp[0], v1 = sp[1], v2 = sp[2], v3 = sp[3];
            float ss = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv = rsqrtf(ss / float(kHD) + kEps);
            const int d = lane * 4;
            v0 *= inv * __bfloat162float(q_norm[d + 0]);
            v1 *= inv * __bfloat162float(q_norm[d + 1]);
            v2 *= inv * __bfloat162float(q_norm[d + 2]);
            v3 *= inv * __bfloat162float(q_norm[d + 3]);
            const int p0 = 2 * lane;
            const int p1 = p0 + 1;
            const float a0 = float(pos) * c_rope_inv_freq[p0];
            const float a1 = float(pos) * c_rope_inv_freq[p1];
            const float c0 = cosf(a0), s0 = sinf(a0);
            const float c1 = cosf(a1), s1 = sinf(a1);
            const float o0 = v0 * c0 - v1 * s0;
            const float o1 = v0 * s0 + v1 * c0;
            const float o2 = v2 * c1 - v3 * s1;
            const float o3 = v2 * s1 + v3 * c1;
            const __half2 h01 = __floats2half2_rn(o0, o1);
            const __half2 h23 = __floats2half2_rn(o2, o3);
            uint2 out;
            memcpy(&out.x, &h01, 4);
            memcpy(&out.y, &h23, 4);
            __half* dst = qbuf + (((size_t)hq * Qg + row) * kHD) + lane * 4;
            *reinterpret_cast<uint2*>(dst) = out;
        } else if (task < 16) {
            const int kh = task - 12;
            const float* sp = src + 1536 + kh * kHD + lane * 4;
            float v0 = sp[0], v1 = sp[1], v2 = sp[2], v3 = sp[3];
            float ss = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv = rsqrtf(ss / float(kHD) + kEps);
            const int d = lane * 4;
            v0 *= inv * __bfloat162float(k_norm[d + 0]);
            v1 *= inv * __bfloat162float(k_norm[d + 1]);
            v2 *= inv * __bfloat162float(k_norm[d + 2]);
            v3 *= inv * __bfloat162float(k_norm[d + 3]);
            const int p0 = 2 * lane;
            const int p1 = p0 + 1;
            const float a0 = float(pos) * c_rope_inv_freq[p0];
            const float a1 = float(pos) * c_rope_inv_freq[p1];
            const float c0 = cosf(a0), s0 = sinf(a0);
            const float c1 = cosf(a1), s1 = sinf(a1);
            const float o0 = v0 * c0 - v1 * s0;
            const float o1 = v0 * s0 + v1 * c0;
            const float o2 = v2 * c1 - v3 * s1;
            const float o3 = v2 * s1 + v3 * c1;
            const __half2 h01 = __floats2half2_rn(o0, o1);
            const __half2 h23 = __floats2half2_rn(o2, o3);
            uint2 out;
            memcpy(&out.x, &h01, 4);
            memcpy(&out.y, &h23, 4);
            __half* dst = kblk + (((size_t)kh * Qg + row) * kHD) + lane * 4;
            *reinterpret_cast<uint2*>(dst) = out;
        } else {
            const int kh = task - 16;
            const float* sp = src + 2048 + kh * kHD + lane * 4;
            const __half2 h01 = __floats2half2_rn(sp[0], sp[1]);
            const __half2 h23 = __floats2half2_rn(sp[2], sp[3]);
            uint2 out;
            memcpy(&out.x, &h01, 4);
            memcpy(&out.y, &h23, 4);
            __half* dst = vblk + (((size_t)kh * Qg + row) * kHD) + lane * 4;
            *reinterpret_cast<uint2*>(dst) = out;
        }
    }
}

__global__ void k_attn_group(const __half* __restrict__ qbuf,
                             const __half* __restrict__ kblk,
                             const __half* __restrict__ vblk,
                             const __half* __restrict__ ring_k,
                             const __half* __restrict__ ring_v,
                             __half* __restrict__ attn_out,
                             const KernelArgs* __restrict__ args,
                             int gid, int group_slots, int Qg, int layer) {
    // Grid: (group_slots, 4 kv_heads, 6 query_groups)
    // Each CTA handles 8 queries (one per warp, 256 threads): 48 queries per slot/kvhead.
    const int l = int(blockIdx.x);
    const int kh = int(blockIdx.y);
    const int qg = int(blockIdx.z);
    if (l >= group_slots) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qi = qg * 8 + warp;
    const int r = qi / 3;
    const int g = qi - r * 3;
    const int hq = kh * 3 + g;
    const int row = l * kBlock + r;

    const int s = args->grp_slot[gid][l];
    const int bank = args->slot_bank[s];
    const int anchor = args->slot_anchor[s];
    const int first = args->slot_first[s];

    __shared__ __half sK[32][kHD];
    __shared__ __half sV[32][kHD];
    __shared__ __half sKb[16][kHD];
    __shared__ __half sVb[16][kHD];

    // Load block K/V for this slot (16 rows) into shared.
    {
        constexpr int kChunks = 16 * kHD / 8; // 256 uint4
        for (int idx = tid; idx < kChunks; idx += blockDim.x) {
            const int rr = idx >> 4;
            const int c = idx & 15;
            const int brow = l * kBlock + rr;
            const size_t off = (((size_t)kh * Qg + brow) * kHD) + c * 8;
            *reinterpret_cast<uint4*>(&sKb[rr][c * 8]) =
                *reinterpret_cast<const uint4*>(kblk + off);
            *reinterpret_cast<uint4*>(&sVb[rr][c * 8]) =
                *reinterpret_cast<const uint4*>(vblk + off);
        }
    }

    const __half* qp = qbuf + (((size_t)hq * Qg + row) * kHD) + lane * 4;
    const uint2 qv = *reinterpret_cast<const uint2*>(qp);
    const __half2 q01 = *reinterpret_cast<const __half2*>(&qv.x);
    const __half2 q23 = *reinterpret_cast<const __half2*>(&qv.y);
    const float2 qf01 = __half22float2(q01);
    const float2 qf23 = __half22float2(q23);
    const float q0 = qf01.x, q1 = qf01.y, q2 = qf23.x, q3 = qf23.y;

    float m = -INFINITY;
    float lsum = 0.f;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    int t_lo = anchor - (kRing - 1);
    if (t_lo < first) t_lo = first;
    if (t_lo < 0) t_lo = 0;
    int tstart = anchor + r - (kRing - 1);
    if (tstart < first) tstart = first;
    if (tstart < 0) tstart = 0;

    const size_t kv_head_base = (((size_t)bank * kLayers + layer) * kHKV + kh) * kRing * kHD;

    for (int t0 = t_lo; t0 < anchor; t0 += 32) {
        int cnt = anchor - t0;
        if (cnt > 32) cnt = 32;
        const int total_chunks = cnt * 16;
        for (int idx = tid; idx < total_chunks; idx += blockDim.x) {
            const int k = idx >> 4;
            const int c = idx & 15;
            const int t = t0 + k;
            const int slot = t & (kRing - 1);
            const size_t off = kv_head_base + (size_t)slot * kHD + c * 8;
            *reinterpret_cast<uint4*>(&sK[k][c * 8]) =
                *reinterpret_cast<const uint4*>(ring_k + off);
            *reinterpret_cast<uint4*>(&sV[k][c * 8]) =
                *reinterpret_cast<const uint4*>(ring_v + off);
        }
        __syncthreads();

        int ks = tstart - t0;
        if (ks < 0) ks = 0;
        int k = ks;
        for (; k + 3 < cnt; k += 4) {
            float dot[4];
            float4 vf[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint2 kv = *reinterpret_cast<const uint2*>(&sK[k + u][lane * 4]);
                const uint2 vv = *reinterpret_cast<const uint2*>(&sV[k + u][lane * 4]);
                const __half2 k01 = *reinterpret_cast<const __half2*>(&kv.x);
                const __half2 k23 = *reinterpret_cast<const __half2*>(&kv.y);
                const __half2 v01 = *reinterpret_cast<const __half2*>(&vv.x);
                const __half2 v23 = *reinterpret_cast<const __half2*>(&vv.y);
                const float2 kf01 = __half22float2(k01);
                const float2 kf23 = __half22float2(k23);
                const float2 vv01 = __half22float2(v01);
                const float2 vv23 = __half22float2(v23);
                vf[u].x = vv01.x; vf[u].y = vv01.y; vf[u].z = vv23.x; vf[u].w = vv23.y;
                dot[u] = kf01.x * q0 + kf01.y * q1 + kf23.x * q2 + kf23.y * q3;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot[0] += __shfl_xor_sync(0xffffffffu, dot[0], off);
                dot[1] += __shfl_xor_sync(0xffffffffu, dot[1], off);
                dot[2] += __shfl_xor_sync(0xffffffffu, dot[2], off);
                dot[3] += __shfl_xor_sync(0xffffffffu, dot[3], off);
            }
            const float s0 = dot[0] * kInvSqrtD;
            const float s1 = dot[1] * kInvSqrtD;
            const float s2 = dot[2] * kInvSqrtD;
            const float s3 = dot[3] * kInvSqrtD;
            const float mx = fmaxf(fmaxf(fmaxf(m, s0), fmaxf(s1, s2)), s3);
            const float corr = expf(m - mx);
            const float w0 = expf(s0 - mx);
            const float w1 = expf(s1 - mx);
            const float w2 = expf(s2 - mx);
            const float w3 = expf(s3 - mx);
            lsum = lsum * corr + w0 + w1 + w2 + w3;
            acc0 = acc0 * corr + w0 * vf[0].x + w1 * vf[1].x + w2 * vf[2].x + w3 * vf[3].x;
            acc1 = acc1 * corr + w0 * vf[0].y + w1 * vf[1].y + w2 * vf[2].y + w3 * vf[3].y;
            acc2 = acc2 * corr + w0 * vf[0].z + w1 * vf[1].z + w2 * vf[2].z + w3 * vf[3].z;
            acc3 = acc3 * corr + w0 * vf[0].w + w1 * vf[1].w + w2 * vf[2].w + w3 * vf[3].w;
            m = mx;
        }
        for (; k < cnt; ++k) {
            const uint2 kv = *reinterpret_cast<const uint2*>(&sK[k][lane * 4]);
            const uint2 vv = *reinterpret_cast<const uint2*>(&sV[k][lane * 4]);
            const __half2 k01 = *reinterpret_cast<const __half2*>(&kv.x);
            const __half2 k23 = *reinterpret_cast<const __half2*>(&kv.y);
            const __half2 v01 = *reinterpret_cast<const __half2*>(&vv.x);
            const __half2 v23 = *reinterpret_cast<const __half2*>(&vv.y);
            const float2 kf01 = __half22float2(k01);
            const float2 kf23 = __half22float2(k23);
            const float2 vf01 = __half22float2(v01);
            const float2 vf23 = __half22float2(v23);
            float dot = kf01.x * q0 + kf01.y * q1 + kf23.x * q2 + kf23.y * q3;
            dot = warp_sum(dot);
            const float sc = dot * kInvSqrtD;
            if (sc > m) {
                const float corr = expf(m - sc);
                lsum *= corr;
                acc0 *= corr; acc1 *= corr; acc2 *= corr; acc3 *= corr;
                m = sc;
            }
            const float w = expf(sc - m);
            lsum += w;
            acc0 += w * vf01.x; acc1 += w * vf01.y; acc2 += w * vf23.x; acc3 += w * vf23.y;
        }
        __syncthreads();
    }

    // Block keys (causal within block: k <= r).
    {
        int k = 0;
        for (; k + 3 <= r; k += 4) {
            float dot[4];
            float4 vf[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint2 kv = *reinterpret_cast<const uint2*>(&sKb[k + u][lane * 4]);
                const uint2 vv = *reinterpret_cast<const uint2*>(&sVb[k + u][lane * 4]);
                const __half2 k01 = *reinterpret_cast<const __half2*>(&kv.x);
                const __half2 k23 = *reinterpret_cast<const __half2*>(&kv.y);
                const __half2 v01 = *reinterpret_cast<const __half2*>(&vv.x);
                const __half2 v23 = *reinterpret_cast<const __half2*>(&vv.y);
                const float2 kf01 = __half22float2(k01);
                const float2 kf23 = __half22float2(k23);
                const float2 vv01 = __half22float2(v01);
                const float2 vv23 = __half22float2(v23);
                vf[u].x = vv01.x; vf[u].y = vv01.y; vf[u].z = vv23.x; vf[u].w = vv23.y;
                dot[u] = kf01.x * q0 + kf01.y * q1 + kf23.x * q2 + kf23.y * q3;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot[0] += __shfl_xor_sync(0xffffffffu, dot[0], off);
                dot[1] += __shfl_xor_sync(0xffffffffu, dot[1], off);
                dot[2] += __shfl_xor_sync(0xffffffffu, dot[2], off);
                dot[3] += __shfl_xor_sync(0xffffffffu, dot[3], off);
            }
            const float s0 = dot[0] * kInvSqrtD;
            const float s1 = dot[1] * kInvSqrtD;
            const float s2 = dot[2] * kInvSqrtD;
            const float s3 = dot[3] * kInvSqrtD;
            const float mx = fmaxf(fmaxf(fmaxf(m, s0), fmaxf(s1, s2)), s3);
            const float corr = expf(m - mx);
            const float w0 = expf(s0 - mx);
            const float w1 = expf(s1 - mx);
            const float w2 = expf(s2 - mx);
            const float w3 = expf(s3 - mx);
            lsum = lsum * corr + w0 + w1 + w2 + w3;
            acc0 = acc0 * corr + w0 * vf[0].x + w1 * vf[1].x + w2 * vf[2].x + w3 * vf[3].x;
            acc1 = acc1 * corr + w0 * vf[0].y + w1 * vf[1].y + w2 * vf[2].y + w3 * vf[3].y;
            acc2 = acc2 * corr + w0 * vf[0].z + w1 * vf[1].z + w2 * vf[2].z + w3 * vf[3].z;
            acc3 = acc3 * corr + w0 * vf[0].w + w1 * vf[1].w + w2 * vf[2].w + w3 * vf[3].w;
            m = mx;
        }
        for (; k <= r; ++k) {
            const uint2 kv = *reinterpret_cast<const uint2*>(&sKb[k][lane * 4]);
            const uint2 vv = *reinterpret_cast<const uint2*>(&sVb[k][lane * 4]);
            const __half2 k01 = *reinterpret_cast<const __half2*>(&kv.x);
            const __half2 k23 = *reinterpret_cast<const __half2*>(&kv.y);
            const __half2 v01 = *reinterpret_cast<const __half2*>(&vv.x);
            const __half2 v23 = *reinterpret_cast<const __half2*>(&vv.y);
            const float2 kf01 = __half22float2(k01);
            const float2 kf23 = __half22float2(k23);
            const float2 vf01 = __half22float2(v01);
            const float2 vf23 = __half22float2(v23);
            float dot = kf01.x * q0 + kf01.y * q1 + kf23.x * q2 + kf23.y * q3;
            dot = warp_sum(dot);
            const float sc = dot * kInvSqrtD;
            if (sc > m) {
                const float corr = expf(m - sc);
                lsum *= corr;
                acc0 *= corr; acc1 *= corr; acc2 *= corr; acc3 *= corr;
                m = sc;
            }
            const float w = expf(sc - m);
            lsum += w;
            acc0 += w * vf01.x; acc1 += w * vf01.y; acc2 += w * vf23.x; acc3 += w * vf23.y;
        }
    }

    const float inv = 1.0f / lsum;
    const __half2 h01 = __floats2half2_rn(acc0 * inv, acc1 * inv);
    const __half2 h23 = __floats2half2_rn(acc2 * inv, acc3 * inv);
    uint2 out;
    memcpy(&out.x, &h01, 4);
    memcpy(&out.y, &h23, 4);
    __half* dst = attn_out + (size_t)row * 1536 + hq * kHD + lane * 4;
    *reinterpret_cast<uint2*>(dst) = out;
}

__global__ void k_final_norm_head(const float* __restrict__ h,
                                  const __nv_bfloat16* __restrict__ norm_w,
                                  __half* __restrict__ out_h,
                                  int group_slots) {
    const int m = int(blockIdx.x);
    const int Mhead = kDraft * group_slots;
    if (m >= Mhead) return;
    const int ls = m / kDraft;
    const int j = (m - ls * kDraft) + 1;
    const int row = ls * kBlock + j;
    const float* sp = h + (size_t)row * kH;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.f;
    for (int d = tid; d < kH; d += blockDim.x) {
        const float v = sp[d];
        ss += v * v;
    }
    __shared__ float sw[32];
    ss = warp_sum(ss);
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sw[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(sw[0] / float(kH) + kEps);
    __half* dp = out_h + (size_t)m * kH;
    for (int d = tid; d < kH; d += blockDim.x) {
        const float y = sp[d] * inv * __bfloat162float(norm_w[d]);
        dp[d] = __float2half_rn(y);
    }
}

// ----------------------------------------------------------------------------
// Safetensors parsing / loading host helpers
// ----------------------------------------------------------------------------
struct StTensor {
    std::string dtype;
    uint64_t start = 0, end = 0;
    std::vector<int64_t> shape;
};

struct StFile {
    int fd = -1;
    uint64_t data_base = 0;
    std::unordered_map<std::string, StTensor> tensors;
    ~StFile() { if (fd >= 0) ::close(fd); }
};

struct JCur {
    const char* p = nullptr;
    const char* e = nullptr;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool ch(char c) { ws(); if (p < e && *p == c) { ++p; return true; } return false; }
    bool str(std::string& s) {
        ws();
        if (p >= e || *p != '"') return false;
        ++p;
        s.clear();
        while (p < e) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= e) return false;
                char x = *p++;
                if (x == 'u') { if (p + 4 > e) return false; p += 4; s.push_back('?'); }
                else s.push_back(x);
            } else s.push_back(c);
        }
        return false;
    }
    bool i64(int64_t& v) {
        ws();
        if (p >= e) return false;
        bool neg = false;
        if (*p == '-') { neg = true; ++p; }
        if (p >= e || *p < '0' || *p > '9') return false;
        uint64_t u = 0;
        while (p < e && *p >= '0' && *p <= '9') { u = u * 10 + uint64_t(*p - '0'); ++p; }
        v = neg ? -(int64_t)u : (int64_t)u;
        return true;
    }
    bool skip_value() {
        ws();
        if (p >= e) return false;
        char c = *p;
        if (c == '"') { std::string t; return str(t); }
        if (c == '{') {
            ++p; ws();
            if (p < e && *p == '}') { ++p; return true; }
            while (true) {
                std::string k;
                if (!str(k)) return false;
                if (!ch(':')) return false;
                if (!skip_value()) return false;
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++p; ws();
            if (p < e && *p == ']') { ++p; return true; }
            while (true) {
                if (!skip_value()) return false;
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; return true; }
                return false;
            }
        }
        while (p < e) {
            char x = *p;
            if (x == ',' || x == '}' || x == ']' || x == ' ' || x == '\n' || x == '\r' || x == '\t') break;
            ++p;
        }
        return true;
    }
};

static bool pread_all(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}

static bool open_st_file(const std::string& path, StFile& f, std::string& err) {
    f.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (f.fd < 0) { err = "cannot open " + path; return false; }
    uint64_t hlen = 0;
    if (!pread_all(f.fd, &hlen, 8, 0) || hlen == 0 || hlen > (256ull << 20)) {
        err = "bad safetensors header length: " + path;
        return false;
    }
    std::vector<char> hdr((size_t)hlen);
    if (!pread_all(f.fd, hdr.data(), (size_t)hlen, 8)) {
        err = "cannot read safetensors header: " + path;
        return false;
    }
    f.data_base = 8 + hlen;
    JCur j{hdr.data(), hdr.data() + hdr.size()};
    if (!j.ch('{')) { err = "bad header JSON: " + path; return false; }
    j.ws();
    if (j.p < j.e && *j.p == '}') { ++j.p; return true; }
    while (true) {
        std::string name;
        if (!j.str(name)) { err = "bad header key: " + path; return false; }
        if (!j.ch(':')) { err = "bad header colon: " + path; return false; }
        if (name == "__metadata__") {
            if (!j.skip_value()) { err = "bad metadata: " + path; return false; }
        } else {
            StTensor t;
            if (!j.ch('{')) { err = "bad tensor obj: " + path; return false; }
            j.ws();
            if (j.p < j.e && *j.p == '}') { ++j.p; }
            else {
                while (true) {
                    std::string tk;
                    if (!j.str(tk)) { err = "bad tensor field: " + path; return false; }
                    if (!j.ch(':')) { err = "bad tensor colon: " + path; return false; }
                    if (tk == "dtype") {
                        if (!j.str(t.dtype)) { err = "bad dtype"; return false; }
                    } else if (tk == "shape") {
                        if (!j.ch('[')) { err = "bad shape"; return false; }
                        j.ws();
                        if (j.p < j.e && *j.p == ']') { ++j.p; }
                        else {
                            while (true) {
                                int64_t v = 0;
                                if (!j.i64(v)) { err = "bad shape int"; return false; }
                                t.shape.push_back(v);
                                j.ws();
                                if (j.p < j.e && *j.p == ',') { ++j.p; continue; }
                                if (j.p < j.e && *j.p == ']') { ++j.p; break; }
                                err = "bad shape sep";
                                return false;
                            }
                        }
                    } else if (tk == "data_offsets") {
                        int64_t a = 0, b = 0;
                        if (!j.ch('[') || !j.i64(a) || !j.ch(',') || !j.i64(b) || !j.ch(']')) {
                            err = "bad offsets";
                            return false;
                        }
                        t.start = (uint64_t)a;
                        t.end = (uint64_t)b;
                    } else {
                        if (!j.skip_value()) { err = "bad tensor value"; return false; }
                    }
                    j.ws();
                    if (j.p < j.e && *j.p == ',') { ++j.p; continue; }
                    if (j.p < j.e && *j.p == '}') { ++j.p; break; }
                    err = "bad tensor sep";
                    return false;
                }
            }
            f.tensors[name] = std::move(t);
        }
        j.ws();
        if (j.p < j.e && *j.p == ',') { ++j.p; continue; }
        if (j.p < j.e && *j.p == '}') { ++j.p; break; }
        err = "bad root sep: " + path;
        return false;
    }
    return true;
}

static bool check_shape2(const StTensor& t, int64_t a, int64_t b) {
    return t.shape.size() == 2 && t.shape[0] == a && t.shape[1] == b;
}

static bool read_upload(StFile& f, const std::string& name, void* dst_dev, size_t expect_bytes,
                        const char* expect_dtype, std::string& err) {
    auto it = f.tensors.find(name);
    if (it == f.tensors.end()) { err = "missing tensor: " + name; return false; }
    const StTensor& t = it->second;
    if (!expect_dtype || t.dtype != expect_dtype) {
        err = "dtype mismatch for " + name + " got " + t.dtype;
        return false;
    }
    const uint64_t nbytes = t.end - t.start;
    if (nbytes != expect_bytes) {
        err = "size mismatch for " + name + " got " + std::to_string(nbytes) +
              " expected " + std::to_string(expect_bytes);
        return false;
    }
    std::vector<uint8_t> host((size_t)nbytes);
    if (!pread_all(f.fd, host.data(), (size_t)nbytes, f.data_base + t.start)) {
        err = "pread failed: " + name;
        return false;
    }
    cudaError_t ce = cudaMemcpy(dst_dev, host.data(), (size_t)nbytes, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) { err = "cudaMemcpy failed: " + name; return false; }
    return true;
}

static bool load_linear_into(StFile& f, const std::string& key,
                             uint8_t* dst_w, uint8_t* dst_s,
                             int row_off, int rows, int cols, std::string& err) {
    if ((cols & 31) != 0) { err = "cols not %32: " + key; return false; }
    const std::string wk = key + ".weight_mxfp4";
    const std::string sk = key + ".scale";
    auto iw = f.tensors.find(wk);
    auto is = f.tensors.find(sk);
    if (iw == f.tensors.end()) { err = "missing tensor: " + wk; return false; }
    if (is == f.tensors.end()) { err = "missing tensor: " + sk; return false; }
    if (!check_shape2(iw->second, rows, cols / 2) || iw->second.dtype != "U8") {
        err = "bad shape/dtype for " + wk; return false;
    }
    if (!check_shape2(is->second, rows, cols / 32) || is->second.dtype != "U8") {
        err = "bad shape/dtype for " + sk; return false;
    }
    const size_t wbytes = (size_t)rows * (cols / 2);
    const size_t sbytes = (size_t)rows * (cols / 32);
    uint8_t* dw = dst_w + (size_t)row_off * (cols / 2);
    uint8_t* ds = dst_s + (size_t)row_off * (cols / 32);
    return read_upload(f, wk, dw, wbytes, "U8", err) &&
           read_upload(f, sk, ds, sbytes, "U8", err);
}

static bool load_bf16_tensor(StFile& f, const std::string& key,
                             __nv_bfloat16* dst, size_t nelems,
                             const std::vector<int64_t>& shape, std::string& err) {
    auto it = f.tensors.find(key);
    if (it == f.tensors.end()) { err = "missing tensor: " + key; return false; }
    const StTensor& t = it->second;
    if (t.dtype != "BF16") { err = "dtype mismatch for " + key + " got " + t.dtype; return false; }
    if (t.shape != shape) { err = "shape mismatch for " + key; return false; }
    return read_upload(f, key, dst, nelems * 2, "BF16", err);
}

static bool load_gate_up_interleaved(StFile& f, const std::string& gkey, const std::string& ukey,
                                     uint8_t* dst_w, uint8_t* dst_s, int cols, std::string& err) {
    const int rows = kFFN;
    auto read_one = [&](const std::string& key, bool is_w, std::vector<uint8_t>& out) -> bool {
        const std::string tk = key + (is_w ? ".weight_mxfp4" : ".scale");
        auto it = f.tensors.find(tk);
        if (it == f.tensors.end()) { err = "missing tensor: " + tk; return false; }
        const int64_t c2 = is_w ? (cols / 2) : (cols / 32);
        if (!check_shape2(it->second, rows, c2) || it->second.dtype != "U8") {
            err = "bad shape/dtype for " + tk; return false;
        }
        const size_t nb = (size_t)rows * (size_t)c2;
        out.resize(nb);
        if (!pread_all(f.fd, out.data(), nb, f.data_base + it->second.start)) {
            err = "pread failed: " + tk; return false;
        }
        return true;
    };
    std::vector<uint8_t> gw, uw, gs, us;
    if (!read_one(gkey, true, gw) || !read_one(ukey, true, uw)) return false;
    if (!read_one(gkey, false, gs) || !read_one(ukey, false, us)) return false;
    std::vector<uint8_t> iw((size_t)2 * rows * (cols / 2));
    std::vector<uint8_t> is((size_t)2 * rows * (cols / 32));
    const size_t wrb = (size_t)cols / 2;
    const size_t srb = (size_t)cols / 32;
    for (int r = 0; r < rows; ++r) {
        memcpy(iw.data() + (size_t)(2 * r) * wrb, gw.data() + (size_t)r * wrb, wrb);
        memcpy(iw.data() + (size_t)(2 * r + 1) * wrb, uw.data() + (size_t)r * wrb, wrb);
        memcpy(is.data() + (size_t)(2 * r) * srb, gs.data() + (size_t)r * srb, srb);
        memcpy(is.data() + (size_t)(2 * r + 1) * srb, us.data() + (size_t)r * srb, srb);
    }
    if (cudaMemcpy(dst_w, iw.data(), iw.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dst_s, is.data(), is.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cudaMemcpy failed gate_up interleaved"; return false;
    }
    return true;
}

static bool load_specialist_file(const std::string& path, int domain_id,
                                 Specialist& sp, std::string& err) {
    StFile f;
    if (!open_st_file(path, f, err)) return false;

    auto its = f.tensors.find("shortlist_ids");
    if (its == f.tensors.end()) { err = "missing shortlist_ids in " + path; return false; }
    if (its->second.dtype != "I32" || its->second.shape.size() != 1) {
        err = "bad shortlist_ids in " + path;
        return false;
    }
    const int V = (int)its->second.shape[0];
    if (V <= 0 || (V % 128) != 0) {
        err = "shortlist_ids size must be divisible by 128";
        return false;
    }
    sp.head_vocab = V;
    sp.domain_id = domain_id;
    sp.shortlist = (int32_t*)sp.alloc((size_t)V * 4);
    if (!sp.shortlist || !read_upload(f, "shortlist_ids", sp.shortlist, (size_t)V * 4, "I32", err))
        return false;

    auto alloc_mat = [&](MatW& m, int rows, int cols) -> bool {
        m.rows = rows;
        m.cols = cols;
        m.w = (uint8_t*)sp.alloc((size_t)rows * (cols / 2));
        m.s = (uint8_t*)sp.alloc((size_t)rows * (cols / 32));
        return m.w && m.s;
    };

    if (!alloc_mat(sp.tap_proj, kH, kTap)) { err = "oom tap_proj"; return false; }
    if (!load_linear_into(f, "tap_proj", sp.tap_proj.w, sp.tap_proj.s, 0, kH, kTap, err)) return false;

    if (!alloc_mat(sp.embed_proj, kH, kEmb)) { err = "oom embed_proj"; return false; }
    if (!load_linear_into(f, "embed_proj", sp.embed_proj.w, sp.embed_proj.s, 0, kH, kEmb, err)) return false;

    if (!alloc_mat(sp.lm_head, V, kH)) { err = "oom lm_head"; return false; }
    if (!load_linear_into(f, "lm_head", sp.lm_head.w, sp.lm_head.s, 0, V, kH, err)) return false;

    for (int l = 0; l < kLayers; ++l) {
        LayerW& lw = sp.layer[l];
        if (!alloc_mat(lw.qkv, 2560, kH)) { err = "oom qkv"; return false; }
        if (!load_linear_into(f, "layers." + std::to_string(l) + ".self_attn.q_proj",
                              lw.qkv.w, lw.qkv.s, 0, 1536, kH, err)) return false;
        if (!load_linear_into(f, "layers." + std::to_string(l) + ".self_attn.k_proj",
                              lw.qkv.w, lw.qkv.s, 1536, 512, kH, err)) return false;
        if (!load_linear_into(f, "layers." + std::to_string(l) + ".self_attn.v_proj",
                              lw.qkv.w, lw.qkv.s, 2048, 512, kH, err)) return false;

        if (!alloc_mat(lw.o, kH, kH)) { err = "oom o_proj"; return false; }
        if (!load_linear_into(f, "layers." + std::to_string(l) + ".self_attn.o_proj",
                              lw.o.w, lw.o.s, 0, kH, kH, err)) return false;

        if (!alloc_mat(lw.gate_up, 2 * kFFN, kH)) { err = "oom gate_up"; return false; }
        if (!load_gate_up_interleaved(f,
                "layers." + std::to_string(l) + ".mlp.gate_proj",
                "layers." + std::to_string(l) + ".mlp.up_proj",
                lw.gate_up.w, lw.gate_up.s, kH, err)) return false;

        if (!alloc_mat(lw.down, kH, kFFN)) { err = "oom down_proj"; return false; }
        if (!load_linear_into(f, "layers." + std::to_string(l) + ".mlp.down_proj",
                              lw.down.w, lw.down.s, 0, kH, kFFN, err)) return false;
    }

    sp.tap_slice_norm = (__nv_bfloat16*)sp.alloc((size_t)kTapSlices * kTapSlice * 2);
    if (!sp.tap_slice_norm || !load_bf16_tensor(f, "tap_slice_norm", sp.tap_slice_norm,
                                                (size_t)kTapSlices * kTapSlice,
                                                {kTapSlices, kTapSlice}, err)) return false;

    sp.tap_rms = (__nv_bfloat16*)sp.alloc(kH * 2);
    if (!sp.tap_rms || !load_bf16_tensor(f, "tap_rms.weight", sp.tap_rms, kH, {kH}, err)) return false;

    sp.block_mask_embed = (__nv_bfloat16*)sp.alloc((size_t)kDraft * kH * 2);
    if (!sp.block_mask_embed || !load_bf16_tensor(f, "block_mask_embed", sp.block_mask_embed,
                                                  (size_t)kDraft * kH, {kDraft, kH}, err)) return false;

    sp.norm = (__nv_bfloat16*)sp.alloc(kH * 2);
    if (!sp.norm || !load_bf16_tensor(f, "norm.weight", sp.norm, kH, {kH}, err)) return false;

    for (int l = 0; l < kLayers; ++l) {
        LayerW& lw = sp.layer[l];
        const std::string p = "layers." + std::to_string(l) + ".";
        lw.input_ln = (__nv_bfloat16*)sp.alloc(kH * 2);
        if (!lw.input_ln || !load_bf16_tensor(f, p + "input_layernorm.weight", lw.input_ln, kH, {kH}, err)) return false;
        lw.post_ln = (__nv_bfloat16*)sp.alloc(kH * 2);
        if (!lw.post_ln || !load_bf16_tensor(f, p + "post_attention_layernorm.weight", lw.post_ln, kH, {kH}, err)) return false;
        lw.q_norm = (__nv_bfloat16*)sp.alloc(kHD * 2);
        if (!lw.q_norm || !load_bf16_tensor(f, p + "self_attn.q_norm.weight", lw.q_norm, kHD, {kHD}, err)) return false;
        lw.k_norm = (__nv_bfloat16*)sp.alloc(kHD * 2);
        if (!lw.k_norm || !load_bf16_tensor(f, p + "self_attn.k_norm.weight", lw.k_norm, kHD, {kHD}, err)) return false;
    }
    sp.loaded = true;
    return true;
}

static bool file_exists(const std::string& path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

// ----------------------------------------------------------------------------
// Pool implementation
// ----------------------------------------------------------------------------
struct GraphEntry {
    cudaGraphExec_t exec = nullptr;
    std::vector<std::vector<int>> groups;
    std::vector<int> group_spec;
};

struct PoolImpl {
    std::mutex mu;
    bool initialized = false;
    DSpark16Config cfg;
    int max_batch = 0;
    int num_specs = 0;
    int domain_to_spec[4] = {-1, -1, -1, -1};
    int loaded_mask = 0;
    int first_loaded_spec = 0;
    std::vector<Specialist> specs;
    const __nv_bfloat16* stock_embed = nullptr;
    BankState banks[kMaxBatchCap];
    Workspace ws;
    std::unordered_map<std::string, GraphEntry> graphs;
    cudaStream_t cap_stream = nullptr;
    bool use_graphs = true;
    float* debug_logits = nullptr;
    // Copy of device args for host fill
    KernelArgs h_args;

    void cleanup() {
        for (auto& kv : graphs) {
            if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        }
        graphs.clear();
        if (cap_stream) { cudaStreamDestroy(cap_stream); cap_stream = nullptr; }
        ws.free_all();
        for (auto& sp : specs) sp.free_all();
        specs.clear();
        initialized = false;
        num_specs = 0;
    }

    int resolve_spec(int domain_id) const {
        if (domain_id < 0 || domain_id >= 4) return -1;
        if (domain_to_spec[domain_id] >= 0) return domain_to_spec[domain_id];
        return first_loaded_spec;
    }

    cudaError_t compute_anchor_kv_range(int bank, int spec_idx, int lo_pos, int rows, cudaStream_t stream) {
        if (rows <= 0) return cudaSuccess;
        if (rows > kRing) return cudaErrorInvalidValue;
        Specialist& sp = specs[spec_idx];
        Workspace& w = ws;

        k_tap_slice_norm<<<dim3((unsigned)rows, (unsigned)kTapSlices), 256, 0, stream>>>(
            w.ring_taps, sp.tap_slice_norm, w.s_tap, bank, lo_pos, rows);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;

        k_gather_embed_half<<<(unsigned)rows, 256, 0, stream>>>(
            stock_embed, w.ring_tok, w.s_emb, bank, lo_pos, rows);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;

        e = gemm_tc(w.s_tap, kTap, sp.tap_proj.w, sp.tap_proj.s,
                    rows, kH, kTap, w.s_tapped, kH, nullptr, 0, w.split, stream);
        if (e != cudaSuccess) return e;
        e = gemm_tc(w.s_emb, kEmb, sp.embed_proj.w, sp.embed_proj.s,
                    rows, kH, kEmb, w.s_embout, kH, nullptr, 0, w.split, stream);
        if (e != cudaSuccess) return e;

        k_finish_anchor<<<(unsigned)rows, 256, 0, stream>>>(
            w.s_tapped, w.s_embout, sp.tap_rms, w.ring_xa, bank, lo_pos, rows);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;

        for (int l = 0; l < kLayers; ++l) {
            LayerW& lw = sp.layer[l];
            k_rmsnorm_f32_to_half<<<(unsigned)rows, 256, 0, stream>>>(
                w.ring_xa + (size_t)bank * kRing * kH, kH, lw.input_ln,
                w.s_xin, kH, rows, kH, kEps, kRing - 1, lo_pos);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;

            const uint8_t* kw = lw.qkv.w + (size_t)1536 * (kH / 2);
            const uint8_t* ks = lw.qkv.s + (size_t)1536 * (kH / 32);
            e = gemm_tc(w.s_xin, kH, kw, ks, rows, 1024, kH, w.s_kv, 1024,
                        nullptr, 0, w.split, stream);
            if (e != cudaSuccess) return e;

            k_ctx_kv_rope_store<<<dim3((unsigned)rows, 4), 128, 0, stream>>>(
                w.s_kv, lw.k_norm, w.ring_k, w.ring_v, bank, l, lo_pos, rows);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }

    void launch_group_forward(int gid, int group_slots, int spec_idx,
                              const KernelArgs* d_args, cudaStream_t stream) {
        Specialist& sp = specs[spec_idx];
        Workspace& w = ws;
        const int Qg = kBlock * group_slots;
        const int Mhead = kDraft * group_slots;

        k_build_h<<<(unsigned)Qg, 256, 0, stream>>>(
            d_args, gid, group_slots, w.ring_xa, sp.block_mask_embed, w.h);

        for (int l = 0; l < kLayers; ++l) {
            LayerW& lw = sp.layer[l];
            k_rmsnorm_f32_to_half<<<(unsigned)Qg, 256, 0, stream>>>(
                w.h, kH, lw.input_ln, w.xin, kH, Qg, kH, kEps, -1, 0);
            gemm_tc(w.xin, kH, lw.qkv.w, lw.qkv.s, Qg, 2560, kH,
                    w.qkv, 2560, nullptr, 0, w.split, stream);
            k_post_qkv_rope<<<(unsigned)Qg, 256, 0, stream>>>(
                w.qkv, lw.q_norm, lw.k_norm, w.qbuf, w.kblk, w.vblk,
                d_args, gid, group_slots, Qg);
            k_attn_group<<<dim3((unsigned)group_slots, 4, 6), 256, 0, stream>>>(
                w.qbuf, w.kblk, w.vblk, w.ring_k, w.ring_v, w.attn,
                d_args, gid, group_slots, Qg, l);
            gemm_tc(w.attn, kH, lw.o.w, lw.o.s, Qg, kH, kH,
                    w.h, kH, w.h, 1, w.split, stream);
            k_rmsnorm_f32_to_half<<<(unsigned)Qg, 256, 0, stream>>>(
                w.h, kH, lw.post_ln, w.mx, kH, Qg, kH, kEps, -1, 0);
            gemm_tc(w.mx, kH, lw.gate_up.w, lw.gate_up.s, Qg, 2 * kFFN, kH,
                    reinterpret_cast<float*>(w.act), kFFN, nullptr, 2, w.split, stream);
            gemm_tc(w.act, kFFN, lw.down.w, lw.down.s, Qg, kH, kFFN,
                    w.h, kH, w.h, 1, w.split, stream);
        }

        k_final_norm_head<<<(unsigned)Mhead, 256, 0, stream>>>(
            w.h, sp.norm, w.outh, group_slots);
        const int N = sp.head_vocab;
        const int gridN = (N + 63) / 64;
        launch_head_gemm(w.outh, sp, d_args, gid, group_slots, w.max_mhead,
                         w.pv, w.pi, stream);
        k_head_finalize<<<(unsigned)Mhead, 256, 0, stream>>>(
            Mhead, gridN, w.max_mhead, w.pv, w.pi, d_args, gid, group_slots, sp.shortlist);
    }

    std::string make_key(int n_slots, const int* spec_per_slot) const {
        std::string k;
        k.push_back((char)n_slots);
        for (int i = 0; i < n_slots; ++i) k.push_back((char)spec_per_slot[i]);
        return k;
    }

    cudaError_t get_graph(const std::string& key, int n_slots, const int* spec_per_slot,
                          GraphEntry** out) {
        auto it = graphs.find(key);
        if (it != graphs.end()) { *out = &it->second; return cudaSuccess; }
        if (graphs.size() >= 128) {
            for (auto& kv : graphs) if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
            graphs.clear();
        }
        GraphEntry ent;
        ent.groups.assign(num_specs, {});
        ent.group_spec.resize(num_specs);
        for (int s = 0; s < num_specs; ++s) ent.group_spec[s] = s;
        for (int slot = 0; slot < n_slots; ++slot)
            ent.groups[spec_per_slot[slot]].push_back(slot);
        // Remove empty groups (keep spec mapping).
        std::vector<std::vector<int>> ng;
        std::vector<int> ns;
        for (int s = 0; s < num_specs; ++s) {
            if (!ent.groups[s].empty()) {
                ng.push_back(ent.groups[s]);
                ns.push_back(s);
            }
        }
        ent.groups = std::move(ng);
        ent.group_spec = std::move(ns);

        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(cap_stream, &cap_status);
        if (cap_status != cudaStreamCaptureStatusNone) return cudaErrorInvalidValue;

        cudaError_t e = cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return e;
        // Fill static host arg mirror for capture? Kernel reads d_args only at runtime.
        for (size_t g = 0; g < ent.groups.size(); ++g) {
            const int gs = (int)ent.groups[g].size();
            launch_group_forward((int)g, gs, ent.group_spec[g], ws.d_args, cap_stream);
        }
        cudaGraph_t graph = nullptr;
        e = cudaStreamEndCapture(cap_stream, &graph);
        if (e != cudaSuccess) return e;
        e = cudaGraphInstantiate(&ent.exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (e != cudaSuccess) return e;
        auto ins = graphs.emplace(key, std::move(ent));
        *out = &ins.first->second;
        return cudaSuccess;
    }

    cudaError_t draft_impl(int n_slots, const int* banks, const int* domain_ids,
                           const DSpark16DraftOutputs& out, cudaStream_t stream) {
        if (!initialized) return cudaErrorInvalidValue;
        if (n_slots < 1 || n_slots > max_batch || !banks || !domain_ids || !out.tok)
            return cudaErrorInvalidValue;
        for (int s = 0; s < n_slots; ++s) {
            const int bank = banks[s];
            if (bank < 0 || bank >= max_batch) return cudaErrorInvalidValue;
        }
        int spec_per_slot[kMaxBatchCap];
        for (int s = 0; s < n_slots; ++s) {
            const int sp = resolve_spec(domain_ids[s]);
            if (sp < 0 || sp >= num_specs) return cudaErrorInvalidValue;
            spec_per_slot[s] = sp;
            const int bank = banks[s];
            BankState& bs = banks_bank(bank);
            if (bs.empty || bs.anchor_pos < 0) return cudaErrorInvalidValue;
            if (bs.active_spec != sp || bs.kv_ready_hi != bs.anchor_pos) {
                cudaError_t e = rebuild_context_kv(bank, domain_ids[s], stream);
                if (e != cudaSuccess) return e;
            }
        }
        // Build host args
        memset(&h_args, 0, sizeof(h_args));
        h_args.n_slots = n_slots;
        h_args.out_tok = out.tok;
        h_args.out_top2 = out.top2;
        h_args.out_conf = out.conf;
        h_args.logits_out = debug_logits;
        for (int s = 0; s < n_slots; ++s) {
            const BankState& bs = banks_bank(banks[s]);
            h_args.slot_bank[s] = banks[s];
            h_args.slot_anchor[s] = bs.anchor_pos;
            h_args.slot_first[s] = bs.first_pos;
        }

        const std::string key = make_key(n_slots, spec_per_slot);
        GraphEntry* ent = nullptr;
        if (use_graphs) {
            cudaError_t e = get_graph(key, n_slots, spec_per_slot, &ent);
            if (e != cudaSuccess) return e;
            // fill group map matching entry
            for (size_t g = 0; g < ent->groups.size(); ++g) {
                h_args.grp_n[g] = (int)ent->groups[g].size();
                for (size_t l = 0; l < ent->groups[g].size(); ++l)
                    h_args.grp_slot[g][l] = ent->groups[g][l];
            }
        } else {
            // eager: derive groups
            int gidx = 0;
            int spec_to_g[kMaxGroups];
            for (int i = 0; i < kMaxGroups; ++i) spec_to_g[i] = -1;
            for (int s = 0; s < n_slots; ++s) {
                const int sp = spec_per_slot[s];
                int g = spec_to_g[sp];
                if (g < 0) {
                    g = gidx++;
                    spec_to_g[sp] = g;
                    h_args.grp_n[g] = 0;
                }
                h_args.grp_slot[g][h_args.grp_n[g]++] = s;
            }
        }
        cudaError_t e = cudaMemcpyAsync(ws.d_args, &h_args, sizeof(KernelArgs),
                                        cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;

        if (use_graphs) {
            return cudaGraphLaunch(ent->exec, stream);
        } else {
            // Eager groups: need group_spec order consistent with above. Find spec per group.
            int gidx = 0;
            int spec_to_g[kMaxGroups];
            for (int i = 0; i < kMaxGroups; ++i) spec_to_g[i] = -1;
            for (int s = 0; s < n_slots; ++s) {
                const int sp = spec_per_slot[s];
                if (spec_to_g[sp] < 0) {
                    const int g = gidx++;
                    spec_to_g[sp] = g;
                    launch_group_forward(g, h_args.grp_n[g], sp, ws.d_args, stream);
                }
            }
            return cudaGetLastError();
        }
    }

    BankState& banks_bank(int bank) { return banks[bank]; }

    cudaError_t rebuild_context_kv(int bank, int domain_id, cudaStream_t stream) {
        if (!initialized) return cudaErrorInvalidValue;
        if (bank < 0 || bank >= max_batch) return cudaErrorInvalidValue;
        const int sp = resolve_spec(domain_id);
        if (sp < 0 || sp >= num_specs) return cudaErrorInvalidValue;
        BankState& bs = banks[bank];
        if (bs.empty || bs.anchor_pos < 0) {
            bs.active_spec = sp;
            bs.kv_ready_hi = -1;
            return cudaSuccess;
        }
        int lo = bs.first_pos;
        const int lo2 = bs.anchor_pos - (kRing - 1);
        if (lo < lo2) lo = lo2;
        if (lo < 0) lo = 0;
        const int rows = bs.anchor_pos - lo + 1;
        bs.active_spec = sp;
        bs.kv_ready_hi = bs.anchor_pos;
        return compute_anchor_kv_range(bank, sp, lo, rows, stream);
    }
};

} // namespace dspark16_impl

// ----------------------------------------------------------------------------
// Public API implementation
// ----------------------------------------------------------------------------
using namespace dspark16_impl;

struct DSpark16Pool::Impl : public dspark16_impl::PoolImpl {};

DSpark16Pool::DSpark16Pool() : impl_(new Impl()) {}
DSpark16Pool::~DSpark16Pool() {
    if (impl_) { impl_->cleanup(); delete impl_; impl_ = nullptr; }
}

void DSpark16Pool::shutdown() {
    if (impl_) impl_->cleanup();
}

bool DSpark16Pool::initialized() const { return impl_ && impl_->initialized; }
const DSpark16Config& DSpark16Pool::config() const { return impl_->cfg; }
int DSpark16Pool::num_specialists() const { return impl_ ? impl_->num_specs : 0; }
int DSpark16Pool::loaded_domain_mask() const { return impl_ ? impl_->loaded_mask : 0; }
int DSpark16Pool::specialist_for_domain(int domain_id) const {
    if (!impl_ || !impl_->initialized) return -1;
    return impl_->resolve_spec(domain_id);
}
void DSpark16Pool::set_use_graphs(bool enable) { if (impl_) impl_->use_graphs = enable; }
bool DSpark16Pool::use_graphs() const { return impl_ ? impl_->use_graphs : false; }
void DSpark16Pool::set_debug_logits_output(float* d_logits) { if (impl_) impl_->debug_logits = d_logits; }
float* DSpark16Pool::debug_logits_output() const { return impl_ ? impl_->debug_logits : nullptr; }

int DSpark16Pool::bank_anchor_pos(int bank) const {
    if (!impl_ || bank < 0 || bank >= impl_->max_batch) return -1;
    return impl_->banks[bank].anchor_pos;
}
int DSpark16Pool::bank_first_pos(int bank) const {
    if (!impl_ || bank < 0 || bank >= impl_->max_batch) return -1;
    return impl_->banks[bank].first_pos;
}
int DSpark16Pool::bank_active_specialist(int bank) const {
    if (!impl_ || bank < 0 || bank >= impl_->max_batch) return -1;
    return impl_->banks[bank].active_spec;
}

cudaError_t DSpark16Pool::init(const std::string& pool_dir,
                               const __nv_bfloat16* d_stock_embed_bf16,
                               int max_batch,
                               cudaStream_t stream) {
    if (!impl_) impl_ = new Impl();
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->cleanup();
    if (!d_stock_embed_bf16) return cudaErrorInvalidValue;
    if (max_batch < 1 || max_batch > dspark16_impl::kMaxBatchCap) return cudaErrorInvalidValue;
    impl_->max_batch = max_batch;
    impl_->stock_embed = d_stock_embed_bf16;
    impl_->num_specs = 0;
    impl_->loaded_mask = 0;
    impl_->first_loaded_spec = 0;
    impl_->debug_logits = nullptr;
    for (int d = 0; d < 4; ++d) impl_->domain_to_spec[d] = -1;

    // Rope inv_freq table (float32).
    float invf[64];
    for (int i = 0; i < 64; ++i) {
        const double f = 1.0 / std::pow((double)impl_->cfg.rope_theta, (2.0 * i) / 128.0);
        invf[i] = (float)f;
    }
    cudaError_t ce = cudaMemcpyToSymbol(dspark16_impl::c_rope_inv_freq, invf, sizeof(invf));
    if (ce != cudaSuccess) return ce;

    // Load specialists in domain order 0..3 (fallback supported).
    const char* dom[4] = {"prose", "code", "struct", "think"};
    std::string err;
    int spec_count = 0;
    int first_spec = -1;
    int max_head_vocab = 0;
    for (int d = 0; d < 4; ++d) {
        const std::string path = pool_dir + "/spec_" + std::string(dom[d]) + "_mxfp4.safetensors";
        if (!file_exists(path)) continue;
        Specialist sp;
        sp.domain_id = d;
        if (!load_specialist_file(path, d, sp, err)) {
            for (auto& s : impl_->specs) s.free_all();
            impl_->specs.clear();
            sp.free_all();
            fprintf(stderr, "[dspark16-pool] load error: %s\n", err.c_str());
            return cudaErrorInvalidValue;
        }
        impl_->domain_to_spec[d] = spec_count;
        impl_->loaded_mask |= (1 << d);
        if (first_spec < 0) first_spec = spec_count;
        max_head_vocab = std::max(max_head_vocab, sp.head_vocab);
        impl_->specs.push_back(std::move(sp));
        ++spec_count;
    }
    if (spec_count == 0) {
        fprintf(stderr, "[dspark16-pool] no specialist safetensors found in %s\n", pool_dir.c_str());
        return cudaErrorInvalidValue;
    }
    impl_->num_specs = spec_count;
    impl_->first_loaded_spec = first_spec;
    for (int d = 0; d < 4; ++d)
        if (impl_->domain_to_spec[d] < 0) impl_->domain_to_spec[d] = first_spec;
    impl_->cfg.head_vocab_size = impl_->specs[0].head_vocab;

    // Allocate workspace
    Workspace& w = impl_->ws;
    w.max_batch = max_batch;
    w.max_q = kBlock * max_batch;
    w.max_mhead = kDraft * max_batch;
    w.max_gridn = (max_head_vocab + 63) / 64;

    auto alloc_ok = [&](void* p) { return p != nullptr; };
    w.h = (float*)w.alloc((size_t)w.max_q * kH * sizeof(float));
    w.xin = (__half*)w.alloc((size_t)w.max_q * kH * sizeof(__half));
    w.qkv = (float*)w.alloc((size_t)w.max_q * 2560 * sizeof(float));
    w.qbuf = (__half*)w.alloc((size_t)kHQ * w.max_q * kHD * sizeof(__half));
    w.kblk = (__half*)w.alloc((size_t)kHKV * w.max_q * kHD * sizeof(__half));
    w.vblk = (__half*)w.alloc((size_t)kHKV * w.max_q * kHD * sizeof(__half));
    w.attn = (__half*)w.alloc((size_t)w.max_q * kH * sizeof(__half));
    w.mx = (__half*)w.alloc((size_t)w.max_q * kH * sizeof(__half));
    w.gate_up = (float*)w.alloc((size_t)w.max_q * 2 * kFFN * sizeof(float));
    w.act = (__half*)w.alloc((size_t)w.max_q * kFFN * sizeof(__half));
    w.outh = (__half*)w.alloc((size_t)w.max_mhead * kH * sizeof(__half));
    w.split = (float*)w.alloc((size_t)4 * 256 * 2560 * sizeof(float));
    w.pv = (float*)w.alloc((size_t)w.max_gridn * w.max_mhead * 2 * sizeof(float));
    w.pi = (int32_t*)w.alloc((size_t)w.max_gridn * w.max_mhead * 2 * sizeof(int32_t));

    w.s_tap = (__half*)w.alloc((size_t)kRing * kTap * sizeof(__half));
    w.s_emb = (__half*)w.alloc((size_t)kRing * kEmb * sizeof(__half));
    w.s_tapped = (float*)w.alloc((size_t)kRing * kH * sizeof(float));
    w.s_embout = (float*)w.alloc((size_t)kRing * kH * sizeof(float));
    w.s_kv = (float*)w.alloc((size_t)kRing * 1024 * sizeof(float));
    w.s_xin = (__half*)w.alloc((size_t)kRing * kH * sizeof(__half));

    w.ring_taps = (__nv_bfloat16*)w.alloc((size_t)max_batch * kRing * kTap * sizeof(__nv_bfloat16));
    w.ring_tok = (int32_t*)w.alloc((size_t)max_batch * kRing * sizeof(int32_t));
    w.ring_xa = (float*)w.alloc((size_t)max_batch * kRing * kH * sizeof(float));
    w.ring_k = (__half*)w.alloc((size_t)max_batch * kLayers * kHKV * kRing * kHD * sizeof(__half));
    w.ring_v = (__half*)w.alloc((size_t)max_batch * kLayers * kHKV * kRing * kHD * sizeof(__half));
    w.d_args = (KernelArgs*)w.alloc(sizeof(KernelArgs));

    bool ok = alloc_ok(w.h) && alloc_ok(w.xin) && alloc_ok(w.qkv) && alloc_ok(w.qbuf) &&
              alloc_ok(w.kblk) && alloc_ok(w.vblk) && alloc_ok(w.attn) && alloc_ok(w.mx) &&
              alloc_ok(w.gate_up) && alloc_ok(w.act) && alloc_ok(w.outh) && alloc_ok(w.split) && alloc_ok(w.pv) &&
              alloc_ok(w.pi) && alloc_ok(w.s_tap) && alloc_ok(w.s_emb) && alloc_ok(w.s_tapped) &&
              alloc_ok(w.s_embout) && alloc_ok(w.s_kv) && alloc_ok(w.s_xin) &&
              alloc_ok(w.ring_taps) && alloc_ok(w.ring_tok) && alloc_ok(w.ring_xa) &&
              alloc_ok(w.ring_k) && alloc_ok(w.ring_v) && alloc_ok(w.d_args);
    if (!ok) {
        fprintf(stderr, "[dspark16-pool] workspace allocation failed\n");
        impl_->cleanup();
        return cudaErrorMemoryAllocation;
    }

    for (int b = 0; b < dspark16_impl::kMaxBatchCap; ++b) impl_->banks[b] = dspark16_impl::BankState();
    ce = cudaStreamCreateWithFlags(&impl_->cap_stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) { impl_->cleanup(); return ce; }
    impl_->initialized = true;
    (void)stream;
    return cudaSuccess;
}

cudaError_t DSpark16Pool::reset_bank(int bank, cudaStream_t stream) {
    if (!impl_ || !impl_->initialized) return cudaErrorInvalidValue;
    if (bank < 0 || bank >= impl_->max_batch) return cudaErrorInvalidValue;
    impl_->banks[bank] = BankState();
    (void)stream;
    return cudaSuccess;
}

cudaError_t DSpark16Pool::seed_anchors(int bank, int domain_id,
                                       const __nv_bfloat16* d_taps_bf16,
                                       const int32_t* d_tok_ids,
                                       int start_pos, int n_rows,
                                       cudaStream_t stream) {
    if (!impl_ || !impl_->initialized) return cudaErrorInvalidValue;
    if (bank < 0 || bank >= impl_->max_batch) return cudaErrorInvalidValue;
    if (!d_taps_bf16 || !d_tok_ids) return cudaErrorInvalidValue;
    if (n_rows <= 0) return cudaSuccess;
    if (start_pos < 0) return cudaErrorInvalidValue;
    if (n_rows > kRing) {
        const int cut = n_rows - kRing;
        start_pos += cut;
        d_taps_bf16 += (size_t)cut * kTap;
        d_tok_ids += cut;
        n_rows = kRing;
    }
    const int sp = impl_->resolve_spec(domain_id);
    if (sp < 0 || sp >= impl_->num_specs) return cudaErrorInvalidValue;
    BankState& bs = impl_->banks[bank];
    const int old_anchor = bs.anchor_pos;
    const int old_first = bs.first_pos;
    const bool old_empty = bs.empty;
    const bool old_ready = !old_empty && bs.active_spec == sp && bs.kv_ready_hi == old_anchor;

    const int new_anchor = start_pos + n_rows - 1;
    bool incremental = false;
    int new_first = start_pos;
    if (!old_empty && start_pos == old_anchor + 1) {
        new_first = old_first;
        incremental = old_ready;
    } else if (old_empty) {
        new_first = start_pos;
    } else {
        new_first = start_pos;
    }

    Workspace& w = impl_->ws;
    k_copy_ring_rows<<<(unsigned)n_rows, 256, 0, stream>>>(
        w.ring_taps, w.ring_tok, bank, start_pos, d_taps_bf16, d_tok_ids, n_rows);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    int comp_lo = start_pos;
    int comp_rows = n_rows;
    if (!incremental) {
        comp_lo = new_first;
        int lo2 = new_anchor - (kRing - 1);
        if (comp_lo < lo2) comp_lo = lo2;
        if (comp_lo < 0) comp_lo = 0;
        comp_rows = new_anchor - comp_lo + 1;
        if (comp_rows > kRing) comp_rows = kRing;
    }

    bs.first_pos = new_first;
    bs.anchor_pos = new_anchor;
    bs.active_spec = sp;
    bs.kv_ready_hi = new_anchor;
    bs.empty = false;
    return impl_->compute_anchor_kv_range(bank, sp, comp_lo, comp_rows, stream);
}

cudaError_t DSpark16Pool::seed_anchors_batch(const DSpark16SeedItem* items, int n_items,
                                             cudaStream_t stream) {
    if (!impl_ || !impl_->initialized) return cudaErrorInvalidValue;
    if (!items && n_items > 0) return cudaErrorInvalidValue;
    for (int i = 0; i < n_items; ++i) {
        const DSpark16SeedItem& it = items[i];
        cudaError_t e = seed_anchors(it.bank, it.domain_id, it.taps_bf16, it.tok_ids,
                                     it.start_pos, it.n_rows, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t DSpark16Pool::rebuild_context_kv(int bank, int domain_id, cudaStream_t stream) {
    if (!impl_ || !impl_->initialized) return cudaErrorInvalidValue;
    return impl_->rebuild_context_kv(bank, domain_id, stream);
}

cudaError_t DSpark16Pool::draft_block16(int bank, int domain_id,
                                        const DSpark16DraftOutputs& out,
                                        cudaStream_t stream) {
    int b = bank, d = domain_id;
    return draft_block16_batch(1, &b, &d, out, stream);
}

cudaError_t DSpark16Pool::draft_block16_batch(int n_slots,
                                              const int* banks,
                                              const int* domain_ids,
                                              const DSpark16DraftOutputs& out,
                                              cudaStream_t stream) {
    if (!impl_ || !impl_->initialized) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->draft_impl(n_slots, banks, domain_ids, out, stream);
}

cudaError_t DSpark16Pool::debug_copy_bank_context(int bank,
                                                  float* d_xanchor,
                                                  __half* d_k,
                                                  __half* d_v,
                                                  cudaStream_t stream) {
    if (!impl_ || !impl_->initialized) return cudaErrorInvalidValue;
    if (bank < 0 || bank >= impl_->max_batch) return cudaErrorInvalidValue;
    Workspace& w = impl_->ws;
    if (d_xanchor) {
        cudaError_t e = cudaMemcpyAsync(d_xanchor,
                         w.ring_xa + (size_t)bank * kRing * kH,
                         (size_t)kRing * kH * sizeof(float),
                         cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
    }
    if (d_k) {
        cudaError_t e = cudaMemcpyAsync(d_k,
                         w.ring_k + (size_t)bank * kLayers * kHKV * kRing * kHD,
                         (size_t)kLayers * kHKV * kRing * kHD * sizeof(__half),
                         cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
    }
    if (d_v) {
        cudaError_t e = cudaMemcpyAsync(d_v,
                         w.ring_v + (size_t)bank * kLayers * kHKV * kRing * kHD,
                         (size_t)kLayers * kHKV * kRing * kHD * sizeof(__half),
                         cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

} // namespace aldrise_dsv41
