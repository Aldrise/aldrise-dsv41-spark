#include "dsv41_aldrise.cuh"
#include "prefill_plan.h"
#include "engram_layout.h"
#include "v2_lean_rdma.cuh"

#include <atomic>
#include <algorithm>
#include <condition_variable>
#include <chrono>
#include <errno.h>
#include <fcntl.h>
#include <future>
#include <mutex>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <linux/io_uring.h>
#include <thread>
#include <unistd.h>

namespace aldrise_dsv41 {
namespace {

static constexpr uint64_t kEngramMagic = 0x31344E4531565344ULL;
static constexpr int kEngramHeaderBytes = 4096;
static constexpr int kEngramRowBytes = 264;
static constexpr int kEngramEntryBytes = 272;
static constexpr int kPreadThreads = 16;

__host__ __device__ __forceinline__ uint64_t engram_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float engram_e4m3_to_float(uint8_t v) {
    uint32_t s = (v >> 7) & 1u;
    uint32_t e = (v >> 3) & 0xFu;
    uint32_t m = v & 7u;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        float f = float(m) * 0.001953125f;
        return s ? -f : f;
    }
    if (e == 15u && m == 7u) {
        return __uint_as_float(0x7fc00000u | (s << 31));
    }
    uint32_t bits = ((e + 120u) << 23) | (m << 20) | (s << 31);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int engram_probe_tag(const uint64_t* tags, uint32_t mask, uint64_t tag) {
    uint32_t idx = uint32_t(engram_splitmix64(tag)) & mask;
    for (uint32_t i = 0; i <= mask; ++i) {
        uint64_t t = tags[idx];
        if (t == 0ULL) return -1;
        if (t == tag) return int(idx);
        idx = (idx + 1u) & mask;
    }
    return -1;
}

struct EngramHashConsts {
    int64_t mult[2][4];
    uint32_t primes[2][24];
    uint32_t offsets[2][24];
    int32_t pad_id;
};

__global__ void engram_apply_patch_kernel(const EngramStagingPatch* patch,
                                          uint64_t* tags, uint8_t* fp8, uint8_t* scales) {
    uint32_t i = blockIdx.x;
    if (i >= patch->count) return;
    uint32_t slot = patch->slot_idx[i];
    if (threadIdx.x == 0) tags[slot] = patch->row_tag[i];
    const uint8_t* src = patch->fp8_data[i];
    uint8_t* dst = fp8 + (size_t)slot * 256u;
    for (uint32_t k = threadIdx.x; k < 256u; k += blockDim.x) dst[k] = src[k];
    if (threadIdx.x < 8u) scales[(size_t)slot * 8u + threadIdx.x] = patch->scales[i][threadIdx.x];
}

__global__ void engram_lookup_dequant_kernel(const uint32_t* hash_ids,
                                             const uint64_t* tags,
                                             const uint8_t* fp8,
                                             const uint8_t* scales,
                                             uint32_t cap_mask,
                                             uint32_t lo, uint32_t hi,
                                             int M,
                                             __nv_bfloat16* out) {
    int col_global = blockIdx.x;
    if (col_global >= M * ENGRAM_HASH_COLS) return;
    int m = col_global / ENGRAM_HASH_COLS;
    int c = col_global - m * ENGRAM_HASH_COLS;
    uint32_t row = hash_ids[col_global];
    __nv_bfloat16* dst = out + (size_t)m * ENGRAM_FLAT_DIM + (size_t)c * ENGRAM_HEAD_DIM;
    int slot = -1;
    if (row >= lo && row < hi) {
        uint64_t tag = uint64_t(row) + 1ULL;
        slot = engram_probe_tag(tags, cap_mask, tag);
    }
    if (slot < 0) {
        for (int j = threadIdx.x; j < ENGRAM_HEAD_DIM; j += blockDim.x) {
            dst[j] = __float2bfloat16_rn(0.0f);
        }
        return;
    }
    const uint8_t* w = fp8 + (size_t)slot * 256u;
    const uint8_t* sc = scales + (size_t)slot * 8u;
    for (int j = threadIdx.x; j < ENGRAM_HEAD_DIM; j += blockDim.x) {
        uint8_t sb = sc[j >> 5];
        float v = engram_e4m3_to_float(w[j]) * ue8m0_to_float(sb);
        dst[j] = __float2bfloat16_rn(v);
    }
}

// The file layout is negotiated across ranks. Only the prime intervals
// intersecting a rank's file can contribute. Boundary columns can belong to
// two ranks, so retain both and use the original ordered BF16 sum on receive.
struct EngramColumns {
    int first[4]{}, count[4]{}, pitch = 0;
};
static EngramColumns engram_columns(int slot, int parts) {
    EngramColumns a{};
    const uint64_t rows = ENGRAM_NUM_ROWS[slot];
    for (int r = 0; r < parts; ++r) {
        uint64_t base = 0;
        for (int c = 0; c < ENGRAM_HASH_COLS; ++c) {
            const uint64_t end = base + ENGRAM_PRIMES[slot][c/8][c%8];
            if (base < rows * (r+1) / parts && end > rows * r / parts) {
                if (!a.count[r]) a.first[r] = c;
                ++a.count[r];
            }
            base = end;
        }
        a.pitch = std::max(a.pitch, a.count[r]);
    }
    return a;
}

static inline bool engram_gpu_fast() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W54_ENG_GPU");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// One warp per 256-element column. No intermediate full-width zero matrix.
static __global__ void engram_lookup_tx(const uint32_t* ids, const uint64_t* tags,
        const uint8_t* fp8, const uint8_t* scales, uint32_t mask, uint32_t lo, uint32_t hi,
        EngramColumns map, int rank, uint4* tx) {
    const int m = blockIdx.x / map.pitch, col = blockIdx.x % map.pitch;
    const int lane = threadIdx.x;
    int slot = -1;
    if (col < map.count[rank]) {
        const uint32_t row = ids[m*ENGRAM_HASH_COLS + map.first[rank] + col];
        if (row >= lo && row < hi) slot = engram_probe_tag(tags, mask, uint64_t(row)+1);
    }
    union { uint4 v; unsigned short bits[8]; } result{};
    if (slot >= 0) {
        const uint2 u = reinterpret_cast<const uint2*>(fp8)[size_t(slot)*32 + lane];
        const float scale = ue8m0_to_float(scales[size_t(slot)*8 + lane/4]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = (i < 4 ? u.x : u.y) >> (8*(i&3));
            result.bits[i] = __bfloat16_as_ushort(__float2bfloat16_rn(engram_e4m3_to_float(b) * scale));
        }
    }
    tx[blockIdx.x*32 + lane] = result.v;
}

// The WKV row shards are disjoint. Preserve sum-with-zero semantics even
// for negative zero and subnormals, without sending the other three shards.
template<bool Wkv>
static __global__ void engram_gather_rx(const uint8_t* tx, const dsv41_v2::detail::Control* ctrl,
        size_t bank, int rank, int stride, EngramColumns map, uint4* out) {
    if (ctrl->error) return;
    const uint8_t* rx = tx + bank * (1 + (ctrl->seq & 1));
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int chunks = Wkv ? ENGRAM_WKV_OUT/32 : ENGRAM_HEAD_DIM/8;
    const int pitch = Wkv ? 1 : map.pitch;
    const int src_rows = stride / (16 * pitch * chunks);
    constexpr int cols = Wkv ? 4 : ENGRAM_HASH_COLS;
    if (i >= src_rows * cols * chunks) return;
    const int col = (i / chunks) % cols;
    const int row = i / (chunks * cols);
    uint4 v[4]{};
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int j = Wkv ? 0 : col - map.first[r];
        if (Wkv ? col == r : unsigned(j) < unsigned(map.count[r])) {
            const uint8_t* src = r == rank ? tx : rx + r * stride;
            v[r] = __ldcv(reinterpret_cast<const uint4*>(src) + (row*pitch+j)*chunks + i%chunks);
        }
    }
    out[i] = dsv41_v2::detail::sum8_values(v[0],v[1],v[2],v[3]);
}

template<bool Wkv>
static cudaError_t engram_gather(dsv41_v2::Ring& ring, int rank, EngramColumns map, int m,
                                const void* src, __nv_bfloat16* dst, cudaStream_t s) {
    const int width = Wkv ? ENGRAM_WKV_OUT / 2 : map.pitch * ENGRAM_HEAD_DIM * 2;
    const int n = m * (Wkv ? ENGRAM_WKV_OUT : ENGRAM_FLAT_DIM) / 8;
    auto h = ring.kick_allgather(src, 4*m, width, s);
    ring.finish_allgather_rx(h, s);
    engram_gather_rx<Wkv><<<(n+127)/128,128,0,s>>>(
        static_cast<const uint8_t*>(ring.tx_mr()),
        static_cast<const dsv41_v2::detail::Control*>(ring.ctrl_dev()),
        ring.bank_bytes(), rank, m*width, map, reinterpret_cast<uint4*>(dst));
    return cudaGetLastError();
}

__global__ void engram_hash_kernel(const DeviceStepState* step,
                                   const int32_t* comp_hist,
                                   const int32_t* tokmap,
                                   const EngramHashConsts* hc,
                                   int slot,
                                   int M_graph,
                                   uint32_t* out) {
    int r = blockIdx.x;
    if (r >= M_graph) return;
    int col = threadIdx.x;
    if (col >= ENGRAM_HASH_COLS) return;
    int32_t pos = step->positions[r];
    int32_t start_pos = step->start_pos;
    int32_t t[4];
    bool blocked = false;
    for (int shift = 0; shift < 4; ++shift) {
        int32_t p = pos - shift;
        int32_t c = -1;
        if (p >= 0) {
            if (p < start_pos) {
                c = comp_hist[p];
            } else {
                int a = r;
                while (a >= 0 && step->positions[a] != p) a = step->parent[a];
                if (a >= 0) {
                    int32_t tok = step->tokens[a];
                    if (tok >= 0 && tok < VOCAB_SIZE) c = tokmap[tok];
                }
            }
        }
        blocked = blocked || (pos < shift) || (p < 0) || (c < 0);
        t[shift] = blocked ? hc->pad_id : c;
    }
    int ng = col >> 3;
    int64_t prod0 = int64_t(t[0]) * hc->mult[slot][0];
    uint64_t rolling = uint64_t(prod0);
    for (int i = 1; i <= ng + 1; ++i) {
        int64_t pr = int64_t(t[i]) * hc->mult[slot][i];
        rolling ^= uint64_t(pr);
    }
    uint32_t prime = hc->primes[slot][col];
    uint32_t val = uint32_t(rolling % uint64_t(prime)) + hc->offsets[slot][col];
    out[r * ENGRAM_HASH_COLS + col] = val;
}

// Wave 30 batched verify hash: each packed row reads its own per-slot
// DeviceStepState and per-slot compressed-token history bank.
__global__ void engram_hash_batch_kernel(const DeviceStepState* __restrict__ steps,
                                         const int32_t* __restrict__ row_slot,
                                         const int32_t* __restrict__ row_local,
                                         const int32_t* __restrict__ comp_hist_all,
                                         int hist_cap0,
                                         int hist_cap1,
                                         const int32_t* __restrict__ tokmap,
                                         const EngramHashConsts* __restrict__ hc,
                                         int slot,
                                         int M_total,
                                         uint32_t* __restrict__ out) {
    int r = blockIdx.x;
    if (r >= M_total) return;
    int col = threadIdx.x;
    if (col >= ENGRAM_HASH_COLS) return;
    const int b = row_slot[r];
    const int lr = row_local[r];
    const DeviceStepState* step = steps + b;
    const size_t hist_off = (b == 0) ? 0u
        : size_t(hist_cap0) + size_t(b - 1) * size_t(hist_cap1);
    const int32_t* comp_hist = comp_hist_all + hist_off;
    int32_t pos = step->positions[lr];
    int32_t start_pos = step->start_pos;
    int32_t t[4];
    bool blocked = false;
    for (int shift = 0; shift < 4; ++shift) {
        int32_t p = pos - shift;
        int32_t c = -1;
        if (p >= 0) {
            if (p < start_pos) {
                c = comp_hist[p];
            } else {
                int a = lr;
                int guard = 0;
                while (a >= 0 && step->positions[a] != p && guard < MAX_VERIFY_ROWS) {
                    a = step->parent[a];
                    ++guard;
                }
                if (a >= 0) {
                    int32_t tok = step->tokens[a];
                    if (tok >= 0 && tok < VOCAB_SIZE) c = tokmap[tok];
                }
            }
        }
        blocked = blocked || (pos < shift) || (p < 0) || (c < 0);
        t[shift] = blocked ? hc->pad_id : c;
    }
    int ng = col >> 3;
    int64_t prod0 = int64_t(t[0]) * hc->mult[slot][0];
    uint64_t rolling = uint64_t(prod0);
    for (int i = 1; i <= ng + 1; ++i) {
        int64_t pr = int64_t(t[i]) * hc->mult[slot][i];
        rolling ^= uint64_t(pr);
    }
    uint32_t prime = hc->primes[slot][col];
    uint32_t val = uint32_t(rolling % uint64_t(prime)) + hc->offsets[slot][col];
    out[r * ENGRAM_HASH_COLS + col] = val;
}

__device__ __forceinline__ float engram_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Match independent reductions over each stream. Each lane accumulates
// four consecutive features independently before the block reduction.
extern "C" __device__ float __nv_expf(float);
template<int Threads>
__global__ void checkpoint_gate(__nv_bfloat16* h,
                                   const __nv_bfloat16* wkv_out,
                                   const __nv_bfloat16* q_weight,
                                   const __nv_bfloat16* k_weight,
                                   int M) {
    int row_copy = blockIdx.x;
    int m = row_copy >> 2;
    if (m >= M) return;
    int c = row_copy & 3;
    __nv_bfloat16* hrow = h + ((size_t)m * 4u + (size_t)c) * HIDDEN_DIM;
    const __nv_bfloat16* krow = wkv_out + (size_t)m * ENGRAM_WKV_OUT + (size_t)c * HIDDEN_DIM;
    const __nv_bfloat16* vrow = wkv_out + (size_t)m * ENGRAM_WKV_OUT + (size_t)4u * HIDDEN_DIM;
    const __nv_bfloat16* qrow = q_weight + (size_t)c * HIDDEN_DIM;
    const __nv_bfloat16* krow_w = k_weight + (size_t)c * HIDDEN_DIM;

    float ss[3][4]={};
    for (int d=4*threadIdx.x; d<HIDDEN_DIM; d+=4*Threads) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            float x=__bfloat162float(hrow[d+i]), k=__bfloat162float(krow[d+i]);
            float w=__bfloat162float(qrow[d+i])*__bfloat162float(krow_w[d+i]);
            ss[0][i]=__fadd_rn(ss[0][i],__fmul_rn(x,x));
            ss[1][i]=__fadd_rn(ss[1][i],__fmul_rn(k,k));
            ss[2][i]=__fadd_rn(ss[2][i],__fmul_rn(__fmul_rn(x,w),k));
        }
    }
    __shared__ float sums[3][Threads];
    const int t=threadIdx.x;
    for (int j=0;j<3;++j) sums[j][t]=((ss[j][0]+ss[j][1])+ss[j][2])+ss[j][3];
    for (int off=Threads/2; off>0; off/=2) {
        __syncthreads();
        if (t<off) for (int j=0;j<3;++j) sums[j][t]+=sums[j][t+off];
    }
    __syncthreads();
    float inv=rsqrtf(__fmul_rn(sums[0][0],1.f/HIDDEN_DIM)+1e-20f)
             *rsqrtf(__fmul_rn(sums[1][0],1.f/HIDDEN_DIM)+1e-20f);
    float dval=sums[2][0]*inv*0.01397542486240752f;
    float arg=copysignf(__fsqrt_rn(fmaxf(fabsf(dval),1e-6f)),dval);
    float gate=__fdiv_rn(1.f,1.f+__nv_expf(-arg));
    for (int d=t;d<HIDDEN_DIM;d+=Threads) {
        float y=__fadd_rn(__bfloat162float(hrow[d]),__fmul_rn(gate,__bfloat162float(vrow[d])));
        hrow[d]=__float2bfloat16_rn(y);
    }
}

// Wave 17: TP4 decode Engram WKV row-shard pack. Each rank computes 1/4 of
// the 25600 WKV outputs (6400 rows); zero-pad the other columns so the
// existing Decode-wire allreduce acts as an exact all-gather (sum with zeros).
static __global__ void engram_wkv_shard_pack(const __nv_bfloat16* __restrict__ part,
                                             __nv_bfloat16* __restrict__ full,
                                             int M, int col_off) {
    constexpr int SHARD = ENGRAM_WKV_OUT / 4; // 6400
    constexpr int FULL_U4 = ENGRAM_WKV_OUT / 8;
    const int chunks = M * FULL_U4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunks;
         i += gridDim.x * blockDim.x) {
        const int row = i / FULL_U4;
        const int c = (i - row * FULL_U4) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (c >= col_off && c < col_off + SHARD)
            v = __ldg(reinterpret_cast<const uint4*>(part + (size_t)row * SHARD + (c - col_off)));
        reinterpret_cast<uint4*>(full)[i] = v;
    }
}
static inline bool engram_tp4_shard_enabled() {
    const char* v = std::getenv("DSV41_ENGRAM_TP4_SHARD");
    if (v && v[0] == '0' && !v[1]) return false;
    // Bit-exact row shard requires the invariant MX decode GEMM path.
    const char* inv = std::getenv("DSV41_INVARIANT_FP8");
    return inv && inv[0] == '1' && !inv[1];
}
__device__ __forceinline__ float engram_reduce_gate(float h2, float k2, float dot) {
    __shared__ float sh[3][8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    h2 = engram_warp_sum(h2);
    k2 = engram_warp_sum(k2);
    dot = engram_warp_sum(dot);
    if (lane == 0) {
        sh[0][warp] = h2;
        sh[1][warp] = k2;
        sh[2][warp] = dot;
    }
    __syncthreads();
    if (warp == 0) {
        float v0 = (lane < 8) ? sh[0][lane] : 0.0f;
        float v1 = (lane < 8) ? sh[1][lane] : 0.0f;
        float v2 = (lane < 8) ? sh[2][lane] : 0.0f;
        v0 = engram_warp_sum(v0);
        v1 = engram_warp_sum(v1);
        v2 = engram_warp_sum(v2);
        if (lane == 0) {
            const float inv_dim = 1.0f / 5120.0f;
            const float inv_sqrt_dim = 0.01397542486240752f;
            float rstd = rsqrtf(v0 * inv_dim + 1e-20f) * rsqrtf(v1 * inv_dim + 1e-20f);
            float dval = v2 * rstd * inv_sqrt_dim;
            float s = copysignf(sqrtf(fmaxf(fabsf(dval), 1e-6f)), dval);
            sh[0][0] = 1.0f / (1.0f + expf(-s));
        }
    }
    __syncthreads();
    return sh[0][0];
}

__global__ void engram_gate_kernel(__nv_bfloat16* h,
                                   const __nv_bfloat16* wkv_out,
                                   const __nv_bfloat16* q_weight,
                                   const __nv_bfloat16* k_weight,
                                   int M) {
    int row_copy = blockIdx.x;
    int m = row_copy >> 2;
    if (m >= M) return;
    int c = row_copy & 3;
    __nv_bfloat16* hrow = h + ((size_t)m * 4u + (size_t)c) * HIDDEN_DIM;
    const __nv_bfloat16* krow = wkv_out + (size_t)m * ENGRAM_WKV_OUT + (size_t)c * HIDDEN_DIM;
    const __nv_bfloat16* vrow = wkv_out + (size_t)m * ENGRAM_WKV_OUT + (size_t)4u * HIDDEN_DIM;
    const __nv_bfloat16* qrow = q_weight + (size_t)c * HIDDEN_DIM;
    const __nv_bfloat16* krow_w = k_weight + (size_t)c * HIDDEN_DIM;
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    for (int d = threadIdx.x; d < HIDDEN_DIM; d += blockDim.x) {
        float hf = __bfloat162float(hrow[d]);
        float kf = __bfloat162float(krow[d]);
        float w = __bfloat162float(qrow[d]) * __bfloat162float(krow_w[d]);
        h2 += hf * hf;
        k2 += kf * kf;
        dot += hf * w * kf;
    }
    const float gate = engram_reduce_gate(h2, k2, dot);
    for (int d = threadIdx.x; d < HIDDEN_DIM; d += blockDim.x) {
        float hf = __bfloat162float(hrow[d]);
        float vf = __bfloat162float(vrow[d]);
        hrow[d] = __float2bfloat16_rn(hf + gate * vf);
    }
}

static __global__ void engram_gate_small(__nv_bfloat16* h,
                                   const __nv_bfloat16* wkv_out,
                                   const __nv_bfloat16* q_weight,
                                   const __nv_bfloat16* k_weight,
                                   int M) {
    int row_copy = blockIdx.x;
    int m = row_copy >> 2;
    if (m >= M) return;
    int c = row_copy & 3;
    __nv_bfloat16* hrow = h + ((size_t)m * 4u + (size_t)c) * HIDDEN_DIM;
    const __nv_bfloat16* krow = wkv_out + (size_t)m * ENGRAM_WKV_OUT + (size_t)c * HIDDEN_DIM;
    const __nv_bfloat16* vrow = wkv_out + (size_t)m * ENGRAM_WKV_OUT + (size_t)4u * HIDDEN_DIM;
    const __nv_bfloat16* qrow = q_weight + (size_t)c * HIDDEN_DIM;
    const __nv_bfloat16* krow_w = k_weight + (size_t)c * HIDDEN_DIM;
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    // Preserve all 20 terms per lane and both warp trees. The small
    // variant keeps H and V in registers across the two reductions.
    constexpr int steps = HIDDEN_DIM / 256;
    float hval[steps], vval[steps];
    #pragma unroll
    for (int i = 0; i < steps; ++i) {
        const int d = threadIdx.x + i * 256;
        float hf = __bfloat162float(hrow[d]);
        hval[i] = hf;
        vval[i] = __bfloat162float(vrow[d]);
        float kf = __bfloat162float(krow[d]);
        float w = __bfloat162float(qrow[d]) * __bfloat162float(krow_w[d]);
        h2 += hf * hf;
        k2 += kf * kf;
        dot += hf * w * kf;
    }
    const float gate = engram_reduce_gate(h2, k2, dot);
    #pragma unroll
    for (int i = 0; i < steps; ++i) {
        const int d = threadIdx.x + i * 256;
        hrow[d] = __float2bfloat16_rn(hval[i] + gate * vval[i]);
    }
}

// Wave 73-r37 (0-BIT exact): 1-block-per-token Engram gate for prefill.
// Reads vrow ONCE across all 4 hyper-connections (4x less v DRAM), keeps hrow in registers
// (2x less h DRAM), uses L2-streaming __ldcs on k/v so 210 MB wkv_out never evicts h_buf_a
// from GB10's 24 MiB L2 before mhc_collapse_rmsnorm, and preserves the exact 20-term lane order.
static __global__ void engram_gate_vec_0bit(__nv_bfloat16* __restrict__ h,
                                            const __nv_bfloat16* __restrict__ wkv_out,
                                            const __nv_bfloat16* __restrict__ q_weight,
                                            const __nv_bfloat16* __restrict__ k_weight,
                                            int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    constexpr int steps = HIDDEN_DIM / 256; // 20
    const uint16_t* vrow_u16 = reinterpret_cast<const uint16_t*>(
        wkv_out + (size_t)m * ENGRAM_WKV_OUT + (size_t)4u * HIDDEN_DIM);
    __nv_bfloat16 v_reg[steps];
    #pragma unroll
    for (int i = 0; i < steps; ++i) {
        const uint16_t vb = __ldcs(vrow_u16 + threadIdx.x + i * 256);
        v_reg[i] = __ushort_as_bfloat16(vb);
    }
    for (int c = 0; c < 4; ++c) {
        __nv_bfloat16* hrow = h + ((size_t)m * 4u + (size_t)c) * HIDDEN_DIM;
        const uint16_t* krow_u16 = reinterpret_cast<const uint16_t*>(
            wkv_out + (size_t)m * ENGRAM_WKV_OUT + (size_t)c * HIDDEN_DIM);
        const __nv_bfloat16* qrow = q_weight + (size_t)c * HIDDEN_DIM;
        const __nv_bfloat16* krow_w = k_weight + (size_t)c * HIDDEN_DIM;
        __nv_bfloat16 h_reg[steps];
        float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < steps; ++i) {
            const int d = threadIdx.x + i * 256;
            const __nv_bfloat16 hb = hrow[d];
            h_reg[i] = hb;
            const float hf = __bfloat162float(hb);
            const float kf = __bfloat162float(__ushort_as_bfloat16(__ldcs(krow_u16 + d)));
            const float w = __bfloat162float(qrow[d]) * __bfloat162float(krow_w[d]);
            h2 += hf * hf;
            k2 += kf * kf;
            dot += hf * w * kf;
        }
        const float gate = engram_reduce_gate(h2, k2, dot);
        #pragma unroll
        for (int i = 0; i < steps; ++i) {
            const int d = threadIdx.x + i * 256;
            hrow[d] = __float2bfloat16_rn(__bfloat162float(h_reg[i]) + gate * __bfloat162float(v_reg[i]));
        }
    }
}

struct ColdRow {
    uint64_t tag;
    uint8_t data[kEngramRowBytes];
};

// W53: fixed graph addresses. The CPU owns indices and tags, io_uring writes
// the 264-byte payload directly into mapped storage. Each layer has its own
// release/acquire publication so L1 never waits on the L14 queue.
struct alignas(64) DecodePatch {
    static constexpr uint32_t pending = UINT32_MAX, failed = UINT32_MAX - 1;
    uint32_t count;
    uint32_t slots[EngramStagingPatch::MAX_PATCHES];
    ColdRow rows[EngramStagingPatch::MAX_PATCHES];
};

__device__ __forceinline__ void engram_write_row(const ColdRow& row, uint32_t slot,
                                                 uint64_t* tags, uint8_t* fp8, uint8_t* scales) {
    const uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        reinterpret_cast<uint64_t*>(fp8 + (size_t)slot * 256u)[tid] =
            reinterpret_cast<const uint64_t*>(row.data)[tid];
    }
    if (tid == 0u) {
        tags[slot] = row.tag;
        *reinterpret_cast<uint64_t*>(scales + (size_t)slot * 8u) =
            *reinterpret_cast<const uint64_t*>(row.data + 256u);
    }
}

__global__ void engram_apply_bulk_patch_kernel(const ColdRow* __restrict__ rows,
                                               const uint32_t* __restrict__ slot_idx,
                                               uint32_t count,
                                               uint64_t* __restrict__ tags,
                                               uint8_t* __restrict__ fp8,
                                               uint8_t* __restrict__ scales) {
    const uint32_t i = blockIdx.x;
    if (i < count) engram_write_row(rows[i], slot_idx[i], tags, fp8, scales);
}

// A single waiter keeps polling traffic off the memory fabric. The next
// kernel in the stream can then read all the rows with ordinary loads.
__global__ void engram_wait_decode_patch(const DecodePatch* patch) {
    uint32_t n = dsv41_v2::detail::load_sys(&patch->count);
    if (n == DecodePatch::pending) {
        // Match the ring's 30 s watchdog in case the device stops responding.
        unsigned long long start, now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        do {
            __nanosleep(512);
            n = dsv41_v2::detail::load_sys(&patch->count);
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        } while (n == DecodePatch::pending && now - start < 30000000000ull);
    }
    if (n > EngramStagingPatch::MAX_PATCHES) {
        // A timeout or failed read plus retry must fail verify sync instead
        // of letting a missing row silently contribute zero.
        asm volatile("trap;");
    }
}

__global__ void engram_apply_decode_patch(const DecodePatch* patch,
                                         uint64_t* tags, uint8_t* fp8, uint8_t* scales) {
    const uint32_t n = patch->count;
    for (uint32_t i = blockIdx.x; i < n; i += gridDim.x)
        engram_write_row(patch->rows[i], patch->slots[i], tags, fp8, scales);
}

class IoRing {
public:
    IoRing() = default;
    ~IoRing() { destroy(); }
    IoRing(const IoRing&) = delete;
    IoRing& operator=(const IoRing&) = delete;

    bool init(unsigned entries) {
        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        fd_ = int(::syscall(__NR_io_uring_setup, entries, &p));
        if (fd_ < 0) return false;
        qd_ = p.sq_entries;
        size_t sqsz = p.sq_off.array + size_t(p.sq_entries) * sizeof(unsigned);
        size_t cqsz = p.cq_off.cqes + size_t(p.cq_entries) * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cqsz > sqsz) sqsz = cqsz;
            cqsz = sqsz;
        }
        sqptr_ = ::mmap(nullptr, sqsz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQ_RING);
        if (sqptr_ == MAP_FAILED) { sqptr_ = nullptr; destroy(); return false; }
        sqsz_ = sqsz;
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cqptr_ = sqptr_;
        } else {
            cqptr_ = ::mmap(nullptr, cqsz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_CQ_RING);
            if (cqptr_ == MAP_FAILED) { cqptr_ = nullptr; destroy(); return false; }
            cqsz_ = cqsz;
        }
        size_t sqesz = size_t(p.sq_entries) * sizeof(struct io_uring_sqe);
        void* sp = ::mmap(nullptr, sqesz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES);
        if (sp == MAP_FAILED) { destroy(); return false; }
        sqes_ = reinterpret_cast<struct io_uring_sqe*>(sp);
        sqes_sz_ = sqesz;
        char* sqb = reinterpret_cast<char*>(sqptr_);
        char* cqb = reinterpret_cast<char*>(cqptr_);
        sq_head_ = reinterpret_cast<unsigned*>(sqb + p.sq_off.head);
        sq_tail_ = reinterpret_cast<unsigned*>(sqb + p.sq_off.tail);
        sq_mask_ = reinterpret_cast<unsigned*>(sqb + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<unsigned*>(sqb + p.sq_off.array);
        cq_head_ = reinterpret_cast<unsigned*>(cqb + p.cq_off.head);
        cq_tail_ = reinterpret_cast<unsigned*>(cqb + p.cq_off.tail);
        cq_mask_ = reinterpret_cast<unsigned*>(cqb + p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<struct io_uring_cqe*>(cqb + p.cq_off.cqes);
        return true;
    }

    void destroy() {
        if (pending_) (void)drain_batches();
        if (sqes_) { ::munmap(sqes_, sqes_sz_); sqes_ = nullptr; }
        if (cqptr_ && cqptr_ != sqptr_) ::munmap(cqptr_, cqsz_);
        cqptr_ = nullptr;
        if (sqptr_) { ::munmap(sqptr_, sqsz_); sqptr_ = nullptr; }
        qd_ = 0;
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    }

    unsigned qd() const { return qd_; }

    struct ReadBatch {
        int fd;
        const uint64_t* tags;
        uint64_t lo;
        ColdRow* out;
        size_t base;
        size_t count;
    };

    bool read_batch(int fd, const uint64_t* tags, uint64_t lo, ColdRow* out,
                    size_t base, size_t cnt) {
        const ReadBatch batch{fd, tags, lo, out, base, cnt};
        return read_batches(&batch, 1);
    }

    // One owner per ring. Entries always point to disjoint destinations,
    // so completion order cannot change the order of the cache inserts.
    bool read_batches(const ReadBatch* batches, int nb) {
        return submit_batches(batches, nb) && drain_batches();
    }

    // SQEs retain only the destination address, never the batch or tag array.
    bool submit_batches(const ReadBatch* batches, int nb) {
        if (fd_ < 0 || pending_) return false;
        unsigned tail = *sq_tail_;
        size_t cnt = 0;
        for (int k = 0; k < nb; ++k) {
            const ReadBatch& batch = batches[k];
            if (batch.count > qd_ - cnt) return false;
            for (size_t j = 0; j < batch.count; ++j) {
                size_t i = batch.base + j;
                unsigned slot = (tail + unsigned(cnt + j)) & (*sq_mask_);
                struct io_uring_sqe* sqe = &sqes_[slot];
                std::memset(sqe, 0, sizeof(*sqe));
                uint64_t row = batch.tags[i] - 1ULL;
                off_t off = off_t(kEngramHeaderBytes + (row - batch.lo) * uint64_t(kEngramRowBytes));
                sqe->opcode = IORING_OP_READ;
                sqe->fd = batch.fd;
                sqe->off = off;
                sqe->addr = uint64_t(batch.out[i].data);
                sqe->len = kEngramRowBytes;
                sqe->user_data = cnt + j;
                sq_array_[slot] = slot;
                batch.out[i].tag = batch.tags[i];
            }
            cnt += batch.count;
        }
        if (!cnt) return true;
        __atomic_store_n(sq_tail_, tail + unsigned(cnt), __ATOMIC_RELEASE);
        unsigned submitted = 0;
        while (submitted < unsigned(cnt)) {
            int rc = int(::syscall(__NR_io_uring_enter, fd_, unsigned(cnt) - submitted, 0u, 0u, nullptr, 0));
            if (rc < 0 && errno == EINTR) continue;
            if (rc <= 0) break;
            submitted += unsigned(rc);
        }
        // This queue has one producer and no SQPOLL. Drain every accepted
        // read before freeing its destination, even after a partial submit.
        pending_ = submitted;
        if (submitted != cnt) {
            destroy();  // Drain accepted reads and discard unsubmitted SQEs.
            return false;
        }
        return true;
    }

    bool drain_batches() {
        const unsigned submitted = pending_;
        bool ok = true;
        unsigned got = 0;
        while (got < submitted) {
            unsigned head = __atomic_load_n(cq_head_, __ATOMIC_ACQUIRE);
            unsigned ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (head == ctail) {
                int rc = int(::syscall(__NR_io_uring_enter, fd_, 0u, 1u, IORING_ENTER_GETEVENTS, nullptr, 0));
                if (rc < 0 && errno != EINTR && errno != EAGAIN) {
                    // Closing an io_uring fd alone does not fence pending writes.
                    std::perror("[Engram] cannot drain outstanding io_uring reads");
                    ::_exit(1);
                }
                continue;
            }
            while (head != ctail && got < submitted) {
                struct io_uring_cqe cqe = cqes_[head & (*cq_mask_)];
                if (cqe.res != kEngramRowBytes) ok = false;
                head++;
                got++;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
        pending_ = 0;
        return ok;
    }

private:
    int fd_ = -1;
    unsigned qd_ = 0;
    unsigned pending_ = 0;
    void* sqptr_ = nullptr;
    void* cqptr_ = nullptr;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t sqsz_ = 0;
    size_t cqsz_ = 0;
    size_t sqes_sz_ = 0;
    unsigned* sq_head_ = nullptr;
    unsigned* sq_tail_ = nullptr;
    unsigned* sq_mask_ = nullptr;
    unsigned* sq_array_ = nullptr;
    unsigned* cq_head_ = nullptr;
    unsigned* cq_tail_ = nullptr;
    unsigned* cq_mask_ = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
};

class PreadPool {
public:
    struct Job {
        int fd;
        const uint64_t* tags;
        uint64_t lo;
        ColdRow* out;
        size_t n;
        std::atomic<size_t> next;
        std::atomic<int> fail;
    };

    void start(const std::string& keepalive_path) {
        // Dedicated open file description. The ordinary 264-byte reads
        // must remain buffered and must never inherit O_DIRECT.
        if (!keepalive_path.empty()) {
            keepalive_fd_ = ::open(keepalive_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (keepalive_fd_ < 0) std::perror("[Engram] direct keepalive disabled");
            else std::fprintf(stderr, "[Engram] idle NVMe keepalive 4096 bytes every 25 ms\n");
        }
        rings_.clear();
        rings_.resize(kPreadThreads);
        for (int i = 0; i < kPreadThreads; ++i) {
            rings_[i] = std::unique_ptr<IoRing>(new IoRing());
            if (!rings_[i]->init(1024u)) rings_[i].reset();
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = false;
            job_ = nullptr;
            job_epoch_ = 0;
            finished_ = 0;
            workers_.reserve(kPreadThreads);
            for (int i = 0; i < kPreadThreads; ++i) {
                workers_.emplace_back([this, i]() { worker_loop(size_t(i)); });
            }
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (workers_.empty()) { rings_.clear(); return; }
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) t.join();
        workers_.clear();
        rings_.clear();
        if (keepalive_fd_ >= 0) {
            ::close(keepalive_fd_);
            keepalive_fd_ = -1;
        }
    }

    bool run(int fd, const uint64_t* tags, uint64_t lo, ColdRow* out, size_t n) {
        if (n == 0) return true;
        Job j;
        j.fd = fd;
        j.tags = tags;
        j.lo = lo;
        j.out = out;
        j.n = n;
        j.next.store(0, std::memory_order_relaxed);
        j.fail.store(0, std::memory_order_relaxed);
        std::unique_lock<std::mutex> lk(mtx_);
        job_ = &j;
        job_epoch_++;
        cv_start_.notify_all();
        cv_done_.wait(lk, [this]() { return job_ == nullptr; });
        return j.fail.load(std::memory_order_relaxed) == 0;
    }

private:
    void process_pread(Job* j) {
        for (;;) {
            size_t i = j->next.fetch_add(1, std::memory_order_relaxed);
            if (i >= j->n) break;
            uint64_t row = j->tags[i] - 1ULL;
            off_t off = off_t(kEngramHeaderBytes + (row - j->lo) * uint64_t(kEngramRowBytes));
            uint8_t* dst = j->out[i].data;
            size_t got = 0;
            while (got < kEngramRowBytes) {
                ssize_t r = ::pread(j->fd, dst + got, size_t(kEngramRowBytes) - got, off + off_t(got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (r == 0) break;
                got += size_t(r);
            }
            j->out[i].tag = j->tags[i];
            if (got != kEngramRowBytes) {
                j->fail.store(1, std::memory_order_relaxed);
                break;
            }
        }
    }

    void process_uring(Job* j, IoRing* ring) {
        size_t batch = size_t(ring->qd());
        if (batch == 0) { process_pread(j); return; }
        for (;;) {
            if (j->fail.load(std::memory_order_relaxed)) break;
            size_t base = j->next.fetch_add(batch, std::memory_order_relaxed);
            if (base >= j->n) break;
            size_t cnt = std::min(batch, j->n - base);
            if (!ring->read_batch(j->fd, j->tags, j->lo, j->out, base, cnt)) {
                j->fail.store(1, std::memory_order_relaxed);
                break;
            }
        }
    }

    void worker_loop(size_t index) {
        std::unique_lock<std::mutex> lk(mtx_);
        uint64_t seen = 0;
        using Clock = std::chrono::steady_clock;
        constexpr auto period = std::chrono::milliseconds(25);
        auto next_read = Clock::now() + period;
        for (;;) {
            auto ready = [this, seen] { return stop_ || (job_ && job_epoch_ != seen); };
            if (index == 0 && keepalive_fd_ >= 0) {
                if (!cv_start_.wait_until(lk, next_read, ready)) {
                    // Measure from submission so I/O latency does not stretch the period.
                    next_read = Clock::now() + period;
                    if (job_) continue; // another worker is finishing the current batch
                    lk.unlock();
                    alignas(4096) uint8_t page[4096];
                    const auto got = ::pread(keepalive_fd_, page, sizeof(page), 0);
                    if (got != ssize_t(sizeof(page)) && !(got < 0 && errno == EINTR)) {
                        std::fprintf(stderr, "[Engram] idle direct read failed, disabling keepalive\n");
                        ::close(keepalive_fd_);
                        keepalive_fd_ = -1;
                    }
                    lk.lock();
                    continue;
                }
            } else {
                cv_start_.wait(lk, ready);
            }
            if (stop_) break;
            seen = job_epoch_;
            Job* j = job_;
            IoRing* ring = (index < rings_.size()) ? rings_[index].get() : nullptr;
            lk.unlock();
            if (ring) process_uring(j, ring);
            else process_pread(j);
            if (index == 0) next_read = Clock::now() + period;
            lk.lock();
            finished_++;
            if (finished_ == int(workers_.size())) {
                finished_ = 0;
                job_ = nullptr;
                cv_done_.notify_one();
            }
        }
    }

    std::vector<std::unique_ptr<IoRing>> rings_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    int keepalive_fd_ = -1; // only worker zero accesses it until join
    Job* job_ = nullptr;
    uint64_t job_epoch_ = 0;
    int finished_ = 0;
    bool stop_ = false;
};

} // namespace

struct EngramTp3Runtime::Impl {
    struct SlotFile {
        int fd = -1;
        uint64_t file_lo = 0;
        uint64_t lo = 0;
        uint64_t hi = 0;
        uint64_t rows = 0;
        uint64_t size = 0;
        int layer = 0;
    };

    int rank = 0;
    int tp_size = 3;
    dsv41_v2::Ring* v2_ring = nullptr;
    bool initialized = false;
    int max_seq_len = 0;
    int hist_cap = 0;              // active slot capacity (mirror)
    int hist_cap0 = 0;             // FIX B: bank 0 full context
    int hist_cap1 = 0;             // FIX B: banks 1.. batch_slot_cap
    std::vector<size_t> hist_off;  // per-slot base offsets in comp_hist
    int max_rows = MAX_PREFILL_CHUNK;
    bool v2_tight = false;
    size_t saved_bytes = 0;
    aldrise_dsv41::V2RankMap v2_map{};
    int sp_local_cap = 0;
    int sp_limit(int M) const {
        if (v2_tight && !v2_map.balanced)
            return aldrise_dsv41::v2_rank_map_max_local_rows(v2_map, M);
        return (M + 3) / 4;
    }
    int cap = 1;
    uint32_t cap_mask = 0;
    int32_t pad_comp_id = ENGRAM_PAD_TOKEN;
    std::vector<int32_t> tokmap;
    std::vector<int32_t> comp_hist; // [hist_slots * hist_cap] per-stream histories
    int hist_slots = 1;
    int active_hist_slot = 0;
    int slot_hist_cap(int s) const { return s == 0 ? hist_cap0 : hist_cap1; }
    size_t slot_hist_off(int s) const {
        if (s >= 0 && size_t(s) < hist_off.size()) return hist_off[size_t(s)];
        return size_t(s) * size_t(hist_cap);
    }
    int32_t* hist_ptr() { return comp_hist.data() + slot_hist_off(active_hist_slot); }
    const int32_t* hist_ptr() const { return comp_hist.data() + slot_hist_off(active_hist_slot); }
    int32_t* hist_ptr(int s) { return comp_hist.data() + slot_hist_off(s); }
    const int32_t* hist_ptr(int s) const { return comp_hist.data() + slot_hist_off(s); }
    int32_t* d_hist_ptr() { return d_comp_hist + slot_hist_off(active_hist_slot); }
    const int32_t* d_hist_ptr() const { return d_comp_hist + slot_hist_off(active_hist_slot); }
    const int32_t* h_pin_ptr(int s) const { return h_comp_pinned ? (h_comp_pinned + slot_hist_off(s)) : nullptr; }
    int32_t* h_pin_ptr_mut(int s) { return h_comp_pinned ? (h_comp_pinned + slot_hist_off(s)) : nullptr; }
    SlotFile files[2];
    EngramColumns columns[2];
    uint32_t offsets[2][24];

    std::vector<uint64_t> shadow_tags[2];
    // Each group of eight home slots shares an upper bound on probe
    // distance. Even a full table then has bounded negative lookups.
    std::vector<uint32_t> max_probe[2];
    std::vector<uint64_t> active_tags[2];
    size_t resident[2] = {};
    bool clear_tags[2] = {};
    bool unpublished[2] = {};
    bool graph_pending[2] = {};

    uint64_t* d_tags[2] = {nullptr, nullptr};
    uint8_t* d_fp8[2] = {nullptr, nullptr};
    uint8_t* d_scales[2] = {nullptr, nullptr};
    EngramStagingPatch* d_patch_buf[2] = {nullptr, nullptr};
    EngramStagingPatch* h_patch_buf[2] = {nullptr, nullptr};
    cudaEvent_t patch_ev[2] = {nullptr, nullptr};
    bool patch_pending[2] = {false, false};

    __nv_bfloat16* d_embed_local = nullptr;
    __nv_bfloat16* d_embed_global = nullptr;
    // P3: per-slot local SP reduce-scatter destinations (max_rows/4 rows) so
    // slot1's async RS can run while slot0's wkv GEMM reads slot0's buffer.
    __nv_bfloat16* d_embed_global_sp[2] = {nullptr, nullptr};
    __nv_bfloat16* d_wkv_out = nullptr;
    // Wave 17: TP4 decode WKV row-shard scratch (M<=80 fits 4 MiB small wire).
    static constexpr int kWkvShardMaxM = 80;
    __nv_bfloat16* d_wkv_dec_full = nullptr;
    __nv_bfloat16* d_wkv_dec_part = nullptr;
    // P3: dedicated side stream + completion events + CPU worker for async
    // engram lookup / reduce-scatter overlap behind the main prefill layers.
    cudaStream_t proj_stream = nullptr;
    cudaEvent_t proj_done[2] = {nullptr, nullptr};
    std::future<void> proj_future;
    bool proj_armed[2] = {false, false};
    std::atomic<bool> proj_ready[2] = {false, false};
    cudaError_t proj_err = cudaSuccess;
    // W6 split prepare: CPU worker waits NVMe prefetch, then launches GPU
    // patch/lookup/dequant into d_embed_local on proj_stream.
    cudaEvent_t prep_done[2] = {nullptr, nullptr};
    cudaEvent_t prep_go = nullptr;
    std::future<void> prep_fut[2];
    std::atomic<bool> prep_ready[2] = {false, false};
    bool prep_armed[2] = {false, false};
    cudaError_t prep_err[2] = {cudaSuccess, cudaSuccess};
    int device_id = 0;
    uint32_t* d_hash_ids = nullptr;
    uint32_t* h_hash_pinned = nullptr;
    // Double-buffered per-slot prefill prefetch (chunk c active, chunk c+1 next).
    struct PrefetchBuf {
        std::future<bool> fut;
        int start = -1, M = -1;
        uint64_t key = 0;  // which text the rows are for, see text_key()
        size_t n = 0;
        bool unpublished = false;
        bool bulk_pending = false;
        uint32_t* h_hash = nullptr;
        uint32_t* d_hash = nullptr;
        ColdRow* h_rows = nullptr;
        ColdRow* d_rows = nullptr;
        uint32_t* h_slots = nullptr;
        uint32_t* d_slots = nullptr;
        cudaEvent_t bulk_ev = nullptr;
        std::vector<uint64_t> miss;
    };
    PrefetchBuf pfb[2][2];
    bool packed = false;  // several users' prompts in this step

    // Rows depend on the M mapped tokens and the three before them. Start and
    // length are not enough to tell two users' buffers apart.
    template <class At>
    static uint64_t text_key(int start, int M, At at) {
        uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t(uint32_t(start)) << 32 | uint32_t(M));
        for (int p = start - 3; p < start + M; ++p) {
            h ^= uint32_t(p < 0 ? -1 : at(p));
            h *= 0xff51afd7ed558ccdull;
            h ^= h >> 32;
        }
        return h;
    }
    // The text now recorded at [start, start + M) for the selected user.
    uint64_t word_key(int start, int M) const {
        const int32_t* h = hist_ptr();
        return text_key(start, M, [&](int p) { return h[size_t(p)]; });
    }
    static bool holds(const PrefetchBuf& p, int start, int M, uint64_t key) {
        return p.fut.valid() && p.start == start && p.M == M && p.key == key;
    }
    int active_buf[2] = {0, 0};
    std::mutex shadow_mu[2];
    // Launch-order ticket lock for the single-job PreadPool: current-chunk
    // prefetches started before chunk-ahead prefetches always get I/O first.
    std::mutex pool_mu;
    std::mutex pf_ticket_mu;
    std::condition_variable pf_ticket_cv;
    uint64_t pf_ticket_next = 0, pf_ticket_serving = 0;
    uint64_t new_pf_ticket() {
        std::lock_guard<std::mutex> lk(pf_ticket_mu);
        return pf_ticket_next++;
    }
    void pf_wait_turn(uint64_t t) {
        std::unique_lock<std::mutex> lk(pf_ticket_mu);
        pf_ticket_cv.wait(lk, [&]{ return pf_ticket_serving == t; });
    }
    void pf_release_turn(uint64_t t) {
        std::lock_guard<std::mutex> lk(pf_ticket_mu);
        if (pf_ticket_serving == t) ++pf_ticket_serving;
        pf_ticket_cv.notify_all();
    }
    cudaEvent_t hash_ev = nullptr;
    bool hash_pending = false;
    int32_t* d_comp_hist = nullptr;
    int32_t* h_comp_pinned = nullptr;
    int32_t* d_tokmap = nullptr;
    EngramHashConsts* d_hash_const = nullptr;

    // separate destinations keep layer 1 and 14 reads independent.
    std::vector<uint64_t> graph_misses[2];
    std::vector<ColdRow> graph_rows[2];
    IoRing graph_io;
    bool fast_decode = false;
    DecodePatch* h_decode[2] = {};
    DecodePatch* d_decode[2] = {};
    std::thread decode_worker;
    struct CpuCluster {
        int id;
        unsigned peak = 0;
        cpu_set_t allowed{}, preferred{};
    };
    std::vector<CpuCluster> decode_clusters;
    int decode_cluster = -1;
    std::mutex decode_mu;
    std::condition_variable decode_cv;
    bool decode_busy = false, decode_stop = false, decode_reuse = false;
    // Only the launch thread manages reuse of the two mapped patches.
    bool decode_active = false;
    cudaStream_t decode_stream = nullptr;
    // Per-runtime scratch, separate from the prefill futures and verified cache.
    // Immutable weights can be reused by exact (file,tag) regardless of path.
    ColdRow draft_rows[2][ENGRAM_HASH_COLS];
    uint64_t draft_tags[2][ENGRAM_HASH_COLS];
    int draft_count[2] = {};
    int draft_start = -1;
    IoRing draft_io;
    PreadPool pool;
    size_t bytes = 0;

    ~Impl() { shutdown(); }

    void finish_decode(bool committed = false) {
        if (!decode_active) return;
        {
            std::unique_lock<std::mutex> lock(decode_mu);
            decode_cv.wait(lock, [this] { return !decode_busy; });
        }
        // Normal commit follows the engine's verify sync. On abandonment
        // there may still be a replay reading the mapped source.
        if (!committed) (void)cudaStreamSynchronize(decode_stream);
        decode_active = false;
    }

    void drain_pfb(int s, int b, bool discard_unpublished) {
        PrefetchBuf& p = pfb[s][b];
        if (p.fut.valid()) {
            p.fut.wait();
            p.fut = std::future<bool>();
        }
        if (p.bulk_pending) {
            if (p.bulk_ev) cudaEventSynchronize(p.bulk_ev);
            p.bulk_pending = false;
        }
        if (discard_unpublished && p.unpublished) {
            std::lock_guard<std::mutex> lk(shadow_mu[s]);
            invalidate_slot(s);
            if (unpublished[s]) unpublished[s] = false;
        }
        p.unpublished = false;
        p.start = -1;
        p.M = -1;
        p.n = 0;
        p.miss.clear();
    }

    void wait_slot_prefetch(int s) {
        for (int b = 0; b < 2; ++b) drain_pfb(s, b, true);
        // An abandoned async prefetch or a failed graph launch never
        // became a reliable GPU hit. Discard that shadow before reuse.
        if (unpublished[s]) {
            std::lock_guard<std::mutex> lk(shadow_mu[s]);
            invalidate_slot(s);
            unpublished[s] = false;
        }
        graph_pending[s] = false;
    }

    void wait_project() {
        if (proj_future.valid()) {
            try { proj_future.get(); } catch (...) { if (proj_err == cudaSuccess) proj_err = cudaErrorUnknown; }
        }
        proj_armed[0] = proj_armed[1] = false;
    }
    void wait_prepare() {
        for (int slot = 0; slot < 2; ++slot) {
            if (prep_fut[slot].valid()) {
                try { prep_fut[slot].get(); } catch (...) {
                    if (prep_err[slot] == cudaSuccess) prep_err[slot] = cudaErrorUnknown;
                }
            }
        }
        for (int slot = 0; slot < 2; ++slot) {
            if (prep_armed[slot]) {
                if (prep_done[slot]) (void)cudaEventSynchronize(prep_done[slot]);
                prep_armed[slot] = false;
                prep_ready[slot].store(false, std::memory_order_release);
                prep_err[slot] = cudaSuccess;
            }
        }
    }
    void wait_all_prefetch() {
        finish_decode();
        wait_prepare();
        wait_project();
        wait_slot_prefetch(0);
        wait_slot_prefetch(1);
    }

    void free_events() {
        if (hash_ev) { cudaEventDestroy(hash_ev); hash_ev = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (patch_ev[s]) { cudaEventDestroy(patch_ev[s]); patch_ev[s] = nullptr; }
            for (int b = 0; b < 2; ++b)
                if (pfb[s][b].bulk_ev) { cudaEventDestroy(pfb[s][b].bulk_ev); pfb[s][b].bulk_ev = nullptr; }
            if (proj_done[s]) { cudaEventDestroy(proj_done[s]); proj_done[s] = nullptr; }
            if (prep_done[s]) { cudaEventDestroy(prep_done[s]); prep_done[s] = nullptr; }
        }
        if (prep_go) { cudaEventDestroy(prep_go); prep_go = nullptr; }
        if (proj_stream) { cudaStreamDestroy(proj_stream); proj_stream = nullptr; }
        hash_pending = false;
        patch_pending[0] = patch_pending[1] = false;
        for (int s2 = 0; s2 < 2; ++s2) for (int b = 0; b < 2; ++b)
            pfb[s2][b].bulk_pending = false;
    }

    void shutdown() {
        wait_all_prefetch();
        if (decode_worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock(decode_mu);
                decode_stop = true;
            }
            decode_cv.notify_one();
            decode_worker.join();
        }
        fast_decode = false;
        draft_io.destroy();
        draft_start = -1;
        graph_io.destroy();
        pool.stop();
        pool_started = false;
        cudaDeviceSynchronize();
        free_events();
        for (int s = 0; s < 2; ++s) {
            if (h_decode[s]) { cudaFreeHost(h_decode[s]); h_decode[s] = d_decode[s] = nullptr; }
            if (h_patch_buf[s]) { cudaFreeHost(h_patch_buf[s]); h_patch_buf[s] = nullptr; }
            if (d_patch_buf[s]) { cudaFree(d_patch_buf[s]); d_patch_buf[s] = nullptr; }
            for (int b = 0; b < 2; ++b) {
                PrefetchBuf& p = pfb[s][b];
                if (p.h_hash) { cudaFreeHost(p.h_hash); p.h_hash = nullptr; p.d_hash = nullptr; }
                if (p.h_rows) { cudaFreeHost(p.h_rows); p.h_rows = nullptr; p.d_rows = nullptr; }
                if (p.h_slots) { cudaFreeHost(p.h_slots); p.h_slots = nullptr; p.d_slots = nullptr; }
                p.miss.clear();
                p.fut = std::future<bool>();
                p.start = p.M = -1; p.n = 0; p.unpublished = p.bulk_pending = false;
            }
            if (d_tags[s]) { cudaFree(d_tags[s]); d_tags[s] = nullptr; }
            if (d_fp8[s]) { cudaFree(d_fp8[s]); d_fp8[s] = nullptr; }
            if (d_scales[s]) { cudaFree(d_scales[s]); d_scales[s] = nullptr; }
            resident[s] = 0;
            unpublished[s] = clear_tags[s] = false;
            shadow_tags[s].clear();
            shadow_tags[s].shrink_to_fit();
            max_probe[s].clear();
            active_tags[s].clear();
        }
        if (h_hash_pinned) { cudaFreeHost(h_hash_pinned); h_hash_pinned = nullptr; }
        if (h_comp_pinned) { cudaFreeHost(h_comp_pinned); h_comp_pinned = nullptr; }
        if (d_embed_local) { cudaFree(d_embed_local); d_embed_local = nullptr; }
        if (d_embed_global) { cudaFree(d_embed_global); d_embed_global = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (d_embed_global_sp[s]) { cudaFree(d_embed_global_sp[s]); d_embed_global_sp[s] = nullptr; }
        }
        if (d_wkv_out) { cudaFree(d_wkv_out); d_wkv_out = nullptr; }
        if (d_wkv_dec_full) { cudaFree(d_wkv_dec_full); d_wkv_dec_full = nullptr; }
        if (d_wkv_dec_part) { cudaFree(d_wkv_dec_part); d_wkv_dec_part = nullptr; }
        if (d_hash_ids) { cudaFree(d_hash_ids); d_hash_ids = nullptr; }
        if (d_comp_hist) { cudaFree(d_comp_hist); d_comp_hist = nullptr; }
        if (d_tokmap) { cudaFree(d_tokmap); d_tokmap = nullptr; }
        if (d_hash_const) { cudaFree(d_hash_const); d_hash_const = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (files[s].fd >= 0) { ::close(files[s].fd); files[s].fd = -1; }
        }
        tokmap.clear();
        comp_hist.clear();
        for (int slot = 0; slot < 2; ++slot) {
            graph_misses[slot].clear();
            graph_rows[slot].clear();
        }
        bytes = 0;
        initialized = false;
    }

    bool pool_started = false;

    int32_t map_token(int32_t tok) const {
        if (tok < 0 || tok >= int32_t(tokmap.size())) return -1;
        return tokmap[size_t(tok)];
    }

    int shadow_find(int slot, uint64_t tag) const {
        const auto& v = shadow_tags[slot];
        uint32_t idx = uint32_t(engram_splitmix64(tag)) & cap_mask;
        const uint32_t last = max_probe[slot][idx / 8];
        for (uint32_t i = 0; i <= last; ++i) {
            uint64_t t = v[idx];
            if (t == 0ULL) return -1;
            if (t == tag) return int(idx);
            idx = (idx + 1u) & cap_mask;
        }
        return -1;
    }

    int shadow_insert(int slot, uint64_t tag) {
        auto& v = shadow_tags[slot];
        uint32_t idx = uint32_t(engram_splitmix64(tag)) & cap_mask;
        auto& last = max_probe[slot][idx / 8];
        const auto& pinned = active_tags[slot];
        for (uint32_t i = 0; i < uint32_t(cap); ++i) {
            const uint64_t old = v[idx];
            // Replacement never opens a hole in an existing probe chain.
            // Pinned includes earlier insertions in the same GPU patch.
            if (!old || (!pinned.empty() && !std::binary_search(pinned.begin(), pinned.end(), old))) {
                v[idx] = tag;
                last = std::max(last, i);
                if (!old) ++resident[slot];
                unpublished[slot] = true;
                return int(idx);
            }
            idx = (idx + 1u) & cap_mask;
        }
        std::fprintf(stderr, "[Engram] rank %d layer %d full cache, refusing to evict live rows\n",
                     rank, files[slot].layer);
        return -1;
    }

    inline void emit_hash(int slot, const int32_t t[4], uint32_t* out24) const {
        int64_t prod[4];
        for (int s = 0; s < 4; ++s) prod[s] = int64_t(t[s]) * ENGRAM_MULTIPLIERS[slot][s];
        uint64_t rolling = uint64_t(prod[0]);
        for (int ng = 0; ng < 3; ++ng) {
            rolling ^= uint64_t(prod[ng + 1]);
            for (int h = 0; h < 8; ++h) {
                int col = ng * 8 + h;
                uint32_t p = ENGRAM_PRIMES[slot][ng][h];
                out24[col] = uint32_t(rolling % uint64_t(p)) + offsets[slot][col];
            }
        }
    }

    void compute_hash_from_hist(int slot, int start_pos, int M, uint32_t* out,
                                const int32_t* hist = nullptr, int hcap = -1) const {
        if (!hist) hist = hist_ptr();
        if (hcap < 0) hcap = hist_cap;
        for (int r = 0; r < M; ++r) {
            int32_t pos = int32_t(start_pos + r);
            int32_t t[4];
            bool blocked = false;
            for (int shift = 0; shift < 4; ++shift) {
                int32_t p = pos - shift;
                int32_t c = -1;
                if (p >= 0 && p < hcap) c = hist[size_t(p)];
                blocked = blocked || (pos < shift) || (p < 0) || (c < 0);
                t[shift] = blocked ? pad_comp_id : c;
            }
            emit_hash(slot, t, out + (size_t)r * ENGRAM_HASH_COLS);
        }
    }

    void compute_hash_provisional(int slot, const int32_t* host_tokens, int start_pos, int M,
                                  uint32_t* out, const int32_t* prev3 = nullptr) const {
        for (int r = 0; r < M; ++r) {
            int32_t pos = int32_t(start_pos + r);
            int32_t t[4];
            bool blocked = false;
            for (int shift = 0; shift < 4; ++shift) {
                int32_t p = pos - shift;
                int32_t c = -1;
                if (p >= 0) {
                    if (p < start_pos) {
                        if (prev3) {
                            const int back = start_pos - p; // 1..3
                            if (back >= 1 && back <= 3) c = prev3[3 - back];
                        } else if (p < hist_cap) {
                            c = hist_ptr()[size_t(p)];
                        }
                    } else {
                        int idx = p - start_pos;
                        if (idx >= 0 && idx < M) c = map_token(host_tokens[idx]);
                    }
                }
                blocked = blocked || (pos < shift) || (p < 0) || (c < 0);
                t[shift] = blocked ? pad_comp_id : c;
            }
            emit_hash(slot, t, out + (size_t)r * ENGRAM_HASH_COLS);
        }
    }

    void compute_hash_provisional_tree(int slot, const DeviceStepState& hs, uint32_t* out) const {
        const int M = hs.rows;
        const int32_t start_pos = hs.start_pos;
        for (int r = 0; r < M; ++r) {
            int32_t pos = hs.positions[r];
            int32_t t[4];
            bool blocked = false;
            for (int shift = 0; shift < 4; ++shift) {
                int32_t p = pos - shift;
                int32_t c = -1;
                if (p >= 0) {
                    if (p < start_pos) {
                        if (p < hist_cap) c = hist_ptr()[size_t(p)];
                    } else {
                        int a = r;
                        int guard = 0;
                        while (a >= 0 && a < M && hs.positions[a] != p && guard < MAX_VERIFY_ROWS) {
                            a = hs.parent[a];
                            ++guard;
                        }
                        if (a >= 0 && a < M && hs.positions[a] == p) c = map_token(hs.tokens[a]);
                    }
                }
                blocked = blocked || (pos < shift) || (p < 0) || (c < 0);
                t[shift] = blocked ? pad_comp_id : c;
            }
            emit_hash(slot, t, out + (size_t)r * ENGRAM_HASH_COLS);
        }
    }

    void compute_hash_provisional_tree_batch(int slot,
                                             const DeviceStepState* steps,
                                             const int32_t* row_slot,
                                             const int32_t* row_local,
                                             int M_total,
                                             uint32_t* out) const {
        for (int r = 0; r < M_total; ++r) {
            const int b = row_slot[r];
            const int lr = row_local[r];
            const DeviceStepState& hs = steps[b];
            const int32_t* h = hist_ptr(b);
            const int32_t pos = hs.positions[lr];
            const int32_t start_pos = hs.start_pos;
            int32_t t[4];
            bool blocked = false;
            for (int shift = 0; shift < 4; ++shift) {
                const int32_t p = pos - shift;
                int32_t c = -1;
                if (p >= 0) {
                    if (p < start_pos) {
                        if (p < slot_hist_cap(b)) c = h[size_t(p)];
                    } else {
                        int a = lr;
                        int guard = 0;
                        while (a >= 0 && hs.positions[a] != p && guard < MAX_VERIFY_ROWS) {
                            a = hs.parent[a];
                            ++guard;
                        }
                        if (a >= 0 && hs.positions[a] == p) c = map_token(hs.tokens[a]);
                    }
                }
                blocked = blocked || (pos < shift) || (p < 0) || (c < 0);
                t[shift] = blocked ? pad_comp_id : c;
            }
            emit_hash(slot, t, out + (size_t)r * ENGRAM_HASH_COLS);
        }
    }

    // Preserve ordinary insertion below 7/8 load. Above it, pin only
    // the local working set so a refill never rereads a current hit.
    size_t resident_limit() const { return size_t(cap) - size_t(cap) / 8; }

    void invalidate_slot(int slot) {
        std::fill(shadow_tags[slot].begin(), shadow_tags[slot].end(), 0ULL);
        std::fill(max_probe[slot].begin(), max_probe[slot].end(), 0U);
        active_tags[slot].clear();
        resident[slot] = 0;
        clear_tags[slot] = true;
        unpublished[slot] = false;
    }

    bool gather_misses(int slot, const uint32_t* ids, size_t count, std::vector<uint64_t>& out) {
        const uint64_t lo = files[slot].lo, hi = files[slot].hi;
        auto gather = [&](bool all, std::vector<uint64_t>& tags) {
            tags.clear();
            for (size_t i = 0; i < count; ++i) {
                const uint64_t row = ids[i];
                if (row >= lo && row < hi && (all || shadow_find(slot, row + 1) < 0))
                    tags.push_back(row + 1);
            }
            if (tags.size() > 1) {
                std::sort(tags.begin(), tags.end());
                tags.erase(std::unique(tags.begin(), tags.end()), tags.end());
            }
        };
        auto& pinned = active_tags[slot];
        pinned.clear();
        gather(false, out);
        if (out.empty() || resident[slot] + out.size() <= resident_limit()) return true;
        gather(true, pinned);
        if (pinned.size() > resident_limit()) {
            std::fprintf(stderr, "[Engram] rank %d layer %d requires %zu local tags, limit %zu. "
                         "Increase --engram-hot-mib or reduce --prefill-chunk.\n",
                         rank, files[slot].layer, pinned.size(), resident_limit());
            pinned.clear();
            return false;
        }
        return true;
    }

    // Only the launch thread touches CUDA. The clear follows all earlier
    // lookups and precedes the bulk update or graph replay on this stream.
    cudaError_t prepare_device_tags(int slot, cudaStream_t s) {
        if (!clear_tags[slot]) return cudaSuccess;
        cudaError_t e = cudaMemsetAsync(d_tags[slot], 0, size_t(cap) * sizeof(uint64_t), s);
        if (e == cudaSuccess) clear_tags[slot] = false;
        return e;
    }

    cudaError_t publish_graph_rows(int slot, cudaStream_t s) {
        const auto& scratch_miss = graph_misses[slot];
        const auto& cold_rows = graph_rows[slot];
        const size_t n = scratch_miss.size();
        cudaError_t clear = prepare_device_tags(slot, s);
        if (clear != cudaSuccess) return clear;
        if (n == 0) {
            cudaError_t e = cudaMemsetAsync(d_patch_buf[slot], 0, sizeof(uint32_t), s);
            return e;
        }
        if (patch_pending[slot]) {
            cudaError_t e = cudaEventSynchronize(patch_ev[slot]);
            if (e != cudaSuccess) return e;
            patch_pending[slot] = false;
        }
        EngramStagingPatch* hp = h_patch_buf[slot];
        hp->count = uint32_t(n);
        for (size_t j = 0; j < n; ++j) {
            uint64_t tag = scratch_miss[j];
            int idx = shadow_insert(slot, tag);
            if (idx < 0) return cudaErrorInvalidValue;
            hp->slot_idx[j] = uint32_t(idx);
            hp->row_tag[j] = tag;
            std::memcpy(hp->fp8_data[j], cold_rows[j].data, 256);
            std::memcpy(hp->scales[j], cold_rows[j].data + 256, 8);
        }
        cudaError_t e = cudaMemcpyAsync(d_patch_buf[slot], hp, sizeof(EngramStagingPatch),
                                        cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(patch_ev[slot], s);
        if (e != cudaSuccess) return e;
        patch_pending[slot] = true;
        graph_pending[slot] = true;
        return cudaSuccess;
    }

    // A row hashes once into each of 24 disjoint prime-sized intervals.
    // Every rank checks the same worst shard of the negotiated layout.
    size_t max_local_tags(int slot, int parts, int rows) const {
        const uint64_t total = ENGRAM_NUM_ROWS[slot];
        size_t largest = 0;
        for (int r = 0; r < parts; ++r) {
            const uint64_t lo = total * r / parts, hi = total * (r + 1) / parts;
            size_t tags = 0;
            uint64_t first = 0;
            for (const auto& group : ENGRAM_PRIMES[slot]) {
                for (uint32_t prime : group) {
                    const uint64_t end = first + prime;
                    if (first < hi && end > lo)
                        tags += std::min<uint64_t>(rows, std::min(end, hi) - std::max(first, lo));
                    first = end;
                }
            }
            largest = std::max(largest, tags);
        }
        return largest;
    }

    bool init(int tp_rank, const char* packed_engram_dir, const char* tokmap_bin_path,
              int max_seq_len_in, int hot_mib, int tp_size_in, uint32_t shard_flags, int capacity,
              bool tight = false, int max_batch = 1, int batch_slot_cap = 0) {
        if (initialized) shutdown();
        if ((tp_size_in != 3 && tp_size_in != 4) || tp_rank < 0 || tp_rank >= tp_size_in) return false;
        if (!packed_engram_dir || !tokmap_bin_path) return false;
        // Standalone test clients omit the negotiated mask.
        if (shard_flags == ~0u) shard_flags = engram_layout::available(packed_engram_dir, tp_rank, tp_size_in);
        if (max_seq_len_in <= 0 || hot_mib <= 0) return false;
        rank = tp_rank;
        tp_size = tp_size_in;
        max_seq_len = max_seq_len_in;
        hist_cap0 = max_seq_len + MAX_VERIFY_ROWS + 8;
        const int small_seq = (batch_slot_cap > 0) ? std::min(max_seq_len, batch_slot_cap)
                                                   : std::min(max_seq_len, 135168);
        hist_cap1 = ((max_batch > 1) ? small_seq : max_seq_len) + MAX_VERIFY_ROWS + 8;
        hist_cap = hist_cap0;
        if (capacity < MAX_VERIFY_ROWS || capacity != prefill_plan::capacity(tp_size, capacity))
            return false;
        max_rows = capacity;
        v2_tight = tight && tp_size_in == 4;
        v2_map = aldrise_dsv41::v2_rank_map_from_env();
        sp_local_cap = (v2_tight && !v2_map.balanced)
            ? std::max(MAX_VERIFY_ROWS, v2_map.local_rows(rank, max_rows))
            : (max_rows + 3) / 4;
        saved_bytes = 0;

        int tfd = ::open(tokmap_bin_path, O_RDONLY | O_CLOEXEC);
        if (tfd < 0) {
            std::fprintf(stderr, "EngramTp3Runtime: cannot open tokmap %s\n", tokmap_bin_path);
            return false;
        }
        struct stat tst;
        if (::fstat(tfd, &tst) != 0 || tst.st_size < 8) {
            ::close(tfd);
            return false;
        }
        size_t tsize = size_t(tst.st_size);
        std::vector<uint8_t> raw(tsize);
        size_t got = 0;
        while (got < tsize) {
            ssize_t r = ::pread(tfd, raw.data() + got, tsize - got, off_t(got));
            if (r < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (r == 0) break;
            got += size_t(r);
        }
        ::close(tfd);
        if (got != tsize) return false;
        uint32_t vocab_len = 0, compressed_size = 0;
        std::memcpy(&vocab_len, raw.data(), 4);
        std::memcpy(&compressed_size, raw.data() + 4, 4);
        if (vocab_len != uint32_t(VOCAB_SIZE) || compressed_size != uint32_t(ENGRAM_COMPRESSED_V)) return false;
        if (tsize < 8u + size_t(vocab_len) * 4u) return false;
        tokmap.resize(vocab_len);
        std::memcpy(tokmap.data(), raw.data() + 8, size_t(vocab_len) * 4u);
        for (uint32_t i = 0; i < vocab_len; ++i) {
            if (tokmap[i] < 0 || uint32_t(tokmap[i]) >= compressed_size) return false;
        }
        pad_comp_id = tokmap[size_t(ENGRAM_PAD_TOKEN)];

        for (int slot = 0; slot < 2; ++slot) {
            int layer = slot == 0 ? 1 : 14;
            files[slot].layer = layer;
            const int parts = engram_layout::select(shard_flags, slot, tp_size);
            if (!parts) return false;
            columns[slot] = engram_columns(slot, parts);
            // A non-owner joins both collectives with zeros. It never
            // consumes a second copy of a shard from another checkpoint.
            if (!engram_layout::owns(rank, parts)) {
                files[slot] = SlotFile{};
                files[slot].layer = layer;
                continue;
            }
            const auto path = engram_layout::path(packed_engram_dir, slot, rank, parts);
            // Never make a per-rank fallback after agreeing on a partition.
            int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                std::fprintf(stderr, "EngramTp3Runtime: cannot open %s\n", path.c_str());
                return false;
            }
            files[slot].fd = fd;
            struct stat st;
            if (::fstat(fd, &st) != 0) return false;
            uint8_t hdr[kEngramHeaderBytes];
            size_t hg = 0;
            while (hg < size_t(kEngramHeaderBytes)) {
                ssize_t r = ::pread(fd, hdr + hg, size_t(kEngramHeaderBytes) - hg, off_t(hg));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (r == 0) return false;
                hg += size_t(r);
            }
            uint64_t f[6];
            std::memcpy(f, hdr, sizeof(f));
            uint64_t magic = f[0], hlayer = f[1], file_lo = f[2], file_hi = f[3], rows = f[4], row_bytes = f[5];
            if (magic != kEngramMagic || hlayer != uint64_t(layer) || row_bytes != uint64_t(kEngramRowBytes)) return false;
            if (rows != ENGRAM_NUM_ROWS[slot]) return false;
            uint64_t exp_denom = uint64_t(parts);
            uint64_t exp_num   = uint64_t(rank);
            uint64_t exp_lo = rows * exp_num / exp_denom;
            uint64_t exp_hi = rows * (exp_num + 1ULL) / exp_denom;
            if (file_lo != exp_lo || file_hi != exp_hi || file_hi <= file_lo || file_hi > rows) return false;
            uint64_t expected_size = uint64_t(kEngramHeaderBytes) + (file_hi - file_lo) * uint64_t(kEngramRowBytes);
            if (uint64_t(st.st_size) != expected_size) return false;
            files[slot].file_lo = file_lo;
            files[slot].lo = file_lo;
            files[slot].hi = file_hi;
            files[slot].rows = rows;
            files[slot].size = expected_size;
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        }

        uint64_t budget = uint64_t(hot_mib) * 1024ULL * 1024ULL / 2ULL;
        uint64_t maxcap = budget / uint64_t(kEngramEntryBytes);
        if (maxcap < 1024ULL) maxcap = 1024ULL;
        uint64_t c = 1ULL;
        while (c * 2ULL <= maxcap) c *= 2ULL;
        if (c > INT32_MAX) return false;
        cap = int(c);
        cap_mask = uint32_t(c - 1ULL);

        for (int slot = 0; slot < 2; ++slot) {
            const int parts = engram_layout::select(shard_flags, slot, tp_size);
            const size_t needed = max_local_tags(slot, parts, max_rows);
            if (needed > resident_limit() ||
                max_local_tags(slot, parts, MAX_VERIFY_ROWS) > EngramStagingPatch::MAX_PATCHES) {
                std::fprintf(stderr, "[Engram] TP%d layer %d needs room for %zu tags per %d-row batch, "
                             "limit %zu. Increase --engram-hot-mib or reduce --prefill-chunk.\n",
                             tp_size, files[slot].layer, needed, max_rows, resident_limit());
                return false;
            }
            shadow_tags[slot].assign(size_t(cap), 0ULL);
            max_probe[slot].assign(size_t(cap) / 8, 0);
            active_tags[slot].reserve(needed);
        }

        for (int slot = 0; slot < 2; ++slot) {
            uint32_t acc = 0u;
            for (int ng = 0; ng < 3; ++ng) {
                for (int h = 0; h < 8; ++h) {
                    int col = ng * 8 + h;
                    offsets[slot][col] = acc;
                    acc += ENGRAM_PRIMES[slot][ng][h];
                }
            }
        }

        auto ck = [](cudaError_t e, const char* what) -> bool {
            if (e != cudaSuccess) {
                std::fprintf(stderr, "EngramTp3Runtime init failed (%s): %s\n", what, cudaGetErrorString(e));
                return false;
            }
            return true;
        };
        auto alloc_dev = [&](void** p, size_t n, const char* what) -> bool {
            if (!ck(cudaMalloc(p, n), what)) return false;
            bytes += n;
            return true;
        };

        const char* fast = std::getenv("DSV41_W53_ENGRAM_FAST");
        fast_decode = fast && !std::strcmp(fast, "1") && (files[0].fd >= 0 || files[1].fd >= 0);
        size_t max_bulk = size_t(max_rows) * ENGRAM_HASH_COLS;
        for (int slot = 0; slot < 2; ++slot) {
            if (!alloc_dev(reinterpret_cast<void**>(&d_tags[slot]), size_t(cap) * sizeof(uint64_t), "d_tags")) return false;
            if (!alloc_dev(reinterpret_cast<void**>(&d_fp8[slot]), size_t(cap) * 256, "d_fp8")) return false;
            if (!alloc_dev(reinterpret_cast<void**>(&d_scales[slot]), size_t(cap) * 8, "d_scales")) return false;
            if (!ck(cudaMemset(d_tags[slot], 0, size_t(cap) * sizeof(uint64_t)), "memset tags")) return false;
            if (fast_decode) {
                if (!ck(cudaHostAlloc(&h_decode[slot], sizeof(DecodePatch), cudaHostAllocMapped), "decode patch") ||
                    !ck(cudaHostGetDevicePointer(&d_decode[slot], h_decode[slot], 0), "mapped decode patch")) return false;
                h_decode[slot]->count = 0;
            } else {
                if (!alloc_dev(reinterpret_cast<void**>(&d_patch_buf[slot]), sizeof(EngramStagingPatch), "d_patch")) return false;
                if (!ck(cudaMemset(d_patch_buf[slot], 0, sizeof(EngramStagingPatch)), "memset patch")) return false;
                if (!ck(cudaMallocHost(reinterpret_cast<void**>(&h_patch_buf[slot]), sizeof(EngramStagingPatch)), "h_patch")) return false;
                if (!ck(cudaEventCreateWithFlags(&patch_ev[slot], cudaEventDisableTiming), "patch event")) return false;
            }
            for (int b = 0; b < 2; ++b) {
                PrefetchBuf& p = pfb[slot][b];
                if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&p.h_hash), max_bulk * sizeof(uint32_t), cudaHostAllocMapped), "h_hash_slot")) return false;
                if (!ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&p.d_hash), p.h_hash, 0), "d_hash_slot")) return false;
                if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&p.h_rows), max_bulk * sizeof(ColdRow), cudaHostAllocMapped), "h_bulk_rows")) return false;
                if (!ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&p.d_rows), p.h_rows, 0), "d_bulk_rows")) return false;
                if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&p.h_slots), max_bulk * sizeof(uint32_t), cudaHostAllocMapped), "h_bulk_slots")) return false;
                if (!ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&p.d_slots), p.h_slots, 0), "d_bulk_slots")) return false;
                if (!ck(cudaEventCreateWithFlags(&p.bulk_ev, cudaEventDisableTiming), "bulk event")) return false;
                p.miss.reserve(max_bulk);
            }
        }

        size_t flat_elems = size_t(max_rows) * ENGRAM_FLAT_DIM;
        size_t wkv_elems = size_t(max_rows) * ENGRAM_WKV_OUT;
        const size_t sp_elems = size_t(sp_local_cap) * ENGRAM_FLAT_DIM;
        // Tight V2: only local SP rows (or MAX_VERIFY_ROWS for the graph path)
        // are ever written to the gathered buffer and WKV output.
        size_t global_elems = flat_elems;
        size_t wkv_out_elems = wkv_elems;
        if (v2_tight) {
            global_elems = std::max(sp_elems, size_t(MAX_VERIFY_ROWS) * ENGRAM_FLAT_DIM);
            wkv_out_elems = std::max(size_t(sp_local_cap), size_t(MAX_VERIFY_ROWS)) * ENGRAM_WKV_OUT;
            saved_bytes = (flat_elems - global_elems + wkv_elems - wkv_out_elems) * sizeof(__nv_bfloat16);
        }
        if (!alloc_dev(reinterpret_cast<void**>(&d_embed_local), flat_elems * sizeof(__nv_bfloat16), "embed_local")) return false;
        if (!alloc_dev(reinterpret_cast<void**>(&d_embed_global), global_elems * sizeof(__nv_bfloat16), "embed_global")) return false;
        if (!v2_tight) {
            for (int s = 0; s < 2; ++s) {
                if (!alloc_dev(reinterpret_cast<void**>(&d_embed_global_sp[s]),
                               sp_elems * sizeof(__nv_bfloat16), "embed_global_sp")) return false;
            }
        } else {
            saved_bytes += 2 * sp_elems * sizeof(__nv_bfloat16);
        }
        if (!ck(cudaStreamCreateWithFlags(&proj_stream, cudaStreamNonBlocking), "proj stream")) return false;
        for (int s = 0; s < 2; ++s) {
            if (!ck(cudaEventCreateWithFlags(&proj_done[s], cudaEventDisableTiming), "proj event")) return false;
            if (!ck(cudaEventCreateWithFlags(&prep_done[s], cudaEventDisableTiming), "prep event")) return false;
        }
        if (!ck(cudaEventCreateWithFlags(&prep_go, cudaEventDisableTiming), "prep go event")) return false;
        if (cudaGetDevice(&device_id) != cudaSuccess) return false;
        if (!alloc_dev(reinterpret_cast<void**>(&d_wkv_out), wkv_out_elems * sizeof(__nv_bfloat16), "wkv_out")) return false;
        if (tp_size == 4) {
            if (!alloc_dev(reinterpret_cast<void**>(&d_wkv_dec_full),
                           size_t(kWkvShardMaxM) * ENGRAM_WKV_OUT * sizeof(__nv_bfloat16),
                           "wkv_dec_full")) return false;
            if (!alloc_dev(reinterpret_cast<void**>(&d_wkv_dec_part),
                           size_t(kWkvShardMaxM) * (ENGRAM_WKV_OUT / 4) * sizeof(__nv_bfloat16),
                           "wkv_dec_part")) return false;
        }
        if (!alloc_dev(reinterpret_cast<void**>(&d_hash_ids), size_t(max_rows) * ENGRAM_HASH_COLS * sizeof(uint32_t), "hash_ids")) return false;
        if (!ck(cudaMallocHost(reinterpret_cast<void**>(&h_hash_pinned), size_t(max_rows) * ENGRAM_HASH_COLS * sizeof(uint32_t)), "h_hash")) return false;
        if (!ck(cudaEventCreateWithFlags(&hash_ev, cudaEventDisableTiming), "hash event")) return false;

        hist_slots = std::max(1, std::min(8, max_batch));
        active_hist_slot = 0;
        hist_off.assign(size_t(hist_slots) + 1, 0);
        for (int s = 0; s < hist_slots; ++s)
            hist_off[size_t(s) + 1] = hist_off[size_t(s)] + size_t(slot_hist_cap(s));
        const size_t hist_total = hist_off[size_t(hist_slots)];
        if (tp_rank == 0 && hist_slots > 1) {
            fprintf(stderr, "[dsv41-batch] Engram histories slots=%d cap[0]=%d cap[1..]=%d "
                    "total=%.2f MiB/rank\n", hist_slots, hist_cap0, hist_cap1,
                    double(hist_total * sizeof(int32_t)) / (1024.0 * 1024.0));
        }
        if (!alloc_dev(reinterpret_cast<void**>(&d_comp_hist), hist_total * sizeof(int32_t), "comp_hist")) return false;
        if (!ck(cudaMemset(d_comp_hist, 0, hist_total * sizeof(int32_t)), "memset comp_hist")) return false;
        comp_hist.assign(hist_total, 0);
        if (!ck(cudaMallocHost(reinterpret_cast<void**>(&h_comp_pinned),
                               hist_total * sizeof(int32_t)), "comp_hist pinned")) return false;
        std::memset(h_comp_pinned, 0, hist_total * sizeof(int32_t));

        if (!alloc_dev(reinterpret_cast<void**>(&d_tokmap), size_t(VOCAB_SIZE) * sizeof(int32_t), "tokmap")) return false;
        if (!ck(cudaMemcpy(d_tokmap, tokmap.data(), size_t(VOCAB_SIZE) * sizeof(int32_t), cudaMemcpyHostToDevice), "upload tokmap")) return false;

        EngramHashConsts hc_host;
        std::memset(&hc_host, 0, sizeof(hc_host));
        for (int slot = 0; slot < 2; ++slot) {
            for (int s = 0; s < 4; ++s) hc_host.mult[slot][s] = ENGRAM_MULTIPLIERS[slot][s];
            for (int ng = 0; ng < 3; ++ng) {
                for (int h = 0; h < 8; ++h) {
                    int col = ng * 8 + h;
                    hc_host.primes[slot][col] = ENGRAM_PRIMES[slot][ng][h];
                    hc_host.offsets[slot][col] = offsets[slot][col];
                }
            }
        }
        hc_host.pad_id = pad_comp_id;
        if (!alloc_dev(reinterpret_cast<void**>(&d_hash_const), sizeof(EngramHashConsts), "hash consts")) return false;
        if (!ck(cudaMemcpy(d_hash_const, &hc_host, sizeof(EngramHashConsts), cudaMemcpyHostToDevice), "upload hash consts")) return false;

        for (int slot = 0; slot < 2; ++slot) {
            graph_misses[slot].reserve(MAX_VERIFY_ROWS * ENGRAM_HASH_COLS);
            if (!fast_decode) graph_rows[slot].reserve(EngramStagingPatch::MAX_PATCHES);
        }
        const char* paired = std::getenv("DSV41_ENGRAM_PAIR");
        if (paired ? !std::strcmp(paired, "1") : fast_decode) {
            if (!graph_io.init(2048u)) graph_io.destroy();
            const char* enabled = std::getenv("DSV41_ENGRAM_DRAFT");
            if (graph_io.qd() && (!enabled || std::strcmp(enabled, "0") != 0)) {
                if (!draft_io.init(2u * ENGRAM_HASH_COLS)) draft_io.destroy();
            }
            std::fprintf(stderr, "[Engram] rank %d paired decode queue depth=%u, draft depth=%u\n",
                         rank, graph_io.qd(), draft_io.qd());
        }
        std::string keepalive_path;
        const char* keepalive = std::getenv("DSV41_ENGRAM_KEEPALIVE");
        if (keepalive && !std::strcmp(keepalive,"1")) {
            for (int slot=0; slot<2; ++slot) {
                if (files[slot].fd < 0) continue; // non-owner in a three-way layout
                const int parts = engram_layout::select(shard_flags,slot,tp_size);
                keepalive_path = engram_layout::path(packed_engram_dir,slot,rank,parts);
                break;
            }
        }
        pool.start(keepalive_path);
        pool_started = true;
        if (!ck(cudaDeviceSynchronize(), "init sync")) return false;
        if (fast_decode) {
            decode_stop = false;
            find_decode_cpus();
            decode_worker = std::thread([this] { decode_loop(); });
            std::fprintf(stderr, "[Engram] rank %d W53 async decode L1 then L14, mapped bytes=%zu\n",
                         rank, 2 * sizeof(DecodePatch));
        }
        initialized = true;
        return true;
    }

    bool prepare_slot_bulk_in(int slot, int b, const int32_t* host_tokens, int start_pos,
                              int M, bool provisional, size_t& out_n, uint64_t ticket,
                              const int32_t* prev3 = nullptr,
                              const int32_t* hist = nullptr, int hcap = -1) {
        pf_wait_turn(ticket);
        struct Guard {
            Impl* self; uint64_t ticket;
            ~Guard() { self->pf_release_turn(ticket); }
        } guard{this, ticket};
        PrefetchBuf& p = pfb[slot][b];
        if (provisional) compute_hash_provisional(slot, host_tokens, start_pos, M, p.h_hash, prev3);
        else compute_hash_from_hist(slot, start_pos, M, p.h_hash, hist, hcap);
        {
            std::lock_guard<std::mutex> lk(shadow_mu[slot]);
            if (!gather_misses(slot, p.h_hash, size_t(M) * ENGRAM_HASH_COLS, p.miss)) return false;
        }
        const size_t n = p.miss.size();
        out_n = n;
        p.n = n;
        if (n == 0) return true;
        {
            std::lock_guard<std::mutex> plk(pool_mu);
            if (!pool.run(files[slot].fd, p.miss.data(), files[slot].file_lo, p.h_rows, n))
                return false;
        }
        {
            std::lock_guard<std::mutex> lk(shadow_mu[slot]);
            for (size_t j = 0; j < n; ++j) {
                const int idx = shadow_insert(slot, p.miss[j]);
                if (idx < 0) return false;
                p.h_slots[j] = uint32_t(idx);
            }
            p.unpublished = true;
        }
        return true;
    }

    // Kept for decode/diagnostic callers: synchronous into the active buffer.
    bool prepare_slot_bulk(int slot, int start_pos, int M, size_t& out_n) {
        return prepare_slot_bulk_in(slot, active_buf[slot], nullptr, start_pos, M, false, out_n,
                                    new_pf_ticket());
    }

    void launch_prefetch_in(int slot, int b, const int32_t* host_tokens, int start_pos,
                            int M, bool provisional) {
        drain_pfb(slot, b, true);
        PrefetchBuf& p = pfb[slot][b];
        p.start = start_pos;
        p.M = M;
        p.n = 0;
        p.unpublished = false;
        const uint64_t ticket = new_pf_ticket();
        // Copy next-chunk tokens and the 3-token compressed prefix lookback
        // by value before spawning async work: callers (e.g. follower ranks
        // receiving broadcast_prefetch_tokens into a stack vector) may free
        // host_tokens or switch active_hist_slot before the ticket runs.
        std::vector<int32_t> owned_tokens;
        std::array<int32_t, 3> prev3 = {-1, -1, -1};
        if (provisional && host_tokens && M > 0) {
            owned_tokens.assign(host_tokens, host_tokens + M);
            const int32_t* h = hist_ptr();
            for (int back = 1; back <= 3; ++back) {
                const int pp = start_pos - back;
                if (pp >= 0 && pp < hist_cap) prev3[3 - back] = h[size_t(pp)];
            }
        }
        // The worker may start after another user is selected.
        const int32_t* hist = !provisional ? hist_ptr() : nullptr;
        const int hcap = hist_cap;
        p.key = !provisional ? word_key(start_pos, M)
            : text_key(start_pos, M, [&](int q) {
                  return q < start_pos ? prev3[size_t(3 - (start_pos - q))]
                                       : map_token(host_tokens[q - start_pos]);
              });
        p.fut = std::async(std::launch::async,
                           [this, slot, b, hist, hcap, owned = std::move(owned_tokens), prev3,
                            start_pos, M, provisional, ticket]() -> bool {
            size_t n = 0;
            const int32_t* tok_ptr = provisional ? owned.data() : nullptr;
            const int32_t* prev_ptr = provisional ? prev3.data() : nullptr;
            bool ok = prepare_slot_bulk_in(slot, b, tok_ptr, start_pos, M, provisional, n, ticket, prev_ptr, hist, hcap);
            pfb[slot][b].n = n;
            return ok;
        });
    }

    void launch_slot_prefetch_async(int slot, int start_pos, int M) {
        if (files[slot].fd < 0 || M <= 0 || M > max_rows) return;
        // One buffer pair serves one user. Fetching for each user here would
        // throw away the rows just fetched for the one before.
        if (packed) return;
        const uint64_t key = word_key(start_pos, M);
        const int b = active_buf[slot];
        PrefetchBuf& p = pfb[slot][b];
        if (holds(p, start_pos, M, key)) return;
        const int other = b ^ 1;
        PrefetchBuf& q = pfb[slot][other];
        if (holds(q, start_pos, M, key)) {
            drain_pfb(slot, b, true);
            active_buf[slot] = other;
            return;
        }
        drain_pfb(slot, b, true);
        launch_prefetch_in(slot, b, nullptr, start_pos, M, false);
    }

    // Chunk-ahead NVMe prefetch for chunk c+1 into each slot's inactive buffer.
    // Uses the already-updated comp_hist for prefix lookback and host tokens
    // for positions in the next chunk.
    void prefetch_next_chunk_nvme(const int32_t* next_tokens, int next_start, int next_M) {
        if (!initialized || !next_tokens || next_M <= 0 || next_M > max_rows) return;
        if (next_start < 0 || next_start + next_M > hist_cap) return;
        if (decode_active) wait_all_prefetch();
        for (int slot = 0; slot < 2; ++slot) {
            if (files[slot].fd < 0) continue;
            const int b = active_buf[slot] ^ 1;
            // Fetch again rather than keep another text's rows.
            drain_pfb(slot, b, true);
            launch_prefetch_in(slot, b, next_tokens, next_start, next_M, true);
        }
    }

    void discard_draft() {
        if (decode_active) wait_all_prefetch();
        if (draft_start >= 0) {
            (void)draft_io.drain_batches();
            draft_start = -1;
        }
    }

    void prefetch_draft(int32_t anchor, int start_pos) {
        discard_draft();
        if (!initialized || !draft_io.qd() || start_pos < 0 || start_pos >= hist_cap) return;
        // A live prefill future can mutate its shadow table. In this unusual
        // case let the ordinary verification path wait and do the entire read.
        for (int s = 0; s < 2; ++s) for (int b = 0; b < 2; ++b)
            if (pfb[s][b].fut.valid()) return;
        IoRing::ReadBatch reads[2];
        for (int slot = 0; slot < 2; ++slot) {
            uint32_t hashes[ENGRAM_HASH_COLS];
            compute_hash_provisional(slot, &anchor, start_pos, 1, hashes);
            auto* tags = draft_tags[slot];
            const auto& f = files[slot];
            int n = 0;
            for (uint64_t row : hashes)
                if (row >= f.lo && row < f.hi && shadow_find(slot, row + 1) < 0)
                    tags[n++] = row + 1;
            std::sort(tags, tags + n);
            n = int(std::unique(tags, tags + n) - tags);
            draft_count[slot] = n;
            reads[slot] = {f.fd, tags, f.file_lo, draft_rows[slot], 0, size_t(n)};
        }
        if ((draft_count[0] || draft_count[1]) && draft_io.submit_batches(reads, 2))
            draft_start = start_pos;
    }

    cudaError_t reset() {
        if (!initialized) return cudaErrorNotReady;
        discard_draft();
        wait_all_prefetch();
        if (hash_pending) {
            cudaError_t e = cudaEventSynchronize(hash_ev);
            if (e != cudaSuccess) return e;
            hash_pending = false;
        }
        for (int slot = 0; slot < 2; ++slot) {
            if (patch_pending[slot]) {
                cudaError_t e = cudaEventSynchronize(patch_ev[slot]);
                if (e != cudaSuccess) return e;
                patch_pending[slot] = false;
            }
            for (int b = 0; b < 2; ++b) {
                PrefetchBuf& p = pfb[slot][b];
                if (p.bulk_pending) {
                    cudaError_t e = p.bulk_ev ? cudaEventSynchronize(p.bulk_ev) : cudaSuccess;
                    if (e != cudaSuccess) return e;
                    p.bulk_pending = false;
                }
            }
        }
        // Keep the 1.5 GiB GPU Engram hot cache (shadow_tags + d_tags/d_fp8/d_scales)
        // persistent across requests: Engram table rows are immutable static weights!
        return cudaSuccess;
    }

    cudaError_t record_tokens(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s) {
        if (!initialized) return cudaErrorNotReady;
        if (M <= 0) return cudaSuccess;
        if (!host_tokens || M > max_rows) return cudaErrorInvalidValue;
        if (start_pos < 0 || start_pos + M > hist_cap) return cudaErrorInvalidValue;
        if (decode_active) wait_all_prefetch();
        int32_t* hcur = hist_ptr();
        int32_t* hpin = h_pin_ptr_mut(active_hist_slot);
        for (int i = 0; i < M; ++i) {
            int32_t cid = map_token(host_tokens[i]);
            hcur[size_t(start_pos + i)] = cid;
            if (hpin) hpin[size_t(start_pos + i)] = cid;
        }
        const int32_t* src = hpin ? (hpin + start_pos) : (hcur + start_pos);
        cudaError_t e = cudaMemcpyAsync(d_hist_ptr() + start_pos, src,
                                        size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return e;
        // With several users in one step, each one's rows are read when its turn
        // comes: prepare_sp_local() finds no match and takes the direct path.
        if (packed) return e;
        const uint64_t key = word_key(start_pos, M);
        // Swap in a completed chunk-ahead prefetch for both slots, or launch
        // the current-chunk prefetches (slot 0 = L1, slot 1 = L14) together.
        for (int slot = 0; slot < 2; ++slot) {
            int match = -1;
            for (int b = 0; b < 2; ++b) {
                PrefetchBuf& p = pfb[slot][b];
                if (holds(p, start_pos, M, key)) { match = b; break; }
            }
            if (match >= 0) {
                if (match != active_buf[slot]) {
                    drain_pfb(slot, active_buf[slot], true);
                    active_buf[slot] = match;
                }
            } else {
                const int keep = active_buf[slot];
                drain_pfb(slot, keep ^ 1, true);
                drain_pfb(slot, keep, true);
                launch_prefetch_in(slot, keep, nullptr, start_pos, M, false);
                active_buf[slot] = keep;
            }
        }
        return e;
    }

    // P3: engram lookup + legacy RDMA reduce-scatter only (no wkv GEMM).
    // Runs on the dedicated proj_stream, typically from the async CPU worker.
    cudaError_t phase_a_sp(int slot, Tp3RdmaComm& comm, int start_pos, int M, int sp_rows,
                           cudaStream_t s) {
        if (!initialized) return cudaErrorNotReady;
        if (M <= 0 || sp_rows < 0) return cudaErrorInvalidValue;
        if (slot < 0 || slot > 1) return cudaErrorInvalidValue;
        if (M > max_rows) return cudaErrorInvalidValue;
        if (start_pos < 0 || start_pos + M > hist_cap) return cudaErrorInvalidValue;
        if (sp_rows > sp_limit(M)) return cudaErrorInvalidValue;
        size_t n_miss = 0;
        const int abuf = active_buf[slot];
        PrefetchBuf& pb = pfb[slot][abuf];
        if (holds(pb, start_pos, M, word_key(start_pos, M))) {
            const bool ok = pb.fut.get();
            pb.fut = std::future<bool>();
            if (!ok) return cudaErrorUnknown;
            n_miss = pb.n;
        } else {
            wait_slot_prefetch(slot);
            active_buf[slot] = abuf;
            if (!prepare_slot_bulk(slot, start_pos, M, n_miss)) return cudaErrorUnknown;
        }
        cudaError_t e = prepare_device_tags(slot, s);
        if (e != cudaSuccess) return e;
        if (n_miss > 0) {
            engram_apply_bulk_patch_kernel<<<uint32_t(n_miss), 32, 0, s>>>(
                pb.d_rows, pb.d_slots, uint32_t(n_miss),
                d_tags[slot], d_fp8[slot], d_scales[slot]);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        engram_lookup_dequant_kernel<<<M * ENGRAM_HASH_COLS, 64, 0, s>>>(
            pb.d_hash, d_tags[slot], d_fp8[slot], d_scales[slot], cap_mask,
            uint32_t(files[slot].lo), uint32_t(files[slot].hi), M, d_embed_local);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(pb.bulk_ev, s);
        if (e != cudaSuccess) return e;
        pb.bulk_pending = true;
        pb.unpublished = false;
        unpublished[slot] = pfb[slot][abuf ^ 1].unpublished;
        if (slot == 0) {
            // Start L14 SSD prefetch while slot0's GPU lookup / RS runs.
            launch_slot_prefetch_async(1, start_pos, M);
        }
        if (sp_rows == 0) return cudaSuccess;
        return comm.reduce_scatter_bf16(d_embed_local, d_embed_global_sp[slot],
                                        M, ENGRAM_FLAT_DIM, s);
    }

    // W6 split prepare: same token-patch + lookup/dequant as forward_prefill
    // into d_embed_local, with no RDMA and no d_embed_global write.
    cudaError_t prepare_sp_local(int slot, int start_pos, int M, cudaStream_t s) {
        if (!initialized) return cudaErrorNotReady;
        if (M <= 0) return cudaSuccess;
        if (slot < 0 || slot > 1) return cudaErrorInvalidValue;
        if (M > max_rows) return cudaErrorInvalidValue;
        if (start_pos < 0 || start_pos + M > hist_cap) return cudaErrorInvalidValue;
        size_t n_miss = 0;
        const int abuf = active_buf[slot];
        PrefetchBuf& pb = pfb[slot][abuf];
        if (holds(pb, start_pos, M, word_key(start_pos, M))) {
            const bool ok = pb.fut.get();
            pb.fut = std::future<bool>();
            if (!ok) return cudaErrorUnknown;
            n_miss = pb.n;
        } else {
            wait_slot_prefetch(slot);
            active_buf[slot] = abuf;
            if (!prepare_slot_bulk(slot, start_pos, M, n_miss)) return cudaErrorUnknown;
        }
        cudaError_t e = prepare_device_tags(slot, s);
        if (e != cudaSuccess) return e;
        if (n_miss > 0) {
            engram_apply_bulk_patch_kernel<<<uint32_t(n_miss), 32, 0, s>>>(
                pb.d_rows, pb.d_slots, uint32_t(n_miss),
                d_tags[slot], d_fp8[slot], d_scales[slot]);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        engram_lookup_dequant_kernel<<<M * ENGRAM_HASH_COLS, 64, 0, s>>>(
            pb.d_hash, d_tags[slot], d_fp8[slot], d_scales[slot], cap_mask,
            uint32_t(files[slot].lo), uint32_t(files[slot].hi), M, d_embed_local);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(pb.bulk_ev, s);
        if (e != cudaSuccess) return e;
        pb.bulk_pending = true;
        pb.unpublished = false;
        unpublished[slot] = pfb[slot][abuf ^ 1].unpublished;
        if (slot == 0) launch_slot_prefetch_async(1, start_pos, M);
        return cudaSuccess;
    }

    bool kick_prepare_sp_async(int slot, int start_pos, int M, cudaStream_t main_s) {
        if (!initialized || slot < 0 || slot > 1 || M <= 0 || M > max_rows) return false;
        if (start_pos < 0 || start_pos + M > hist_cap) return false;
        // Join any prior worker before reusing the shared go event / stream.
        for (int q = 0; q < 2; ++q) {
            if (prep_fut[q].valid()) {
                try { prep_fut[q].get(); } catch (...) {}
            }
        }
        if (prep_go && main_s) {
            cudaError_t re = cudaEventRecord(prep_go, main_s);
            if (re != cudaSuccess) return false;
        }
        prep_ready[slot].store(false, std::memory_order_release);
        prep_err[slot] = cudaSuccess;
        prep_armed[slot] = true;
        prep_fut[slot] = std::async(std::launch::async, [this, slot, start_pos, M, main_s]() {
            (void)cudaSetDevice(device_id);
            if (prep_go && main_s) (void)cudaStreamWaitEvent(proj_stream, prep_go, 0);
            cudaError_t e = prepare_sp_local(slot, start_pos, M, proj_stream);
            prep_err[slot] = e;
            cudaError_t er = cudaEventRecord(prep_done[slot], proj_stream);
            if (er != cudaSuccess && prep_err[slot] == cudaSuccess) prep_err[slot] = er;
            prep_ready[slot].store(true, std::memory_order_release);
        });
        return true;
    }

    cudaError_t wait_prepare_sp(int slot, cudaStream_t consumer_s) {
        if (!initialized || slot < 0 || slot > 1) return cudaErrorInvalidValue;
        if (!prep_armed[slot]) return cudaErrorInvalidValue;
        while (!prep_ready[slot].load(std::memory_order_acquire))
            std::this_thread::yield();
        if (prep_err[slot] != cudaSuccess) return prep_err[slot];
        return cudaStreamWaitEvent(consumer_s, prep_done[slot], 0);
    }

    cudaError_t reduce_scatter_sp(int slot, Tp3RdmaComm& comm, int M, int local,
                                  cudaStream_t s, dsv41_v2::Ring* v2_ring) {
        if (!initialized) return cudaErrorNotReady;
        if (slot < 0 || slot > 1 || M <= 0 || M > max_rows ||
            local < 0 || local > sp_limit(M)) return cudaErrorInvalidValue;
        if (v2_ring) {
            v2_ring->reduce_scatter_engram(d_embed_local, d_embed_global, M, ENGRAM_FLAT_DIM, s);
            return cudaGetLastError();
        }
        return comm.reduce_scatter_bf16(d_embed_local, d_embed_global, M, ENGRAM_FLAT_DIM, s);
    }

    cudaError_t forward_prefill(int slot, const LayerEngramWeights& weights,
                                Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                int start_pos, int M, __nv_bfloat16* h_stream, cudaStream_t s,
                                int sp_rows = -1, dsv41_v2::Ring* v2_ring = nullptr) {
        if (!initialized) return cudaErrorNotReady;
        if (M <= 0) return cudaSuccess;
        if (slot < 0 || slot > 1) return cudaErrorInvalidValue;
        if (M > max_rows) return cudaErrorInvalidValue;
        if (start_pos < 0 || start_pos + M > hist_cap) return cudaErrorInvalidValue;
        if (!weights.q_weight || !weights.k_weight || (!h_stream && sp_rows < 0)) return cudaErrorInvalidValue;

        cudaError_t e = prepare_sp_local(slot, start_pos, M, s);
        if (e != cudaSuccess) return e;
        if (sp_rows >= 0) {
            e = reduce_scatter_sp(slot, comm, M, sp_rows, s, v2_ring);
            if (e != cudaSuccess) return e;
            if (sp_rows == 0) return cudaSuccess;
            return fp8_ws.gemm_bf16_out(d_embed_global, weights.wkv, d_wkv_out, sp_rows, s);
        }
        e = comm.allreduce_bf16(d_embed_local, d_embed_global, M * ENGRAM_FLAT_DIM, s);
        if (e != cudaSuccess) return e;
        e = fp8_ws.gemm_bf16_out(d_embed_global, weights.wkv, d_wkv_out, M, s);
        if (e != cudaSuccess) return e;
        if(checkpoint_prefill) {
            auto launch=[&](auto block) {
                constexpr int n=decltype(block)::value;
                checkpoint_gate<n><<<M*4,n,0,s>>>(h_stream,d_wkv_out,weights.q_weight,weights.k_weight,M);
            };
            if(M>=4) launch(std::integral_constant<int,32>{});
            else if(M>=2) launch(std::integral_constant<int,64>{});
            else launch(std::integral_constant<int,128>{});
        } else engram_gate_kernel<<<M * 4, 256, 0, s>>>(h_stream, d_wkv_out, weights.q_weight, weights.k_weight, M);
        return cudaGetLastError();
    }

    ColdRow* decode_rows(int slot) {
        return fast_decode ? h_decode[slot]->rows : graph_rows[slot].data();
    }

    bool read_graph_rows(int first, int end_slot, bool& reuse) {
        // Each matched tag splits at most one contiguous read into two.
        IoRing::ReadBatch reads[2 * (ENGRAM_HASH_COLS + 1)];
        struct Copy { int slot, src; size_t dst; };
        Copy copies[2 * ENGRAM_HASH_COLS];
        int nr = 0, nc = 0;
        size_t count = 0;
        for (int slot = first; slot < end_slot; ++slot) {
            const auto& tags = graph_misses[slot];
            size_t base = 0;
            auto append = [&](size_t end) {
                if (end > base) {
                    reads[nr++] = {files[slot].fd, tags.data(), files[slot].file_lo,
                                   decode_rows(slot), base, end - base};
                    count += end - base;
                }
            };
            if (reuse) {
                size_t j = 0;
                for (int k = 0; k < draft_count[slot]; ++k) {
                    const uint64_t tag = draft_tags[slot][k];
                    while (j < tags.size() && tags[j] < tag) ++j;
                    if (j == tags.size()) break;
                    if (tags[j] != tag) continue;
                    append(j);
                    copies[nc++] = {slot, k, j};
                    base = ++j;
                }
            }
            append(tags.size());
        }
        // Keep new branch reads independent of any still-pending anchor I/O.
        bool ready = !count;
        if (count && count <= graph_io.qd()) {
            ready = graph_io.read_batches(reads, nr);
            if (!ready) {
                std::fprintf(stderr, "[Engram] paired read failed, retrying with the worker pool\n");
                graph_io.destroy();
            }
        }
        if (draft_start >= 0) {
            if (!draft_io.drain_batches()) {
                reuse = false; // neither slot may rely on a failed paired draft
                if (nc) ready = false;
            }
            draft_start = -1;
        }
        if (ready) {
            for (int i = 0; i < nc; ++i) {
                const Copy& c = copies[i];
                decode_rows(c.slot)[c.dst] = draft_rows[c.slot][c.src];
            }
        } else {
            // A failed prefetch, partial submit or CQ error invalidates the
            // entire batch. Reread the original lists before publishing.
            for (int slot = first; slot < end_slot; ++slot) {
                const auto& tags = graph_misses[slot];
                if (!tags.empty()) {
                    std::lock_guard<std::mutex> plk(pool_mu);
                    if (!pool.run(files[slot].fd, tags.data(), files[slot].file_lo,
                                  decode_rows(slot), tags.size())) return false;
                }
            }
        }
        return true;
    }

    // Waking the other (idle) CPU cluster can add ~400 us on GB10.
    // Cache topology once. Respect inherited affinity and both poller CPUs.
    void find_decode_cpus() {
        decode_clusters.clear();
        decode_cluster = -1;
        cpu_set_t allowed;
        if (sched_getaffinity(0, sizeof(allowed), &allowed)) return;
        const char* ring = std::getenv("DSV41_V2_RDMA_CPU");
        const char* legacy = std::getenv("DSV41_RDMA_POLLER_CPU");
        const int ring_cpu = ring ? std::atoi(ring) : 19;
        const int legacy_cpu = legacy ? std::atoi(legacy) : 5;
        auto read_attr = [](int cpu, const char* attr) {
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/%s", cpu, attr);
            FILE* f = std::fopen(path, "r");
            if (!f) return -1;
            int value;
            int ok = std::fscanf(f, "%d", &value);
            std::fclose(f);
            return ok == 1 ? value : -1;
        };
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &allowed)) continue;
            int id = read_attr(c, "topology/cluster_id");
            int freq = read_attr(c, "cpufreq/cpuinfo_max_freq");
            if (id < 0 || freq <= 0) { decode_clusters.clear(); return; }
            auto it = std::find_if(decode_clusters.begin(), decode_clusters.end(),
                                   [id](const CpuCluster& g) { return g.id == id; });
            if (it == decode_clusters.end()) {
                decode_clusters.push_back(CpuCluster{id});
                it = decode_clusters.end() - 1;
            }
            CPU_SET(c, &it->allowed);
            if (unsigned(freq) > it->peak) { CPU_ZERO(&it->preferred); it->peak = unsigned(freq); }
            if (unsigned(freq) == it->peak && c != ring_cpu && c != legacy_cpu) CPU_SET(c, &it->preferred);
        }
    }

    // One job in flight. The worker never touches CUDA, token/history
    // pointers, or the shadow cache. Prioritize L1 on the shared NVMe drive.
    void decode_loop() {
        std::unique_lock<std::mutex> lock(decode_mu);
        for (;;) {
            decode_cv.wait(lock, [this] { return decode_busy || decode_stop; });
            if (decode_stop) return;
            bool reuse = decode_reuse;
            lock.unlock();
            for (int slot = 0; slot < 2; ++slot) {
                bool ok = read_graph_rows(slot, slot + 1, reuse);
                if (graph_misses[slot].empty()) continue; // already published by the launch thread
                if (!ok) std::fprintf(stderr, "[Engram] rank %d layer %d decode read and retry failed\n",
                                      rank, files[slot].layer);
                uint32_t n = ok ? uint32_t(graph_misses[slot].size()) : DecodePatch::failed;
                __atomic_store_n(&h_decode[slot]->count, n, __ATOMIC_RELEASE);
            }
            lock.lock();
            decode_busy = false;
            decode_cv.notify_one();
        }
    }

    bool queue_decode(bool reuse, cudaStream_t s) {
        for (int slot = 0; slot < 2; ++slot) {
            if (prepare_device_tags(slot, s) != cudaSuccess) return false;
            const auto& tags = graph_misses[slot];
            for (size_t j = 0; j < tags.size(); ++j) {
                int idx = shadow_insert(slot, tags[j]);
                if (idx < 0) return false;
                h_decode[slot]->slots[j] = uint32_t(idx);
            }
            graph_pending[slot] = !tags.empty();
        }
        decode_stream = s;
        decode_active = true;
        for (int slot = 0; slot < 2; ++slot)
            __atomic_store_n(&h_decode[slot]->count, graph_pending[slot] ? DecodePatch::pending : 0u,
                             __ATOMIC_RELEASE);
        if (!graph_pending[0] && !graph_pending[1] && draft_start < 0) return true;
        const int cpu = sched_getcpu();
        for (const auto& g : decode_clusters) {
            if (cpu >= 0 && CPU_ISSET(cpu, &g.allowed) && decode_cluster != g.id && CPU_COUNT(&g.preferred) >= 2) {
                if (!pthread_setaffinity_np(decode_worker.native_handle(), sizeof(g.preferred), &g.preferred))
                    decode_cluster = g.id;
                break;
            }
        }
        {
            std::lock_guard<std::mutex> lock(decode_mu);
            decode_reuse = reuse;
            decode_busy = true;
        }
        decode_cv.notify_one();
        return true;
    }

    template<class Hash>
    bool prepare_graph_rows(int start_pos, int M, cudaStream_t s, Hash hash) {
        if (!initialized || M < 0 || M > MAX_VERIFY_ROWS ||
            start_pos < 0 || start_pos > hist_cap - M) return false;
        wait_all_prefetch();
        if (M == 0) {
            discard_draft();
            for (int slot = 0; slot < 2; ++slot) {
                if (fast_decode) __atomic_store_n(&h_decode[slot]->count, 0u, __ATOMIC_RELEASE);
                else if (cudaMemsetAsync(d_patch_buf[slot], 0, sizeof(uint32_t), s) != cudaSuccess) return false;
            }
            return true;
        }
        // Build the exact verification miss lists even if prefetch succeeded.
        for (int slot = 0; slot < 2; ++slot) {
            auto& tags = graph_misses[slot];
            uint32_t hashes[MAX_VERIFY_ROWS * ENGRAM_HASH_COLS];
            hash(slot, hashes);
            if (!gather_misses(slot, hashes, size_t(M) * ENGRAM_HASH_COLS, tags) ||
                tags.size() > size_t(EngramStagingPatch::MAX_PATCHES)) return false;
            if (!fast_decode) graph_rows[slot].resize(tags.size());
        }
        bool reuse = draft_start == start_pos;
        if (fast_decode) return queue_decode(reuse, s);
        if (!read_graph_rows(0, 2, reuse)) return false;
        for (int slot = 0; slot < 2; ++slot)
            if (publish_graph_rows(slot, s) != cudaSuccess) return false;
        return true;
    }

    bool prepare_patch_tree(const DeviceStepState& hs, cudaStream_t s) {
        if (!initialized || hs.start_pos > hist_cap - MAX_VERIFY_ROWS) return false;
        return prepare_graph_rows(hs.start_pos, hs.rows, s, [&](int slot, uint32_t* hashes) {
            compute_hash_provisional_tree(slot, hs, hashes);
        });
    }

    bool prepare_patch_batch(const DeviceStepState* steps, const int32_t* row_slot,
                             const int32_t* row_local, int total_rows, cudaStream_t s) {
        if (!initialized || total_rows < 0 || total_rows > MAX_VERIFY_ROWS || !steps ||
            !row_slot || !row_local) return false;
        discard_draft();
        return prepare_graph_rows(0, total_rows, s, [&](int slot, uint32_t* hashes) {
            compute_hash_provisional_tree_batch(slot, steps, row_slot, row_local,
                                                total_rows, hashes);
        });
    }

    static inline int compact_max_m() {
        static const int v = [] {
            const char* e = std::getenv("DSV41_W69_ENG_COMPACT_MAX_M");
            if (e && *e) {
                int x = std::atoi(e);
                return x < 16 ? 16 : (x > kWkvShardMaxM ? kWkvShardMaxM : x);
            }
            return 64;
        }();
        return v;
    }

    bool compact_decode(int m) const {
        return tp_size == 4 && v2_ring && m <= compact_max_m() && engram_gpu_fast();
    }

    cudaError_t lookup_graph_rows(int slot, const DeviceStepState* steps_dev, int M, cudaStream_t s,
                                  const int32_t* row_slot_dev = nullptr, const int32_t* row_local_dev = nullptr) {
        if (fast_decode) {
            engram_wait_decode_patch<<<1, 1, 0, s>>>(d_decode[slot]);
            engram_apply_decode_patch<<<64, 32, 0, s>>>(
                d_decode[slot], d_tags[slot], d_fp8[slot], d_scales[slot]);
        } else {
            engram_apply_patch_kernel<<<EngramStagingPatch::MAX_PATCHES, 64, 0, s>>>(
                d_patch_buf[slot], d_tags[slot], d_fp8[slot], d_scales[slot]);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        if (row_slot_dev) {
            engram_hash_batch_kernel<<<M, 32, 0, s>>>(
                steps_dev, row_slot_dev, row_local_dev, d_comp_hist, hist_cap0, hist_cap1,
                d_tokmap, d_hash_const, slot, M, d_hash_ids);
        } else {
            engram_hash_kernel<<<M, 32, 0, s>>>(
                steps_dev, d_hist_ptr(), d_tokmap, d_hash_const, slot, M, d_hash_ids);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        if (compact_decode(M)) {
            engram_lookup_tx<<<M * columns[slot].pitch, 32, 0, s>>>(
                d_hash_ids, d_tags[slot], d_fp8[slot], d_scales[slot], cap_mask,
                uint32_t(files[slot].lo), uint32_t(files[slot].hi), columns[slot], rank,
                static_cast<uint4*>(v2_ring->tx_mr()));
            return cudaGetLastError();
        }
        engram_lookup_dequant_kernel<<<M * ENGRAM_HASH_COLS, 64, 0, s>>>(
            d_hash_ids, d_tags[slot], d_fp8[slot], d_scales[slot], cap_mask,
            uint32_t(files[slot].lo), uint32_t(files[slot].hi), M, d_embed_local);
        return cudaGetLastError();
    }

    cudaError_t forward_graph_batch(int slot, const LayerEngramWeights& weights,
                                    Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                    const DeviceStepState* steps_dev,
                                    const int32_t* row_slot_dev, const int32_t* row_local_dev,
                                    int M_total, __nv_bfloat16* h_stream, cudaStream_t s) {
        if (!initialized) return cudaErrorNotReady;
        if (M_total <= 0) return cudaSuccess;
        if (slot < 0 || slot > 1) return cudaErrorInvalidValue;
        if (M_total > MAX_VERIFY_ROWS) return cudaErrorInvalidValue;
        if (!weights.q_weight || !weights.k_weight || !h_stream || !row_slot_dev || !row_local_dev || !steps_dev)
            return cudaErrorInvalidValue;
        cudaError_t e = lookup_graph_rows(slot, steps_dev, M_total, s, row_slot_dev, row_local_dev);
        if (e != cudaSuccess) return e;
        if (v2_ring) {
            try {
                if (compact_decode(M_total)) {
                    e = engram_gather<false>(*v2_ring, rank, columns[slot], M_total,
                                             v2_ring->tx_mr(), d_embed_global, s);
                } else {
                    v2_ring->allreduce_bf16_n(d_embed_local, d_embed_global, M_total, ENGRAM_FLAT_DIM, s);
                    e = cudaGetLastError();
                }
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] engram batch allreduce: %s\n", ex.what());
                e = cudaErrorUnknown;
            }
        } else {
            e = comm.allreduce_bf16(d_embed_local, d_embed_global, M_total * ENGRAM_FLAT_DIM, s);
        }
        if (e != cudaSuccess) return e;
        const bool tp4_shard = tp_size == 4 && v2_ring && engram_tp4_shard_enabled() &&
                               M_total <= kWkvShardMaxM && weights.wkv.weight && weights.wkv.scale &&
                               weights.wkv.rows == ENGRAM_WKV_OUT &&
                               weights.wkv.cols == ENGRAM_FLAT_DIM &&
                               weights.wkv.ld == 0 && weights.wkv.ld_scale == 0 &&
                               d_wkv_dec_full && d_wkv_dec_part;
        if (tp4_shard) {
            constexpr int SHARD = ENGRAM_WKV_OUT / 4;
            const int row_off = rank * SHARD;
            Fp8Block32Mat sh = weights.wkv;
            sh.rows = SHARD;
            sh.weight = weights.wkv.weight + (size_t)row_off * ENGRAM_FLAT_DIM;
            sh.scale = weights.wkv.scale + (size_t)(row_off / 32) * (ENGRAM_FLAT_DIM / 32);
            e = fp8_ws.gemm_bf16_out(d_embed_global, sh, d_wkv_dec_part, M_total, s);
            if (e != cudaSuccess) return e;
            try {
                if (compact_decode(M_total)) {
                    e = engram_gather<true>(*v2_ring, rank, {}, M_total, d_wkv_dec_part, d_wkv_out, s);
                } else {
                    const int chunks = M_total * (ENGRAM_WKV_OUT / 8);
                    engram_wkv_shard_pack<<<(chunks + 255) / 256, 256, 0, s>>>(
                        d_wkv_dec_part, d_wkv_dec_full, M_total, row_off);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) return e;
                    v2_ring->allreduce_bf16_n(d_wkv_dec_full, d_wkv_out, M_total, ENGRAM_WKV_OUT, s);
                    e = cudaGetLastError();
                }
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] engram batch wkv allreduce: %s\n", ex.what());
                e = cudaErrorUnknown;
            }
            if (e != cudaSuccess) return e;
        } else {
            e = fp8_ws.gemm_bf16_out(d_embed_global, weights.wkv, d_wkv_out, M_total, s);
            if (e != cudaSuccess) return e;
        }
        auto gate = engram_gpu_fast() && M_total <= compact_max_m() ? engram_gate_small : engram_gate_kernel;
        gate<<<M_total * 4, 256, 0, s>>>(h_stream, d_wkv_out,
                                                       weights.q_weight, weights.k_weight, M_total);
        return cudaGetLastError();
    }

    bool prepare_patch(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s) {
        if (M > 0 && !host_tokens) return false;
        return prepare_graph_rows(start_pos, M, s, [&](int slot, uint32_t* hashes) {
            compute_hash_provisional(slot, host_tokens, start_pos, M, hashes);
        });
    }

    void commit_tokens(const int32_t* accepted_tokens, int start_pos, int accepted_count,
                       cudaStream_t s = 0) {
        if (!initialized || accepted_count <= 0 || !accepted_tokens) return;
        if (start_pos < 0 || start_pos + accepted_count > hist_cap) return;
        // Verification is synchronized before the engine commits. All
        // staged rows are immutable cache values, including rejected paths.
        finish_decode(true);
        for (int slot = 0; slot < 2; ++slot) {
            if (graph_pending[slot]) {
                unpublished[slot] = false;
                graph_pending[slot] = false;
            }
        }
        int32_t* hcur = hist_ptr();
        int32_t* hpin = h_pin_ptr_mut(active_hist_slot);
        for (int i = 0; i < accepted_count; ++i) {
            int32_t cid = map_token(accepted_tokens[i]);
            hcur[size_t(start_pos + i)] = cid;
            if (hpin) hpin[size_t(start_pos + i)] = cid;
        }
        const int32_t* src = hpin ? (hpin + start_pos) : (hcur + start_pos);
        cudaMemcpyAsync(d_hist_ptr() + start_pos, src,
                        size_t(accepted_count) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, s);
    }

    cudaError_t forward_graph(int slot, const LayerEngramWeights& weights,
                              Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                              const DeviceStepState* d_step, int M_graph,
                              __nv_bfloat16* h_stream, cudaStream_t s) {
        if (!initialized) return cudaErrorNotReady;
        if (M_graph <= 0) return cudaSuccess;
        if (slot < 0 || slot > 1) return cudaErrorInvalidValue;
        if (M_graph > MAX_VERIFY_ROWS) return cudaErrorInvalidValue;
        if (!weights.q_weight || !weights.k_weight || !h_stream || !d_step) return cudaErrorInvalidValue;
        cudaError_t e = lookup_graph_rows(slot, d_step, M_graph, s);
        if (e != cudaSuccess) return e;
        if (v2_ring) {
            try {
                if (compact_decode(M_graph)) {
                    e = engram_gather<false>(*v2_ring, rank, columns[slot], M_graph,
                                             v2_ring->tx_mr(), d_embed_global, s);
                } else {
                    v2_ring->allreduce_bf16_n(d_embed_local, d_embed_global, M_graph, ENGRAM_FLAT_DIM, s);
                    e = cudaGetLastError();
                }
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] engram allreduce: %s\n", ex.what());
                e = cudaErrorUnknown;
            }
        } else {
            e = comm.allreduce_bf16(d_embed_local, d_embed_global, M_graph * ENGRAM_FLAT_DIM, s);
        }
        if (e != cudaSuccess) return e;
        const bool tp4_shard = tp_size == 4 && v2_ring && engram_tp4_shard_enabled() &&
                               M_graph <= kWkvShardMaxM && weights.wkv.weight && weights.wkv.scale &&
                               weights.wkv.rows == ENGRAM_WKV_OUT &&
                               weights.wkv.cols == ENGRAM_FLAT_DIM &&
                               weights.wkv.ld == 0 && weights.wkv.ld_scale == 0 &&
                               d_wkv_dec_full && d_wkv_dec_part;
        if (tp4_shard) {
            constexpr int SHARD = ENGRAM_WKV_OUT / 4; // 6400 rows/rank
            const int row_off = rank * SHARD;
            Fp8Block32Mat sh = weights.wkv;
            sh.rows = SHARD;
            sh.weight = weights.wkv.weight + (size_t)row_off * ENGRAM_FLAT_DIM;
            sh.scale = weights.wkv.scale + (size_t)(row_off / 32) * (ENGRAM_FLAT_DIM / 32);
            e = fp8_ws.gemm_bf16_out(d_embed_global, sh, d_wkv_dec_part, M_graph, s);
            if (e != cudaSuccess) return e;
            try {
                if (compact_decode(M_graph)) {
                    e = engram_gather<true>(*v2_ring, rank, {}, M_graph, d_wkv_dec_part, d_wkv_out, s);
                } else {
                    const int chunks = M_graph * (ENGRAM_WKV_OUT / 8);
                    engram_wkv_shard_pack<<<(chunks + 255) / 256, 256, 0, s>>>(
                        d_wkv_dec_part, d_wkv_dec_full, M_graph, row_off);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) return e;
                    v2_ring->allreduce_bf16_n(d_wkv_dec_full, d_wkv_out, M_graph, ENGRAM_WKV_OUT, s);
                    e = cudaGetLastError();
                }
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-v2] engram wkv allreduce: %s\n", ex.what());
                e = cudaErrorUnknown;
            }
            if (e != cudaSuccess) return e;
        } else {
            e = fp8_ws.gemm_bf16_out(d_embed_global, weights.wkv, d_wkv_out, M_graph, s);
            if (e != cudaSuccess) return e;
        }
        auto gate = engram_gpu_fast() && M_graph <= compact_max_m() ? engram_gate_small : engram_gate_kernel;
        gate<<<M_graph * 4, 256, 0, s>>>(h_stream, d_wkv_out, weights.q_weight, weights.k_weight, M_graph);
        return cudaGetLastError();
    }
};

EngramTp3Runtime::EngramTp3Runtime() : impl_(new Impl()) {}
EngramTp3Runtime::~EngramTp3Runtime() {
    if (impl_) {
        impl_->shutdown();
        delete impl_;
        impl_ = nullptr;
    }
}

bool EngramTp3Runtime::init(int tp_rank, const char* packed_engram_dir, const char* tokmap_bin_path,
                            int max_seq_len, int hot_mib, int tp_size, uint32_t shard_flags, int max_rows,
                            bool v2_tight, int max_batch, int batch_slot_cap) {
    if (!impl_) impl_ = new Impl();
    bool ok = impl_->init(tp_rank, packed_engram_dir, tokmap_bin_path, max_seq_len, hot_mib, tp_size, shard_flags, max_rows, v2_tight, max_batch, batch_slot_cap);
    bytes_ = impl_->bytes;
    saved_ = impl_->saved_bytes;
    return ok;
}

void EngramTp3Runtime::shutdown() {
    if (impl_) {
        impl_->shutdown();
        bytes_ = 0;
    }
}

void EngramTp3Runtime::reset() {
    if (impl_) impl_->reset();
}

bool EngramTp3Runtime::prefix_export(std::vector<int32_t>& out, int length) const {
    if (!impl_ || length < 0 || length > impl_->hist_cap)
        return false;
    const int32_t* h = impl_->hist_ptr();
    out.assign(h, h + length);
    return true;
}

cudaError_t EngramTp3Runtime::prefix_import(const std::vector<int32_t>& src, int length,
                                            cudaStream_t s) {
    if (!impl_) return cudaErrorNotReady;
    if (length < 0 || length > impl_->hist_cap || int(src.size()) < length)
        return cudaErrorInvalidValue;
    if (length <= 0) return cudaSuccess;
    std::memcpy(impl_->hist_ptr(), src.data(), size_t(length) * sizeof(int32_t));
    if (impl_->h_pin_ptr_mut(impl_->active_hist_slot))
        std::memcpy(impl_->h_pin_ptr_mut(impl_->active_hist_slot), src.data(),
                    size_t(length) * sizeof(int32_t));
    return cudaMemcpyAsync(impl_->d_hist_ptr(), src.data(),
                           size_t(length) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
}
cudaError_t EngramTp3Runtime::prefill_record_tokens(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s) {
    if (!impl_) return cudaErrorNotReady;
    return impl_->record_tokens(host_tokens, start_pos, M, s);
}

void EngramTp3Runtime::set_packed(bool on) {
    if (impl_) impl_->packed = on;
}

void EngramTp3Runtime::prefetch_next_chunk_nvme(const int32_t* next_tokens, int next_start, int next_M) {
    if (impl_) impl_->prefetch_next_chunk_nvme(next_tokens, next_start, next_M);
}

cudaError_t EngramTp3Runtime::project_sp(int slot, const LayerEngramWeights& weights,
                                          Fp8GemmWorkspace& ws, Tp3RdmaComm& comm, int start,
                                          int M, int local, cudaStream_t s,
                                          dsv41_v2::Ring* v2_ring) {
    if (!impl_ || !comm.sp4() || local < 0 || local > impl_->sp_limit(M)) return cudaErrorInvalidValue;
    return impl_->forward_prefill(slot, weights, ws, comm, start, M, nullptr, s, local, v2_ring);
}

bool EngramTp3Runtime::kick_project_pair_async(const LayerEngramWeights* w_slot0,
                                               const LayerEngramWeights* w_slot1,
                                               Tp3RdmaComm& comm, int start, int M, int local,
                                               int layers_run) {
    if (!impl_ || !comm.sp4()) return false;
    Impl* im = impl_;
    if (im->proj_future.valid()) {
        try { im->proj_future.get(); } catch (...) {}
    }
    const bool do0 = w_slot0 && layers_run > 1 && local > 0 && M > 0;
    const bool do1 = w_slot1 && layers_run > 14 && local > 0 && M > 0;
    if (!do0 && !do1) return false;
    if (M > im->max_rows || local > im->sp_limit(M)) return false;
    // Kick BOTH L1 (slot 0) and L14 (slot 1) NVMe prefetches at chunk start.
    // record_tokens() has already launched them for (start, M); never cancel
    // an in-flight matching prefetch.
    if (do0) im->launch_slot_prefetch_async(0, start, M);
    if (do1) im->launch_slot_prefetch_async(1, start, M);
    return false;
}

cudaError_t EngramTp3Runtime::wait_project_slot_on_stream(int slot, cudaStream_t s) {
    if (!impl_ || slot < 0 || slot > 1) return cudaErrorInvalidValue;
    if (!impl_->proj_armed[slot]) return cudaErrorInvalidValue;
    // The completion event is recorded by the async worker. Wait until it is
    // actually recorded before asking the main stream to wait on it; waiting
    // on an unrecorded CUDA event completes immediately.
    while (!impl_->proj_ready[slot].load(std::memory_order_acquire))
        std::this_thread::yield();
    if (impl_->proj_err != cudaSuccess) return impl_->proj_err;
    return cudaStreamWaitEvent(s, impl_->proj_done[slot], 0);
}

cudaError_t EngramTp3Runtime::finish_project_sp(int slot, const LayerEngramWeights& weights,
                                                Fp8GemmWorkspace& ws, int local, cudaStream_t s) {
    if (!impl_ || slot < 0 || slot > 1) return cudaErrorInvalidValue;
    if (local <= 0) return cudaSuccess;
    if (local > impl_->sp_local_cap) return cudaErrorInvalidValue;
    if (!weights.wkv.weight || !weights.wkv.scale) return cudaErrorInvalidValue;
    return ws.gemm_bf16_out(impl_->d_embed_global_sp[slot], weights.wkv,
                            impl_->d_wkv_out, local, s);
}

cudaError_t EngramTp3Runtime::join_project_async() {
    if (!impl_) return cudaErrorNotReady;
    impl_->wait_project();
    impl_->wait_prepare();
    cudaError_t e = impl_->proj_err;
    impl_->proj_err = cudaSuccess;
    return e;
}

cudaError_t EngramTp3Runtime::gate_sp(const LayerEngramWeights& weights,
                                       __nv_bfloat16* h, int local, cudaStream_t s) {
    if (!impl_ || local < 0 || local > impl_->max_rows || !h) return cudaErrorInvalidValue;
    if (local == 0) return cudaSuccess;
    static const bool w73_gate_vec = [] {
        const char* v = std::getenv("DSV41_W73_ENGRAM_GATE_VEC");
        return v && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (w73_gate_vec && local >= 64) {
        engram_gate_vec_0bit<<<local, 256, 0, s>>>(h, impl_->d_wkv_out, weights.q_weight, weights.k_weight, local);
        return cudaGetLastError();
    }
    engram_gate_kernel<<<local * 4, 256, 0, s>>>(h, impl_->d_wkv_out, weights.q_weight, weights.k_weight, local);
    return cudaGetLastError();
}

cudaError_t EngramTp3Runtime::project_sp_rs(int slot, const LayerEngramWeights& weights,
                                               Fp8GemmWorkspace& ws, Tp3RdmaComm& comm,
                                               int start, int M, int local, cudaStream_t s,
                                               dsv41_v2::Ring* v2_ring) {
    if (!impl_ || !comm.sp4() || local < 0 || local > impl_->sp_limit(M)) return cudaErrorInvalidValue;
    cudaError_t e = impl_->prepare_sp_local(slot, start, M, s);
    if (e != cudaSuccess) return e;
    return impl_->reduce_scatter_sp(slot, comm, M, local, s, v2_ring);
}

cudaError_t EngramTp3Runtime::prepare_sp_local(int slot, int start, int M, cudaStream_t s) {
    if (!impl_) return cudaErrorNotReady;
    return impl_->prepare_sp_local(slot, start, M, s);
}

bool EngramTp3Runtime::kick_prepare_sp_async(int slot, int start, int M, cudaStream_t main_s) {
    if (!impl_) return false;
    return impl_->kick_prepare_sp_async(slot, start, M, main_s);
}

cudaError_t EngramTp3Runtime::wait_prepare_sp(int slot, cudaStream_t consumer_s) {
    if (!impl_) return cudaErrorNotReady;
    return impl_->wait_prepare_sp(slot, consumer_s);
}

cudaError_t EngramTp3Runtime::reduce_scatter_sp(int slot, Tp3RdmaComm& comm, int M, int local,
                                                cudaStream_t s, dsv41_v2::Ring* v2_ring) {
    if (!impl_ || !comm.sp4() || local < 0 || local > impl_->sp_limit(M)) return cudaErrorInvalidValue;
    return impl_->reduce_scatter_sp(slot, comm, M, local, s, v2_ring);
}

cudaError_t EngramTp3Runtime::wkv_gemm_sp(const LayerEngramWeights& weights, Fp8GemmWorkspace& ws,
                                          int local, cudaStream_t s) {
    if (!impl_ || local < 0 || local > impl_->sp_local_cap) return cudaErrorInvalidValue;
    // Wave 15-B: a rank with zero owned rows (M < 4, e.g. rank 3 at M=3) still
    // participates in the engram ring RS/fork ordering; its local WKV GEMM is
    // an empty no-op rather than a hard error.
    if (local == 0) return cudaSuccess;
    if (!weights.wkv.weight || !weights.wkv.scale) return cudaErrorInvalidValue;
    return ws.gemm_bf16_out(impl_->d_embed_global, weights.wkv, impl_->d_wkv_out, local, s);
}

cudaError_t EngramTp3Runtime::wkv_gemm_sp_slice(const LayerEngramWeights& weights, Fp8GemmWorkspace& ws,
                                                int row_off, int slice_rows, cudaStream_t s) {
    if (!impl_ || row_off < 0 || slice_rows < 0 || row_off + slice_rows > impl_->sp_local_cap)
        return cudaErrorInvalidValue;
    if (slice_rows == 0) return cudaSuccess;
    if (!weights.wkv.weight || !weights.wkv.scale) return cudaErrorInvalidValue;
    const __nv_bfloat16* x_sl = impl_->d_embed_global + (size_t)row_off * ENGRAM_FLAT_DIM;
    __nv_bfloat16* y_sl = impl_->d_wkv_out + (size_t)row_off * ENGRAM_WKV_OUT;
    return ws.gemm_bf16_out(x_sl, weights.wkv, y_sl, slice_rows, s);
}

cudaError_t EngramTp3Runtime::wkv_gemm_sp_nslice(const LayerEngramWeights& weights, Fp8GemmWorkspace& ws,
                                                 int slice_start, int slice_count, int local, cudaStream_t s) {
    if (!impl_ || slice_start < 0 || slice_count <= 0 || slice_start + slice_count > 5 ||
        local < 0 || local > impl_->sp_local_cap)
        return cudaErrorInvalidValue;
    if (local == 0) return cudaSuccess;
    if (!weights.wkv.weight || !weights.wkv.scale ||
        weights.wkv.rows != ENGRAM_WKV_OUT || weights.wkv.cols != ENGRAM_FLAT_DIM ||
        weights.wkv.ld != 0 || weights.wkv.ld_scale != 0)
        return cudaErrorInvalidValue;
    constexpr int kSliceN = ENGRAM_WKV_OUT / 5;   // 5120 (multiple of 128 -> exact LT scale tile boundary)
    constexpr int kGroups = ENGRAM_FLAT_DIM / 32; // 192  (multiple of 4)
    static_assert(kSliceN * 5 == ENGRAM_WKV_OUT, "ENGRAM_WKV_OUT must be divisible by 5");
    static_assert((kSliceN & 127) == 0, "kSliceN must align to 128-row cuBLASLt scale tiles");
    static_assert((kGroups & 3) == 0, "kGroups must align to 4-group cuBLASLt scale tiles");
    const int row_off = slice_start * kSliceN;
    const int slice_n = slice_count * kSliceN;
    Fp8Block32Mat sh{};
    sh.weight = weights.wkv.weight + (size_t)row_off * ENGRAM_FLAT_DIM;
    sh.scale = weights.wkv.scale + (size_t)(row_off / 32) * kGroups;
    sh.lt_scale = weights.wkv.lt_scale ? (weights.wkv.lt_scale + (size_t)row_off * kGroups) : nullptr;
    sh.rows = slice_n;
    sh.cols = ENGRAM_FLAT_DIM;
    sh.ld = 0;
    sh.ld_scale = 0;
    return ws.gemm_bf16_out_strided(impl_->d_embed_global, sh, impl_->d_wkv_out + row_off,
                                    local, ENGRAM_WKV_OUT, s);
}

cudaError_t EngramTp3Runtime::forward_engram_prefill(int slot_0_or_1, const LayerEngramWeights& weights,
                                                     Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                                     int start_pos, int M, __nv_bfloat16* h_stream, cudaStream_t s) {
    if (!impl_) return cudaErrorNotReady;
    return impl_->forward_prefill(slot_0_or_1, weights, fp8_ws, comm, start_pos, M, h_stream, s);
}

void EngramTp3Runtime::prefetch_draft(int32_t anchor, int start_pos) {
    if (impl_) impl_->prefetch_draft(anchor, start_pos);
}

bool EngramTp3Runtime::prepare_step_patch(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s) {
    if (!impl_) return false;
    return impl_->prepare_patch(host_tokens, start_pos, M, s);
}

bool EngramTp3Runtime::prepare_step_patch_tree(const DeviceStepState& hs, cudaStream_t s) {
    if (!impl_) return false;
    return impl_->prepare_patch_tree(hs, s);
}

void EngramTp3Runtime::commit_tokens_host(const int32_t* accepted_tokens, int start_pos,
                                          int accepted_count, cudaStream_t s) {
    if (impl_) impl_->commit_tokens(accepted_tokens, start_pos, accepted_count, s);
}

void EngramTp3Runtime::set_v2_comm(dsv41_v2::Ring* ring) {
    v2_ring_ = ring;
    if (impl_) impl_->v2_ring = ring;
}

cudaError_t EngramTp3Runtime::forward_engram_graph(int slot_0_or_1, const LayerEngramWeights& weights,
                                                   Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                                   const DeviceStepState* d_step, int M_graph,
                                                   __nv_bfloat16* h_stream, cudaStream_t s) {
    if (!impl_) return cudaErrorNotReady;
    return impl_->forward_graph(slot_0_or_1, weights, fp8_ws, comm, d_step, M_graph, h_stream, s);
}

// Wave 30: per-stream compressed history banks + batched verify lookup.
void EngramTp3Runtime::select_slot(int slot) {
    if (!impl_) return;
    if (slot < 0) slot = 0;
    if (slot >= impl_->hist_slots) slot = impl_->hist_slots - 1;
    impl_->active_hist_slot = slot;
    impl_->hist_cap = impl_->slot_hist_cap(slot);
}

int EngramTp3Runtime::selected_slot() const {
    return impl_ ? impl_->active_hist_slot : 0;
}

int EngramTp3Runtime::hist_slots() const {
    return impl_ ? impl_->hist_slots : 0;
}

cudaError_t EngramTp3Runtime::reset_slot_history(int slot, cudaStream_t s) {
    if (!impl_) return cudaErrorNotReady;
    if (slot < 0 || slot >= impl_->hist_slots) return cudaErrorInvalidValue;
    // Wave 73-r46: comp_hist/d_comp_hist are strictly append-only [0..pos) and
    // overwritten by prefill_record_tokens before any read (matches NsaMhcState::reset_slot).
    static const bool fast_reset_slot = [] {
        const char* v = std::getenv("DSV41_W73_FAST_RESET_SLOT");
        return v && v[0] == '1' && !v[1];
    }();
    if (fast_reset_slot) return cudaSuccess;
    const size_t cap = size_t(impl_->slot_hist_cap(slot));
    int32_t* h = impl_->hist_ptr(slot);
    std::memset(h, 0, cap * sizeof(int32_t));
    if (int32_t* hp = impl_->h_pin_ptr_mut(slot))
        std::memset(hp, 0, cap * sizeof(int32_t));
    return cudaMemsetAsync(impl_->d_comp_hist + impl_->slot_hist_off(slot), 0,
                           cap * sizeof(int32_t), s);
}

bool EngramTp3Runtime::prepare_step_patch_batch(const DeviceStepState* slot_steps,
                                                const int32_t* row_slot, const int32_t* row_local,
                                                int n_steps, int total_rows, cudaStream_t s) {
    (void)n_steps;
    if (!impl_) return false;
    return impl_->prepare_patch_batch(slot_steps, row_slot, row_local, total_rows, s);
}

cudaError_t EngramTp3Runtime::forward_engram_graph_batch(
        int layer_slot, const LayerEngramWeights& weights, Fp8GemmWorkspace& fp8_ws,
        Tp3RdmaComm& comm, const DeviceStepState* slot_steps, const int32_t* row_slot,
        const int32_t* row_local, int total_rows, __nv_bfloat16* h_stream, cudaStream_t s) {
    if (!impl_) return cudaErrorNotReady;
    return impl_->forward_graph_batch(layer_slot, weights, fp8_ws, comm, slot_steps,
                                      row_slot, row_local, total_rows, h_stream, s);
}

} // namespace aldrise_dsv41
