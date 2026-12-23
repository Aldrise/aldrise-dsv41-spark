// ALDRISE Engine DSV41 — Module 1: Auto-Configuring Multi-Topology RoCE v2 Collectives (TP=3 & TP=4)
// Implements Tp3RdmaComm (include/dsv41_aldrise.cuh Section 5).
//
// Supported Cluster Topologies (100% Auto-Discovered via sysfs IB + getifaddrs + TCP bootstrap):
//   1. TOPO_MESH_3 (TP=3 dedicated 3-Spark triangle ring 0<->1<->2<->0 or switched RoCE fabric):
//      - Small/Decode (<=256 KiB or Top1): 1-Hop Simultaneous Direct AllGather + local canonical ((r0+r1)+r2).
//      - Large/Prefill (>256 KiB): 1-Hop 3-Shard Owner Scatter + 3x parallel 14-core ARM reduction + 1-Hop Broadcast.
//   2. TOPO_HUB_3  (TP=3 3-of-4 line chain A<->Hub<->B with ANY rank {0,1,2} as Hub):
//      - Auto-detects degree-2 rank as Hub (no requirement for Rank 1 to be the center box).
//      - Includes 4- or 8-slice pipelined ring collectives on >=2 MiB non-capturing prefill AllReduces
//        overlapping GPU staging, Dual-Rail 200G RoCE TX/RX, and lock-free 14-core ARM reduction.
//   3. TOPO_RING_4 (TP=4 4-Spark square ring c0<->c1<->c2<->c3<->c0 in ANY rank permutation):
//      - Small/Decode (<=256 KiB or Top1): 2-Hop Bidirectional AllGather + local canonical (((r0+r1)+r2)+r3).
//      - Large/Prefill (>256 KiB): 4-Shard Owner Gather + 4x parallel 14-core ARM reduction + Bidirectional Broadcast.
//   4. TOPO_MESH_4 (TP=4 full 6-edge switched RoCE fabric):
//      - 1-Hop Direct AllGather (<=256 KiB) and 1-Hop 4-Shard Owner Scatter + Reduce + Broadcast (>256 KiB).
//
// All modes preserve exact canonical rank-order FP32 summation (((r0 + r1) + r2) [+ r3]) and are
// 100% CUDA-Graph capturable with zero host CUDA API calls inside graph replay.

#include "dsv41_aldrise.cuh"
#include <poll.h>
#include <sys/time.h>
#include "prefill_plan.h"

#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <dirent.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace aldrise_dsv41 {

// ----------------------------------------------------------------------------
// Shared ring constants & POD structures (mapped host/GPU + Verbs MR)
// ----------------------------------------------------------------------------
static constexpr int      DSV41_SLOTS              = 8;
static constexpr int      DSV41_MAX_WORLD          = 4;
static constexpr int      DSV41_MAX_PEERS          = 3;
static constexpr int      DSV41_MAX_NICS           = 8;
static constexpr int      DSV41_MAX_RAILS          = 2;
static constexpr uint64_t DSV41_DEFAULT_SLOT_BYTES = 48ull * 1024ull * 1024ull;
static constexpr uint32_t DSV41_DEFAULT_DUAL_MIN   = 32768u;
static constexpr uint32_t DSV41_SMALL_DIRECT_MAX   = 262144u; // <= 256 KiB uses direct AllGather
static constexpr uint64_t DSV41_DEFAULT_TIMEOUT_NS = 5000ull * 1000000ull;

enum OpKind : uint32_t {
    OP_BF16_AR     = 0, // tx BF16, rx BF16
    OP_F32_TO_BF16 = 1, // tx FP32, rx BF16
    OP_F32_INPLACE = 2, // tx FP32, rx FP32
    OP_TOPK1_MAX   = 3, // tx Top1Pair[rows], rx Top1Pair[rows]
    OP_DIRECT_TX     = 4, // HUB_3 or RING_4 local descriptor. BF16 payload at tx_base + slice_off.
    // count = 128-byte-aligned bytes per cyclic row shard. TP4 ring only.
    OP_SP_RS_BF16 = 5, OP_SP_RS_F32 = 6, OP_SP_AG_ROWS = 7, OP_SP_AG_FP8 = 8
};

enum TopoMode : int {
    TOPO_HUB_3  = 0,
    TOPO_MESH_3 = 1,
    TOPO_RING_4 = 2,
    TOPO_MESH_4 = 3
};

// TP4 only. Startup intersects the settings across all four ranks.
// A legacy peer advertises zero through the former handshake padding.
static constexpr uint32_t RING_W2 = 1u, RING_WO = 2u, RING_VERIFY = 4u;
// Separate from ring features. This handshake field is exchanged even
// on the hub and mesh. Legacy builds advertise zero in the unused bits.
static constexpr uint32_t MODEL_READY = 1u << 8;
static constexpr uint32_t RING_OVERLAP = 32u;
static constexpr uint32_t RING_SP4 = 64u;
// EP changes the weight layout. Unlike performance preferences, every
// rank must agree on this flag and have negotiated SP4 before loading.
static constexpr uint32_t RING_EP = 128u;
// Short reductions use a different exchange order and shard layout.
// A mixed-version ring keeps the original dispatch on every rank.
static constexpr uint32_t RING_SP4_SHORT = 512u;
// These settings alter the packet shape and number of ordered collectives.
static constexpr uint32_t SP_PROJECT = 1024u, SP_PIPELINE = 2048u, SP_REFERENCE = 4096u;
// Older SP4 TP binaries send FP32 FFN shards and skip direct FFN verify.
static constexpr uint32_t SP_TP_BF16 = 8192u;
// Query sharding adds ordered top-k and L20 mask collectives.
static constexpr uint32_t SP_INDEX = 16384u, SP_MOE_SPLIT = 32768u;
// A mixed ring must keep the original panel-wise FFN message order.
static constexpr uint32_t SP_QUARTERS = 1u << 16;
static_assert(DSV41_SLOTS >= 8 && (DSV41_SLOTS & (DSV41_SLOTS - 1)) == 0);

struct alignas(64) SlotCtrl {
    volatile uint64_t tx_ready_seq; // GPU writes seq after payload + metadata are globally visible
    volatile uint32_t op_kind;
    volatile uint32_t count;        // element count (or rows for OP_TOPK1_MAX)
    volatile uint32_t nbytes;       // TX wire bytes
    volatile uint32_t out_nbytes;   // RX wire bytes
    volatile uint32_t slice_off;    // byte offset of a direct band or a hub staging slice
    volatile uint32_t pad0;
    uint64_t pad[4];
};
static_assert(sizeof(SlotCtrl) == 64, "SlotCtrl must be 64 bytes");

struct alignas(64) RingMeta {
    SlotCtrl ctrl[DSV41_SLOTS];
    volatile uint64_t rx_done_seq;  // CPU poller writes seq once result is in rx_buf[slot]
    volatile uint64_t gpu_seq;      // Monotonic sequence incremented ONLY on GPU
    volatile uint32_t error_flag;
    volatile uint32_t rank_id;
    volatile uint32_t world_size;
    volatile uint32_t stage_blk_cnt; // GPU grid barrier counter for fused stage+doorbell
    volatile uint64_t timeout_ns;
    uint64_t pad1[7];
};

// ----------------------------------------------------------------------------
// Device helpers & CUDA-Graph-safe collective kernels
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint64_t dsv41_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void dsv41_copy_to_mapped(
    uint8_t* dst, const uint8_t* src, uint32_t nbytes, int tid, int nt
) {
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(dst) |
                              reinterpret_cast<uintptr_t>(src)) & 15u) == 0u);
    if (aligned16) {
        const uint32_t n16 = nbytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = static_cast<uint32_t>(tid); i < n16; i += static_cast<uint32_t>(nt)) {
            d4[i] = s4[i];
        }
        for (uint32_t i = (n16 << 4) + static_cast<uint32_t>(tid); i < nbytes; i += static_cast<uint32_t>(nt)) {
            dst[i] = src[i];
        }
    } else {
        for (uint32_t i = static_cast<uint32_t>(tid); i < nbytes; i += static_cast<uint32_t>(nt)) {
            dst[i] = src[i];
        }
    }
}

__device__ __forceinline__ void dsv41_copy_from_mapped(
    uint8_t* dst, const uint8_t* src, uint32_t nbytes, int tid, int nt
) {
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(dst) |
                              reinterpret_cast<uintptr_t>(src)) & 15u) == 0u);
    if (aligned16) {
        const uint32_t n16 = nbytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = static_cast<uint32_t>(tid); i < n16; i += static_cast<uint32_t>(nt)) {
            d4[i] = __ldcv(s4 + i);
        }
        for (uint32_t i = (n16 << 4) + static_cast<uint32_t>(tid); i < nbytes; i += static_cast<uint32_t>(nt)) {
            dst[i] = __ldcv(src + i);
        }
    } else {
        for (uint32_t i = static_cast<uint32_t>(tid); i < nbytes; i += static_cast<uint32_t>(nt)) {
            dst[i] = __ldcv(src + i);
        }
    }
}

__device__ __forceinline__ void dsv41_wait_for_seq(RingMeta* ring, uint64_t seq) {
    const uint64_t timeout_ns = ring->timeout_ns;
    const uint64_t t0 = dsv41_globaltimer_ns();
    volatile uint64_t* rseq = &ring->rx_done_seq;
    volatile uint32_t* err = &ring->error_flag;
    uint32_t spins = 0;
    while (*rseq < seq) {
        if ((++spins & 16383u) == 0u) {
            if (*err != 0u) break;
            if (timeout_ns > 0ull && (dsv41_globaltimer_ns() - t0) > timeout_ns) {
                *err = 1u;
                __threadfence_system();
                break;
            }
        }
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(64);
        #endif
    }
    __threadfence_system();
}

__device__ __forceinline__ void dsv41_ring_doorbell_and_wait(
    RingMeta* ring, int slot, uint64_t seq, uint32_t op_kind,
    uint32_t count, uint32_t tx_nbytes, uint32_t out_nbytes, uint32_t slice_off = 0u
) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        SlotCtrl* sc = &ring->ctrl[slot];
        sc->op_kind = op_kind;
        sc->count = count;
        sc->nbytes = tx_nbytes;
        sc->out_nbytes = out_nbytes;
        sc->slice_off = slice_off;
        __threadfence_system();
        sc->tx_ready_seq = seq;
        __threadfence_system();
        dsv41_wait_for_seq(ring, seq);
    }
    __syncthreads();
}

__global__ void dsv41_rdma_collective_kernel(
    const void* src,
    void* dst,
    RingMeta* __restrict__ ring,
    uint8_t* __restrict__ tx_base,
    uint8_t* __restrict__ rx_base,
    uint32_t slot_bytes,
    uint32_t op_kind,
    uint32_t count,
    uint32_t tx_nbytes,
    uint32_t out_nbytes
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);

    __shared__ uint64_t s_seq;
    if (tid == 0) {
        const uint64_t seq = ring->gpu_seq + 1ull;
        ring->gpu_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int slot = static_cast<int>(seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
    uint8_t* tx = tx_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_bytes);
    uint8_t* rx = rx_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_bytes);

    dsv41_copy_to_mapped(tx, reinterpret_cast<const uint8_t*>(src), tx_nbytes, tid, nt);
    dsv41_ring_doorbell_and_wait(ring, slot, seq, op_kind, count, tx_nbytes, out_nbytes, 0u);
    dsv41_copy_from_mapped(reinterpret_cast<uint8_t*>(dst), rx, out_nbytes, tid, nt);
}

__global__ void dsv41_rdma_f32_via_bf16_wire_kernel(
    const float* __restrict__ src_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    RingMeta* __restrict__ ring,
    uint8_t* __restrict__ tx_base,
    uint8_t* __restrict__ rx_base,
    uint32_t slot_bytes,
    uint32_t count
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nt  = static_cast<int>(blockDim.x);

    __shared__ uint64_t s_seq;
    if (tid == 0) {
        const uint64_t seq = ring->gpu_seq + 1ull;
        ring->gpu_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int slot = static_cast<int>(seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
    uint8_t* tx = tx_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_bytes);
    uint8_t* rx = rx_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_bytes);
    const uint32_t wire_bytes = count * 2u;

    __nv_bfloat162* tx2 = reinterpret_cast<__nv_bfloat162*>(tx);
    const float2* src2 = reinterpret_cast<const float2*>(src_f32);
    const uint32_t pairs = count >> 1;
    for (uint32_t i = static_cast<uint32_t>(tid); i < pairs; i += static_cast<uint32_t>(nt)) {
        float2 f = src2[i];
        tx2[i] = __floats2bfloat162_rn(f.x, f.y);
    }
    if ((count & 1u) != 0u && tid == 0) {
        reinterpret_cast<__nv_bfloat16*>(tx)[count - 1u] = __float2bfloat16_rn(src_f32[count - 1u]);
    }

    dsv41_ring_doorbell_and_wait(ring, slot, seq, OP_BF16_AR, count, wire_bytes, wire_bytes, 0u);
    dsv41_copy_from_mapped(reinterpret_cast<uint8_t*>(dst_bf16), rx, wire_bytes, tid, nt);
}

__global__ void dsv41_stage_tx_multi_kernel(
    const void* src,
    const RingMeta* __restrict__ ring,
    uint8_t* __restrict__ tx_base,
    uint32_t slot_bytes,
    uint32_t tx_nbytes,
    uint32_t seq_offset
) {
    const uint64_t seq = ring->gpu_seq + static_cast<uint64_t>(seq_offset);
    const int slot = static_cast<int>(seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
    uint8_t* tx = tx_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_bytes);
    const int gtid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int gnt  = static_cast<int>(gridDim.x * blockDim.x);
    dsv41_copy_to_mapped(tx, reinterpret_cast<const uint8_t*>(src), tx_nbytes, gtid, gnt);
}

__global__ void dsv41_stage_tx_f32_to_bf16_multi_kernel(
    const float* __restrict__ src_f32,
    const RingMeta* __restrict__ ring,
    uint8_t* __restrict__ tx_base,
    uint32_t slot_bytes,
    uint32_t count,
    uint32_t seq_offset
) {
    const uint64_t seq = ring->gpu_seq + static_cast<uint64_t>(seq_offset);
    const int slot = static_cast<int>(seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
    uint8_t* tx = tx_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_bytes);
    const int gtid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int gnt  = static_cast<int>(gridDim.x * blockDim.x);
    __nv_bfloat162* tx2 = reinterpret_cast<__nv_bfloat162*>(tx);
    const float2* src2 = reinterpret_cast<const float2*>(src_f32);
    const uint32_t pairs = count >> 1;
    for (uint32_t i = static_cast<uint32_t>(gtid); i < pairs; i += static_cast<uint32_t>(gnt)) {
        float2 f = src2[i];
        tx2[i] = __floats2bfloat162_rn(f.x, f.y);
    }
    if ((count & 1u) != 0u && gtid == 0) {
        reinterpret_cast<__nv_bfloat16*>(tx)[count - 1u] = __float2bfloat16_rn(src_f32[count - 1u]);
    }
}

__global__ void dsv41_doorbell_nowait_kernel(
    RingMeta* __restrict__ ring,
    uint32_t seq_offset,
    uint32_t op_kind,
    uint32_t count,
    uint32_t tx_nbytes,
    uint32_t out_nbytes,
    uint32_t slice_off
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        const uint64_t seq = ring->gpu_seq + static_cast<uint64_t>(seq_offset);
        const int slot = static_cast<int>(seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
        SlotCtrl* sc = &ring->ctrl[slot];
        sc->op_kind = op_kind;
        sc->count = count;
        sc->nbytes = tx_nbytes;
        sc->out_nbytes = out_nbytes;
        sc->slice_off = slice_off;
        __threadfence_system();
        sc->tx_ready_seq = seq;
        __threadfence_system();
    }
}

__global__ void dsv41_wait_and_advance_seq_kernel(
    RingMeta* __restrict__ ring,
    uint32_t seq_offset,
    uint32_t advance_gpu_seq
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint64_t seq = ring->gpu_seq + static_cast<uint64_t>(seq_offset);
        dsv41_wait_for_seq(ring, seq);
        if (advance_gpu_seq > 0u) {
            ring->gpu_seq = ring->gpu_seq + static_cast<uint64_t>(advance_gpu_seq);
        }
    }
}

__global__ void dsv41_doorbell_wait_only_kernel(
    RingMeta* __restrict__ ring,
    uint32_t op_kind,
    uint32_t count,
    uint32_t tx_nbytes,
    uint32_t out_nbytes
) {
    __shared__ uint64_t s_seq;
    if (threadIdx.x == 0) {
        const uint64_t seq = ring->gpu_seq + 1ull;
        ring->gpu_seq = seq;
        s_seq = seq;
    }
    __syncthreads();
    const uint64_t seq = s_seq;
    const int slot = static_cast<int>(seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
    dsv41_ring_doorbell_and_wait(ring, slot, seq, op_kind, count, tx_nbytes, out_nbytes, 0u);
}

__global__ void dsv41_stage_rx_multi_kernel(
    void* dst,
    const RingMeta* __restrict__ ring,
    const uint8_t* __restrict__ rx_base,
    uint32_t slot_bytes,
    uint32_t out_nbytes,
    uint32_t seq_offset
) {
    const uint64_t seq = ring->gpu_seq + static_cast<uint64_t>(seq_offset);
    const int slot = static_cast<int>(seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
    const uint8_t* rx = rx_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_bytes);
    const int gtid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int gnt  = static_cast<int>(gridDim.x * blockDim.x);
    dsv41_copy_from_mapped(reinterpret_cast<uint8_t*>(dst), rx, out_nbytes, gtid, gnt);
}

// ----------------------------------------------------------------------------
// Single-GPU loopback simulation kernels
// ----------------------------------------------------------------------------
__global__ void dsv41_sim_bf16_copy_kernel(
    const __nv_bfloat16* src, __nv_bfloat16* dst, int count
) {
    uint32_t nbytes = static_cast<uint32_t>(count) * 2u;
    dsv41_copy_to_mapped(reinterpret_cast<uint8_t*>(dst),
                         reinterpret_cast<const uint8_t*>(src),
                         nbytes,
                         static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x),
                         static_cast<int>(gridDim.x * blockDim.x));
}

__global__ void dsv41_sim_f32_to_bf16_kernel(
    const float* src, __nv_bfloat16* dst, int count
) {
    const int gtid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    if (count <= 0) return;
    const bool aligned = (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u));
    if (aligned) {
        const int n4 = count >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dst);
        for (int i = gtid; i < n4; i += stride) {
            float4 f = s4[i];
            d2[2 * i + 0] = __floats2bfloat162_rn(f.x, f.y);
            d2[2 * i + 1] = __floats2bfloat162_rn(f.z, f.w);
        }
        for (int i = (n4 << 2) + gtid; i < count; i += stride) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    } else {
        for (int i = gtid; i < count; i += stride) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    }
}

__global__ void dsv41_sim_f32_inplace_kernel(float* buf, int count) {
    const int gtid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = gtid; i < count; i += stride) {
        buf[i] = buf[i];
    }
}

__global__ void dsv41_sim_top1_copy_kernel(
    const Top1Pair* src, Top1Pair* dst, int rows
) {
    const int gtid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = gtid; i < rows; i += stride) {
        Top1Pair p;
        memcpy(&p, &src[i], sizeof(Top1Pair));
        memcpy(&dst[i], &p, sizeof(Top1Pair));
    }
}

// ----------------------------------------------------------------------------
// Host helpers: time, TCP, canonical rank-order FP32 reduction, hybrid spin pool
// ----------------------------------------------------------------------------
namespace {

static inline uint64_t mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

static inline void cpu_relax() {
    #if defined(__aarch64__) && !defined(__CUDA_ARCH__)
    asm volatile("yield" ::: "memory");
    #else
    sched_yield();
    #endif
}

static inline void w72_apply_uclamp_min() {
#if defined(__linux__) && defined(SYS_sched_setattr)
    static const uint32_t u = []() -> uint32_t {
        const char* e = std::getenv("DSV41_W72_UCLAMP_MIN");
        if (!e || !*e) return 1024u;
        int v = std::atoi(e);
        return (v <= 0) ? 0u : (v > 1024 ? 1024u : uint32_t(v));
    }();
    if (!u) return;
    struct {
        uint32_t size, sched_policy;
        uint64_t sched_flags;
        int32_t sched_nice;
        uint32_t sched_priority;
        uint64_t sched_runtime, sched_deadline, sched_period;
        uint32_t sched_util_min, sched_util_max;
    } attr{};
    attr.size = sizeof(attr);
    attr.sched_flags = 0x08ull | 0x10ull | 0x20ull;
    attr.sched_util_min = u;
    (void)::syscall(SYS_sched_setattr, static_cast<pid_t>(0), &attr, 0u);
#endif
}

static inline void pin_current_thread_cpu(int target_cpu) {
    if (target_cpu < 0) return;
    const int ncpu = static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN));
    if (ncpu > 0 && target_cpu < ncpu) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(target_cpu, &set);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    w72_apply_uclamp_min();
}

static inline int parse_env_int(const char* name, int def) {
    const char* e = getenv(name);
    if (!e || !e[0]) return def;
    return atoi(e);
}

static inline uint64_t parse_env_u64(const char* name, uint64_t def) {
    const char* e = getenv(name);
    if (!e || !e[0]) return def;
    return strtoull(e, nullptr, 10);
}

static int tcp_send_all(int fd, const void* buf, size_t len) {
    const char* p = reinterpret_cast<const char*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        sent += static_cast<size_t>(n);
    }
    return 0;
}

static int tcp_recv_all(int fd, void* buf, size_t len) {
    char* p = reinterpret_cast<char*>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        got += static_cast<size_t>(n);
    }
    return 0;
}

static inline void set_tcp_nodelay(int fd) {
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    (void)setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
}

static inline bool top1_better(const Top1Pair& a, const Top1Pair& b) {
    const bool a_nan = (a.logit != a.logit);
    const bool b_nan = (b.logit != b.logit);
    if (a_nan != b_nan) return !a_nan;
    if (!a_nan && a.logit != b.logit) return a.logit > b.logit;
    return a.token_id < b.token_id;
}

struct ReduceCtx {
    int op;
    int world_size;
    int count;
    const uint8_t* r[DSV41_MAX_WORLD];
    uint8_t* out;
};

static inline float bf16_bits_to_f32(uint16_t u16) {
    const uint32_t u32 = static_cast<uint32_t>(u16) << 16;
    float f;
    memcpy(&f, &u32, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_bits_rn(float s) {
    uint32_t us;
    memcpy(&us, &s, sizeof(us));
    us += 0x7fffu + ((us >> 16) & 1u);
    return static_cast<uint16_t>(us >> 16);
}

static void reduce_slice_n(void* vctx, int tid, int nt) {
    const ReduceCtx* c = reinterpret_cast<const ReduceCtx*>(vctx);
    const int count = c->count;
    const int start = static_cast<int>((static_cast<int64_t>(count) * tid) / nt);
    const int end   = static_cast<int>((static_cast<int64_t>(count) * (tid + 1)) / nt);
    if (start >= end) return;

    if (c->world_size == 3) {
        if (c->op == OP_BF16_AR) {
            const uint16_t* __restrict__ a = reinterpret_cast<const uint16_t*>(c->r[0]);
            const uint16_t* __restrict__ b = reinterpret_cast<const uint16_t*>(c->r[1]);
            const uint16_t* __restrict__ d = reinterpret_cast<const uint16_t*>(c->r[2]);
            uint16_t* __restrict__ o = reinterpret_cast<uint16_t*>(c->out);
            for (int i = start; i < end; ++i) {
                const float s = (bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i])) + bf16_bits_to_f32(d[i]);
                o[i] = f32_to_bf16_bits_rn(s);
            }
        } else if (c->op == OP_F32_TO_BF16) {
            const float* __restrict__ a = reinterpret_cast<const float*>(c->r[0]);
            const float* __restrict__ b = reinterpret_cast<const float*>(c->r[1]);
            const float* __restrict__ d = reinterpret_cast<const float*>(c->r[2]);
            uint16_t* __restrict__ o = reinterpret_cast<uint16_t*>(c->out);
            for (int i = start; i < end; ++i) {
                o[i] = f32_to_bf16_bits_rn((a[i] + b[i]) + d[i]);
            }
        } else {
            const float* __restrict__ a = reinterpret_cast<const float*>(c->r[0]);
            const float* __restrict__ b = reinterpret_cast<const float*>(c->r[1]);
            const float* __restrict__ d = reinterpret_cast<const float*>(c->r[2]);
            float* __restrict__ o = reinterpret_cast<float*>(c->out);
            for (int i = start; i < end; ++i) {
                o[i] = (a[i] + b[i]) + d[i];
            }
        }
    } else { // world_size == 4
        if (c->op == OP_BF16_AR) {
            const uint16_t* __restrict__ a = reinterpret_cast<const uint16_t*>(c->r[0]);
            const uint16_t* __restrict__ b = reinterpret_cast<const uint16_t*>(c->r[1]);
            const uint16_t* __restrict__ d = reinterpret_cast<const uint16_t*>(c->r[2]);
            const uint16_t* __restrict__ e = reinterpret_cast<const uint16_t*>(c->r[3]);
            uint16_t* __restrict__ o = reinterpret_cast<uint16_t*>(c->out);
            for (int i = start; i < end; ++i) {
                const float s = ((bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i])) +
                                 bf16_bits_to_f32(d[i])) + bf16_bits_to_f32(e[i]);
                o[i] = f32_to_bf16_bits_rn(s);
            }
        } else if (c->op == OP_F32_TO_BF16) {
            const float* __restrict__ a = reinterpret_cast<const float*>(c->r[0]);
            const float* __restrict__ b = reinterpret_cast<const float*>(c->r[1]);
            const float* __restrict__ d = reinterpret_cast<const float*>(c->r[2]);
            const float* __restrict__ e = reinterpret_cast<const float*>(c->r[3]);
            uint16_t* __restrict__ o = reinterpret_cast<uint16_t*>(c->out);
            for (int i = start; i < end; ++i) {
                o[i] = f32_to_bf16_bits_rn(((a[i] + b[i]) + d[i]) + e[i]);
            }
        } else {
            const float* __restrict__ a = reinterpret_cast<const float*>(c->r[0]);
            const float* __restrict__ b = reinterpret_cast<const float*>(c->r[1]);
            const float* __restrict__ d = reinterpret_cast<const float*>(c->r[2]);
            const float* __restrict__ e = reinterpret_cast<const float*>(c->r[3]);
            float* __restrict__ o = reinterpret_cast<float*>(c->out);
            for (int i = start; i < end; ++i) {
                o[i] = ((a[i] + b[i]) + d[i]) + e[i];
            }
        }
    }
}

static void reduce_top1_all(const ReduceCtx* c) {
    Top1Pair* out = reinterpret_cast<Top1Pair*>(c->out);
    for (int i = 0; i < c->count; ++i) {
        Top1Pair best = reinterpret_cast<const Top1Pair*>(c->r[0])[i];
        for (int rk = 1; rk < c->world_size; ++rk) {
            const Top1Pair& cand = reinterpret_cast<const Top1Pair*>(c->r[rk])[i];
            if (top1_better(cand, best)) best = cand;
        }
        memset(&out[i], 0, sizeof(Top1Pair));
        out[i].logit = best.logit;
        out[i].token_id = best.token_id;
    }
}

// Hybrid Lock-Free Atomic Spin-then-Park Worker Pool:
// Stays hot in user space (<0.3 us wakeup, zero futex syscalls) across consecutive prefill collectives,
// then parks on condition_variable after ~25 ms of idle time so idle server CPU load is 0%!
struct ComputePool {
    int nworkers = 0;
    std::vector<std::thread> threads;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::atomic<int> sleeping{0};
    std::atomic<bool> stop{false};
    void (*fn)(void*, int, int) = nullptr;
    void* ctx = nullptr;
    int total_threads = 0;
    std::mutex park_mu;
    std::condition_variable park_cv;

    void worker_loop(int tid) {
        uint64_t last = 0;
        for (;;) {
            uint64_t cur = gen.load(std::memory_order_acquire);
            if (cur == last) {
                int spins = 0;
                while ((cur = gen.load(std::memory_order_acquire)) == last) {
                    if (stop.load(std::memory_order_relaxed)) return;
                    if (++spins > 200000) {
                        sleeping.fetch_add(1, std::memory_order_acq_rel);
                        std::unique_lock<std::mutex> lk(park_mu);
                        park_cv.wait(lk, [&]() {
                            return stop.load(std::memory_order_relaxed) ||
                                   gen.load(std::memory_order_acquire) != last;
                        });
                        sleeping.fetch_sub(1, std::memory_order_relaxed);
                        if (stop.load(std::memory_order_relaxed)) return;
                        cur = gen.load(std::memory_order_acquire);
                        break;
                    }
                    cpu_relax();
                }
            }
            if (stop.load(std::memory_order_relaxed)) return;
            last = cur;
            fn(ctx, tid, total_threads);
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void start(int nw) {
        if (nw <= 0) return;
        nworkers = nw;
        stop.store(false, std::memory_order_relaxed);
        threads.reserve(static_cast<size_t>(nw));
        for (int i = 1; i <= nw; ++i) {
            threads.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    void run(void (*f)(void*, int, int), void* c) {
        if (nworkers <= 0) {
            f(c, 0, 1);
            return;
        }
        fn = f;
        ctx = c;
        total_threads = nworkers + 1;
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        if (sleeping.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(park_mu);
            park_cv.notify_all();
        }
        f(c, 0, nworkers + 1);
        while (done.load(std::memory_order_acquire) < nworkers) {
            cpu_relax();
        }
    }

    void stop_pool() {
        if (nworkers <= 0 && threads.empty()) return;
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(park_mu);
            park_cv.notify_all();
        }
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
        threads.clear();
        nworkers = 0;
    }
};

// ----------------------------------------------------------------------------
// Auto-Discovery & IBVerbs wire structures
// ----------------------------------------------------------------------------
struct DiscoveredNic {
    char dev_name[64];
    char netdev_name[32];
    uint32_t ipv4;      // host byte order
    uint32_t netmask;   // host byte order
    int32_t gid_index;
    int32_t active_mtu;
    union ibv_gid gid;
};

struct NodeNicCatalog {
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_nics;
    uint32_t startup_flags;  // Previously padding, zero on legacy ranks.
    DiscoveredNic nics[DSV41_MAX_NICS];
};

struct NicState {
    struct ibv_context* ctx = nullptr;
    struct ibv_pd* pd = nullptr;
    struct ibv_mr* mr = nullptr;
    union ibv_gid gid{};
    int32_t gid_index = 3;
    int32_t active_mtu = 0;
    uint32_t ipv4 = 0;
    uint32_t netmask = 0;
    char dev_name[64]{};
};

struct RailConnInfo {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    int32_t active_mtu;
    uint64_t p0_sink;     // receiver phase-0 staging buffer dedicated to this sender
    uint64_t p1_sink;     // receiver phase-1 staging buffer dedicated to this sender
    uint64_t p2_sink;     // receiver phase-2 staging buffer dedicated to this sender
    uint64_t result_base; // receiver rx_host slot-0 base
    uint64_t slot_stride;
    union ibv_gid gid;
};

struct PeerConnBundle {
    uint32_t src_rank;
    uint32_t dst_rank;
    uint32_t num_rails;
    uint32_t ring_dual_min;  // formerly zero padding
    RailConnInfo rail[DSV41_MAX_RAILS];
};

struct NodeHandshake {
    uint32_t rank;
    uint32_t ring_bands;     // formerly zero padding
    PeerConnBundle to_peer[DSV41_MAX_WORLD];
};

struct RailState {
    int nic_idx = -1;
    struct ibv_cq* send_cq = nullptr;
    struct ibv_cq* recv_cq = nullptr;
    struct ibv_qp* qp = nullptr;
    uint32_t local_qpn = 0;
    uint32_t local_psn = 0;
    uint32_t local_rkey = 0;
    int32_t local_mtu = 0;
    int32_t local_gid_index = 3;
    uint32_t remote_qpn = 0;
    uint32_t remote_rkey = 0;
    int32_t remote_mtu = 0;
    uint64_t remote_p0_sink = 0;
    uint64_t remote_p1_sink = 0;
    uint64_t remote_p2_sink = 0;
    uint64_t remote_result_base = 0;
    uint64_t remote_stride = 0;
    union ibv_gid remote_gid{};
    uint32_t outstanding_sends = 0;
};

struct PeerLink {
    int peer_rank = -1;
    int num_rails = 0;
    RailState rails[DSV41_MAX_RAILS];
};

static bool read_first_line(const char* path, char* buf, size_t cap) {
    FILE* f = fopen(path, "r");
    if (!f) return false;
    bool ok = (fgets(buf, static_cast<int>(cap), f) != nullptr);
    fclose(f);
    if (!ok) return false;
    size_t n = strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    return n > 0;
}

static inline bool rdma_debug_enabled() {
    static const bool on = (parse_env_int("DSV41_RDMA_DEBUG", 0) != 0);
    return on;
}

static inline void fmt_ipv4(uint32_t ip, char buf[20]) {
    snprintf(buf, 20, "%u.%u.%u.%u",
             (ip >> 24) & 0xffu, (ip >> 16) & 0xffu, (ip >> 8) & 0xffu, ip & 0xffu);
}

static inline uint32_t gid_ipv4_host(const union ibv_gid& g) {
    return (static_cast<uint32_t>(g.raw[12]) << 24) |
           (static_cast<uint32_t>(g.raw[13]) << 16) |
           (static_cast<uint32_t>(g.raw[14]) << 8)  |
            static_cast<uint32_t>(g.raw[15]);
}

struct NetIfIpv4 {
    char name[32];
    uint32_t ipv4;
    uint32_t netmask;
    bool running;
};

static void enumerate_ipv4_ifaces(std::vector<NetIfIpv4>& out) {
    out.clear();
    struct ifaddrs* ifap = nullptr;
    if (getifaddrs(&ifap) != 0 || !ifap) return;
    for (struct ifaddrs* ifa = ifap; ifa != nullptr; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || !ifa->ifa_netmask || !ifa->ifa_name) continue;
        if (ifa->ifa_addr->sa_family != AF_INET) continue;
        if ((ifa->ifa_flags & IFF_UP) == 0 || (ifa->ifa_flags & IFF_LOOPBACK) != 0) continue;
        uint32_t ip = ntohl(reinterpret_cast<struct sockaddr_in*>(ifa->ifa_addr)->sin_addr.s_addr);
        uint32_t nm = ntohl(reinterpret_cast<struct sockaddr_in*>(ifa->ifa_netmask)->sin_addr.s_addr);
        if (ip == 0 || nm == 0) continue;
        NetIfIpv4 item{};
        snprintf(item.name, sizeof(item.name), "%s", ifa->ifa_name);
        item.ipv4 = ip;
        item.netmask = nm;
        item.running = (ifa->ifa_flags & IFF_RUNNING) != 0;
        out.push_back(item);
    }
    freeifaddrs(ifap);
}

struct RoceCidrFilter {
    uint32_t net;  // host byte order, pre-masked
    uint32_t mask; // host byte order
};

static std::vector<RoceCidrFilter> parse_roce_cidr_env() {
    std::vector<RoceCidrFilter> out;
    const char* spec = getenv("DSV41_ROCE_CIDR");
    if (!spec || !spec[0]) return out;
    const char* p = spec;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == ';') ++p;
        if (!*p) break;
        const char* start = p;
        while (*p && *p != ',' && *p != ';' && *p != ' ' && *p != '\t') ++p;
        std::string tok(start, static_cast<size_t>(p - start));
        int prefix_len = 24;
        const size_t slash = tok.find('/');
        std::string ip_str = (slash == std::string::npos) ? tok : tok.substr(0, slash);
        if (slash != std::string::npos) {
            char* end = nullptr;
            const long v = strtol(tok.c_str() + slash + 1, &end, 10);
            if (!end || *end != '\0' || v < 0 || v > 32) continue;
            prefix_len = static_cast<int>(v);
        }
        struct in_addr ia{};
        if (inet_pton(AF_INET, ip_str.c_str(), &ia) != 1) continue;
        const uint32_t ip_h = ntohl(ia.s_addr);
        const uint32_t mask = (prefix_len == 0) ? 0u : (~0u << (32 - prefix_len));
        out.push_back(RoceCidrFilter{ip_h & mask, mask});
    }
    return out;
}

static bool ipv4_in_cidr_list(uint32_t ip_host, const std::vector<RoceCidrFilter>& cidrs) {
    for (const auto& c : cidrs) {
        if ((ip_host & c.mask) == c.net) return true;
    }
    return false;
}

static bool probe_local_roce_nics(std::vector<DiscoveredNic>& out) {
    out.clear();
    std::vector<NetIfIpv4> ifaces;
    enumerate_ipv4_ifaces(ifaces);
    const int forced_gid = parse_env_int("DSV41_RDMA_GID_INDEX", -1);
    const std::vector<RoceCidrFilter> cidr_filters = parse_roce_cidr_env();

    int ndev = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&ndev);
    if (!dev_list || ndev <= 0) {
        if (dev_list) ibv_free_device_list(dev_list);
        return false;
    }

    for (int i = 0; i < ndev && static_cast<int>(out.size()) < DSV41_MAX_NICS; ++i) {
        const char* dname = ibv_get_device_name(dev_list[i]);
        if (!dname || !dname[0]) continue;
        struct ibv_context* ctx = ibv_open_device(dev_list[i]);
        if (!ctx) continue;
        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) {
            ibv_close_device(ctx);
            continue;
        }
        int32_t mtu = static_cast<int32_t>(pattr.active_mtu);
        if (mtu < IBV_MTU_256 || mtu > IBV_MTU_4096) mtu = IBV_MTU_4096;

        // Scan the full port GID table (ConnectX-7 exposes up to 128-256 GIDs)
        // and score candidates so active RoCE v2 GIDs matching a real UP+RUNNING
        // non-link-local IPv4 interface beat stale/link-local/v1 entries.
        const int gid_limit = (pattr.gid_tbl_len > 0) ? std::min<int>(pattr.gid_tbl_len, 256) : 16;
        int best_gid_idx = -1;
        int best_score = -1;
        uint32_t best_ip = 0, best_nm = 0;
        char best_ndev[32] = {0};
        union ibv_gid best_gid{};

        for (int g = 0; g < gid_limit; ++g) {
            if (forced_gid >= 0 && g != forced_gid) continue;
            union ibv_gid gid{};
            if (ibv_query_gid(ctx, 1, g, &gid) != 0) continue;
            // Check IPv4-mapped GID ::ffff:a.b.c.d
            bool v4_mapped = (gid.raw[0] == 0 && gid.raw[1] == 0 && gid.raw[2] == 0 && gid.raw[3] == 0 &&
                              gid.raw[4] == 0 && gid.raw[5] == 0 && gid.raw[6] == 0 && gid.raw[7] == 0 &&
                              gid.raw[8] == 0 && gid.raw[9] == 0 && gid.raw[10] == 0xff && gid.raw[11] == 0xff);
            if (!v4_mapped) continue;

            char type_path[256], type_buf[64] = {0};
            snprintf(type_path, sizeof(type_path),
                     "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", dname, g);
            bool is_rocev2 = read_first_line(type_path, type_buf, sizeof(type_buf)) &&
                             (strstr(type_buf, "RoCE v2") != nullptr || strstr(type_buf, "V2") != nullptr);

            uint32_t g_ip = gid_ipv4_host(gid);
            if (g_ip == 0) continue;
            if (!cidr_filters.empty() && !ipv4_in_cidr_list(g_ip, cidr_filters)) continue;

            char ndev_path[256], ndev_buf[64] = {0};
            snprintf(ndev_path, sizeof(ndev_path),
                     "/sys/class/infiniband/%s/ports/1/gid_attrs/ndevs/%d", dname, g);
            (void)read_first_line(ndev_path, ndev_buf, sizeof(ndev_buf));

            uint32_t nm = 0xffffff00u;
            bool exact_ip = false;
            bool exact_running = false;
            bool ndev_match = false;
            for (const auto& nif : ifaces) {
                if (nif.ipv4 == g_ip) {
                    exact_ip = true;
                    exact_running = nif.running;
                    nm = nif.netmask;
                    if (ndev_buf[0] && strcmp(nif.name, ndev_buf) == 0) ndev_match = true;
                    if (!ndev_buf[0]) snprintf(ndev_buf, sizeof(ndev_buf), "%s", nif.name);
                    break;
                }
            }
            if (!exact_ip && ndev_buf[0]) {
                for (const auto& nif : ifaces) {
                    if (strcmp(nif.name, ndev_buf) == 0) {
                        nm = nif.netmask;
                        ndev_match = true;
                        break;
                    }
                }
            }
            const bool is_link_local = ((g_ip >> 16) == 0xa9feu); // 169.254.0.0/16
            const int score = (is_rocev2 ? 100 : 0) +
                              (exact_ip ? 20 : 0) +
                              (exact_running ? 8 : 0) +
                              (!is_link_local ? 10 : 0) +
                              (ndev_match ? 4 : 0);
            if (score > best_score) {
                best_score = score;
                best_gid_idx = g;
                best_ip = g_ip;
                best_nm = nm;
                best_gid = gid;
                snprintf(best_ndev, sizeof(best_ndev), "%s", ndev_buf);
            }
        }
        ibv_close_device(ctx);
        if (best_gid_idx < 0 || best_ip == 0) continue;

        DiscoveredNic dn{};
        snprintf(dn.dev_name, sizeof(dn.dev_name), "%s", dname);
        snprintf(dn.netdev_name, sizeof(dn.netdev_name), "%s", best_ndev);
        dn.ipv4 = best_ip;
        dn.netmask = best_nm;
        dn.gid_index = best_gid_idx;
        dn.active_mtu = mtu;
        dn.gid = best_gid;
        out.push_back(dn);
    }

    ibv_free_device_list(dev_list);
    // Deterministic sort by IPv4 so rail ordering is identical across runs
    std::sort(out.begin(), out.end(), [](const DiscoveredNic& a, const DiscoveredNic& b) {
        if (a.ipv4 != b.ipv4) return a.ipv4 < b.ipv4;
        return strcmp(a.dev_name, b.dev_name) < 0;
    });
    return !out.empty();
}

} // anonymous namespace

// ----------------------------------------------------------------------------
// Shared RDMA core state
// ----------------------------------------------------------------------------
struct RdmaCore {
    bool sim = false;
    int rank = 0;
    int world_size = 3;
    int prefill_cap = MAX_PREFILL_CHUNK;
    TopoMode topo_mode = TOPO_HUB_3;
    int hub_rank = 1;               // for TOPO_HUB_3: auto-detected hub rank (0, 1, or 2)
    int cyc[DSV41_MAX_WORLD] = {0, 1, 2, 3}; // for TOPO_RING_4: discovered 4-cycle
    int my_cyc_pos = 0;

    uint32_t slot_bytes = 0;
    uint32_t ring_bands = 0;
    bool model_barrier = false;
    std::atomic<bool> overlap_chunk{false};
    uint32_t peer_phase_bytes = 0;  // per-(peer, phase, parity_bank) staging size
    uint32_t peer_bank_bytes = 0;   // 3 * peer_phase_bytes (phases 0, 1, 2)
    uint32_t peer_stride_bytes = 0; // 2 * peer_bank_bytes (parity 0, 1) or slot_bytes on HUB_3
    uint32_t dual_min = DSV41_DEFAULT_DUAL_MIN;
    uint64_t timeout_ns = DSV41_DEFAULT_TIMEOUT_NS;

    // mapped ring allocation
    uint8_t* ring_host = nullptr;
    uint8_t* ring_dev = nullptr;
    RingMeta* meta_host = nullptr;
    RingMeta* meta_dev = nullptr;
    uint8_t* tx_host = nullptr;
    uint8_t* tx_dev = nullptr;
    uint8_t* rx_host = nullptr;
    uint8_t* rx_dev = nullptr;
    uint8_t* peer_in_host = nullptr;
    size_t total_bytes = 0;
    size_t saved_bytes = 0;

    // network state
    int num_nics = 0;
    NicState nics[DSV41_MAX_NICS];
    int num_peers = 0;
    PeerLink peers[DSV41_MAX_PEERS];
    int listen_fd = -1;
    int ctrl_fd = -1;
    int worker_fds[DSV41_MAX_WORLD] = {-1, -1, -1, -1};
    std::mutex ctrl_mu;

    // threads
    pthread_t poller_tid{};
    bool poller_started = false;
    std::atomic<bool> stop{false};
    int poller_cpu = 5;
    ComputePool pool;

    inline uint8_t* peer_p_buf(int pi, int phase, uint64_t seq) const {
        if (topo_mode == TOPO_HUB_3) {
            return peer_in_host + static_cast<size_t>(pi) * static_cast<size_t>(slot_bytes);
        }
        const size_t bank = static_cast<size_t>(seq & 1ull);
        return peer_in_host +
               static_cast<size_t>(pi) * static_cast<size_t>(peer_stride_bytes) +
               bank * static_cast<size_t>(peer_bank_bytes) +
               static_cast<size_t>(phase) * static_cast<size_t>(peer_phase_bytes);
    }

    inline int find_peer_idx(int target_rank) const {
        for (int pi = 0; pi < num_peers; ++pi) {
            if (peers[pi].peer_rank == target_rank) return pi;
        }
        return -1;
    }

    void destroy_ib() {
        for (int pi = 0; pi < num_peers; ++pi) {
            PeerLink& pl = peers[pi];
            for (int w = 0; w < pl.num_rails; ++w) {
                RailState& r = pl.rails[w];
                if (r.qp) { ibv_destroy_qp(r.qp); r.qp = nullptr; }
                if (r.send_cq) { ibv_destroy_cq(r.send_cq); r.send_cq = nullptr; }
                if (r.recv_cq) { ibv_destroy_cq(r.recv_cq); r.recv_cq = nullptr; }
            }
            pl.num_rails = 0;
        }
        for (int d = 0; d < num_nics; ++d) {
            NicState& n = nics[d];
            if (n.mr) { ibv_dereg_mr(n.mr); n.mr = nullptr; }
            if (n.pd) { ibv_dealloc_pd(n.pd); n.pd = nullptr; }
            if (n.ctx) { ibv_close_device(n.ctx); n.ctx = nullptr; }
        }
        num_nics = 0;
    }

    void close_control_sockets() {
        if (listen_fd >= 0) { ::close(listen_fd); listen_fd = -1; }
        if (ctrl_fd >= 0) {
            ::shutdown(ctrl_fd, SHUT_RDWR);
            ::close(ctrl_fd);
            ctrl_fd = -1;
        }
        for (int i = 0; i < DSV41_MAX_WORLD; ++i) {
            if (worker_fds[i] >= 0) {
                ::shutdown(worker_fds[i], SHUT_RDWR);
                ::close(worker_fds[i]);
                worker_fds[i] = -1;
            }
        }
    }
};

struct Tp3RdmaComm::Impl : RdmaCore {};

// ----------------------------------------------------------------------------
// IBVerbs helpers & Multi-Topology Pollers
// ----------------------------------------------------------------------------
namespace {

static inline uint32_t make_imm_tag(uint64_t seq, uint32_t phase) {
    return (static_cast<uint32_t>(seq & 0x0fffffffu) << 4) | (phase & 0xfu);
}

static bool post_one_recv(RailState* r) {
    struct ibv_recv_wr wr{};
    struct ibv_recv_wr* bad = nullptr;
    wr.wr_id = 0;
    wr.next = nullptr;
    wr.sg_list = nullptr;
    wr.num_sge = 0;
    if (ibv_post_recv(r->qp, &wr, &bad) != 0) {
        fprintf(stderr, "[DSV41_RDMA] ibv_post_recv failed\n");
        return false;
    }
    return true;
}

static bool post_rdma_write_imm(
    RdmaCore* im,
    RailState* r,
    const void* local_base,
    uint32_t local_off,
    uint64_t remote_addr,
    uint32_t remote_rkey,
    uint32_t len,
    uint64_t seq,
    uint32_t phase = 0u
) {
    if (len == 0) return true;
    if (r->outstanding_sends >= 32) {
        struct ibv_wc wc[16];
        while (r->outstanding_sends >= 32) {
            int n = ibv_poll_cq(r->send_cq, 16, wc);
            if (n < 0 || (n == 0 && im->stop.load(std::memory_order_relaxed))) return false;
            for (int i = 0; i < n; ++i) {
                if (wc[i].status != IBV_WC_SUCCESS) return false;
                r->outstanding_sends--;
            }
        }
    }
    struct ibv_sge sge{};
    sge.addr = reinterpret_cast<uintptr_t>(local_base) + static_cast<uintptr_t>(local_off);
    sge.length = len;
    sge.lkey = im->nics[r->nic_idx].mr->lkey;

    struct ibv_send_wr wr{};
    struct ibv_send_wr* bad = nullptr;
    wr.wr_id = seq;
    wr.next = nullptr;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.send_flags = IBV_SEND_SIGNALED | ((len <= 256u) ? IBV_SEND_INLINE : 0);
    wr.imm_data = htonl(make_imm_tag(seq, phase));
    wr.wr.rdma.remote_addr = remote_addr;
    wr.wr.rdma.rkey = remote_rkey;

    if (ibv_post_send(r->qp, &wr, &bad) != 0) {
        fprintf(stderr, "[DSV41_RDMA] ibv_post_send failed rank=%d seq=%llu phase=%u len=%u\n",
                im->rank, static_cast<unsigned long long>(seq), phase, len);
        return false;
    }
    r->outstanding_sends++;
    return true;
}

static bool drain_all_send_cqs(RdmaCore* im) {
    bool ok = true;
    struct ibv_wc wc[16];
    for (int pi = 0; pi < im->num_peers; ++pi) {
        PeerLink& pl = im->peers[pi];
        for (int w = 0; w < pl.num_rails; ++w) {
            RailState& r = pl.rails[w];
            for (;;) {
                int n = ibv_poll_cq(r.send_cq, 16, wc);
                if (n < 0) { ok = false; break; }
                if (n == 0) break;
                for (int i = 0; i < n; ++i) {
                    if (wc[i].status != IBV_WC_SUCCESS) {
                        fprintf(stderr,
                                "[DSV41_RDMA] send WC error rank=%d peer=%d rail=%d dev=%s status=%d(%s) vendor_err=0x%x wr_id=%llu\n",
                                im->rank, pl.peer_rank, w, im->nics[r.nic_idx].dev_name,
                                static_cast<int>(wc[i].status), ibv_wc_status_str(wc[i].status),
                                wc[i].vendor_err, static_cast<unsigned long long>(wc[i].wr_id));
                        ok = false;
                    }
                    if (r.outstanding_sends > 0) r.outstanding_sends--;
                }
            }
        }
    }
    // Preserve asynchronous CQ draining but never discard a send fault.
    if (!ok) __atomic_store_n(&im->meta_host->error_flag, 1u, __ATOMIC_RELEASE);
    return ok;
}

static void dump_rdma_wiring(RdmaCore* im) {
    char lip[20], rip[20];
    for (int d = 0; d < im->num_nics; ++d) {
        const NicState& n = im->nics[d];
        fmt_ipv4(n.ipv4, lip);
        fprintf(stderr, "[DSV41_RDMA_DBG] rank=%d nic[%d]=%s ip=%s gid_idx=%d mtu=%d mr_rkey=0x%x\n",
                im->rank, d, n.dev_name, lip, n.gid_index, n.active_mtu,
                n.mr ? n.mr->rkey : 0u);
    }
    for (int pi = 0; pi < im->num_peers; ++pi) {
        const PeerLink& pl = im->peers[pi];
        for (int w = 0; w < pl.num_rails; ++w) {
            const RailState& r = pl.rails[w];
            fmt_ipv4(im->nics[r.nic_idx].ipv4, lip);
            fmt_ipv4(gid_ipv4_host(r.remote_gid), rip);
            fprintf(stderr,
                    "[DSV41_RDMA_DBG] rank=%d peer=%d rail=%d dev=%s %s(gid=%d)->%s qpn=0x%x->0x%x psn=0x%x mtu=%d/%d rem_p0=0x%llx rem_rkey=0x%x\n",
                    im->rank, pl.peer_rank, w, im->nics[r.nic_idx].dev_name,
                    lip, r.local_gid_index, rip,
                    r.local_qpn, r.remote_qpn, r.local_psn, r.local_mtu, r.remote_mtu,
                    static_cast<unsigned long long>(r.remote_p0_sink), r.remote_rkey);
        }
    }
    fflush(stderr);
}

static void dump_watchdog_diagnostics(RdmaCore* im,
                                      const bool done[DSV41_MAX_PEERS][DSV41_MAX_RAILS],
                                      const int expected[DSV41_MAX_PEERS],
                                      int num_peers,
                                      uint64_t exp_seq,
                                      uint32_t exp_phase) {
    (void)drain_all_send_cqs(im);
    char lip[20], rip[20];
    for (int pi = 0; pi < num_peers; ++pi) {
        const PeerLink& pl = im->peers[pi];
        const int nr = expected[pi];
        for (int w = 0; w < nr; ++w) {
            const RailState& r = pl.rails[w];
            fmt_ipv4(im->nics[r.nic_idx].ipv4, lip);
            fmt_ipv4(gid_ipv4_host(r.remote_gid), rip);
            fprintf(stderr,
                    "[DSV41_RDMA]   rank=%d seq=%llu phase=%u peer=%d rail=%d state=%s dev=%s %s(gid=%d)->%s qpn=0x%x->0x%x rem_p0=0x%llx rem_rkey=0x%x out_sends=%u\n",
                    im->rank, static_cast<unsigned long long>(exp_seq), exp_phase,
                    pl.peer_rank, w, done[pi][w] ? "DONE" : "PENDING",
                    im->nics[r.nic_idx].dev_name, lip, r.local_gid_index, rip,
                    r.local_qpn, r.remote_qpn,
                    static_cast<unsigned long long>(r.remote_p0_sink), r.remote_rkey,
                    r.outstanding_sends);
        }
    }
    fflush(stderr);
}

static inline int rails_for_bytes(const PeerLink& pl, uint32_t nbytes, uint32_t dual_min) {
    if (nbytes == 0u || pl.num_rails <= 0) return 0;
    return (pl.num_rails >= 2 && nbytes >= dual_min) ? 2 : 1;
}

static inline void split_dual(uint32_t nbytes, uint32_t* half0, uint32_t* half1) {
    uint32_t h0 = (nbytes >> 1) & ~63u;
    if (h0 == 0) h0 = nbytes >> 1;
    if (h0 == 0) h0 = nbytes;
    *half0 = h0;
    *half1 = nbytes - h0;
}

static bool send_peer_striped(
    RdmaCore* im,
    PeerLink& pl,
    const void* local_ptr,
    uint64_t remote_addr0,
    uint64_t remote_addr1,
    uint32_t nbytes,
    uint64_t seq,
    uint32_t phase
) {
    if (nbytes == 0u) return true;
    const int nr = rails_for_bytes(pl, nbytes, im->dual_min);
    if (nr == 2) {
        uint32_t h0 = 0, h1 = 0;
        split_dual(nbytes, &h0, &h1);
        if (!post_rdma_write_imm(im, &pl.rails[0], local_ptr, 0,
                                 remote_addr0, pl.rails[0].remote_rkey, h0, seq, phase))
            return false;
        if (!post_rdma_write_imm(im, &pl.rails[1], local_ptr, h0,
                                 remote_addr1 + h0, pl.rails[1].remote_rkey, h1, seq, phase))
            return false;
        return true;
    }
    return post_rdma_write_imm(im, &pl.rails[0], local_ptr, 0,
                               remote_addr0, pl.rails[0].remote_rkey, nbytes, seq, phase);
}

struct NoTxProgress {
    bool operator()() const { return true; }
};

// The traced specialization samples the last completion on EACH side
// of a simultaneous receive. These intervals overlap and are not additive.
struct RingCqSample {
    int pi_left;
    uint64_t* seen;
    uint64_t* bytes;
    bool operator()() const { return true; }
    void hit(int pi, uint32_t n) const {
        const int side = pi == pi_left ? 0 : 1;
        seen[side] = mono_ns();
        bytes[side] += n;
    }
};

template <class TxProgress = NoTxProgress>
static bool wait_recvs(
    RdmaCore* im,
    uint64_t exp_seq,
    uint32_t exp_phase,
    const int expected[DSV41_MAX_PEERS],
    int num_peers,
    uint64_t deadline,
    TxProgress progress = {},
    uint32_t expected_bytes = 0u
) {
    bool done[DSV41_MAX_PEERS][DSV41_MAX_RAILS] = {};
    int pending = 0;
    for (int pi = 0; pi < num_peers; ++pi) {
        const int nr = expected[pi];
        for (int w = 0; w < nr; ++w) pending++;
    }
    const uint32_t exp_imm = make_imm_tag(exp_seq, exp_phase);
    uint32_t spins = 0;
    while (pending > 0) {
        if (im->stop.load(std::memory_order_relaxed)) return false;
        bool progressed = false;
        for (int pi = 0; pi < num_peers; ++pi) {
            PeerLink& pl = im->peers[pi];
            const int nr = expected[pi];
            for (int w = 0; w < nr; ++w) {
                if (done[pi][w]) continue;
                struct ibv_wc wc{};
                int n = ibv_poll_cq(pl.rails[w].recv_cq, 1, &wc);
                if (n < 0) {
                    fprintf(stderr, "[DSV41_RDMA] ibv_poll_cq recv error rank=%d\n", im->rank);
                    return false;
                }
                if (n > 0) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        fprintf(stderr, "[DSV41_RDMA] recv WC error rank=%d status=%d seq=%llu phase=%u\n",
                                im->rank, static_cast<int>(wc.status),
                                static_cast<unsigned long long>(exp_seq), exp_phase);
                        return false;
                    }
                    if (expected_bytes) {
                        uint32_t first = expected_bytes, last = 0u;
                        if (nr == 2) split_dual(expected_bytes, &first, &last);
                        if (!(wc.wc_flags & IBV_WC_WITH_IMM) || wc.byte_len != (w ? last : first)) {
                            fprintf(stderr,"[DSV41_RDMA] SP4 length mismatch rank=%d peer=%d rail=%d got=%u expected=%u\n",
                                    im->rank, pl.peer_rank, w, wc.byte_len, w ? last : first);
                            return false;
                        }
                    }
                    if (ntohl(wc.imm_data) != exp_imm) {
                        fprintf(stderr, "[DSV41_RDMA] TAG MISMATCH rank=%d peer=%d rail=%d got=0x%x exp=0x%x (seq=%llu phase=%u)\n",
                                im->rank, pl.peer_rank, w, ntohl(wc.imm_data), exp_imm,
                                static_cast<unsigned long long>(exp_seq), exp_phase);
                        return false;
                    }
                    if constexpr (std::is_same_v<TxProgress, RingCqSample>)
                        progress.hit(pi, wc.byte_len);
                    if (!post_one_recv(&pl.rails[w])) return false;
                    done[pi][w] = true;
                    pending--;
                    progressed = true;
                }
            }
        }
        if (!progressed) {
            ++spins;
            if ((spins & 31u) == 0u && !progress()) return false;
            if ((spins & 1023u) == 0u) {
                if (!drain_all_send_cqs(im)) {
                    fprintf(stderr, "[DSV41_RDMA] SEND FAULT during wait_recvs rank=%d seq=%llu phase=%u pending=%d\n",
                            im->rank, static_cast<unsigned long long>(exp_seq), exp_phase, pending);
                    dump_watchdog_diagnostics(im, done, expected, num_peers, exp_seq, exp_phase);
                    return false;
                }
                if (deadline > 0ull && mono_ns() > deadline) {
                    fprintf(stderr, "[DSV41_RDMA] WATCHDOG TIMEOUT rank=%d seq=%llu phase=%u pending=%d\n",
                            im->rank, static_cast<unsigned long long>(exp_seq), exp_phase, pending);
                    dump_watchdog_diagnostics(im, done, expected, num_peers, exp_seq, exp_phase);
                    return false;
                }
            }
            cpu_relax();
        }
    }
    return true;
}

static inline uint32_t elem_tx_bytes(uint32_t op) {
    switch (op) {
        case OP_BF16_AR:     return 2u;
        case OP_F32_TO_BF16: return 4u;
        case OP_F32_INPLACE: return 4u;
        case OP_TOPK1_MAX:   return static_cast<uint32_t>(sizeof(Top1Pair));
        default:             return 0u;
    }
}

static inline uint32_t elem_rx_bytes(uint32_t op) {
    switch (op) {
        case OP_BF16_AR:     return 2u;
        case OP_F32_TO_BF16: return 2u;
        case OP_F32_INPLACE: return 4u;
        case OP_TOPK1_MAX:   return static_cast<uint32_t>(sizeof(Top1Pair));
        default:             return 0u;
    }
}

static bool validate_ctrl(const SlotCtrl* sc, uint32_t* out_op, uint32_t* out_count,
                          uint32_t* out_tx, uint32_t* out_rx, uint32_t* out_slice_off,
                          uint32_t slot_bytes) {
    const uint32_t kind = sc->op_kind;
    const uint32_t op = kind == OP_DIRECT_TX ? uint32_t(OP_BF16_AR) : kind;
    const uint32_t count = sc->count;
    const uint32_t tx = sc->nbytes;
    const uint32_t rx = sc->out_nbytes;
    const uint32_t soff = sc->slice_off;
    if (op > OP_TOPK1_MAX || count == 0u) return false;
    const uint64_t exp_tx = static_cast<uint64_t>(count) * elem_tx_bytes(op);
    const uint64_t exp_rx = static_cast<uint64_t>(count) * elem_rx_bytes(op);
    if (exp_tx != tx || exp_rx != rx) return false;
    if (tx > slot_bytes || rx > slot_bytes || static_cast<uint64_t>(soff) + tx > slot_bytes) return false;
    *out_op = op;
    *out_count = count;
    *out_tx = tx;
    *out_rx = rx;
    *out_slice_off = soff;
    return true;
}

static inline void run_local_reduction(RdmaCore* im, ReduceCtx& ctx, uint32_t out_bytes) {
    if (ctx.count <= 0) return;
    if (ctx.op == OP_TOPK1_MAX) {
        reduce_top1_all(&ctx);
    } else if (im->topo_mode == TOPO_HUB_3 && ctx.op == OP_BF16_AR &&
               out_bytes <= MAX_VERIFY_ROWS * HIDDEN_DIM * 2u) {
        // A wide verification step exceeds 192 KiB at 20 rows. A single
        // hub core is faster here than waking and joining the worker pool.
        reduce_slice_n(&ctx, 0, 1);
    } else if (out_bytes > 192u * 1024u && im->pool.nworkers > 0) {
        im->pool.run(reduce_slice_n, &ctx);
    } else {
        reduce_slice_n(&ctx, 0, 1);
    }
}

static inline void partition_shards(uint32_t count, int nshards,
                                    uint32_t e_off[DSV41_MAX_WORLD],
                                    uint32_t e_cnt[DSV41_MAX_WORLD]) {
    // 64-element-aligned shards (128B BF16 / 256B FP32) for clean cacheline & dual-rail splits
    uint32_t base = ((count / static_cast<uint32_t>(nshards)) + 63u) & ~63u;
    uint32_t cur = 0;
    for (int s = 0; s < nshards; ++s) {
        e_off[s] = cur;
        uint32_t rem = (cur < count) ? (count - cur) : 0u;
        uint32_t take = (s == nshards - 1) ? rem : std::min(base, rem);
        e_cnt[s] = take;
        cur += take;
    }
}

// ----------------------------------------------------------------------------
// Poller 1A & 1B: TOPO_HUB_3 (Any Rank {0,1,2} as Hub + 8-Deep TX Lookahead Pipeline)
// ----------------------------------------------------------------------------
static void* hub3_leaf_poller_main(void* arg) {
    RdmaCore* im = reinterpret_cast<RdmaCore*>(arg);
    pin_current_thread_cpu(im->poller_cpu);
    RingMeta* meta = im->meta_host;
    PeerLink& pl = im->peers[0];
    uint64_t tx_seq = 1;
    uint64_t rx_seq = 1;
    uint32_t inflight_out_bytes[DSV41_SLOTS] = {};

    // Later slices become visible while the first result is still in flight.
    // Continue servicing TX in the CQ wait. A new independent collective
    // starts at offset zero and must not reuse a pending input buffer here.
    auto post_ready = [&](bool continuation_only) -> bool {
        while (tx_seq < rx_seq + 8ull) {
            const int tslot = static_cast<int>(tx_seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
            SlotCtrl* tsc = &meta->ctrl[tslot];
            if (__atomic_load_n(&tsc->tx_ready_seq, __ATOMIC_ACQUIRE) != tx_seq) break;

            if (continuation_only && tsc->slice_off == 0u) break;
            uint32_t op = 0, count = 0, tx_nbytes = 0, out_nbytes = 0, soff = 0;
            bool ok = validate_ctrl(tsc, &op, &count, &tx_nbytes, &out_nbytes, &soff, im->slot_bytes);
            if (!ok) {
                __atomic_store_n(&meta->error_flag, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&meta->rx_done_seq, tx_seq, __ATOMIC_RELEASE);
                return false;
            }
            uint8_t* tx_slot = im->tx_host + (tsc->op_kind == OP_DIRECT_TX
                ? size_t(soff) : size_t(tslot) * im->slot_bytes);
            if (!send_peer_striped(im, pl, tx_slot,
                                   pl.rails[0].remote_p0_sink + soff,
                                   pl.rails[1].remote_p0_sink + soff,
                                   tx_nbytes, tx_seq, 0u)) {
                __atomic_store_n(&meta->error_flag, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&meta->rx_done_seq, tx_seq, __ATOMIC_RELEASE);
                return false;
            }
            inflight_out_bytes[tslot] = out_nbytes;
            tx_seq++;
        }
        return true;
    };

    while (!im->stop.load(std::memory_order_relaxed)) {
        if (!post_ready(false)) return nullptr;
        if (rx_seq >= tx_seq) {
            cpu_relax();
            continue;
        }

        const int rslot = static_cast<int>(rx_seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
        const uint32_t out_nbytes = inflight_out_bytes[rslot];
        const uint64_t deadline = mono_ns() + im->timeout_ns;
        int expected[DSV41_MAX_PEERS] = {rails_for_bytes(pl, out_nbytes, im->dual_min), 0, 0};
        // Small decode messages cannot have a pending continuation.
        const bool ok = out_nbytes < (256u << 10)
            ? wait_recvs(im, rx_seq, 0u, expected, 1, deadline)
            : wait_recvs(im, rx_seq, 0u, expected, 1, deadline, [&]() { return post_ready(true); });

        __sync_synchronize();
        if (ok) {
            __atomic_store_n(&meta->rx_done_seq, rx_seq, __ATOMIC_RELEASE);
        } else {
            __atomic_store_n(&meta->error_flag, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&meta->rx_done_seq, rx_seq, __ATOMIC_RELEASE);
            return nullptr;
        }
        if ((rx_seq & 7ull) == 0ull) (void)drain_all_send_cqs(im);
        rx_seq++;
    }
    return nullptr;
}

static void* hub3_hub_poller_main(void* arg) {
    RdmaCore* im = reinterpret_cast<RdmaCore*>(arg);
    pin_current_thread_cpu(im->poller_cpu);
    RingMeta* meta = im->meta_host;
    uint64_t next_seq = 1;
    while (!im->stop.load(std::memory_order_relaxed)) {
        const int slot = static_cast<int>(next_seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
        SlotCtrl* sc = &meta->ctrl[slot];
        if (__atomic_load_n(&sc->tx_ready_seq, __ATOMIC_ACQUIRE) != next_seq) {
            cpu_relax();
            continue;
        }
        uint32_t op = 0, count = 0, tx_nbytes = 0, out_nbytes = 0, soff = 0;
        bool ok = validate_ctrl(sc, &op, &count, &tx_nbytes, &out_nbytes, &soff, im->slot_bytes);
        const uint64_t deadline = mono_ns() + im->timeout_ns;

        if (ok) {
            int expected_tx[DSV41_MAX_PEERS] = {
                rails_for_bytes(im->peers[0], tx_nbytes, im->dual_min),
                rails_for_bytes(im->peers[1], tx_nbytes, im->dual_min),
                0
            };
            ok = wait_recvs(im, next_seq, 0u, expected_tx, 2, deadline);
        }

        if (ok) {
            uint8_t* local_tx = im->tx_host + (sc->op_kind == OP_DIRECT_TX
                ? size_t(soff) : size_t(slot) * im->slot_bytes);
            uint8_t* local_rx = im->rx_host + static_cast<size_t>(slot) * im->slot_bytes;
            ReduceCtx ctx{};
            ctx.op = static_cast<int>(op);
            ctx.world_size = 3;
            ctx.count = static_cast<int>(count);
            ctx.r[im->rank] = local_tx;
            ctx.r[im->peers[0].peer_rank] = im->peer_p_buf(0, 0, next_seq) + soff;
            ctx.r[im->peers[1].peer_rank] = im->peer_p_buf(1, 0, next_seq) + soff;
            ctx.out = local_rx;

            run_local_reduction(im, ctx, out_nbytes);
            __sync_synchronize();

            for (int pi = 0; pi < 2 && ok; ++pi) {
                PeerLink& pl = im->peers[pi];
                uint64_t dst0 = pl.rails[0].remote_result_base +
                                static_cast<uint64_t>(slot) * pl.rails[0].remote_stride;
                uint64_t dst1 = pl.rails[1].remote_result_base +
                                static_cast<uint64_t>(slot) * pl.rails[1].remote_stride;
                if (!send_peer_striped(im, pl, local_rx, dst0, dst1, out_nbytes, next_seq, 0u))
                    ok = false;
            }
            __sync_synchronize();
        }

        if (ok) {
            __atomic_store_n(&meta->rx_done_seq, next_seq, __ATOMIC_RELEASE);
        } else {
            __atomic_store_n(&meta->error_flag, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&meta->rx_done_seq, next_seq, __ATOMIC_RELEASE);
            return nullptr;
        }
        if ((next_seq & 7ull) == 0ull) (void)drain_all_send_cqs(im);
        next_seq++;
    }
    return nullptr;
}

// ----------------------------------------------------------------------------
// Poller 2: TOPO_MESH_3 & TOPO_MESH_4 (3-Spark Triangle Ring or 3/4-Spark Switched Fabric)
//   * Small (<=256 KiB or Top1): 1-Hop Direct AllGather + local canonical sum
//   * Large (>256 KiB): 1-Hop N-Shard Owner Scatter + Nx parallel ARM Reduce + 1-Hop Broadcast
// ----------------------------------------------------------------------------
static void* mesh_poller_main(void* arg) {
    RdmaCore* im = reinterpret_cast<RdmaCore*>(arg);
    pin_current_thread_cpu(im->poller_cpu);
    RingMeta* meta = im->meta_host;
    const int W = im->world_size;
    const int NP = im->num_peers; // W - 1
    uint64_t next_seq = 1;

    while (!im->stop.load(std::memory_order_relaxed)) {
        const int slot = static_cast<int>(next_seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
        SlotCtrl* sc = &meta->ctrl[slot];
        if (__atomic_load_n(&sc->tx_ready_seq, __ATOMIC_ACQUIRE) != next_seq) {
            cpu_relax();
            continue;
        }
        uint32_t op = 0, count = 0, tx_nbytes = 0, out_nbytes = 0, soff = 0;
        bool ok = validate_ctrl(sc, &op, &count, &tx_nbytes, &out_nbytes, &soff, im->slot_bytes);
        const uint64_t deadline = mono_ns() + im->timeout_ns;
        uint8_t* local_tx = im->tx_host + static_cast<size_t>(slot) * im->slot_bytes;
        uint8_t* local_rx = im->rx_host + static_cast<size_t>(slot) * im->slot_bytes;
        const size_t bank_off = static_cast<size_t>(next_seq & 1ull) * im->peer_bank_bytes;

        if (__builtin_expect(rdma_debug_enabled() && next_seq <= 4ull, 0)) {
            fprintf(stderr,
                    "[DSV41_RDMA_DBG] mesh rank=%d seq=%llu op=%u count=%u tx=%u out=%u bank_off=0x%zx slot=%d ok=%d\n",
                    im->rank, static_cast<unsigned long long>(next_seq), op, count, tx_nbytes, out_nbytes,
                    bank_off, slot, int(ok));
            fflush(stderr);
        }

        if (ok && (op == OP_TOPK1_MAX || tx_nbytes <= DSV41_SMALL_DIRECT_MAX)) {
            // 1-Hop Direct AllGather across all peers simultaneously
            int expected[DSV41_MAX_PEERS] = {};
            for (int pi = 0; pi < NP && ok; ++pi) {
                PeerLink& pl = im->peers[pi];
                expected[pi] = rails_for_bytes(pl, tx_nbytes, im->dual_min);
                if (!send_peer_striped(im, pl, local_tx,
                                       pl.rails[0].remote_p0_sink + bank_off,
                                       pl.rails[1].remote_p0_sink + bank_off,
                                       tx_nbytes, next_seq, 0u)) ok = false;
            }
            if (ok) ok = wait_recvs(im, next_seq, 0u, expected, NP, deadline);
            if (ok) {
                ReduceCtx ctx{};
                ctx.op = static_cast<int>(op);
                ctx.world_size = W;
                ctx.count = static_cast<int>(count);
                ctx.r[im->rank] = local_tx;
                for (int pi = 0; pi < NP; ++pi) {
                    ctx.r[im->peers[pi].peer_rank] = im->peer_p_buf(pi, 0, next_seq);
                }
                ctx.out = local_rx;
                run_local_reduction(im, ctx, out_nbytes);
                __sync_synchronize();
            }
        } else if (ok) {
            // 1-Hop N-Shard Owner Scatter + Parallel Distributed ARM Reduction + 1-Hop Owner Broadcast
            uint32_t e_off[DSV41_MAX_WORLD] = {}, e_cnt[DSV41_MAX_WORLD] = {};
            partition_shards(count, W, e_off, e_cnt);
            const uint32_t txb = elem_tx_bytes(op);
            const uint32_t rxb = elem_rx_bytes(op);

            int exp_p0[DSV41_MAX_PEERS] = {};
            const uint32_t my_tx_len = e_cnt[im->rank] * txb;
            for (int pi = 0; pi < NP && ok; ++pi) {
                PeerLink& pl = im->peers[pi];
                const int pr = pl.peer_rank;
                const uint32_t send_len = e_cnt[pr] * txb;
                exp_p0[pi] = rails_for_bytes(pl, my_tx_len, im->dual_min);
                if (!send_peer_striped(im, pl, local_tx + static_cast<size_t>(e_off[pr]) * txb,
                                       pl.rails[0].remote_p0_sink + bank_off,
                                       pl.rails[1].remote_p0_sink + bank_off,
                                       send_len, next_seq, 0u)) ok = false;
            }
            if (ok) ok = wait_recvs(im, next_seq, 0u, exp_p0, NP, deadline);

            const uint32_t my_rx_off = e_off[im->rank] * rxb;
            const uint32_t my_rx_len = e_cnt[im->rank] * rxb;
            if (ok && e_cnt[im->rank] > 0u) {
                ReduceCtx ctx{};
                ctx.op = static_cast<int>(op);
                ctx.world_size = W;
                ctx.count = static_cast<int>(e_cnt[im->rank]);
                ctx.r[im->rank] = local_tx + static_cast<size_t>(e_off[im->rank]) * txb;
                for (int pi = 0; pi < NP; ++pi) {
                    ctx.r[im->peers[pi].peer_rank] = im->peer_p_buf(pi, 0, next_seq);
                }
                ctx.out = local_rx + my_rx_off;
                run_local_reduction(im, ctx, my_rx_len);
                __sync_synchronize();
            }

            int exp_p1[DSV41_MAX_PEERS] = {};
            for (int pi = 0; pi < NP && ok; ++pi) {
                PeerLink& pl = im->peers[pi];
                const int pr = pl.peer_rank;
                exp_p1[pi] = rails_for_bytes(pl, e_cnt[pr] * rxb, im->dual_min);
                uint64_t dst0 = pl.rails[0].remote_result_base +
                                static_cast<uint64_t>(slot) * pl.rails[0].remote_stride + my_rx_off;
                uint64_t dst1 = pl.rails[1].remote_result_base +
                                static_cast<uint64_t>(slot) * pl.rails[1].remote_stride + my_rx_off;
                if (!send_peer_striped(im, pl, local_rx + my_rx_off, dst0, dst1,
                                       my_rx_len, next_seq, 1u)) ok = false;
            }
            if (ok) ok = wait_recvs(im, next_seq, 1u, exp_p1, NP, deadline);
            __sync_synchronize();
        }

        if (ok) {
            __atomic_store_n(&meta->rx_done_seq, next_seq, __ATOMIC_RELEASE);
        } else {
            __atomic_store_n(&meta->error_flag, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&meta->rx_done_seq, next_seq, __ATOMIC_RELEASE);
            return nullptr;
        }
        if ((next_seq & 7ull) == 0ull) (void)drain_all_send_cqs(im);
        next_seq++;
    }
    return nullptr;
}

// ----------------------------------------------------------------------------
// Poller 3: TOPO_RING_4 (4-Spark Dual-Rail 200G Square Ring c0<->c1<->c2<->c3<->c0)
//   * Small (<=256 KiB or Top1): 2-Hop Bidirectional AllGather + canonical (((r0+r1)+r2)+r3)
//   * Large (>256 KiB): 4-Shard Owner Gather + 4x parallel 14-core ARM Reduce + Bidirectional Broadcast
// ----------------------------------------------------------------------------
// Private diagnostic. No per-message allocation, stream synchronization
// or added network data. All buckets are local to one host poller thread.
struct RingTrace {
    struct Phase {
        uint64_t post[2]{}, wait{}, cq[2]{}, tx[2]{}, rx[2]{}, peak{}, peak_seq{};
    };
    Phase p[5]{};
    uint64_t start{}, last{}, first{}, count{}, small{}, gpu{}, sum{}, drain{}, payload{};
    void ready(uint64_t now, uint64_t seq) {
        if (!start) start = last = now;
        if (!count) first = seq;
        gpu += now - last;
        ++count;
    }
    void flush(int rank, int left, int right, uint64_t now) {
        if (!count) return;
        timespec ts{};
        clock_gettime(CLOCK_REALTIME, &ts);
        // Per phase, in ns/bytes: postL,postR,waitBoth,cqL,cqR,txL,txR,
        // rxL,rxR,maxWait,maxSeq. Only waitBoth counts toward total time.
        char body[5][288]{};
        using U = unsigned long long;
        for (int i = 0; i < 5; ++i) {
            const Phase& b = p[i];
            snprintf(body[i], sizeof(body[i]),
                     "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu",
                     U(b.post[0]), U(b.post[1]), U(b.wait), U(b.cq[0]), U(b.cq[1]),
                     U(b.tx[0]), U(b.tx[1]), U(b.rx[0]), U(b.rx[1]), U(b.peak), U(b.peak_seq));
        }
        fprintf(stderr, "RING_TRACE utc_ns=%llu rank=%d left=%d right=%d span_ns=%llu "
                "seq=%llu n=%llu small=%llu payload_B=%llu ready_ns=%llu sum_ns=%llu drain_ns=%llu "
                "p0=%s p1=%s p2=%s p3=%s p4=%s\n",
                U(ts.tv_sec) * 1000000000ull + U(ts.tv_nsec), rank, left, right, U(now - start),
                U(first), U(count), U(small), U(payload), U(gpu), U(sum), U(drain),
                body[0], body[1], body[2], body[3], body[4]);
        *this = RingTrace{};
        start = last = mono_ns();
    }
};

template <bool Trace>
static void* ring4_poller_run(void* arg) {
    RdmaCore* im = reinterpret_cast<RdmaCore*>(arg);
    pin_current_thread_cpu(im->poller_cpu);
    RingMeta* meta = im->meta_host;

    const int my_pos    = im->my_cyc_pos;
    const int left_pos  = (my_pos + 3) & 3;
    const int right_pos = (my_pos + 1) & 3;
    const int opp_pos   = (my_pos + 2) & 3;

    const int left_rank  = im->cyc[left_pos];
    const int right_rank = im->cyc[right_pos];
    const int opp_rank   = im->cyc[opp_pos];

    const int pi_left  = im->find_peer_idx(left_rank);
    const int pi_right = im->find_peer_idx(right_rank);
    PeerLink& pl_left  = im->peers[pi_left];
    PeerLink& pl_right = im->peers[pi_right];

    uint64_t next_seq = 1;
    RingTrace trace;
    // SP4 has distinct wire tags (5..14), while the trace indexes the
    // local exchange phases as 0..2. Normal collectives keep tags 0..4.
    uint32_t phase_base = 0;
    auto post = [&](PeerLink& peer, const void* src, uint64_t dst0, uint64_t dst1,
                    uint32_t bytes, uint64_t seq, uint32_t phase) {
        uint64_t t = 0;
        if constexpr (Trace) t = mono_ns();
        const bool ok = send_peer_striped(im, peer, src, dst0, dst1, bytes, seq, phase_base + phase);
        if constexpr (Trace) {
            const int d = &peer == &pl_left ? 0 : 1;
            trace.p[phase].post[d] += mono_ns() - t;
            trace.p[phase].tx[d] += bytes;
        }
        return ok;
    };
    auto receive = [&](uint32_t phase, const int* exp, uint64_t deadline, uint32_t bytes = 0u) {
        if constexpr (!Trace) {
            return wait_recvs(im, next_seq, phase_base + phase, exp, 2, deadline, NoTxProgress{}, bytes);
        } else {
            auto& b = trace.p[phase];
            uint64_t seen[2]{};
            const uint64_t t = mono_ns();
            const bool ok = wait_recvs(im, next_seq, phase_base + phase, exp, 2, deadline,
                                       RingCqSample{pi_left, seen, b.rx}, bytes);
            const uint64_t delay = mono_ns() - t;
            b.wait += delay;
            for (int d = 0; d < 2; ++d)
                if (seen[d]) b.cq[d] += seen[d] - t;
            if (delay > b.peak) { b.peak = delay; b.peak_seq = next_seq; }
            return ok;
        }
    };
    auto reduce = [&](ReduceCtx& ctx, uint32_t bytes) {
        uint64_t t = 0;
        if constexpr (Trace) t = mono_ns();
        run_local_reduction(im, ctx, bytes);
        if constexpr (Trace) trace.sum += mono_ns() - t;
    };
    while (!im->stop.load(std::memory_order_relaxed)) {
        const int slot = static_cast<int>(next_seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
        SlotCtrl* sc = &meta->ctrl[slot];
        if (__atomic_load_n(&sc->tx_ready_seq, __ATOMIC_ACQUIRE) != next_seq) {
            cpu_relax();
            continue;
        }
        if constexpr (Trace) trace.ready(mono_ns(), next_seq);
        uint32_t op = 0, count = 0, tx_nbytes = 0, out_nbytes = 0, soff = 0;
        const uint32_t kind = sc->op_kind;
        const bool sp = (im->ring_bands & RING_SP4) && kind >= OP_SP_RS_BF16 && kind <= OP_SP_AG_FP8;
        bool ok;
        phase_base = 0;
        if (sp) {
            op = kind;
            count = sc->count;
            tx_nbytes = sc->nbytes;
            out_nbytes = sc->out_nbytes;
            ok = count && !(count & 127u) && count <= im->slot_bytes / 4u &&
                 count <= im->peer_phase_bytes && !sc->slice_off &&
                 tx_nbytes == (kind <= OP_SP_RS_F32 ? 4u * count : count) &&
                 out_nbytes == 4u * count;
            phase_base = kind == OP_SP_RS_BF16 ? 5 : kind == OP_SP_RS_F32 ? 8 :
                         kind == OP_SP_AG_ROWS ? 11 : 13;
        } else {
            ok = validate_ctrl(sc, &op, &count, &tx_nbytes, &out_nbytes, &soff, im->slot_bytes);
        }
        if constexpr (Trace) trace.payload += tx_nbytes;
        const uint64_t deadline = mono_ns() + im->timeout_ns;
        uint8_t* local_tx = im->tx_host + static_cast<size_t>(slot) * im->slot_bytes;
        // Direct bands share TX slot zero. validate_ctrl checked the entire
        // [soff, soff + tx_nbytes) span and mapped OP_DIRECT_TX to BF16.
        // RX, parity staging, remote addresses and rank-indexed reduction
        // remain identical to one ordinary collective per band.
        if (ok && sc->op_kind == OP_DIRECT_TX)
            local_tx = im->tx_host + soff;
        uint8_t* local_rx = im->rx_host + static_cast<size_t>(slot) * im->slot_bytes;
        const size_t bank_off = static_cast<size_t>(next_seq & 1ull) * im->peer_bank_bytes;

        if (ok && sp) {
            if (slot == 0) local_tx = im->tx_host + size_t(DSV41_SLOTS / 2) * im->slot_bytes;
            // No CPU data reads, additions or copies. Address RX by *rank*,
            // not by cycle position. Each sender owns a disjoint shard of
            // the receiver's slot. The non-neighbor uses two disjoint halves.
            const uint32_t shard = count, half = shard / 2u;
            const uint64_t base = uint64_t(slot) * im->slot_bytes;
            auto write = [&](PeerLink& p, const void* src, int sender,
                             uint32_t off, uint32_t n, uint32_t phase) {
                const uint64_t start = base + uint64_t(sender) * shard + off;
                return post(p, src, p.rails[0].remote_result_base + start,
                            p.rails[1].remote_result_base + start, n, next_seq, phase);
            };
            auto wait = [&](uint32_t phase, uint32_t n) {
                int expected[DSV41_MAX_PEERS] = {};
                expected[pi_left] = rails_for_bytes(pl_left, n, im->dual_min);
                expected[pi_right] = rails_for_bytes(pl_right, n, im->dual_min);
                return receive(phase, expected, deadline, n);
            };
            if (op <= OP_SP_RS_F32) {
                // Queue both direct contributions behind the two relay inputs.
                // Each P0 sink is private to the sending peer and parity.
                auto via = [&](PeerLink& p, uint32_t offset) {
                    return post(p, local_tx + opp_rank * shard + offset,
                                p.rails[0].remote_p0_sink + bank_off,
                                p.rails[1].remote_p0_sink + bank_off, half, next_seq, 0);
                };
                ok = via(pl_right, 0) && via(pl_left, half) &&
                     write(pl_right, local_tx + right_rank * shard, im->rank, 0, shard, 1) &&
                     write(pl_left, local_tx + left_rank * shard, im->rank, 0, shard, 1) &&
                     wait(0, half) &&
                     write(pl_right, im->peer_p_buf(pi_left, 0, next_seq), left_rank, 0, half, 2) &&
                     write(pl_left, im->peer_p_buf(pi_right, 0, next_seq), right_rank, half, half, 2) &&
                     wait(1, shard) && wait(2, half);
            } else {
                // Send only the owner payload. Forward the lower half of the
                // left child and upper half of the right child to the opposite.
                ok = write(pl_right, local_tx, im->rank, 0, shard, 0) &&
                     write(pl_left, local_tx, im->rank, 0, shard, 0) &&
                     wait(0, shard) &&
                     write(pl_right, local_rx + left_rank * shard, left_rank, 0, half, 1) &&
                     write(pl_left, local_rx + right_rank * shard + half, right_rank, half, half, 1) &&
                     wait(1, half);
            }
            __sync_synchronize();
        } else if (ok && (op == OP_TOPK1_MAX || tx_nbytes <= DSV41_SMALL_DIRECT_MAX)) {
            if constexpr (Trace) ++trace.small;
            // Hop 1: Send local_tx simultaneously to Left and Right
            int exp0[DSV41_MAX_PEERS] = {};
            exp0[pi_left]  = rails_for_bytes(pl_left,  tx_nbytes, im->dual_min);
            exp0[pi_right] = rails_for_bytes(pl_right, tx_nbytes, im->dual_min);
            if (!post(pl_left, local_tx,
                                   pl_left.rails[0].remote_p0_sink + bank_off,
                                   pl_left.rails[1].remote_p0_sink + bank_off,
                                   tx_nbytes, next_seq, 0u)) ok = false;
            if (ok && !post(pl_right, local_tx,
                                         pl_right.rails[0].remote_p0_sink + bank_off,
                                         pl_right.rails[1].remote_p0_sink + bank_off,
                                         tx_nbytes, next_seq, 0u)) ok = false;
            if (ok) ok = receive(0u, exp0, deadline);

            // A direct verifier reuses TX at offset zero after each collective.
            // Forward complementary halves through both neighbors, so BOTH
            // neighbors must have received our Hop 1 before TX can be reused.
            // Each phase-1 input lives in its own peer's staging bank.
            const bool half = (im->ring_bands & RING_VERIFY) && op == OP_BF16_AR &&
                              count >= 4u * HIDDEN_DIM && count % HIDDEN_DIM == 0u;
            const uint32_t first = half ? tx_nbytes / 2u : tx_nbytes;
            int exp1[DSV41_MAX_PEERS] = {};
            exp1[pi_left] = rails_for_bytes(pl_left, first, im->dual_min);
            if (ok && !post(pl_right, im->peer_p_buf(pi_left, 0, next_seq),
                                         pl_right.rails[0].remote_p1_sink + bank_off,
                                         pl_right.rails[1].remote_p1_sink + bank_off,
                                         first, next_seq, 1u)) ok = false;
            if (half) {
                exp1[pi_right] = rails_for_bytes(pl_right, first, im->dual_min);
                if (ok && !post(pl_left, im->peer_p_buf(pi_right, 0, next_seq) + first,
                                             pl_left.rails[0].remote_p1_sink + bank_off + first,
                                             pl_left.rails[1].remote_p1_sink + bank_off + first,
                                             first, next_seq, 1u)) ok = false;
            }
            if (ok) ok = receive(1u, exp1, deadline);
            if (ok) {
                for (int h = 0; h < (half ? 2 : 1); ++h) {
                    const uint32_t off = h * first;
                    ReduceCtx ctx{};
                    ctx.op = static_cast<int>(op);
                    ctx.world_size = 4;
                    ctx.count = static_cast<int>(half ? count / 2u : count);
                    ctx.r[im->rank]   = local_tx + off;
                    ctx.r[left_rank]  = im->peer_p_buf(pi_left,  0, next_seq) + off;
                    ctx.r[right_rank] = im->peer_p_buf(pi_right, 0, next_seq) + off;
                    ctx.r[opp_rank]   = im->peer_p_buf(h ? pi_right : pi_left, 1, next_seq) + off;
                    ctx.out = local_rx + off;
                    reduce(ctx, half ? first : out_nbytes);
                }
                __sync_synchronize();
            }
        } else if (ok && op == OP_BF16_AR && im->overlap_chunk.load(std::memory_order_acquire) &&
                   tx_nbytes >= (1u << 20) && !(count & 255u) &&
                   tx_nbytes / 8u >= im->dual_min) {
            // Four equal shards, each split on a 64-byte boundary. Each rank owns
            // shard my_pos in cycle order. Sum inputs are indexed by rank below.
            const uint32_t shard = tx_nbytes / 4, half = shard / 2;
            const uint32_t mine = my_pos * shard;
            const uint32_t left = left_pos * shard, right = right_pos * shard;
            const uint32_t opp = opp_pos * shard;
            int small[DSV41_MAX_PEERS] = {}, large[DSV41_MAX_PEERS] = {};
            small[pi_left] = rails_for_bytes(pl_left, half, im->dual_min);
            small[pi_right] = rails_for_bytes(pl_right, half, im->dual_min);
            large[pi_left] = rails_for_bytes(pl_left, shard, im->dual_min);
            large[pi_right] = rails_for_bytes(pl_right, shard, im->dual_min);

            // First send the opposite owner's two halves through different
            // neighbors. Immediately queue the adjacent owners' full shards.
            // Each RC queue consumes phases 0,1,2 in order, with one receive
            // per active rail. Only phase 0 data must be ready to relay.
            auto gather = [&](PeerLink& pl, const void* src, uint32_t phase, uint32_t bytes) {
                auto dest = [&](const auto& r) {
                    return bank_off + (phase == 0 ? r.remote_p0_sink :
                                       phase == 1 ? r.remote_p1_sink : r.remote_p2_sink);
                };
                return post(pl, src, dest(pl.rails[0]), dest(pl.rails[1]), bytes, next_seq, phase);
            };
            ok = gather(pl_right, local_tx + opp, 0, half) &&
                 gather(pl_left, local_tx + opp + half, 0, half) &&
                 gather(pl_right, local_tx + right, 1, shard) &&
                 gather(pl_left, local_tx + left, 1, shard) &&
                 receive(0, small, deadline) &&
                 gather(pl_right, im->peer_p_buf(pi_left, 0, next_seq), 2, half) &&
                 gather(pl_left, im->peer_p_buf(pi_right, 0, next_seq), 2, half) &&
                 receive(1, large, deadline) && receive(2, small, deadline);
            ReduceCtx pair[2]{};
            for (int h = 0; h < 2; ++h) {
                ReduceCtx& c = pair[h];
                c.op = OP_BF16_AR;
                c.world_size = 4;
                c.count = int(half / 2);
                c.r[im->rank]   = local_tx + mine + h * half;
                c.r[left_rank]  = im->peer_p_buf(pi_left, 1, next_seq) + h * half;
                c.r[right_rank] = im->peer_p_buf(pi_right, 1, next_seq) + h * half;
                c.r[opp_rank]   = im->peer_p_buf(h ? pi_right : pi_left, 2, next_seq);
                c.out = local_rx + mine + h * half;
            }
            auto publish = [&](PeerLink& pl, uint32_t off, uint32_t bytes, uint32_t phase) {
                auto dest = [&](const auto& r) {
                    return r.remote_result_base + uint64_t(slot) * r.remote_stride + off;
                };
                return post(pl, local_rx + off, dest(pl.rails[0]), dest(pl.rails[1]),
                            bytes, next_seq, phase);
            };
            if (ok) {
                // Each wave carries one half-shard per direction. Overlap
                // reducing B with the direct sends of A. On each RC queue
                // both phase-4 writes are ordered, disjoint and equally sized.
                reduce(pair[0], half);
                __sync_synchronize();
                ok = publish(pl_right, mine, half, 3) && publish(pl_left, mine, half, 3);
                if (ok) {
                    reduce(pair[1], half);
                    __sync_synchronize();
                    ok = receive(3, small, deadline) &&
                         publish(pl_right, left, half, 4) && publish(pl_left, mine + half, half, 4) &&
                         receive(4, small, deadline) &&
                         publish(pl_right, mine + half, half, 4) && publish(pl_left, right + half, half, 4) &&
                         receive(4, small, deadline);
                }
            }
            __sync_synchronize();
        } else if (ok) {
            // Large Prefill: 4-Shard Owner Gather + 4x Parallel ARM Reduce + Bidirectional Owner Broadcast
            uint32_t e_off[DSV41_MAX_WORLD] = {}, e_cnt[DSV41_MAX_WORLD] = {};
            partition_shards(count, 4, e_off, e_cnt);
            const uint32_t txb = elem_tx_bytes(op);
            const uint32_t rxb = elem_rx_bytes(op);

            // Phase 0: Right <- S_opp (for relay), Left <- S_left (direct to owner)
            int exp0[DSV41_MAX_PEERS] = {};
            exp0[pi_left]  = rails_for_bytes(pl_left,  e_cnt[right_pos] * txb, im->dual_min);
            exp0[pi_right] = rails_for_bytes(pl_right, e_cnt[my_pos]    * txb, im->dual_min);
            if (!post(pl_right,
                                   local_tx + static_cast<size_t>(e_off[opp_pos]) * txb,
                                   pl_right.rails[0].remote_p0_sink + bank_off,
                                   pl_right.rails[1].remote_p0_sink + bank_off,
                                   e_cnt[opp_pos] * txb, next_seq, 0u)) ok = false;
            if (ok && !post(pl_left,
                                         local_tx + static_cast<size_t>(e_off[left_pos]) * txb,
                                         pl_left.rails[0].remote_p0_sink + bank_off,
                                         pl_left.rails[1].remote_p0_sink + bank_off,
                                         e_cnt[left_pos] * txb, next_seq, 0u)) ok = false;
            if (ok) ok = receive(0u, exp0, deadline);

            // Phase 1: Right <- S_right (direct to owner)
            int exp1[DSV41_MAX_PEERS] = {};
            exp1[pi_left] = rails_for_bytes(pl_left, e_cnt[my_pos] * txb, im->dual_min);
            if (ok && !post(pl_right,
                                         local_tx + static_cast<size_t>(e_off[right_pos]) * txb,
                                         pl_right.rails[0].remote_p1_sink + bank_off,
                                         pl_right.rails[1].remote_p1_sink + bank_off,
                                         e_cnt[right_pos] * txb, next_seq, 1u)) ok = false;
            if (ok) ok = receive(1u, exp1, deadline);

            // Phase 2: Relay Left's S_right (in p0[pi_left]) -> Right (arrives at owner as opp's shard)
            int exp2[DSV41_MAX_PEERS] = {};
            exp2[pi_left] = rails_for_bytes(pl_left, e_cnt[my_pos] * txb, im->dual_min);
            if (ok && !post(pl_right,
                                         im->peer_p_buf(pi_left, 0, next_seq),
                                         pl_right.rails[0].remote_p2_sink + bank_off,
                                         pl_right.rails[1].remote_p2_sink + bank_off,
                                         e_cnt[right_pos] * txb, next_seq, 2u)) ok = false;
            if (ok) ok = receive(2u, exp2, deadline);

            // Parallel 14-core ARM Reduction on owned shard S_{my_pos} across all 4 Sparks simultaneously!
            const uint32_t my_rx_off = e_off[my_pos] * rxb;
            const uint32_t my_rx_len = e_cnt[my_pos] * rxb;
            if (ok && e_cnt[my_pos] > 0u) {
                ReduceCtx ctx{};
                ctx.op = static_cast<int>(op);
                ctx.world_size = 4;
                ctx.count = static_cast<int>(e_cnt[my_pos]);
                ctx.r[im->rank]   = local_tx + static_cast<size_t>(e_off[my_pos]) * txb;
                ctx.r[right_rank] = im->peer_p_buf(pi_right, 0, next_seq);
                ctx.r[left_rank]  = im->peer_p_buf(pi_left,  1, next_seq);
                ctx.r[opp_rank]   = im->peer_p_buf(pi_left,  2, next_seq);
                ctx.out = local_rx + my_rx_off;
                reduce(ctx, my_rx_len);
                __sync_synchronize();
            }

            // Phase 3: Broadcast owned S_{my_pos} simultaneously to Right and Left rx_host[slot]
            int exp3[DSV41_MAX_PEERS] = {};
            exp3[pi_left]  = rails_for_bytes(pl_left,  e_cnt[left_pos]  * rxb, im->dual_min);
            exp3[pi_right] = rails_for_bytes(pl_right, e_cnt[right_pos] * rxb, im->dual_min);
            if (ok) {
                uint64_t rdst0 = pl_right.rails[0].remote_result_base +
                                 static_cast<uint64_t>(slot) * pl_right.rails[0].remote_stride + my_rx_off;
                uint64_t rdst1 = pl_right.rails[1].remote_result_base +
                                 static_cast<uint64_t>(slot) * pl_right.rails[1].remote_stride + my_rx_off;
                if (!post(pl_right, local_rx + my_rx_off, rdst0, rdst1,
                                       my_rx_len, next_seq, 3u)) ok = false;
            }
            if (ok) {
                uint64_t ldst0 = pl_left.rails[0].remote_result_base +
                                 static_cast<uint64_t>(slot) * pl_left.rails[0].remote_stride + my_rx_off;
                uint64_t ldst1 = pl_left.rails[1].remote_result_base +
                                 static_cast<uint64_t>(slot) * pl_left.rails[1].remote_stride + my_rx_off;
                if (!post(pl_left, local_rx + my_rx_off, ldst0, ldst1,
                                       my_rx_len, next_seq, 3u)) ok = false;
            }
            if (ok) ok = receive(3u, exp3, deadline);
            __sync_synchronize();

            // Phase 4: Relay S_{left_pos} (already sitting in local_rx + e_off[left_pos]*rxb!) to Right
            int exp4[DSV41_MAX_PEERS] = {};
            exp4[pi_left] = rails_for_bytes(pl_left, e_cnt[opp_pos] * rxb, im->dual_min);
            const uint32_t left_rx_off = e_off[left_pos] * rxb;
            const uint32_t left_rx_len = e_cnt[left_pos] * rxb;
            if (ok) {
                uint64_t rdst0 = pl_right.rails[0].remote_result_base +
                                 static_cast<uint64_t>(slot) * pl_right.rails[0].remote_stride + left_rx_off;
                uint64_t rdst1 = pl_right.rails[1].remote_result_base +
                                 static_cast<uint64_t>(slot) * pl_right.rails[1].remote_stride + left_rx_off;
                if (!post(pl_right, local_rx + left_rx_off, rdst0, rdst1,
                                       left_rx_len, next_seq, 4u)) ok = false;
            }
            if (ok) ok = receive(4u, exp4, deadline);
            __sync_synchronize();
        }

        if (ok) {
            __atomic_store_n(&meta->rx_done_seq, next_seq, __ATOMIC_RELEASE);
        } else {
            __atomic_store_n(&meta->error_flag, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&meta->rx_done_seq, next_seq, __ATOMIC_RELEASE);
            return nullptr;
        }
        if ((next_seq & 7ull) == 0ull) {
            uint64_t t = 0;
            if constexpr (Trace) t = mono_ns();
            (void)drain_all_send_cqs(im);
            if constexpr (Trace) trace.drain += mono_ns() - t;
        }
        if constexpr (Trace) {
            trace.last = mono_ns();
            if (trace.last - trace.start >= 1000000000ull)
                trace.flush(im->rank, left_rank, right_rank, trace.last);
        }
        next_seq++;
    }
    if constexpr (Trace) trace.flush(im->rank, left_rank, right_rank, trace.last);
    return nullptr;
}

static void* ring4_poller_main(void* arg) {
    return parse_env_int("DSV41_RING_TRACE", 0) == 1
        ? ring4_poller_run<true>(arg) : ring4_poller_run<false>(arg);
}

// ----------------------------------------------------------------------------
// TCP bootstrap + NIC catalog exchange + Auto-Topology solver
// ----------------------------------------------------------------------------
struct CtrlMsgHeader {
    uint32_t type; // 1 = StepControlCmd, 2 = prefill tokens
    uint32_t nbytes;
};

// run_worker_loop executes the decode planner and submits synchronous
// Engram misses on the same thread as recv_ctrl. On heterogeneous hosts
// keep that thread on the fastest allowed CPUs, away from both pollers.
// Never widen an inherited CPU mask. Leave homogeneous hosts unchanged.
static void prefer_fast_worker_cpus(int legacy_cpu) {
    cpu_set_t allowed, fast;
    if (pthread_getaffinity_np(pthread_self(), sizeof(allowed), &allowed) ||
        CPU_COUNT(&allowed) < 2) return;
    const int ring_cpu = parse_env_int("DSV41_V2_RDMA_CPU", 19);
    CPU_ZERO(&fast);
    unsigned peak = 0, low = ~0u;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &allowed)) continue;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE* f = fopen(path, "r");
        if (!f) return;
        unsigned freq = 0;
        const int ok = fscanf(f, "%u", &freq);
        fclose(f);
        if (ok != 1 || !freq) return;
        low = std::min(low, freq);
        if (freq > peak) { CPU_ZERO(&fast); peak = freq; }
        if (freq == peak && i != legacy_cpu && i != ring_cpu) CPU_SET(i, &fast);
    }
    if (peak > low && CPU_COUNT(&fast) >= 2)
        (void)pthread_setaffinity_np(pthread_self(), sizeof(fast), &fast);
    w72_apply_uclamp_min();
}

// ctrl_mu serializes complete frames. Preserve the two-part byte stream
// (including the command padding used by batch CRC), but offer the frame
// to every worker before draining a short write or a blocked socket.
template<class Cmd>
static bool send_ctrl_frame(RdmaCore* im, const CtrlMsgHeader& hdr, const Cmd* cmd) {
    static_assert(std::is_trivially_copyable_v<Cmd>);
    static const bool fast = parse_env_int("DSV41_W52_CTRL_FAST", 0) == 1;
    if (!fast) {
        for (int r = 1; r < im->world_size; ++r) {
            int fd = im->worker_fds[r];
            if (fd < 0 || tcp_send_all(fd, &hdr, sizeof(hdr)) ||
                tcp_send_all(fd, cmd, sizeof(Cmd))) return false;
        }
        return true;
    }
    unsigned char frame[sizeof(hdr) + sizeof(Cmd)];
    memcpy(frame, &hdr, sizeof(hdr));
    memcpy(frame + sizeof(hdr), cmd, sizeof(Cmd));
    size_t sent[DSV41_MAX_WORLD]{};
    for (int r = 1; r < im->world_size; ++r) {
        const int fd = im->worker_fds[r];
        if (fd < 0) return false;
        const ssize_t n = ::send(fd, frame, sizeof(frame), MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n > 0) sent[r] = size_t(n);
        else if (!n || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) return false;
    }
    for (int r = 1; r < im->world_size; ++r)
        if (sent[r] < sizeof(frame) &&
            tcp_send_all(im->worker_fds[r], frame + sent[r], sizeof(frame) - sent[r])) return false;
    return true;
}

static int tcp_open_and_exchange_catalog(
    RdmaCore* im,
    const char* head_ip,
    int port,
    const NodeNicCatalog* local_cat,
    NodeNicCatalog all_cats[DSV41_MAX_WORLD]
) {
    const int rank = im->rank;
    const int W = im->world_size;
    if (rank == 0) {
        int lfd = socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) { perror("socket"); return -1; }
        int opt = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = INADDR_ANY;
        if (bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            perror("bind"); ::close(lfd); return -1;
        }
        if (listen(lfd, 8) != 0) {
            perror("listen"); ::close(lfd); return -1;
        }
        all_cats[0] = *local_cat;
        uint32_t got = 1u;
        for (int c = 0; c < W - 1; ++c) {
            int conn = accept(lfd, nullptr, nullptr);
            if (conn < 0) { perror("accept"); ::close(lfd); return -1; }
            set_tcp_nodelay(conn);
            { timeval tv{5, 0}; setsockopt(conn, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)); }  // a client that connects and sends nothing cannot stall startup
            NodeNicCatalog cat{};
            if (tcp_recv_all(conn, &cat, sizeof(cat)) != 0 ||
                cat.rank == 0 || cat.rank >= static_cast<uint32_t>(W) ||
                cat.world_size != static_cast<uint32_t>(W) ||
                (got & (1u << cat.rank)) != 0u) {
                fprintf(stderr, "[DSV41_RDMA] ignoring non-worker connection on control port (rank=%u world=%u/%d)\n",
                        cat.rank, cat.world_size, W);
                ::close(conn); --c; continue;  // port scanners and health probes must not abort startup
            }
            { timeval tv0{0, 0}; setsockopt(conn, SOL_SOCKET, SO_RCVTIMEO, &tv0, sizeof(tv0)); }
            got |= (1u << cat.rank);
            all_cats[cat.rank] = cat;
            im->worker_fds[cat.rank] = conn;
        }
        ::close(lfd);
        im->listen_fd = -1;
        if (got != ((1u << W) - 1u)) return -1;
        for (int r = 1; r < W; ++r) {
            if (tcp_send_all(im->worker_fds[r], all_cats, sizeof(NodeNicCatalog) * W) != 0)
                return -1;
        }
    } else {
        int conn = -1;
        for (int attempt = 0; attempt < 6000; ++attempt) {
            int fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) return -1;
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            inet_pton(AF_INET, head_ip, &addr.sin_addr);
            if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                conn = fd;
                break;
            }
            ::close(fd);
            usleep(50000);
        }
        if (conn < 0) {
            fprintf(stderr, "[DSV41_RDMA] rank %d connect failed to %s:%d\n", rank, head_ip, port);
            return -1;
        }
        set_tcp_nodelay(conn);
        if (tcp_send_all(conn, local_cat, sizeof(NodeNicCatalog)) != 0 ||
            tcp_recv_all(conn, all_cats, sizeof(NodeNicCatalog) * W) != 0) {
            ::close(conn);
            return -1;
        }
        im->ctrl_fd = conn;
    }
    return 0;
}

static int tcp_exchange_handshakes(
    RdmaCore* im,
    const NodeHandshake* local_hs,
    NodeHandshake all_hs[DSV41_MAX_WORLD]
) {
    const int W = im->world_size;
    if (im->rank == 0) {
        all_hs[0] = *local_hs;
        for (int r = 1; r < W; ++r) {
            if (tcp_recv_all(im->worker_fds[r], &all_hs[r], sizeof(NodeHandshake)) != 0) return -1;
        }
        for (int r = 1; r < W; ++r) {
            if (tcp_send_all(im->worker_fds[r], all_hs, sizeof(NodeHandshake) * W) != 0) return -1;
        }
    } else {
        if (tcp_send_all(im->ctrl_fd, local_hs, sizeof(NodeHandshake)) != 0 ||
            tcp_recv_all(im->ctrl_fd, all_hs, sizeof(NodeHandshake) * W) != 0) return -1;
    }
    // Validate the complete matrix on every topology. Both peers must
    // agree on slot offsets and on how many completions to expect.
    for (int r = 0; r < W; ++r) {
        for (const auto& link : all_hs[r].to_peer) {
            if (link.num_rails > DSV41_MAX_RAILS) return -1;
            if (link.num_rails == 2 && link.ring_dual_min && link.ring_dual_min != im->dual_min) {
                fprintf(stderr, "[DSV41_RDMA] TP%d dual threshold mismatch at rank %d\n", W, r);
                return -1;
            }
            for (uint32_t w = 0; w < link.num_rails; ++w) {
                if (link.rail[w].slot_stride != im->slot_bytes) {
                    fprintf(stderr, "[DSV41_RDMA] TP%d slot size mismatch at rank %d\n", W, r);
                    return -1;
                }
            }
        }
    }
    return 0;
}

static int tcp_barrier_char(RdmaCore* im, char tok, uint64_t deadline = 0) {
    auto receive = [=](int fd) {
        // No other reader owns the control socket during initialization.
        while (deadline) {
            const uint64_t now = mono_ns();
            if (now >= deadline) return false;
            pollfd p{fd, POLLIN, 0};
            const int ms = int((deadline - now + 999999ull) / 1000000ull);
            const int n = ::poll(&p, 1, ms);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0 || !(p.revents & POLLIN)) return false;
            break;
        }
        char got = 0;
        return tcp_recv_all(fd, &got, 1) == 0 && got == tok;
    };
    const int W = im->world_size;
    if (im->rank == 0) {
        for (int r = 1; r < W; ++r) {
            if (!receive(im->worker_fds[r])) return -1;
        }
        for (int r = 1; r < W; ++r) {
            if (tcp_send_all(im->worker_fds[r], &tok, 1) != 0) return -1;
        }
    } else {
        if (tcp_send_all(im->ctrl_fd, &tok, 1) != 0 || !receive(im->ctrl_fd)) return -1;
    }
    return 0;
}

struct SolvedPairLink {
    int num_rails = 0;
    int nic_a[DSV41_MAX_RAILS] = {-1, -1}; // index into all_cats[a].nics
    int nic_b[DSV41_MAX_RAILS] = {-1, -1}; // index into all_cats[b].nics
};

static bool solve_cluster_topology(
    RdmaCore* im,
    const NodeNicCatalog all_cats[DSV41_MAX_WORLD],
    SolvedPairLink pair_links[DSV41_MAX_WORLD][DSV41_MAX_WORLD]
) {
    const int W = im->world_size;
    // Note: On point-to-point /24 or /30 subnets each NIC belongs to 1 link; on a shared switch
    // one NIC can talk to multiple peers! So track claimed NICs per-(a, b) pair, NOT globally,
    // while preferring point-to-point matches cleanly.
    for (int a = 0; a < W; ++a) {
        for (int b = a + 1; b < W; ++b) {
            bool used_a[DSV41_MAX_NICS] = {};
            bool used_b[DSV41_MAX_NICS] = {};
            SolvedPairLink link{};
            for (uint32_t ia = 0; ia < all_cats[a].num_nics && link.num_rails < DSV41_MAX_RAILS; ++ia) {
                if (used_a[ia]) continue;
                const DiscoveredNic& na = all_cats[a].nics[ia];
                for (uint32_t ib = 0; ib < all_cats[b].num_nics; ++ib) {
                    if (used_b[ib]) continue;
                    const DiscoveredNic& nb = all_cats[b].nics[ib];
                    if (na.ipv4 != 0 && nb.ipv4 != 0 && na.netmask == nb.netmask &&
                        (na.ipv4 & na.netmask) == (nb.ipv4 & nb.netmask)) {
                        link.nic_a[link.num_rails] = static_cast<int>(ia);
                        link.nic_b[link.num_rails] = static_cast<int>(ib);
                        link.num_rails++;
                        used_a[ia] = true;
                        used_b[ib] = true;
                        break;
                    }
                }
            }
            pair_links[a][b] = link;
            SolvedPairLink rev{};
            rev.num_rails = link.num_rails;
            for (int r = 0; r < link.num_rails; ++r) {
                rev.nic_a[r] = link.nic_b[r];
                rev.nic_b[r] = link.nic_a[r];
            }
            pair_links[b][a] = rev;
        }
    }

    const int force_hub = parse_env_int("DSV41_RDMA_FORCE_HUB", -1);
    if (W == 3) {
        const bool e01 = pair_links[0][1].num_rails > 0;
        const bool e12 = pair_links[1][2].num_rails > 0;
        const bool e02 = pair_links[0][2].num_rails > 0;
        if (e01 && e12 && e02 && force_hub < 0) {
            im->topo_mode = TOPO_MESH_3;
            im->hub_rank = -1;
        } else {
            // Find any rank connected to the other 2 ranks
            int hub = -1;
            if (force_hub >= 0 && force_hub < 3) {
                int o0 = (force_hub + 1) % 3, o1 = (force_hub + 2) % 3;
                if (pair_links[force_hub][o0].num_rails > 0 && pair_links[force_hub][o1].num_rails > 0)
                    hub = force_hub;
            }
            if (hub < 0) {
                if (e01 && e12) hub = 1;
                else if (e01 && e02) hub = 0;
                else if (e02 && e12) hub = 2;
            }
            if (hub < 0) {
                fprintf(stderr, "[DSV41_RDMA] TP=3 topology disconnected (edges: 0-1=%d, 1-2=%d, 0-2=%d)\n",
                        pair_links[0][1].num_rails, pair_links[1][2].num_rails, pair_links[0][2].num_rails);
                return false;
            }
            // Prune non-hub chord if force_hub was set on a triangle
            int l0 = (hub + 1) % 3, l1 = (hub + 2) % 3;
            pair_links[l0][l1].num_rails = 0;
            pair_links[l1][l0].num_rails = 0;
            im->topo_mode = TOPO_HUB_3;
            im->hub_rank = hub;
        }
        return true;
    }

    // W == 4: Check full 6-edge mesh (switched RoCE fabric), otherwise solve
    // Hamiltonian 4-cycle on switchless direct links.
    // On switched fabrics (all6 == true), default to synthesizing a logical
    // dual-rail TOPO_RING_4 (0-1-2-3-0) so RING_SP4, V2 Engine, and continuous
    // batching (max_batch > 1) stay enabled unless DSV41_RDMA_FORCE_MESH4=1 or
    // V2/SP4 are both disabled.
    bool all6 = true;
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b)
            if (pair_links[a][b].num_rails <= 0) all6 = false;
    const bool force_mesh4 = parse_env_int("DSV41_RDMA_FORCE_MESH4", 0) == 1;
    const bool want_ring4 = !force_mesh4 &&
                            (parse_env_int("DSV41_RDMA_FORCE_RING4", 0) == 1 ||
                             parse_env_int("DSV41_SP4", 0) == 1 ||
                             parse_env_int("DSV41_V2", 1) == 1);
    if (all6 && !want_ring4) {
        im->topo_mode = TOPO_MESH_4;
        return true;
    }

    if (all6) {
        // Synthesize a balanced logical 4-node dual-rail ring (0-1-2-3-0) over
        // the switched fabric: spread across distinct NICs/subnets when multiple
        // ports exist, and ensure num_rails == 2 on every cycle edge (duplicating
        // rail 0 on 1-port switched nodes) so RING_SP4 negotiates cleanly.
        int used_cnt[4][DSV41_MAX_NICS] = {};
        for (int e = 0; e < 4; ++e) {
            const int a = e;
            const int b = (e + 1) % 4;
            SolvedPairLink link{};
            int prev_ia = -1, prev_ib = -1;
            uint32_t prev_sub = 0;
            bool has_prev_sub = false;
            for (int k = 0; k < DSV41_MAX_RAILS; ++k) {
                int best_ia = -1, best_ib = -1;
                int best_score = 1 << 30;
                for (uint32_t ia = 0; ia < all_cats[a].num_nics; ++ia) {
                    const DiscoveredNic& na = all_cats[a].nics[ia];
                    if (na.ipv4 == 0) continue;
                    for (uint32_t ib = 0; ib < all_cats[b].num_nics; ++ib) {
                        const DiscoveredNic& nb = all_cats[b].nics[ib];
                        if (nb.ipv4 == 0 || na.netmask != nb.netmask ||
                            (na.ipv4 & na.netmask) != (nb.ipv4 & nb.netmask)) continue;
                        int sc = (used_cnt[a][ia] + used_cnt[b][ib]) * 1000;
                        if (k == 1) {
                            if (static_cast<int>(ia) == prev_ia) sc += 500;
                            if (static_cast<int>(ib) == prev_ib) sc += 500;
                            if (has_prev_sub && (na.ipv4 & na.netmask) == prev_sub) sc += 100;
                        }
                        sc += static_cast<int>(ia) * 4 + static_cast<int>(ib);
                        if (sc < best_score) {
                            best_score = sc;
                            best_ia = static_cast<int>(ia);
                            best_ib = static_cast<int>(ib);
                        }
                    }
                }
                if (best_ia < 0) break;
                link.nic_a[link.num_rails] = best_ia;
                link.nic_b[link.num_rails] = best_ib;
                link.num_rails++;
                used_cnt[a][best_ia]++;
                used_cnt[b][best_ib]++;
                prev_ia = best_ia;
                prev_ib = best_ib;
                prev_sub = all_cats[a].nics[best_ia].ipv4 & all_cats[a].nics[best_ia].netmask;
                has_prev_sub = true;
            }
            if (link.num_rails == 1) {
                link.nic_a[1] = link.nic_a[0];
                link.nic_b[1] = link.nic_b[0];
                link.num_rails = 2;
            }
            pair_links[a][b] = link;
            SolvedPairLink rev{};
            rev.num_rails = link.num_rails;
            for (int r = 0; r < link.num_rails; ++r) {
                rev.nic_a[r] = link.nic_b[r];
                rev.nic_b[r] = link.nic_a[r];
            }
            pair_links[b][a] = rev;
        }
        fprintf(stderr,
                "[DSV41_RDMA] rank=%d switched fabric (all 6 pairs reachable): "
                "synthesizing logical dual-rail TOPO_RING_4 (0-1-2-3-0) for V2/SP4\n",
                im->rank);
    }

    const int perms[3][4] = {
        {0, 1, 2, 3},
        {0, 1, 3, 2},
        {0, 2, 1, 3}
    };
    int found = -1;
    for (int p = 0; p < 3; ++p) {
        const int* c = perms[p];
        if (pair_links[c[0]][c[1]].num_rails > 0 &&
            pair_links[c[1]][c[2]].num_rails > 0 &&
            pair_links[c[2]][c[3]].num_rails > 0 &&
            pair_links[c[3]][c[0]].num_rails > 0) {
            found = p;
            break;
        }
    }
    if (found < 0) {
        fprintf(stderr, "[DSV41_RDMA] TP=4 could not find a connected 4-node RoCE ring!\n");
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        im->cyc[i] = perms[found][i];
        if (im->cyc[i] == im->rank) im->my_cyc_pos = i;
    }
    // Keep only the 4 cycle edges active for TOPO_RING_4
    pair_links[im->cyc[0]][im->cyc[2]].num_rails = 0;
    pair_links[im->cyc[2]][im->cyc[0]].num_rails = 0;
    pair_links[im->cyc[1]][im->cyc[3]].num_rails = 0;
    pair_links[im->cyc[3]][im->cyc[1]].num_rails = 0;
    im->topo_mode = TOPO_RING_4;
    return true;
}

static const char* topo_mode_name(TopoMode m) {
    switch (m) {
        case TOPO_HUB_3:  return "TOPO_HUB_3";
        case TOPO_MESH_3: return "TOPO_MESH_3 (3-Ring/Mesh)";
        case TOPO_RING_4: return "TOPO_RING_4 (4-Spark Square Ring)";
        case TOPO_MESH_4: return "TOPO_MESH_4 (4-Node Mesh)";
        default:          return "UNKNOWN";
    }
}

} // anonymous namespace

// ----------------------------------------------------------------------------
// Tp3RdmaComm public implementation
// ----------------------------------------------------------------------------
Tp3RdmaComm::Tp3RdmaComm() : impl_(nullptr), rank_(0), sim_(false) {}

Tp3RdmaComm::~Tp3RdmaComm() {
    shutdown();
}

bool Tp3RdmaComm::init(int rank, const char* head_ip, int tcp_port, bool sim_loopback, int tp_size, uint32_t* common_flags, int prefill_rows) {
    if (impl_ != nullptr) shutdown();
    if ((tp_size != 3 && tp_size != 4) || rank < 0 || rank >= tp_size) return false;
    if (!sim_loopback && (!head_ip || !head_ip[0] || tcp_port <= 0 || tcp_port > 65535)) return false;

    if (prefill_rows <= 0 || prefill_plan::capacity(tp_size, prefill_rows) != prefill_rows) return false;
    rank_ = rank;
    sim_ = sim_loopback;
    impl_ = new Impl();
    Impl* im = impl_;
    im->sim = sim_loopback;
    im->rank = rank;
    im->world_size = tp_size;
    im->prefill_cap = prefill_rows;
    im->poller_cpu = parse_env_int("DSV41_RDMA_POLLER_CPU", 5);
    im->dual_min = static_cast<uint32_t>(parse_env_u64("DSV41_RDMA_DUAL_MIN", DSV41_DEFAULT_DUAL_MIN));
    if (im->dual_min == 0u) im->dual_min = DSV41_DEFAULT_DUAL_MIN;
    im->timeout_ns = parse_env_u64("DSV41_RDMA_TIMEOUT_MS", 5000ull) * 1000000ull;
    if (im->timeout_ns == 0ull) im->timeout_ns = DSV41_DEFAULT_TIMEOUT_NS;

    if (sim_loopback) return true;

    // 1. Auto-discover local active RoCE v2 NICs + IPv4 subnets and exchange across cluster
    std::vector<DiscoveredNic> local_nics;
    if (!probe_local_roce_nics(local_nics)) {
        fprintf(stderr, "[DSV41_RDMA] rank=%d found no active RoCE v2 IPv4 NICs\n", rank);
        shutdown();
        return false;
    }
    NodeNicCatalog local_cat{};
    local_cat.rank = static_cast<uint32_t>(rank);
    local_cat.startup_flags = prefill_plan::catalog(prefill_rows, common_flags ? *common_flags : 0u);
    local_cat.world_size = static_cast<uint32_t>(tp_size);
    local_cat.num_nics = static_cast<uint32_t>(std::min<size_t>(local_nics.size(), DSV41_MAX_NICS));
    for (uint32_t i = 0; i < local_cat.num_nics; ++i) local_cat.nics[i] = local_nics[i];

    NodeNicCatalog all_cats[DSV41_MAX_WORLD]{};
    if (tcp_open_and_exchange_catalog(im, head_ip, tcp_port, &local_cat, all_cats) != 0) {
        fprintf(stderr, "[DSV41_RDMA] rank=%d catalog exchange failed\n", rank);
        shutdown();
        return false;
    }

    for (int r = 0; r < tp_size; ++r) {
        const uint32_t flags = all_cats[r].startup_flags;
        if (!prefill_plan::agrees(local_cat.startup_flags, flags)) {
            fprintf(stderr, "[DSV41_RDMA] mismatched TP%d prefill cap at rank %d\n", tp_size, r);
            shutdown();
            return false;
        }
        if (common_flags) *common_flags &= flags & 0xffffu;
    }

    // 2. Solve optimal cluster topology & select only the local NICs actually used
    SolvedPairLink pair_links[DSV41_MAX_WORLD][DSV41_MAX_WORLD]{};
    if (!solve_cluster_topology(im, all_cats, pair_links)) {
        shutdown();
        return false;
    }

    // Compute slot_bytes AFTER solve_cluster_topology so switched TOPO_MESH_4
    // (where v2_enabled / sp4() is false) never shrinks its prefill slot to 8 MiB!
    uint64_t slot_bytes = parse_env_u64("DSV41_RDMA_SLOT_BYTES", DSV41_DEFAULT_SLOT_BYTES);
    if (slot_bytes < 4096ull) slot_bytes = DSV41_DEFAULT_SLOT_BYTES;
    if (tp_size == 4) {
        static_assert(prefill_plan::row_bytes == ENGRAM_FLAT_DIM * sizeof(__nv_bfloat16));
        const char* v2env = getenv("DSV41_V2");
        const bool v2_mode = v2env && v2env[0] == '1' && !v2env[1];
        if (v2_mode && im->topo_mode == TOPO_RING_4) {
            // V2 prefill/decode use Ring for all large collectives (including
            // Engram reduce-scatter). Legacy comm only carries tiny control,
            // tap/final AllGathers and verify-Engram/ballot traffic; an 8 MiB
            // slot still fits M=128 Engram (1.57 MB) and the SP helpers slice
            // anything larger, freeing >1.1 GiB of pinned DMA RAM vs 64 MiB.
            const char* venv = getenv("DSV41_RDMA_V2_SLOT_BYTES");
            uint64_t want = (venv && *venv) ? strtoull(venv, nullptr, 10) : (8ull << 20);
            want = std::max<uint64_t>(want, 4ull * ENGRAM_FLAT_DIM * sizeof(__nv_bfloat16));
            want = (want + 4095ull) & ~4095ull;
            if (want > 0xfffff000ull) want = 8ull << 20;
            slot_bytes = want;
            fprintf(stderr, "[DSV41_RDMA] TP4 V2 legacy slot=%llu bytes (cap=%d)\n",
                    static_cast<unsigned long long>(slot_bytes), prefill_rows);
        } else {
            slot_bytes = prefill_plan::tp4_slot(std::max(prefill_rows, MAX_VERIFY_ROWS), slot_bytes);
            if (!slot_bytes) {
                fprintf(stderr, "[DSV41_RDMA] TP4 slot or peer stride would overflow\n");
                shutdown();
                return false;
            }
            fprintf(stderr, "[DSV41_RDMA] TP4 prefill cap=%d slot=%llu bytes\n",
                    prefill_rows, static_cast<unsigned long long>(slot_bytes));
        }
    } else {
        if (slot_bytes > 0xfffff000ull) slot_bytes = DSV41_DEFAULT_SLOT_BYTES;
        slot_bytes = std::max(slot_bytes, prefill_plan::row_bytes * std::max(prefill_rows, MAX_VERIFY_ROWS));
        slot_bytes = (slot_bytes + 4095ull) & ~4095ull;
    }
    im->slot_bytes = static_cast<uint32_t>(slot_bytes);

    int cat_to_local_nic[DSV41_MAX_NICS];
    for (int i = 0; i < DSV41_MAX_NICS; ++i) cat_to_local_nic[i] = -1;
    im->num_nics = 0;
    im->num_peers = 0;
    for (int pr = 0; pr < tp_size; ++pr) {
        if (pr == rank) continue;
        const SolvedPairLink& sl = pair_links[rank][pr];
        if (sl.num_rails <= 0) continue;
        PeerLink& pl = im->peers[im->num_peers++];
        pl.peer_rank = pr;
        pl.num_rails = sl.num_rails;
        for (int w = 0; w < sl.num_rails; ++w) {
            const int cat_idx = sl.nic_a[w];
            if (cat_to_local_nic[cat_idx] < 0) {
                const int lid = im->num_nics++;
                cat_to_local_nic[cat_idx] = lid;
                const DiscoveredNic& dn = all_cats[rank].nics[cat_idx];
                NicState& ns = im->nics[lid];
                snprintf(ns.dev_name, sizeof(ns.dev_name), "%s", dn.dev_name);
                ns.gid = dn.gid;
                ns.gid_index = dn.gid_index;
                ns.active_mtu = dn.active_mtu;
                ns.ipv4 = dn.ipv4;
                ns.netmask = dn.netmask;
            }
            pl.rails[w].nic_idx = cat_to_local_nic[cat_idx];
            pl.rails[w].local_gid_index = im->nics[pl.rails[w].nic_idx].gid_index;
        }
    }

    // 3. Allocate mapped ring + peer incoming staging buffers
    const size_t meta_bytes = (sizeof(RingMeta) + 4095ull) & ~4095ull;
    const size_t ring_bytes = static_cast<size_t>(DSV41_SLOTS) * static_cast<size_t>(im->slot_bytes);
    const size_t tx_off = meta_bytes;
    const size_t rx_off = tx_off + ring_bytes;
    const size_t peer_in_off = rx_off + ring_bytes;
    size_t peer_in_bytes = 0;
    if (im->topo_mode == TOPO_HUB_3) {
        im->peer_phase_bytes = im->slot_bytes;
        im->peer_bank_bytes = im->slot_bytes;
        im->peer_stride_bytes = im->slot_bytes;
        peer_in_bytes = (rank == im->hub_rank) ? (2ull * static_cast<size_t>(im->slot_bytes)) : 0ull;
    } else {
        // Owner shards are at most ceil(slot_bytes / world_size) (<=16 MiB for 48 MiB slot_bytes),
        // and direct AllGather only runs up to DSV41_SMALL_DIRECT_MAX (256 KiB).
        uint64_t sh_max = (static_cast<uint64_t>(im->slot_bytes) + static_cast<uint64_t>(tp_size) - 1ull) /
                          static_cast<uint64_t>(tp_size);
        sh_max = std::max<uint64_t>(sh_max, DSV41_SMALL_DIRECT_MAX * 2ull);
        sh_max = (sh_max + (1ull << 20) - 1ull) & ~((1ull << 20) - 1ull);
        const int nphases = (im->topo_mode == TOPO_RING_4) ? 3 : 1;
        if (im->topo_mode == TOPO_RING_4 && sh_max * 2ull * nphases > 0xffffffffull) {
            fprintf(stderr, "[DSV41_RDMA] TP4 peer stride exceeds 32-bit storage\n");
            shutdown();
            return false;
        }
        im->peer_phase_bytes = static_cast<uint32_t>(sh_max);
        im->peer_bank_bytes = im->peer_phase_bytes * static_cast<uint32_t>(nphases);
        im->peer_stride_bytes = im->peer_bank_bytes * 2u; // 2 parity banks (seq & 1)
        peer_in_bytes = static_cast<size_t>(im->num_peers) * static_cast<size_t>(im->peer_stride_bytes);
    }
    const size_t total = peer_in_off + peer_in_bytes;
    im->total_bytes = total;
    if (tp_size == 4 && im->topo_mode == TOPO_RING_4) {
        const char* v2env = getenv("DSV41_V2");
        if (v2env && v2env[0] == '1' && !v2env[1]) {
            auto mapped = [&](uint64_t sb) -> size_t {
                const size_t rb = size_t(DSV41_SLOTS) * size_t(sb);
                uint64_t sh = (sb + uint64_t(tp_size) - 1) / uint64_t(tp_size);
                sh = std::max<uint64_t>(sh, uint64_t(DSV41_SMALL_DIRECT_MAX) * 2ull);
                sh = (sh + (1ull << 20) - 1ull) & ~((1ull << 20) - 1ull);
                const uint32_t stride = uint32_t(sh) * 3u * 2u;
                return meta_bytes + 2ull * rb + size_t(im->num_peers) * size_t(stride);
            };
            const size_t old_t = mapped(64ull << 20);
            im->saved_bytes = old_t > total ? old_t - total : 0;
            fprintf(stderr, "[DSV41_RDMA] TP4 V2 legacy ring mapped %.1f MiB (saved %.1f MiB)\n",
                    double(total) / (1024.0 * 1024.0), double(im->saved_bytes) / (1024.0 * 1024.0));
        }
    }

    const char* spin_env = getenv("DSV41_W57_SPIN_SYNC");
    const unsigned dev_flags = (spin_env && spin_env[0] == '1' && !spin_env[1])
        ? (cudaDeviceMapHost | cudaDeviceScheduleSpin) : cudaDeviceMapHost;
    (void)cudaSetDeviceFlags(dev_flags);
    void* rh = nullptr;
    cudaError_t ce = cudaHostAlloc(&rh, total, cudaHostAllocMapped | cudaHostAllocPortable);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[DSV41_RDMA] cudaHostAlloc(%zu MiB) failed: %s\n",
                total >> 20, cudaGetErrorString(ce));
        shutdown();
        return false;
    }
    im->ring_host = reinterpret_cast<uint8_t*>(rh);
    void* rd = nullptr;
    ce = cudaHostGetDevicePointer(&rd, im->ring_host, 0);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[DSV41_RDMA] cudaHostGetDevicePointer failed: %s\n", cudaGetErrorString(ce));
        shutdown();
        return false;
    }
    im->ring_dev = reinterpret_cast<uint8_t*>(rd);
    memset(im->ring_host, 0, sizeof(RingMeta));
    im->meta_host = reinterpret_cast<RingMeta*>(im->ring_host);
    im->meta_dev = reinterpret_cast<RingMeta*>(im->ring_dev);
    im->meta_host->rank_id = static_cast<uint32_t>(rank);
    im->meta_host->world_size = static_cast<uint32_t>(tp_size);
    im->meta_host->timeout_ns = im->timeout_ns;
    im->tx_host = im->ring_host + tx_off;
    im->tx_dev = im->ring_dev + tx_off;
    im->rx_host = im->ring_host + rx_off;
    im->rx_dev = im->ring_dev + rx_off;
    im->peer_in_host = (peer_in_bytes > 0) ? (im->ring_host + peer_in_off) : nullptr;

    // 4. Open active IBVerbs devices & register MR
    int ndev = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&ndev);
    if (!dev_list || ndev <= 0) {
        shutdown();
        return false;
    }
    bool ok = true;
    for (int d = 0; d < im->num_nics && ok; ++d) {
        NicState& n = im->nics[d];
        struct ibv_device* dev = nullptr;
        for (int i = 0; i < ndev; ++i) {
            if (strcmp(ibv_get_device_name(dev_list[i]), n.dev_name) == 0) {
                dev = dev_list[i];
                break;
            }
        }
        if (!dev) { ok = false; break; }
        n.ctx = ibv_open_device(dev);
        if (!n.ctx) { perror("ibv_open_device"); ok = false; break; }
        n.pd = ibv_alloc_pd(n.ctx);
        if (!n.pd) { perror("ibv_alloc_pd"); ok = false; break; }
        n.mr = ibv_reg_mr(n.pd, im->ring_host, total,
                          IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
        if (!n.mr) { perror("ibv_reg_mr"); ok = false; break; }
    }
    ibv_free_device_list(dev_list);
    if (!ok) {
        shutdown();
        return false;
    }

    // 5. Create RC QPs for every active peer rail and exchange QP connection info
    NodeHandshake local_hs{};
    local_hs.rank = static_cast<uint32_t>(rank);
    if (im->topo_mode == TOPO_RING_4) {
        local_hs.ring_bands =
            (parse_env_int("DSV41_RING_W2", 0) == 1 ? RING_W2 : 0u) |
            (parse_env_int("DSV41_RING_WO", 0) == 1 ? RING_WO : 0u) |
            (parse_env_int("DSV41_RING_VERIFY", 0) == 1 ? RING_VERIFY : 0u) |
            (parse_env_int("DSV41_RING_OVERLAP", 0) == 1 ? RING_OVERLAP : 0u) |
            (parse_env_int("DSV41_SP4", 0) == 1 ? RING_SP4 : 0u);
    }
    for (int pi = 0; pi < im->num_peers && ok; ++pi) {
        PeerLink& pl = im->peers[pi];
        PeerConnBundle& bundle = local_hs.to_peer[pl.peer_rank];
        bundle.src_rank = static_cast<uint32_t>(rank);
        bundle.dst_rank = static_cast<uint32_t>(pl.peer_rank);
        bundle.num_rails = static_cast<uint32_t>(pl.num_rails);
        bundle.ring_dual_min = im->dual_min;

        const uint64_t p0_base = (im->peer_in_host != nullptr)
            ? reinterpret_cast<uint64_t>(im->peer_p_buf(pi, 0, 0))
            : 0ull;
        const uint64_t p1_base = (im->peer_in_host != nullptr && im->topo_mode == TOPO_RING_4)
            ? reinterpret_cast<uint64_t>(im->peer_p_buf(pi, 1, 0))
            : 0ull;
        const uint64_t p2_base = (im->peer_in_host != nullptr && im->topo_mode == TOPO_RING_4)
            ? reinterpret_cast<uint64_t>(im->peer_p_buf(pi, 2, 0))
            : 0ull;

        for (int w = 0; w < pl.num_rails; ++w) {
            RailState& r = pl.rails[w];
            NicState& nic = im->nics[r.nic_idx];
            r.send_cq = ibv_create_cq(nic.ctx, 256, nullptr, nullptr, 0);
            r.recv_cq = ibv_create_cq(nic.ctx, 256, nullptr, nullptr, 0);
            if (!r.send_cq || !r.recv_cq) { perror("ibv_create_cq"); ok = false; break; }
            struct ibv_qp_init_attr qia{};
            qia.send_cq = r.send_cq;
            qia.recv_cq = r.recv_cq;
            qia.qp_type = IBV_QPT_RC;
            qia.cap.max_send_wr = 256;
            qia.cap.max_recv_wr = 256;
            qia.cap.max_send_sge = 1;
            qia.cap.max_recv_sge = 1;
            qia.cap.max_inline_data = 256;
            r.qp = ibv_create_qp(nic.pd, &qia);
            if (!r.qp) { perror("ibv_create_qp"); ok = false; break; }
            struct ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_INIT;
            attr.pkey_index = 0;
            attr.port_num = 1;
            attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
            if (ibv_modify_qp(r.qp, &attr,
                              IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                perror("ibv_modify_qp INIT"); ok = false; break;
            }
            r.local_qpn = r.qp->qp_num;
            r.local_psn = ((0x100000u + static_cast<uint32_t>(rank * 17 + pl.peer_rank * 7 + w)) ^
                           (r.qp->qp_num * 2654435761u)) & 0xFFFFFFu;
            r.local_rkey = nic.mr->rkey;
            r.local_mtu = nic.active_mtu;
            r.local_gid_index = nic.gid_index;
            r.outstanding_sends = 0;

            RailConnInfo& ci = bundle.rail[w];
            ci.qpn = r.local_qpn;
            ci.psn = r.local_psn;
            ci.rkey = r.local_rkey;
            ci.active_mtu = r.local_mtu;
            ci.p0_sink = p0_base;
            ci.p1_sink = p1_base;
            ci.p2_sink = p2_base;
            ci.result_base = reinterpret_cast<uint64_t>(im->rx_host);
            ci.slot_stride = static_cast<uint64_t>(im->slot_bytes);
            ci.gid = nic.gid;
        }
    }
    if (!ok) {
        shutdown();
        return false;
    }

    const char* ep = std::getenv("DSV41_EP");
    if (im->world_size == 4 && ep && std::strcmp(ep, "1") == 0)
        local_hs.ring_bands |= RING_EP;
    else if (local_hs.ring_bands & RING_SP4)
        local_hs.ring_bands |= SP_TP_BF16;
    local_hs.ring_bands |= MODEL_READY | RING_SP4_SHORT | SP_INDEX | SP_QUARTERS;
    const char* math=std::getenv("DSV41_CHECKPOINT_MATH");
    if (math && std::strcmp(math,"1")==0) local_hs.ring_bands |= SP_REFERENCE;
    const char* project=std::getenv("DSV41_SP_PROJECT");
    const char* pipeline=std::getenv("DSV41_SP_PIPELINE");
    const char* split_moe=std::getenv("DSV41_SP_MOE_SPLIT");
    if (split_moe && std::strcmp(split_moe,"1")==0) local_hs.ring_bands |= SP_MOE_SPLIT;
    if (project && std::strcmp(project,"1")==0) local_hs.ring_bands |= SP_PROJECT;
    if (!pipeline || std::strcmp(pipeline,"0")!=0) local_hs.ring_bands |= SP_PIPELINE;
    NodeHandshake all_hs[DSV41_MAX_WORLD]{};
    if (tcp_exchange_handshakes(im, &local_hs, all_hs) != 0) {
        shutdown();
        return false;
    }

    im->model_barrier = true;
    int ep_ranks = 0;
    for (int r = 0; r < im->world_size; ++r) {
        if (!(all_hs[r].ring_bands & MODEL_READY)) im->model_barrier = false;
        if (all_hs[r].ring_bands & RING_EP) ++ep_ranks;
    }
    if (ep_ranks && (ep_ranks != 4 || im->topo_mode != TOPO_RING_4)) {
        fprintf(stderr, "[DSV41_RDMA] EP requires four matching TP4 ring ranks\n");
        shutdown();
        return false;
    }
    if (im->topo_mode == TOPO_RING_4) {
        // All ranks inspect the same handshake matrix, including opposite
        // peers. A partial rollout or a single-rail edge uses legacy scheduling.
        uint32_t bands = RING_W2 | RING_WO | RING_VERIFY | RING_OVERLAP | RING_SP4 | RING_SP4_SHORT | SP_QUARTERS;
        for (int r = 0; r < 4; ++r) {
            bands &= all_hs[r].ring_bands;
            for (const auto& link : all_hs[r].to_peer) {
                if (!link.num_rails) continue;
                if (link.num_rails != 2) bands = 0u;
                if (!link.ring_dual_min) bands &= ~(RING_OVERLAP | RING_SP4);
                // Peer parity-bank offsets depend on the slot size. Disagreeing
                // dual thresholds also mean different receive completion counts.
                if (link.num_rails > DSV41_MAX_RAILS ||
                    (link.ring_dual_min && link.ring_dual_min != im->dual_min) ||
                    link.rail[0].slot_stride != im->slot_bytes ||
                    (link.num_rails == 2 && link.rail[1].slot_stride != im->slot_bytes)) {
                    fprintf(stderr, "[DSV41_RDMA] incompatible TP4 ring parameters rank=%d\n", r);
                    shutdown();
                    return false;
                }
            }
        }
        if (bands & RING_SP4) {
            for (int r = 1; r < 4; ++r) {
                if ((all_hs[0].ring_bands ^ all_hs[r].ring_bands) &
                    (SP_PROJECT | SP_PIPELINE | SP_REFERENCE | SP_TP_BF16 | SP_INDEX | SP_MOE_SPLIT)) {
                    fprintf(stderr,"[DSV41_RDMA] SP project, pipeline, MoE split, checkpoint math, index or FFN wire format differs across ranks\n");
                    shutdown();
                    return false;
                }
            }
        }
        if (!(bands & RING_SP4)) bands &= ~RING_SP4_SHORT;
        if (ep_ranks && !(bands & RING_SP4)) {
            fprintf(stderr, "[DSV41_RDMA] EP requires a common dual-rail SP4 transport\n");
            shutdown();
            return false;
        }
        im->ring_bands = bands;
        if (local_hs.ring_bands & RING_SP4)
            fprintf(stderr, "[DSV41_RDMA] TP4 cyclic SP4=%d\n", int(bool(bands & RING_SP4)));
        fprintf(stderr, "[DSV41_RDMA] TP4 ring overlap=%d\n", int(bool(bands & RING_OVERLAP)));
        fprintf(stderr, "[DSV41_RDMA] TP4 ring verify=%d\n", int(bool(bands & RING_VERIFY)));
        fprintf(stderr, "[DSV41_RDMA] TP4 ring prefill W2=%d WO=%d slot=%u dual_min=%u\n",
                int(bool(bands & RING_W2)), int(bool(bands & RING_WO)), im->slot_bytes, im->dual_min);
    }

    for (int pi = 0; pi < im->num_peers && ok; ++pi) {
        PeerLink& pl = im->peers[pi];
        const PeerConnBundle& rem_b = all_hs[pl.peer_rank].to_peer[rank];
        if (static_cast<int>(rem_b.num_rails) != pl.num_rails) {
            ok = false;
            break;
        }
        for (int w = 0; w < pl.num_rails && ok; ++w) {
            RailState& r = pl.rails[w];
            const RailConnInfo& rem = rem_b.rail[w];
            r.remote_qpn = rem.qpn;
            r.remote_rkey = rem.rkey;
            r.remote_mtu = rem.active_mtu;
            r.remote_p0_sink = rem.p0_sink;
            r.remote_p1_sink = rem.p1_sink;
            r.remote_p2_sink = rem.p2_sink;
            r.remote_result_base = rem.result_base;
            r.remote_stride = rem.slot_stride;
            r.remote_gid = rem.gid;

            const int32_t mtu = (r.local_mtu < rem.active_mtu) ? r.local_mtu : rem.active_mtu;
            struct ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_RTR;
            attr.path_mtu = static_cast<enum ibv_mtu>(mtu);
            attr.dest_qp_num = rem.qpn;
            attr.rq_psn = rem.psn;
            attr.max_dest_rd_atomic = 1;
            attr.min_rnr_timer = 12;
            const int rdma_sl = parse_env_int("DSV41_RDMA_SL", 0);
            const int rdma_tc = parse_env_int("DSV41_RDMA_TC", 0);
            attr.ah_attr.is_global = 1;
            attr.ah_attr.port_num = 1;
            attr.ah_attr.sl = static_cast<uint8_t>(std::max(0, std::min(15, rdma_sl)));
            attr.ah_attr.grh.dgid = rem.gid;
            attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(r.local_gid_index);
            attr.ah_attr.grh.traffic_class = static_cast<uint8_t>(std::max(0, std::min(255, rdma_tc)));
            attr.ah_attr.grh.hop_limit = 64;
            if (ibv_modify_qp(r.qp, &attr,
                              IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
                perror("ibv_modify_qp RTR"); ok = false; break;
            }
            for (int i = 0; i < 128; ++i) {
                if (!post_one_recv(&r)) { ok = false; break; }
            }
            if (!ok) break;
            memset(&attr, 0, sizeof(attr));
            attr.qp_state = IBV_QPS_RTS;
            attr.timeout = 14;
            attr.retry_cnt = 7;
            attr.rnr_retry = 7;
            attr.sq_psn = r.local_psn;
            attr.max_rd_atomic = 1;
            if (ibv_modify_qp(r.qp, &attr,
                              IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                              IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                perror("ibv_modify_qp RTS"); ok = false; break;
            }
        }
    }
    if (!ok || tcp_barrier_char(im, 'Q') != 0) {
        fprintf(stderr, "[DSV41_RDMA] QP connect / post-barrier failed rank=%d\n", rank);
        shutdown();
        return false;
    }

    // Start 14-thread lock-free ARM reduction pool on all ranks that execute local reductions
    int compute_threads = parse_env_int("DSV41_RDMA_COMPUTE_THREADS", 14);
    if (compute_threads < 1) compute_threads = 1;
    if (compute_threads > 32) compute_threads = 32;
    const bool needs_pool = (im->topo_mode != TOPO_HUB_3) || (rank == im->hub_rank);
    if (needs_pool && compute_threads > 1) {
        im->pool.start(compute_threads - 1);
    }

    im->stop.store(false, std::memory_order_relaxed);
    void* (*entry)(void*) = nullptr;
    if (im->topo_mode == TOPO_HUB_3) {
        entry = (rank == im->hub_rank) ? hub3_hub_poller_main : hub3_leaf_poller_main;
    } else if (im->topo_mode == TOPO_RING_4) {
        entry = ring4_poller_main;
    } else {
        entry = mesh_poller_main;
    }
    if (pthread_create(&im->poller_tid, nullptr, entry, static_cast<RdmaCore*>(im)) != 0) {
        fprintf(stderr, "[DSV41_RDMA] pthread_create poller failed\n");
        shutdown();
        return false;
    }
    im->poller_started = true;

    char peer_desc[128] = {0};
    int off = 0;
    for (int pi = 0; pi < im->num_peers; ++pi) {
        off += snprintf(peer_desc + off, sizeof(peer_desc) - static_cast<size_t>(off),
                        "%sr%d(%dx)", pi ? "," : "", im->peers[pi].peer_rank, im->peers[pi].num_rails);
    }
    fprintf(stderr,
            "[DSV41_RDMA] rank=%d/%d ready: mode=%s hub=%d peers=[%s] nics=%d ring=%zu MiB\n",
            rank, tp_size, topo_mode_name(im->topo_mode), im->hub_rank,
            peer_desc, im->num_nics, total >> 20);
    if (rdma_debug_enabled()) dump_rdma_wiring(im);
    fflush(stderr);
    return true;
}

// QP readiness precedes model I/O. Never expose a new job to requests
// while another rank is still loading weights or building CUDA graphs.
bool Tp3RdmaComm::wait_model_ready() {
    Impl* im = impl_;
    if (!im) return false;
    if (im->sim || !im->model_barrier) return true;
    const uint64_t begin = mono_ns();
    const bool ok = tcp_barrier_char(im, 'M', begin + 900ull * 1000000000ull) == 0;
    fprintf(stderr, "[DSV41_RDMA] model barrier rank=%d wait_ms=%.2f status=%s\n",
            im->rank, (mono_ns() - begin) * 1e-6, ok ? "ready" : "failed");
    return ok;
}

bool Tp3RdmaComm::check_health() {
    Impl* im = impl_;
    if (!im) return false;
    if (im->sim) return true;
    // RX sequence progress unblocks the graph even on transport failure.
    // Only the separate sticky flag certifies its outputs after stream sync.
    if (__atomic_load_n(&im->meta_host->error_flag, __ATOMIC_ACQUIRE) == 0u) return true;
    std::lock_guard<std::mutex> lk(im->ctrl_mu);
    if (!im->stop.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[DSV41_RDMA] rank=%d transport failure, discarding results and retiring session\n", im->rank);
        // Wake idle workers and block any future reset command. Keep mapped
        // memory and verbs resources alive until normal shutdown joins the poller.
        im->close_control_sockets();
    }
    return false;
}

void Tp3RdmaComm::shutdown() {
    if (impl_ == nullptr) {
        rank_ = 0;
        sim_ = false;
        return;
    }
    Impl* im = impl_;
    if (!im->sim) {
        im->stop.store(true, std::memory_order_relaxed);
        if (im->poller_started) {
            pthread_join(im->poller_tid, nullptr);
            im->poller_started = false;
        }
        im->pool.stop_pool();
        im->close_control_sockets();
        if (im->ring_host) {
            (void)cudaDeviceSynchronize();
        }
        im->destroy_ib();
        if (im->ring_host) {
            (void)cudaFreeHost(im->ring_host);
            im->ring_host = nullptr;
            im->ring_dev = nullptr;
            im->meta_host = nullptr;
            im->meta_dev = nullptr;
            im->tx_host = im->tx_dev = nullptr;
            im->rx_host = im->rx_dev = nullptr;
            im->peer_in_host = nullptr;
        }
    }
    delete im;
    impl_ = nullptr;
    rank_ = 0;
    sim_ = false;
}

namespace {
static inline uint32_t choose_threads(uint32_t tx_nbytes, uint32_t op_kind) {
    if (op_kind == OP_TOPK1_MAX) return (tx_nbytes <= 512u) ? 128u : 256u;
    if (tx_nbytes > 65536u) return 1024u;
    if (tx_nbytes > 4096u) return 512u;
    return 256u;
}
static inline uint32_t choose_stage_blocks(uint32_t wire_bytes) {
    const uint32_t b = (wire_bytes + 16383u) / 16384u;
    return (b < 4u) ? 4u : ((b > 48u) ? 48u : b);
}
static inline bool stream_is_not_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &st) != cudaSuccess) return false;
    return st == cudaStreamCaptureStatusNone;
}
}

// Eager SP4 and graph-safe canonical reduction both use the existing GPU
// sequence counter. No host read of that counter, tensor or scratch allocation.
bool Tp3RdmaComm::sp4() const {
    return impl_ && !sim_ && impl_->topo_mode == TOPO_RING_4 && (impl_->ring_bands & RING_SP4);
}

size_t Tp3RdmaComm::saved_bytes() const {
    return impl_ ? impl_->saved_bytes : 0;
}

bool Tp3RdmaComm::sp4_quarters() const {
    return sp4() && (impl_->ring_bands & SP_QUARTERS);
}

namespace {

// One compact cyclic shard per logical rank. A slice always starts on a group
// of four, preserving owners for the odd final group and across cone skips.
struct SpSlice {
    uint32_t first, rows, depth, shard;
};
static inline SpSlice sp_slice(uint32_t first, uint32_t remaining, uint32_t bytes, uint32_t slot) {
    const uint32_t groups = (slot / 4u & ~127u) / bytes;
    const uint32_t rows = std::min(remaining, groups * 4u);
    const uint32_t depth = (rows + 3u) / 4u;
    return {first, rows, depth, (depth * bytes + 127u) & ~127u};
}

__device__ __forceinline__ uint8_t* sp_slot(uint8_t* base, uint32_t bytes, uint64_t seq, bool tx) {
    unsigned slot = unsigned(seq) & (DSV41_SLOTS - 1);
    // Direct verification/W2/WO always use TX slot zero. Keep it independent
    // of any outstanding SP4 DMA, even on transition back to direct mode.
    if (tx && !slot) slot = DSV41_SLOTS / 2;
    return base + size_t(slot) * bytes;
}
__device__ __forceinline__ void sp_zero(uint8_t* p, uint32_t n) {
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) p[i] = 0;
}
// Only one thread per CTA touches the volatile host-mapped sequence.
// All CTA threads participate before any row, rank or tail branch.
__device__ __forceinline__ uint64_t sp_block_seq(const RingMeta* meta) {
    __shared__ uint64_t block_seq;
    if (threadIdx.x == 0) block_seq = meta->gpu_seq;
    __syncthreads();
    return block_seq;
}
__global__ void sp_pack_rs(const uint8_t* full, RingMeta* meta, uint8_t* tx, uint8_t* rx,
                           uint32_t slot, SpSlice cut, uint32_t row_bytes, uint32_t rank, size_t pitch) {
    // Limit mapped control reads to a small persistent grid. Each CTA
    // iterates over rows with the rank and GPU-owned sequence in registers.
    const uint64_t seq = sp_block_seq(meta) + 1;
    for (unsigned row = blockIdx.x; row < 4u * cut.depth; row += gridDim.x) {
        const uint32_t owner = row & 3u, j = row >> 2;
        const bool remote = owner != rank;
        // The private local contribution goes straight into the owner's otherwise
        // unwritten RX segment. Only the other three segments travel over RoCE.
        uint8_t* base = sp_slot(remote ? tx : rx, slot, seq, remote) + owner * cut.shard;
        uint8_t* target = base + j * row_bytes;
        if (row < cut.rows) {
            dsv41_copy_to_mapped(target, full + size_t(cut.first + row) * pitch,
                                 row_bytes, threadIdx.x, blockDim.x);
        } else {
            sp_zero(target, row_bytes);
        }
        const uint32_t used = cut.depth * row_bytes;
        if (j + 1 == cut.depth) sp_zero(base + used, cut.shard - used);
    }
}

__device__ __forceinline__ float sp_add(float a, float b) {
    // Explicit RN without reassociation, including in a fast-math build.
    float x;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(x) : "f"(a), "f"(b));
    return x;
}
__device__ __forceinline__ float sp_sum(float a, float b, float c, float d) {
    return sp_add(sp_add(sp_add(a, b), c), d);
}
template<bool FP32>
__device__ __forceinline__ float sp_load(const uint8_t* p, unsigned i) {
    if constexpr (FP32) return __ldcv(reinterpret_cast<const float*>(p) + i);
    return __uint_as_float(uint32_t(__ldcv(reinterpret_cast<const uint16_t*>(p) + i)) << 16);
}
template<bool FP32>
__global__ void sp_reduce(const RingMeta* meta, uint8_t* rx, uint32_t slot,
                          uint32_t shard, __nv_bfloat16* out, unsigned count,
                          const __nv_bfloat16* shared, unsigned cols, unsigned rank, unsigned ld_cols) {
    const uint8_t* base = sp_slot(rx, slot, sp_block_seq(meta), false);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float x = sp_sum(sp_load<FP32>(base, i), sp_load<FP32>(base + shard, i),
                               sp_load<FP32>(base + 2u * shard, i), sp_load<FP32>(base + 3u * shard, i));
        float y = x;
        if constexpr (FP32) {
            if (shared) {
                const unsigned row = i / cols;
                const size_t idx = i + size_t(3u * row + rank) * cols;
                y = sp_add(x, __bfloat162float(shared[idx]));
            }
        }
        const size_t dst = ld_cols == cols ? i : i + size_t(i / cols) * (ld_cols - cols);
        out[dst] = __float2bfloat16_rn(y);
    }
}

template<bool FP32>
cudaError_t sp_scatter(RdmaCore* im, const void* full, __nv_bfloat16* local,
                       int rows, int cols, cudaStream_t stream,
                       const __nv_bfloat16* shared = nullptr, int ld_cols = 0) {
    if (!rows) return cudaSuccess;
    if (!ld_cols) ld_cols = cols;
    if (ld_cols < cols) return cudaErrorInvalidValue;
    if (shared && shared == local) return cudaErrorInvalidValue;
    constexpr uint32_t elem = FP32 ? 4 : 2;
    if (rows < 0 || rows > im->prefill_cap || cols <= 0 || !full || (!local && rows > im->rank) ||
        uint64_t(cols) * elem > (im->slot_bytes / 4u & ~127u)) return cudaErrorInvalidValue;
    const uint32_t bytes = uint32_t(cols) * elem;
    for (int first = 0; first < rows; ) {
        const SpSlice cut = sp_slice(first, rows - first, bytes, im->slot_bytes);
        sp_pack_rs<<<std::min(48u, 4 * cut.depth), 256, 0, stream>>>(static_cast<const uint8_t*>(full),
                im->meta_dev, im->tx_dev, im->rx_dev, im->slot_bytes, cut, bytes, im->rank, size_t(ld_cols) * elem);
        dsv41_doorbell_wait_only_kernel<<<1, 32, 0, stream>>>(im->meta_dev,
                FP32 ? OP_SP_RS_F32 : OP_SP_RS_BF16, cut.shard, 4 * cut.shard, 4 * cut.shard);
        const uint32_t n = ((cut.rows + 3u - im->rank) / 4u) * uint32_t(cols);
        if (n) {
            const uint32_t blocks = std::min(48u, (n + 255u) / 256u);
            sp_reduce<FP32><<<blocks, 256, 0, stream>>>(im->meta_dev, im->rx_dev,
                    im->slot_bytes, cut.shard, local + size_t(first / 4) * ld_cols, n,
                    shared ? shared + size_t(first) * cols : nullptr, cols, im->rank, ld_cols);
        }
        const auto e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        first += cut.rows;
    }
    return cudaSuccess;
}

// Plane-major within each rank packet. With a 5120+160-byte input even an
// odd sidecar width preserves vector alignment of every E4M3 and UE8M0 row.
struct SpPlanes {
    const uint8_t* local[3];
    uint8_t* full[3];
    uint32_t width[3];
};
template<bool Pack>
__global__ void sp_gather_copy(SpPlanes p, SpSlice cut, const RingMeta* meta,
                               uint8_t* tx, uint8_t* rx, uint32_t slot, uint32_t rank) {
    const uint64_t seq = sp_block_seq(meta) + uint64_t(Pack);
    for (unsigned idx = blockIdx.x; idx < (Pack ? cut.depth : cut.rows); idx += gridDim.x) {
        const uint32_t owner = Pack ? rank : idx & 3u;
        const uint32_t j = Pack ? idx : idx >> 2;
        const uint32_t row = 4u * j + owner;
        uint8_t* data = owner == rank ? sp_slot(tx, slot, seq, true)
                                      : sp_slot(rx, slot, seq, false) + owner * cut.shard;
        uint32_t offset = 0;
        #pragma unroll
        for (unsigned k = 0; k < 3; ++k) {
            const uint32_t width = p.width[k];
            if (!width) continue;
            uint8_t* here = data + offset + j * width;
            if constexpr (Pack) {
                if (row < cut.rows) {
                    const uint8_t* src = p.local[k] + size_t(cut.first / 4u + j) * width;
                    dsv41_copy_to_mapped(here, src, width, threadIdx.x, blockDim.x);
                } else sp_zero(here, width);
            } else {
                uint8_t* dst = p.full[k] + size_t(cut.first + row) * width;
                dsv41_copy_from_mapped(dst, here, width, threadIdx.x, blockDim.x);
            }
            offset += width * cut.depth;
        }
        if (Pack && j + 1u == cut.depth) sp_zero(data + offset, cut.shard - offset);
    }
}

cudaError_t sp_gather(RdmaCore* im, int rows, SpPlanes p, uint32_t op, cudaStream_t stream) {
    if (!rows) return cudaSuccess;
    if (rows < 0 || rows > im->prefill_cap) return cudaErrorInvalidValue;
    uint64_t bytes = 0;
    for (int i = 0; i < 3; ++i) {
        if (p.width[i] && (!p.full[i] || (!p.local[i] && rows > im->rank))) return cudaErrorInvalidValue;
        bytes += p.width[i];
    }
    if (!bytes || bytes > (im->slot_bytes / 4u & ~127u)) return cudaErrorInvalidValue;
    // In-place expansion is safe once the full input has been staged. With
    // multiple slices pack the tail first to preserve all future local rows.
    const uint32_t max_rows = 4u * ((im->slot_bytes / 4u & ~127u) / uint32_t(bytes));
    for (int first = int((rows - 1) / max_rows * max_rows); first >= 0; first -= int(max_rows)) {
        const SpSlice cut = sp_slice(first, rows - first, uint32_t(bytes), im->slot_bytes);
        sp_gather_copy<true><<<std::min(48u, cut.depth), 128, 0, stream>>>(p, cut, im->meta_dev,
                im->tx_dev, im->rx_dev, im->slot_bytes, im->rank);
        dsv41_doorbell_wait_only_kernel<<<1, 32, 0, stream>>>(im->meta_dev, op,
                cut.shard, cut.shard, 4 * cut.shard);
        sp_gather_copy<false><<<std::min(48u, cut.rows), 128, 0, stream>>>(p, cut, im->meta_dev,
                im->tx_dev, im->rx_dev, im->slot_bytes, im->rank);
        const auto e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}
} // anonymous namespace

cudaError_t Tp3RdmaComm::reduce_scatter_bf16(const __nv_bfloat16* full, __nv_bfloat16* local,
                                            int rows, int cols, cudaStream_t s, int ld_cols) {
    if (!sp4()) return cudaErrorNotSupported;
    return sp_scatter<false>(impl_, full, local, rows, cols, s, nullptr, ld_cols);
}
cudaError_t Tp3RdmaComm::reduce_scatter_f32(const float* full, __nv_bfloat16* local,
                                           int rows, int cols, cudaStream_t s,
                                           const __nv_bfloat16* shared) {
    if (!sp4()) return cudaErrorNotSupported;
    return sp_scatter<true>(impl_, full, local, rows, cols, s, shared);
}
cudaError_t Tp3RdmaComm::allgather_rows(const void* local, void* full, int rows, int row_bytes, cudaStream_t s) {
    if (!sp4()) return cudaErrorNotSupported;
    if (row_bytes <= 0) return cudaErrorInvalidValue;
    SpPlanes p{{static_cast<const uint8_t*>(local)}, {static_cast<uint8_t*>(full)}, {uint32_t(row_bytes)}};
    return sp_gather(impl_, rows, p, OP_SP_AG_ROWS, s);
}
cudaError_t Tp3RdmaComm::allgather_fp8(const void* local_q, const void* local_s, const void* local_side,
        void* full_q, void* full_s, void* full_side, int rows, int side_bytes, cudaStream_t s) {
    if (!sp4()) return cudaErrorNotSupported;
    if (side_bytes < 0) return cudaErrorInvalidValue;
    SpPlanes p{{static_cast<const uint8_t*>(local_q), static_cast<const uint8_t*>(local_s),
                static_cast<const uint8_t*>(local_side)},
               {static_cast<uint8_t*>(full_q), static_cast<uint8_t*>(full_s),
                static_cast<uint8_t*>(full_side)},
               {HIDDEN_DIM, HIDDEN_DIM / 32u, uint32_t(side_bytes)}};
    return sp_gather(impl_, rows, p, OP_SP_AG_FP8, s);
}

// Tiny calls fit into a single CTA and one two-hop exchange. Use the same
// FP32 sum and one BF16 rounding as SP4 ReduceScatter. Reading the local
// contribution from the TX shard makes an in-place destination safe.
namespace {
__global__ void sp_f32_allreduce_tiny(const float* src, __nv_bfloat16* dst, uint32_t count,
        RingMeta* meta, uint8_t* tx, uint8_t* rx, uint32_t slot_bytes, uint32_t rank,
        const __nv_bfloat16* shared) {
    __shared__ uint64_t shared_seq;
    if (!threadIdx.x) {
        const uint64_t seq = meta->gpu_seq + 1;
        meta->gpu_seq = seq;
        shared_seq = seq;
    }
    __syncthreads();
    const uint64_t seq = shared_seq;
    const unsigned slot = unsigned(seq) & (DSV41_SLOTS - 1);
    uint8_t* mine = sp_slot(tx, slot_bytes, seq, true);
    uint8_t* base = sp_slot(rx, slot_bytes, seq, false);
    const uint32_t bytes = count * 4u, shard = (bytes + 127u) & ~127u;
    dsv41_copy_to_mapped(mine, reinterpret_cast<const uint8_t*>(src), bytes, threadIdx.x, blockDim.x);
    sp_zero(mine + bytes, shard - bytes);
    dsv41_ring_doorbell_and_wait(meta, slot, seq, OP_SP_AG_ROWS, shard, shard, 4u * shard);
    const uint8_t* r0 = rank == 0 ? mine : base;
    const uint8_t* r1 = rank == 1 ? mine : base + shard;
    const uint8_t* r2 = rank == 2 ? mine : base + 2 * shard;
    const uint8_t* r3 = rank == 3 ? mine : base + 3 * shard;
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        const float x = sp_sum(sp_load<true>(r0, i), sp_load<true>(r1, i),
                               sp_load<true>(r2, i), sp_load<true>(r3, i));
        dst[i] = __float2bfloat16_rn(shared ? sp_add(x, __bfloat162float(shared[i])) : x);
    }
}
// One graph node owns both exchanges. Split the flat vector into four
// contiguous quarters, so the owner can send its rounded BF16 results
// straight from the reduction into the next registered transmit buffer.
// Each shard is padded for both FP32 RS and half-width BF16 AG.
__global__ void sp_f32_allreduce_short(const float* src, __nv_bfloat16* dst, uint32_t count,
        RingMeta* meta, uint8_t* tx, uint8_t* rx, uint32_t slot_bytes, uint32_t rank,
        const __nv_bfloat16* shared) {
    __shared__ uint64_t shared_seq;
    if (!threadIdx.x) {
        const uint64_t seq = meta->gpu_seq + 1;
        meta->gpu_seq = seq;
        shared_seq = seq;
    }
    __syncthreads();
    const uint64_t seq = shared_seq;
    const unsigned slot = unsigned(seq) & (DSV41_SLOTS - 1);
    const unsigned shard = (count + 255u) & ~255u; // bytes in one FP32 quarter
    const unsigned stride = shard >> 2;
    const unsigned first = stride * rank;
    uint8_t* mine = sp_slot(tx, slot_bytes, seq, true);
    uint8_t* base = sp_slot(rx, slot_bytes, seq, false);
    dsv41_copy_to_mapped(mine, reinterpret_cast<const uint8_t*>(src), count*4, threadIdx.x, blockDim.x);
    sp_zero(mine + count*4, 4u * (shard - count));
    dsv41_ring_doorbell_and_wait(meta, slot, seq, OP_SP_RS_F32, shard, 4u * shard, 4u * shard);

    const uint8_t* r0 = rank == 0 ? mine : base;
    const uint8_t* r1 = (rank == 1 ? mine : base) + shard;
    const uint8_t* r2 = (rank == 2 ? mine : base) + 2 * shard;
    const uint8_t* r3 = (rank == 3 ? mine : base) + 3 * shard;
    const uint64_t ag_seq = seq + 1;
    const unsigned ag_slot = unsigned(ag_seq) & (DSV41_SLOTS - 1);
    if (!threadIdx.x) meta->gpu_seq = ag_seq;
    uint8_t* out = sp_slot(tx, slot_bytes, ag_seq, true);
    const uint8_t* full = sp_slot(rx, slot_bytes, ag_seq, false);
    for (unsigned i = threadIdx.x; i < stride; i += blockDim.x) {
        float x = sp_sum(sp_load<true>(r0, i), sp_load<true>(r1, i),
                         sp_load<true>(r2, i), sp_load<true>(r3, i));
        if (shared && first + i < count) x = sp_add(x, __bfloat162float(shared[first + i]));
        reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(x);
    }
    const unsigned part = shard / 2;
    dsv41_ring_doorbell_and_wait(meta, ag_slot, ag_seq, OP_SP_AG_ROWS, part, part, 4u * part);
    #pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const unsigned start = k * stride;
        if (start < count) {
            dsv41_copy_from_mapped(reinterpret_cast<uint8_t*>(dst + start),
                k == rank ? out : full + k * part, 2u * min(stride, count - start),
                threadIdx.x, blockDim.x);
        }
    }
}
} // anonymous namespace

// Unlike allreduce_f32_to_bf16, keep every input bit on the wire. SP4
// reduces on GPU at all widths. Large calls reuse dst for the intermediate.
cudaError_t Tp3RdmaComm::allreduce_rank_f32(const float* src, __nv_bfloat16* dst,
                                          int count, cudaStream_t s,
                                          const __nv_bfloat16* shared) {
    if (!count) return cudaSuccess;
    if (!impl_ || count < 0 || !src || !dst || (shared && shared == dst)) return cudaErrorInvalidValue;
    if (shared && !sp4()) return cudaErrorNotSupported;
    if (sim_) return allreduce_f32_to_bf16(src, dst, count, s);
    Impl* im = impl_;
    if (sp4()) {
        const bool fused = im->ring_bands & RING_SP4_SHORT;
        for (int off = 0; off < count; ) {
            const int left = count - off;
            if (left <= (fused ? 2 : 4) * HIDDEN_DIM && uint32_t(left) <= im->slot_bytes / 16u) {
                sp_f32_allreduce_tiny<<<1, 1024, 0, s>>>(src + off, dst + off, uint32_t(left),
                        im->meta_dev, im->tx_dev, im->rx_dev, im->slot_bytes, im->rank,
                        shared ? shared + off : nullptr);
                return cudaGetLastError();
            }
            if (fused && left <= MAX_VERIFY_ROWS * HIDDEN_DIM && uint32_t(left) <= im->slot_bytes / 16u) {
                sp_f32_allreduce_short<<<1, 1024, 0, s>>>(src + off, dst + off, uint32_t(left),
                        im->meta_dev, im->tx_dev, im->rx_dev, im->slot_bytes, im->rank,
                        shared ? shared + off : nullptr);
                return cudaGetLastError();
            }
            // For short unaligned trees reframe as 256-column rows. Each
            // 5120-wide token then gives exactly five rows to each rank.
            const int cols = left >= 128 * HIDDEN_DIM ? HIDDEN_DIM : 256;
            const int rows = std::min(left / cols, im->prefill_cap);
            if (rows <= 0) return cudaErrorInvalidValue;
            auto e = reduce_scatter_f32(src + off, dst + off, rows, cols, s,
                                        shared ? shared + off : nullptr);
            if (e != cudaSuccess) return e;
            e = allgather_rows(dst + off, dst + off, rows, cols * 2, s);
            if (e != cudaSuccess) return e;
            off += rows * cols;
        }
        return cudaSuccess;
    }
    // Reserve room for the legacy owner's rounding of shard boundaries.
    const uint32_t limit = (im->slot_bytes / 4u) & ~255u;
    if (!limit) return cudaErrorInvalidValue;
    for (uint32_t off = 0; off < uint32_t(count); ) {
        const uint32_t n = std::min(limit, uint32_t(count) - off);
        const uint32_t bytes = 4u * n;
        if (bytes <= 32768u && static_cast<const void*>(src + off) != static_cast<void*>(dst + off)) {
            dsv41_rdma_collective_kernel<<<1, 512, 0, s>>>(src + off, dst + off, im->meta_dev,
                    im->tx_dev, im->rx_dev, im->slot_bytes, OP_F32_TO_BF16, n, bytes, n * 2u);
        } else {
            const uint32_t blocks = choose_stage_blocks(bytes);
            dsv41_stage_tx_multi_kernel<<<blocks, 256, 0, s>>>(src + off, im->meta_dev, im->tx_dev,
                    im->slot_bytes, bytes, 1u);
            dsv41_doorbell_wait_only_kernel<<<1, 32, 0, s>>>(im->meta_dev, OP_F32_TO_BF16, n, bytes, n * 2u);
            dsv41_stage_rx_multi_kernel<<<blocks, 256, 0, s>>>(dst + off, im->meta_dev, im->rx_dev,
                    im->slot_bytes, n * 2u, 0u);
        }
        const auto e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        off += n;
    }
    return cudaSuccess;
}

cudaError_t Tp3RdmaComm::allreduce_bf16(
    const __nv_bfloat16* src, __nv_bfloat16* dst, int count_elems, cudaStream_t s
) {
    if (count_elems <= 0) return cudaSuccess;
    if (impl_ == nullptr) return cudaErrorInvalidValue;
    Impl* im = impl_;
    if (sim_) {
        const int threads = (count_elems > 32768) ? 1024 : 256;
        const int blocks = (count_elems > 262144) ? 8 : 1;
        dsv41_sim_bf16_copy_kernel<<<blocks, threads, 0, s>>>(src, dst, count_elems);
        return cudaGetLastError();
    }
    const uint64_t tx_bytes64 = static_cast<uint64_t>(count_elems) * 2ull;
    if (tx_bytes64 > im->slot_bytes) return cudaErrorInvalidValue;
    const uint32_t tx_bytes = static_cast<uint32_t>(tx_bytes64);

    // Four to eight pipelined slices on TOPO_HUB_3 for >= 2 MiB eager prefill payloads
    if (im->topo_mode == TOPO_HUB_3 && tx_bytes >= (2u << 20) && stream_is_not_capturing(s)) {
        static_assert(DSV41_SLOTS >= 8);
        const int NS = tx_bytes >= (20u << 20) ? 8 : 4;
        uint32_t e_off[8] = {}, e_cnt[8] = {};
        const uint32_t ucnt = static_cast<uint32_t>(count_elems);
        const uint32_t base = ((ucnt / NS) + 255u) & ~255u;
        uint32_t cur = 0;
        int active_slices = 0;
        for (int p = 0; p < NS; ++p) {
            e_off[p] = cur;
            uint32_t rem = (cur < ucnt) ? (ucnt - cur) : 0u;
            uint32_t take = (p == NS - 1) ? rem : std::min(base, rem);
            e_cnt[p] = take;
            cur += take;
            if (take > 0u) active_slices++;
        }
        if (active_slices >= 2) {
            int idx = 0;
            for (int p = 0; p < NS; ++p) {
                if (e_cnt[p] == 0u) continue;
                const uint32_t sb = e_cnt[p] * 2u;
                const uint32_t soff = e_off[p] * 2u;
                const uint32_t blk = choose_stage_blocks(sb);
                const uint32_t seq_off = static_cast<uint32_t>(idx + 1);
                dsv41_stage_tx_multi_kernel<<<blk, 256, 0, s>>>(
                    src + e_off[p], im->meta_dev, im->tx_dev, im->slot_bytes, sb, seq_off);
                dsv41_doorbell_nowait_kernel<<<1, 1, 0, s>>>(
                    im->meta_dev, seq_off, OP_BF16_AR, e_cnt[p], sb, sb, soff);
                idx++;
            }
            int ridx = 0;
            for (int p = 0; p < NS; ++p) {
                if (e_cnt[p] == 0u) continue;
                const uint32_t sb = e_cnt[p] * 2u;
                const uint32_t blk = choose_stage_blocks(sb);
                const uint32_t seq_off = static_cast<uint32_t>(ridx + 1);
                const bool is_last = (ridx == active_slices - 1);
                dsv41_wait_and_advance_seq_kernel<<<1, 1, 0, s>>>(im->meta_dev, seq_off, 0u);
                dsv41_stage_rx_multi_kernel<<<blk, 256, 0, s>>>(
                    dst + e_off[p], im->meta_dev, im->rx_dev, im->slot_bytes, sb, seq_off);
                if (is_last) {
                    dsv41_wait_and_advance_seq_kernel<<<1, 1, 0, s>>>(
                        im->meta_dev, seq_off, static_cast<uint32_t>(active_slices));
                }
                ridx++;
            }
            return cudaGetLastError();
        }
    }

    if (tx_bytes > 32768u) {
        const uint32_t blk = choose_stage_blocks(tx_bytes);
        dsv41_stage_tx_multi_kernel<<<blk, 256, 0, s>>>(src, im->meta_dev, im->tx_dev, im->slot_bytes, tx_bytes, 1u);
        dsv41_doorbell_wait_only_kernel<<<1, 32, 0, s>>>(
            im->meta_dev, OP_BF16_AR, static_cast<uint32_t>(count_elems), tx_bytes, tx_bytes);
        dsv41_stage_rx_multi_kernel<<<blk, 256, 0, s>>>(dst, im->meta_dev, im->rx_dev, im->slot_bytes, tx_bytes, 0u);
        return cudaGetLastError();
    }
    const uint32_t threads = choose_threads(tx_bytes, OP_BF16_AR);
    dsv41_rdma_collective_kernel<<<1, threads, 0, s>>>(
        src, dst, im->meta_dev, im->tx_dev, im->rx_dev,
        im->slot_bytes, OP_BF16_AR, static_cast<uint32_t>(count_elems),
        tx_bytes, tx_bytes
    );
    return cudaGetLastError();
}

__nv_bfloat16* Tp3RdmaComm::verify_tx(int rows) const {
    if (rows <= 0 || rows > MAX_VERIFY_ROWS || !impl_ || sim_ ||
        (impl_->topo_mode != TOPO_HUB_3 && (!(impl_->ring_bands & RING_VERIFY) || rows < 4)) ||
        size_t(rows) * HIDDEN_DIM * 2 > impl_->slot_bytes)
        return nullptr;
    return reinterpret_cast<__nv_bfloat16*>(impl_->tx_dev);
}

cudaError_t Tp3RdmaComm::finish_verify(__nv_bfloat16* dst, int rows, cudaStream_t s) {
    if (!dst || !verify_tx(rows)) return cudaErrorInvalidValue;
    const uint32_t count = rows * HIDDEN_DIM, bytes = count * 2;
    // One complete BF16 message, sequence and receive slot as in allreduce_bf16.
    // A zero offset selects the base and starts an independent collective.
    dsv41_doorbell_wait_only_kernel<<<1, 32, 0, s>>>(
        impl_->meta_dev, OP_DIRECT_TX, count, bytes, bytes);
    dsv41_stage_rx_multi_kernel<<<choose_stage_blocks(bytes), 256, 0, s>>>(
        dst, impl_->meta_dev, impl_->rx_dev, impl_->slot_bytes, bytes, 0u);
    return cudaGetLastError();
}

// Ordering is the same as allreduce_bf16. The previous collective has
// completed before touching TX, all row ranges are disjoint, and finish_attn
// drains every outstanding result before any later collective reuses TX.
// Only the local source address changes. RX keeps the regular slots and
// cache-volatile loads for CPU/NIC writes.
bool Tp3RdmaComm::can_pipeline_attn(int rows) const {
    return impl_ && !sim_ &&
           (impl_->topo_mode == TOPO_HUB_3 || (impl_->ring_bands & RING_WO)) &&
           rows >= 768 && rows <= impl_->prefill_cap &&
           size_t((rows + 31) & ~31) * HIDDEN_DIM * sizeof(__nv_bfloat16) <= impl_->slot_bytes;
}
__nv_bfloat16* Tp3RdmaComm::attn_tx(int rows) const {
    return can_pipeline_attn(rows) ? reinterpret_cast<__nv_bfloat16*>(impl_->tx_dev) : nullptr;
}
cudaError_t Tp3RdmaComm::submit_attn(int rows, int slice, cudaStream_t s) {
    if (!can_pipeline_attn(rows) || slice < 0 || slice >= attn_slices(rows)) return cudaErrorInvalidValue;
    const int start = attn_begin(rows, slice);
    const uint32_t count = (attn_begin(rows, slice + 1) - start) * HIDDEN_DIM;
    dsv41_doorbell_nowait_kernel<<<1, 1, 0, s>>>(
        impl_->meta_dev, slice + 1, OP_DIRECT_TX, count, count * 2, count * 2, start * HIDDEN_DIM * 2);
    return cudaGetLastError();
}
cudaError_t Tp3RdmaComm::finish_attn(__nv_bfloat16* dst, int rows, cudaStream_t s) {
    if (!can_pipeline_attn(rows) || !dst) return cudaErrorInvalidValue;
    static_assert(DSV41_SLOTS >= 8);
    const int slices = attn_slices(rows);
    for (int i = 0; i < slices; ++i) {
        const int start = attn_begin(rows, i);
        const uint32_t bytes = (attn_begin(rows, i + 1) - start) * HIDDEN_DIM * 2;
        dsv41_wait_and_advance_seq_kernel<<<1, 1, 0, s>>>(impl_->meta_dev, i + 1, 0u);
        dsv41_stage_rx_multi_kernel<<<choose_stage_blocks(bytes), 256, 0, s>>>(
            dst + size_t(start) * HIDDEN_DIM, impl_->meta_dev, impl_->rx_dev, impl_->slot_bytes, bytes, i + 1);
    }
    dsv41_wait_and_advance_seq_kernel<<<1, 1, 0, s>>>(impl_->meta_dev, slices, slices);
    return cudaGetLastError();
}

// Each rank submits four disjoint column ranges in order. They use the
// existing BF16 wire format and four distinct RX slots on the hub or ring.
namespace {
constexpr int W2_COLS = HIDDEN_DIM / 4;
static_assert(W2_COLS == 1280 && DSV41_SLOTS >= 4);
__device__ __forceinline__ uint2 pack_w2_bf16(float4 a) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(a.z, a.w);
    return make_uint2(__bfloat16_as_ushort(lo.x) | (unsigned(__bfloat16_as_ushort(lo.y)) << 16),
                      __bfloat16_as_ushort(hi.x) | (unsigned(__bfloat16_as_ushort(hi.y)) << 16));
}

// Each slice is [rows, 1280] in TX. Preserve reduce_w2_slots' FP32
// addition order and stage_w2_columns' single final rounding to BF16.
template<int WIDTH, int FIXED_K, bool DISCARD = false>
__global__ void gather_w2_to_tx(const float4* __restrict__ pairs,
                                const float4* __restrict__ shared,
                                uint2* __restrict__ tx, int rows, int topk, int base) {
    constexpr int vecs = WIDTH / 4;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * vecs) return;
    const int row = i / vecs, col = i % vecs;
    const int k_count = FIXED_K ? FIXED_K : topk;
    float4 sum = shared[row * (HIDDEN_DIM / 4) + base / 4 + col];
    #pragma unroll
    for (int k = 0; k < TOPK_EXPERTS; ++k) {
        if (k >= k_count) break;
        const float4 v = pairs[(row * k_count + k) * vecs + col];
        sum.x = __fadd_rn(sum.x, v.x);
        sum.y = __fadd_rn(sum.y, v.y);
        sum.z = __fadd_rn(sum.z, v.z);
        sum.w = __fadd_rn(sum.w, v.w);
    }
    tx[row * (W2_COLS / 4) + col] = pack_w2_bf16(sum);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (DISCARD) {
        // Every warp covers a full set of four aligned 128-byte lines
        // per expert. Wait for every read before retiring the scratch.
        static_assert(WIDTH % 128 == 0 && FIXED_K == TOPK_EXPERTS);
        __syncwarp();
        if ((threadIdx.x & 7) == 0) {
            #pragma unroll
            for (int k = 0; k < FIXED_K; ++k)
                asm volatile("discard.global.L2 [%0], 128;" ::
                    "l"(pairs + (row * FIXED_K + k) * vecs + col) : "memory");
        }
    }
#endif
}

__global__ void stage_w2_columns(const float4* src, const RingMeta* ring, uint8_t* tx_base, uint32_t stride,
                                 int rows, int slice) {
    const unsigned slot = (ring->gpu_seq + slice + 1) & (DSV41_SLOTS - 1);
    auto dst = reinterpret_cast<uint2*>(tx_base + size_t(slot) * stride);
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < rows * (W2_COLS / 4);
         j += blockDim.x * gridDim.x) {
        const int row = j / (W2_COLS / 4);
        const int col = j % (W2_COLS / 4);
        const float4 a = src[row * (HIDDEN_DIM / 4) + slice * (W2_COLS / 4) + col];
        dst[j] = pack_w2_bf16(a);
    }
}

__global__ void gather_w2_columns(uint4* dst, const RingMeta* ring, const uint8_t* rx_base, uint32_t stride,
                                  int rows, int slice) {
    const unsigned slot = (ring->gpu_seq + slice + 1) & (DSV41_SLOTS - 1);
    auto src = reinterpret_cast<const uint4*>(rx_base + size_t(slot) * stride);
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < rows * (W2_COLS / 8);
         j += blockDim.x * gridDim.x) {
        const int row = j / (W2_COLS / 8);
        const int col = j % (W2_COLS / 8);
        dst[row * (HIDDEN_DIM / 8) + slice * (W2_COLS / 8) + col] = src[j];
    }
}
} // namespace

__nv_bfloat16* Tp3RdmaComm::w2_tx(int rows) const {
    return direct_w2_ && can_pipeline_w2(rows) ? reinterpret_cast<__nv_bfloat16*>(impl_->tx_dev) : nullptr;
}

cudaError_t Tp3RdmaComm::publish_w2(int rows, int slice, cudaStream_t s) {
    if (!w2_tx(rows) || slice < 0 || slice >= 4) return cudaErrorInvalidValue;
    const uint32_t count = rows * W2_COLS, bytes = count * 2;
    dsv41_doorbell_nowait_kernel<<<1, 1, 0, s>>>(
        impl_->meta_dev, slice + 1, OP_DIRECT_TX, count, bytes, bytes, slice * bytes);
    return cudaGetLastError();
}

bool Tp3RdmaComm::can_pipeline_w2(int rows) const {
    return impl_ && !sim_ &&
           (impl_->topo_mode == TOPO_HUB_3 || (impl_->ring_bands & RING_W2)) &&
           rows >= 768 && rows <= impl_->prefill_cap &&
           size_t(rows) * HIDDEN_DIM * 2 <= impl_->slot_bytes;
}
// The step command carries the same chunk length to all peers. Do not
// change the protocol while a doorbell from the previous chunk is live.
void Tp3RdmaComm::set_prefill_rows(int rows) {
    if (impl_ && (impl_->ring_bands & RING_OVERLAP))
        impl_->overlap_chunk.store(rows >= 12288, std::memory_order_release);
}
void Tp3RdmaComm::set_direct_w2(bool enable) {
    // The optional diagnostic dumps require the legacy FP32 partial.
    const char* trace = std::getenv("DSV41_DEBUG_TRACE");
    direct_w2_ = enable && !(trace && *trace == '1');
}

cudaError_t Tp3RdmaComm::gather_w2(const float* pairs, const float* shared, int rows, int topk,
                                    int columns, int column_base, cudaStream_t s) {
    if (!direct_w2_ || !can_pipeline_w2(rows) || !pairs || !shared ||
        topk < 1 || topk > TOPK_EXPERTS || columns <= 0 || columns > W2_COLS ||
        column_base < 0 || column_base > HIDDEN_DIM - columns || column_base % columns)
        return cudaErrorInvalidValue;
    const int slice = column_base / W2_COLS;
    const uint32_t count = rows * W2_COLS, bytes = count * 2;
    // Reuse the mapped attention TX buffer after its collective has drained.
    // Two different quarters have disjoint addresses, even when in flight.
    auto* tx = reinterpret_cast<uint2*>(impl_->tx_dev + size_t(slice) * bytes)
               + (column_base % W2_COLS) / 4;
    auto launch = [&](auto tag) {
        constexpr int width = decltype(tag)::value;
        static_assert(W2_COLS % width == 0 && width % 4 == 0);
        const int blocks = (rows * (width / 4) + 255) / 256;
        const auto* v = reinterpret_cast<const float4*>(pairs);
        const auto* x = reinterpret_cast<const float4*>(shared);
        if (topk != TOPK_EXPERTS)
            gather_w2_to_tx<width, 0><<<blocks, 256, 0, s>>>(v, x, tx, rows, topk, column_base);
        else if (discard_w2_ && (reinterpret_cast<uintptr_t>(pairs) & 127u) == 0)
            gather_w2_to_tx<width, TOPK_EXPERTS, true><<<blocks, 256, 0, s>>>(v, x, tx, rows, topk, column_base);
        else
            gather_w2_to_tx<width, TOPK_EXPERTS><<<blocks, 256, 0, s>>>(v, x, tx, rows, topk, column_base);
    };
    switch (columns) {
        case 128: launch(std::integral_constant<int, 128>{}); break;
        case 256: launch(std::integral_constant<int, 256>{}); break;
        case W2_COLS: launch(std::integral_constant<int, W2_COLS>{}); break;
        default: return cudaErrorInvalidValue;
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess || (column_base + columns) % W2_COLS) return e;
    return publish_w2(rows, slice, s);
}

cudaError_t Tp3RdmaComm::submit_w2(const float* src, int rows, int slice, cudaStream_t s) {
    if (!can_pipeline_w2(rows) || !src || slice < 0 || slice >= 4) return cudaErrorInvalidValue;
    const uint32_t count = rows * W2_COLS, bytes = count * 2;
    Impl* im = impl_;
    stage_w2_columns<<<choose_stage_blocks(bytes), 256, 0, s>>>(
        reinterpret_cast<const float4*>(src), im->meta_dev, im->tx_dev, im->slot_bytes, rows, slice);
    dsv41_doorbell_nowait_kernel<<<1, 1, 0, s>>>(im->meta_dev, slice + 1, OP_BF16_AR, count, bytes, bytes,
                                                 slice * bytes);
    return cudaGetLastError();
}
cudaError_t Tp3RdmaComm::finish_w2(__nv_bfloat16* dst, int rows, cudaStream_t s) {
    if (!can_pipeline_w2(rows) || !dst) return cudaErrorInvalidValue;
    Impl* im = impl_;
    const uint32_t blocks = choose_stage_blocks(rows * W2_COLS * 2);
    for (int i = 0; i < 4; i++) {
        dsv41_wait_and_advance_seq_kernel<<<1, 1, 0, s>>>(im->meta_dev, i + 1, 0u);
        gather_w2_columns<<<blocks, 256, 0, s>>>(reinterpret_cast<uint4*>(dst), im->meta_dev, im->rx_dev,
                                                 im->slot_bytes, rows, i);
    }
    dsv41_wait_and_advance_seq_kernel<<<1, 1, 0, s>>>(im->meta_dev, 4u, 4u);
    return cudaGetLastError();
}

cudaError_t Tp3RdmaComm::allreduce_f32_to_bf16(
    const float* src, __nv_bfloat16* dst, int count_elems, cudaStream_t s
) {
    if (count_elems <= 0) return cudaSuccess;
    if (impl_ == nullptr) return cudaErrorInvalidValue;
    Impl* im = impl_;
    if (sim_) {
        const int threads = (count_elems > 32768) ? 1024 : 256;
        const int blocks = (count_elems > 131072) ? 8 : 1;
        dsv41_sim_f32_to_bf16_kernel<<<blocks, threads, 0, s>>>(src, dst, count_elems);
        return cudaGetLastError();
    }
    const uint64_t wire_bytes64 = static_cast<uint64_t>(count_elems) * 2ull;
    if (wire_bytes64 > im->slot_bytes) return cudaErrorInvalidValue;
    const uint32_t wire_bytes = static_cast<uint32_t>(wire_bytes64);

    if (im->topo_mode == TOPO_HUB_3 && wire_bytes >= (2u << 20) && stream_is_not_capturing(s)) {
        static_assert(DSV41_SLOTS >= 8);
        const int NS = wire_bytes >= (20u << 20) ? 8 : 4;
        uint32_t e_off[8] = {}, e_cnt[8] = {};
        const uint32_t ucnt = static_cast<uint32_t>(count_elems);
        const uint32_t base = ((ucnt / NS) + 255u) & ~255u;
        uint32_t cur = 0;
        int active_slices = 0;
        for (int p = 0; p < NS; ++p) {
            e_off[p] = cur;
            uint32_t rem = (cur < ucnt) ? (ucnt - cur) : 0u;
            uint32_t take = (p == NS - 1) ? rem : std::min(base, rem);
            e_cnt[p] = take;
            cur += take;
            if (take > 0u) active_slices++;
        }
        if (active_slices >= 2) {
            int idx = 0;
            for (int p = 0; p < NS; ++p) {
                if (e_cnt[p] == 0u) continue;
                const uint32_t sb = e_cnt[p] * 2u;
                const uint32_t soff = e_off[p] * 2u;
                const uint32_t blk = choose_stage_blocks(sb);
                const uint32_t seq_off = static_cast<uint32_t>(idx + 1);
                dsv41_stage_tx_f32_to_bf16_multi_kernel<<<blk, 256, 0, s>>>(
                    src + e_off[p], im->meta_dev, im->tx_dev, im->slot_bytes, e_cnt[p], seq_off);
                dsv41_doorbell_nowait_kernel<<<1, 1, 0, s>>>(
                    im->meta_dev, seq_off, OP_BF16_AR, e_cnt[p], sb, sb, soff);
                idx++;
            }
            int ridx = 0;
            for (int p = 0; p < NS; ++p) {
                if (e_cnt[p] == 0u) continue;
                const uint32_t sb = e_cnt[p] * 2u;
                const uint32_t blk = choose_stage_blocks(sb);
                const uint32_t seq_off = static_cast<uint32_t>(ridx + 1);
                const bool is_last = (ridx == active_slices - 1);
                dsv41_wait_and_advance_seq_kernel<<<1, 1, 0, s>>>(im->meta_dev, seq_off, 0u);
                dsv41_stage_rx_multi_kernel<<<blk, 256, 0, s>>>(
                    dst + e_off[p], im->meta_dev, im->rx_dev, im->slot_bytes, sb, seq_off);
                if (is_last) {
                    dsv41_wait_and_advance_seq_kernel<<<1, 1, 0, s>>>(
                        im->meta_dev, seq_off, static_cast<uint32_t>(active_slices));
                }
                ridx++;
            }
            return cudaGetLastError();
        }
    }

    if (wire_bytes > 32768u) {
        const uint32_t blk = choose_stage_blocks(wire_bytes);
        dsv41_stage_tx_f32_to_bf16_multi_kernel<<<blk, 256, 0, s>>>(
            src, im->meta_dev, im->tx_dev, im->slot_bytes, static_cast<uint32_t>(count_elems), 1u);
        dsv41_doorbell_wait_only_kernel<<<1, 32, 0, s>>>(
            im->meta_dev, OP_BF16_AR, static_cast<uint32_t>(count_elems), wire_bytes, wire_bytes);
        dsv41_stage_rx_multi_kernel<<<blk, 256, 0, s>>>(
            dst, im->meta_dev, im->rx_dev, im->slot_bytes, wire_bytes, 0u);
        return cudaGetLastError();
    }
    const uint32_t threads = choose_threads(wire_bytes, OP_BF16_AR);
    dsv41_rdma_f32_via_bf16_wire_kernel<<<1, threads, 0, s>>>(
        src, dst, im->meta_dev, im->tx_dev, im->rx_dev,
        im->slot_bytes, static_cast<uint32_t>(count_elems)
    );
    return cudaGetLastError();
}

cudaError_t Tp3RdmaComm::allreduce_f32_inplace(float* buf, int count_elems, cudaStream_t s) {
    if (count_elems <= 0) return cudaSuccess;
    if (impl_ == nullptr) return cudaErrorInvalidValue;
    Impl* im = impl_;
    if (sim_) {
        const int threads = (count_elems > 32768) ? 1024 : 256;
        const int blocks = (count_elems > 131072) ? 8 : 1;
        dsv41_sim_f32_inplace_kernel<<<blocks, threads, 0, s>>>(buf, count_elems);
        return cudaGetLastError();
    }
    const uint64_t bytes64 = static_cast<uint64_t>(count_elems) * 4ull;
    if (bytes64 > im->slot_bytes) return cudaErrorInvalidValue;
    const uint32_t bytes = static_cast<uint32_t>(bytes64);
    const uint32_t threads = choose_threads(bytes, OP_F32_INPLACE);
    dsv41_rdma_collective_kernel<<<1, threads, 0, s>>>(
        buf, buf, im->meta_dev, im->tx_dev, im->rx_dev,
        im->slot_bytes, OP_F32_INPLACE, static_cast<uint32_t>(count_elems),
        bytes, bytes
    );
    return cudaGetLastError();
}

cudaError_t Tp3RdmaComm::allmax_top1(
    const Top1Pair* local_top1, Top1Pair* global_top1, int rows, cudaStream_t s
) {
    if (rows <= 0) return cudaSuccess;
    if (impl_ == nullptr) return cudaErrorInvalidValue;
    Impl* im = impl_;
    if (sim_) {
        const int threads = (rows <= 32) ? 64 : 256;
        dsv41_sim_top1_copy_kernel<<<1, threads, 0, s>>>(local_top1, global_top1, rows);
        return cudaGetLastError();
    }
    const uint64_t bytes64 = static_cast<uint64_t>(rows) * sizeof(Top1Pair);
    if (bytes64 > im->slot_bytes) return cudaErrorInvalidValue;
    const uint32_t bytes = static_cast<uint32_t>(bytes64);
    const uint32_t threads = choose_threads(bytes, OP_TOPK1_MAX);
    dsv41_rdma_collective_kernel<<<1, threads, 0, s>>>(
        local_top1, global_top1, im->meta_dev, im->tx_dev, im->rx_dev,
        im->slot_bytes, OP_TOPK1_MAX, static_cast<uint32_t>(rows),
        bytes, bytes
    );
    return cudaGetLastError();
}

bool Tp3RdmaComm::broadcast_cmd(StepControlCmd* cmd) {
    if (impl_ == nullptr || cmd == nullptr) return false;
    Impl* im = impl_;
    if (sim_) return true;
    std::lock_guard<std::mutex> lk(im->ctrl_mu);
    CtrlMsgHeader hdr{1u, static_cast<uint32_t>(sizeof(StepControlCmd))};
    if (rank_ == 0) return send_ctrl_frame(im, hdr, cmd);
    if (im->ctrl_fd < 0) return false;
    CtrlMsgHeader rh{};
    if (tcp_recv_all(im->ctrl_fd, &rh, sizeof(rh)) != 0) return false;
    if (rh.type != 1u || rh.nbytes != static_cast<uint32_t>(sizeof(StepControlCmd))) return false;
    if (tcp_recv_all(im->ctrl_fd, cmd, sizeof(StepControlCmd)) != 0) return false;
    return true;
}

// Wave 30: Rank-0 -> Ranks 1..3 lockstep BatchStepCmd (ctrl type 5).
bool Tp3RdmaComm::broadcast_batch_cmd(batch::BatchStepCmd* cmd) {
    if (impl_ == nullptr || cmd == nullptr) return false;
    Impl* im = impl_;
    if (sim_) return true;
    std::lock_guard<std::mutex> lk(im->ctrl_mu);
    CtrlMsgHeader hdr{5u, static_cast<uint32_t>(sizeof(batch::BatchStepCmd))};
    if (rank_ == 0) return send_ctrl_frame(im, hdr, cmd);
    if (im->ctrl_fd < 0) return false;
    CtrlMsgHeader rh{};
    if (tcp_recv_all(im->ctrl_fd, &rh, sizeof(rh)) != 0) return false;
    if (rh.type != 5u || rh.nbytes != static_cast<uint32_t>(sizeof(batch::BatchStepCmd)))
        return false;
    return tcp_recv_all(im->ctrl_fd, cmd, sizeof(batch::BatchStepCmd)) == 0;
}

// Worker-side typed control receive: intermixes legacy StepControlCmd (type 1)
// and Wave 30 BatchStepCmd (type 5) on the same ordered TCP stream.
bool Tp3RdmaComm::recv_ctrl(StepControlCmd* cmd, batch::BatchStepCmd* bcmd, int* kind) {
    if (impl_ == nullptr || cmd == nullptr || bcmd == nullptr || kind == nullptr) return false;
    Impl* im = impl_;
    *kind = 0;
    if (sim_) { *kind = 1; return true; }
    if (rank_ == 0) return false;
    static thread_local bool checked_cpu = false;
    if (!checked_cpu) {
        checked_cpu = true;
        if (im->world_size == 4 && parse_env_int("DSV41_W52_CTRL_FAST", 0) == 1)
            prefer_fast_worker_cpus(im->poller_cpu);
    }
    std::lock_guard<std::mutex> lk(im->ctrl_mu);
    if (im->ctrl_fd < 0) return false;
    CtrlMsgHeader rh{};
    if (tcp_recv_all(im->ctrl_fd, &rh, sizeof(rh)) != 0) return false;
    if (rh.type == 1u && rh.nbytes == static_cast<uint32_t>(sizeof(StepControlCmd))) {
        if (tcp_recv_all(im->ctrl_fd, cmd, sizeof(StepControlCmd)) != 0) return false;
        *kind = 1;
        return true;
    }
    if (rh.type == 5u && rh.nbytes == static_cast<uint32_t>(sizeof(batch::BatchStepCmd))) {
        if (tcp_recv_all(im->ctrl_fd, bcmd, sizeof(batch::BatchStepCmd)) != 0) return false;
        *kind = 2;
        return true;
    }
    return false;
}

bool Tp3RdmaComm::broadcast_prefill_tokens(int32_t* tokens, int count) {
    if (impl_ == nullptr) return false;
    if (count < 0 || (count > 0 && tokens == nullptr)) return false;
    Impl* im = impl_;
    if (sim_) return true;
    std::lock_guard<std::mutex> lk(im->ctrl_mu);
    const uint32_t nbytes = static_cast<uint32_t>(count) * static_cast<uint32_t>(sizeof(int32_t));
    CtrlMsgHeader hdr{2u, nbytes};
    if (rank_ == 0) {
        for (int r = 1; r < im->world_size; ++r) {
            int fd = im->worker_fds[r];
            if (fd < 0) return false;
            if (tcp_send_all(fd, &hdr, sizeof(hdr)) != 0) return false;
            if (nbytes > 0 && tcp_send_all(fd, tokens, nbytes) != 0) return false;
        }
        return true;
    } else {
        if (im->ctrl_fd < 0) return false;
        CtrlMsgHeader rh{};
        if (tcp_recv_all(im->ctrl_fd, &rh, sizeof(rh)) != 0) return false;
        if (rh.type != 2u || rh.nbytes != nbytes) return false;
        if (nbytes > 0 && tcp_recv_all(im->ctrl_fd, tokens, nbytes) != 0) return false;
        return true;
    }
}


bool Tp3RdmaComm::broadcast_prefetch_tokens(const int32_t* tokens, int start, int count,
                                            int32_t* recv, int recv_cap,
                                            int* out_start, int* out_count) {
    if (impl_ == nullptr) return false;
    if (out_start) *out_start = 0;
    if (out_count) *out_count = 0;
    if (count < 0 || (count > 0 && tokens == nullptr)) return false;
    Impl* im = impl_;
    if (sim_) return true;
    std::lock_guard<std::mutex> lk(im->ctrl_mu);
    struct Meta { int32_t start, count; };
    const uint32_t nbytes = static_cast<uint32_t>(sizeof(Meta)) +
                            static_cast<uint32_t>(count) * 4u;
    CtrlMsgHeader hdr{3u, nbytes};
    if (rank_ == 0) {
        Meta meta{start, count};
        for (int r = 1; r < im->world_size; ++r) {
            int fd = im->worker_fds[r];
            if (fd < 0) return false;
            if (tcp_send_all(fd, &hdr, sizeof(hdr)) != 0 ||
                tcp_send_all(fd, &meta, sizeof(meta)) != 0) return false;
            if (count > 0 && tcp_send_all(fd, tokens,
                                          static_cast<uint32_t>(count) * 4u) != 0) return false;
        }
        if (out_start) *out_start = start;
        if (out_count) *out_count = count;
        return true;
    } else {
        if (im->ctrl_fd < 0) return false;
        CtrlMsgHeader rh{};
        if (tcp_recv_all(im->ctrl_fd, &rh, sizeof(rh)) != 0) return false;
        if (rh.type != 3u || rh.nbytes < sizeof(Meta)) return false;
        Meta meta{};
        if (tcp_recv_all(im->ctrl_fd, &meta, sizeof(meta)) != 0) return false;
        if (meta.count < 0 || meta.count > recv_cap ||
            rh.nbytes != static_cast<uint32_t>(sizeof(Meta)) + static_cast<uint32_t>(meta.count) * 4u ||
            (meta.count > 0 && recv == nullptr)) return false;
        if (meta.count > 0 && tcp_recv_all(im->ctrl_fd, recv,
                                           static_cast<uint32_t>(meta.count) * 4u) != 0) return false;
        if (out_start) *out_start = meta.start;
        if (out_count) *out_count = meta.count;
        return true;
    }
}

} // namespace aldrise_dsv41
