// ALDRISE Engine DSV41 — Module 1: Auto-Configuring Multi-Topology RoCE v2 Collectives (TP=3 & TP=4)
// Implements Tp3RdmaComm (include/dsv41_aldrise.cuh Section 5).
//
// Supported Cluster Topologies (100% Auto-Discovered via sysfs IB + getifaddrs + TCP bootstrap):
//   1. TOPO_MESH_3 (TP=3 dedicated 3-Spark triangle ring 0<->1<->2<->0 or switched RoCE fabric):
//      - Small/Decode (<=256 KiB or Top1): 1-Hop Simultaneous Direct AllGather + local canonical ((r0+r1)+r2).
//      - Large/Prefill (>256 KiB): 1-Hop 3-Shard Owner Scatter + 3x parallel 14-core ARM reduction + 1-Hop Broadcast.
//   2. TOPO_HUB_3  (TP=3 3-of-4 line chain A<->Hub<->B with ANY rank {0,1,2} as Hub):
//      - Auto-detects degree-2 rank as Hub (no requirement for Rank 1 to be the center box).
//      - Includes 4-slice pipelined ring collectives on >=2 MiB non-capturing prefill AllReduces
//        overlapping GPU staging, Dual-Rail 200G RoCE TX/RX, and lock-free 14-core ARM reduction.
//   3. TOPO_RING_4 (TP=4 4-Spark square ring c0<->c1<->c2<->c3<->c0 in ANY rank permutation):
//      - Small/Decode (<=256 KiB or Top1): 2-Hop Bidirectional AllGather + local canonical (((r0+r1)+r2)+r3).
//      - Large/Prefill (>256 KiB): 4-Shard Owner Gather + 4x parallel 14-core ARM reduction + Bidirectional Broadcast.
//   4. TOPO_MESH_4 (TP=4 full 6-edge switched RoCE fabric):
//      - 1-Hop Direct AllGather (<=256 KiB) and 1-Hop 4-Shard Owner Scatter + Reduce + Broadcast (>256 KiB).
//
// All modes preserve exact canonical rank-order FP32 summation (((r0 + r1) + r2) [+ r3]) and are
// 100% CUDA-Graph capturable with zero host CUDA API calls inside graph replay.

#include <sys/time.h>
#include "dsv41_aldrise.cuh"

#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <dirent.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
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
    OP_TOPK1_MAX   = 3  // tx Top1Pair[rows], rx Top1Pair[rows]
};

enum TopoMode : int {
    TOPO_HUB_3  = 0,
    TOPO_MESH_3 = 1,
    TOPO_RING_4 = 2,
    TOPO_MESH_4 = 3
};

struct alignas(64) SlotCtrl {
    volatile uint64_t tx_ready_seq; // GPU writes seq after payload + metadata are globally visible
    volatile uint32_t op_kind;
    volatile uint32_t count;        // element count (or rows for OP_TOPK1_MAX)
    volatile uint32_t nbytes;       // TX wire bytes
    volatile uint32_t out_nbytes;   // RX wire bytes
    volatile uint32_t slice_off;    // byte offset in hub staging buffer for pipelined slices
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

static inline void pin_current_thread_cpu(int target_cpu) {
    if (target_cpu < 0) return;
    const int ncpu = static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN));
    if (ncpu > 0 && target_cpu < ncpu) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(target_cpu, &set);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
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
        ssize_t n = ::send(fd, p + sent, len - sent, 0);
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
    uint32_t pad;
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
    uint32_t pad;
    RailConnInfo rail[DSV41_MAX_RAILS];
};

struct NodeHandshake {
    uint32_t rank;
    uint32_t pad;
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

struct NetIfIpv4 {
    char name[32];
    uint32_t ipv4;
    uint32_t netmask;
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
        out.push_back(item);
    }
    freeifaddrs(ifap);
}

static bool probe_local_roce_nics(std::vector<DiscoveredNic>& out) {
    out.clear();
    std::vector<NetIfIpv4> ifaces;
    enumerate_ipv4_ifaces(ifaces);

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

        // Find active RoCE v2 IPv4 GID index and associated Linux netdev
        int best_gid_idx = -1;
        uint32_t best_ip = 0, best_nm = 0;
        char best_ndev[32] = {0};
        union ibv_gid best_gid{};

        for (int g = 0; g < 16; ++g) {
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

            uint32_t g_ip = (static_cast<uint32_t>(gid.raw[12]) << 24) |
                            (static_cast<uint32_t>(gid.raw[13]) << 16) |
                            (static_cast<uint32_t>(gid.raw[14]) << 8)  |
                             static_cast<uint32_t>(gid.raw[15]);
            if (g_ip == 0) continue;

            char ndev_path[256], ndev_buf[64] = {0};
            snprintf(ndev_path, sizeof(ndev_path),
                     "/sys/class/infiniband/%s/ports/1/gid_attrs/ndevs/%d", dname, g);
            (void)read_first_line(ndev_path, ndev_buf, sizeof(ndev_buf));

            uint32_t nm = 0xffffff00u;
            for (const auto& nif : ifaces) {
                if ((ndev_buf[0] && strcmp(nif.name, ndev_buf) == 0) || nif.ipv4 == g_ip) {
                    nm = nif.netmask;
                    if (!ndev_buf[0]) snprintf(ndev_buf, sizeof(ndev_buf), "%s", nif.name);
                    break;
                }
            }
            if (is_rocev2 || best_gid_idx < 0) {
                best_gid_idx = g;
                best_ip = g_ip;
                best_nm = nm;
                best_gid = gid;
                snprintf(best_ndev, sizeof(best_ndev), "%s", ndev_buf);
                if (is_rocev2) break;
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
    TopoMode topo_mode = TOPO_HUB_3;
    int hub_rank = 1;               // for TOPO_HUB_3: auto-detected hub rank (0, 1, or 2)
    int cyc[DSV41_MAX_WORLD] = {0, 1, 2, 3}; // for TOPO_RING_4: discovered 4-cycle
    int my_cyc_pos = 0;

    uint32_t slot_bytes = 0;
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
            if (n < 0) return false;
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
                    if (wc[i].status != IBV_WC_SUCCESS) ok = false;
                    if (r.outstanding_sends > 0) r.outstanding_sends--;
                }
            }
        }
    }
    return ok;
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

static bool wait_recvs(
    RdmaCore* im,
    uint64_t exp_seq,
    uint32_t exp_phase,
    const int expected[DSV41_MAX_PEERS],
    int num_peers,
    uint64_t deadline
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
                    if (ntohl(wc.imm_data) != exp_imm) {
                        fprintf(stderr, "[DSV41_RDMA] TAG MISMATCH rank=%d peer=%d rail=%d got=0x%x exp=0x%x (seq=%llu phase=%u)\n",
                                im->rank, pl.peer_rank, w, ntohl(wc.imm_data), exp_imm,
                                static_cast<unsigned long long>(exp_seq), exp_phase);
                        return false;
                    }
                    if (!post_one_recv(&pl.rails[w])) return false;
                    done[pi][w] = true;
                    pending--;
                    progressed = true;
                }
            }
        }
        if (!progressed) {
            if ((++spins & 1023u) == 0u && deadline > 0ull && mono_ns() > deadline) {
                fprintf(stderr, "[DSV41_RDMA] WATCHDOG TIMEOUT rank=%d seq=%llu phase=%u pending=%d\n",
                        im->rank, static_cast<unsigned long long>(exp_seq), exp_phase, pending);
                return false;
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
    const uint32_t op = sc->op_kind;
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
// Poller 1A & 1B: TOPO_HUB_3 (Any Rank {0,1,2} as Hub + 4-Deep TX Lookahead Pipeline)
// ----------------------------------------------------------------------------
static void* hub3_leaf_poller_main(void* arg) {
    RdmaCore* im = reinterpret_cast<RdmaCore*>(arg);
    pin_current_thread_cpu(im->poller_cpu);
    RingMeta* meta = im->meta_host;
    PeerLink& pl = im->peers[0];
    uint64_t tx_seq = 1;
    uint64_t rx_seq = 1;
    uint32_t inflight_out_bytes[DSV41_SLOTS] = {};

    while (!im->stop.load(std::memory_order_relaxed)) {
        // Post up to 4 ready TX slices ahead into ConnectX-7 SQ so Dual-Rail RoCE streams back-to-back!
        bool posted_any = false;
        while (tx_seq < rx_seq + 4ull) {
            const int tslot = static_cast<int>(tx_seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
            SlotCtrl* tsc = &meta->ctrl[tslot];
            if (__atomic_load_n(&tsc->tx_ready_seq, __ATOMIC_ACQUIRE) != tx_seq) break;

            uint32_t op = 0, count = 0, tx_nbytes = 0, out_nbytes = 0, soff = 0;
            bool ok = validate_ctrl(tsc, &op, &count, &tx_nbytes, &out_nbytes, &soff, im->slot_bytes);
            if (!ok) {
                __atomic_store_n(&meta->error_flag, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&meta->rx_done_seq, tx_seq, __ATOMIC_RELEASE);
                return nullptr;
            }
            uint8_t* tx_slot = im->tx_host + static_cast<size_t>(tslot) * im->slot_bytes;
            if (!send_peer_striped(im, pl, tx_slot,
                                   pl.rails[0].remote_p0_sink + soff,
                                   pl.rails[1].remote_p0_sink + soff,
                                   tx_nbytes, tx_seq, 0u)) {
                __atomic_store_n(&meta->error_flag, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&meta->rx_done_seq, tx_seq, __ATOMIC_RELEASE);
                return nullptr;
            }
            inflight_out_bytes[tslot] = out_nbytes;
            tx_seq++;
            posted_any = true;
        }

        if (rx_seq >= tx_seq) {
            if (!posted_any) cpu_relax();
            continue;
        }

        const int rslot = static_cast<int>(rx_seq & static_cast<uint64_t>(DSV41_SLOTS - 1));
        const uint32_t out_nbytes = inflight_out_bytes[rslot];
        const uint64_t deadline = mono_ns() + im->timeout_ns;
        int expected[DSV41_MAX_PEERS] = {rails_for_bytes(pl, out_nbytes, im->dual_min), 0, 0};
        bool ok = wait_recvs(im, rx_seq, 0u, expected, 1, deadline);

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
            uint8_t* local_tx = im->tx_host + static_cast<size_t>(slot) * im->slot_bytes;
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
static void* ring4_poller_main(void* arg) {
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

        if (ok && (op == OP_TOPK1_MAX || tx_nbytes <= DSV41_SMALL_DIRECT_MAX)) {
            // Hop 1: Send local_tx simultaneously to Left and Right
            int exp0[DSV41_MAX_PEERS] = {};
            exp0[pi_left]  = rails_for_bytes(pl_left,  tx_nbytes, im->dual_min);
            exp0[pi_right] = rails_for_bytes(pl_right, tx_nbytes, im->dual_min);
            if (!send_peer_striped(im, pl_left, local_tx,
                                   pl_left.rails[0].remote_p0_sink + bank_off,
                                   pl_left.rails[1].remote_p0_sink + bank_off,
                                   tx_nbytes, next_seq, 0u)) ok = false;
            if (ok && !send_peer_striped(im, pl_right, local_tx,
                                         pl_right.rails[0].remote_p0_sink + bank_off,
                                         pl_right.rails[1].remote_p0_sink + bank_off,
                                         tx_nbytes, next_seq, 0u)) ok = false;
            if (ok) ok = wait_recvs(im, next_seq, 0u, exp0, 2, deadline);

            // Hop 2: Forward Left's payload to Right -> arrives from Left as Opposite rank's payload
            int exp1[DSV41_MAX_PEERS] = {};
            exp1[pi_left] = rails_for_bytes(pl_left, tx_nbytes, im->dual_min);
            if (ok && !send_peer_striped(im, pl_right, im->peer_p_buf(pi_left, 0, next_seq),
                                         pl_right.rails[0].remote_p1_sink + bank_off,
                                         pl_right.rails[1].remote_p1_sink + bank_off,
                                         tx_nbytes, next_seq, 1u)) ok = false;
            if (ok) ok = wait_recvs(im, next_seq, 1u, exp1, 2, deadline);

            if (ok) {
                ReduceCtx ctx{};
                ctx.op = static_cast<int>(op);
                ctx.world_size = 4;
                ctx.count = static_cast<int>(count);
                ctx.r[im->rank]   = local_tx;
                ctx.r[left_rank]  = im->peer_p_buf(pi_left,  0, next_seq);
                ctx.r[right_rank] = im->peer_p_buf(pi_right, 0, next_seq);
                ctx.r[opp_rank]   = im->peer_p_buf(pi_left,  1, next_seq);
                ctx.out = local_rx;
                run_local_reduction(im, ctx, out_nbytes);
                __sync_synchronize();
            }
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
            if (!send_peer_striped(im, pl_right,
                                   local_tx + static_cast<size_t>(e_off[opp_pos]) * txb,
                                   pl_right.rails[0].remote_p0_sink + bank_off,
                                   pl_right.rails[1].remote_p0_sink + bank_off,
                                   e_cnt[opp_pos] * txb, next_seq, 0u)) ok = false;
            if (ok && !send_peer_striped(im, pl_left,
                                         local_tx + static_cast<size_t>(e_off[left_pos]) * txb,
                                         pl_left.rails[0].remote_p0_sink + bank_off,
                                         pl_left.rails[1].remote_p0_sink + bank_off,
                                         e_cnt[left_pos] * txb, next_seq, 0u)) ok = false;
            if (ok) ok = wait_recvs(im, next_seq, 0u, exp0, 2, deadline);

            // Phase 1: Right <- S_right (direct to owner)
            int exp1[DSV41_MAX_PEERS] = {};
            exp1[pi_left] = rails_for_bytes(pl_left, e_cnt[my_pos] * txb, im->dual_min);
            if (ok && !send_peer_striped(im, pl_right,
                                         local_tx + static_cast<size_t>(e_off[right_pos]) * txb,
                                         pl_right.rails[0].remote_p1_sink + bank_off,
                                         pl_right.rails[1].remote_p1_sink + bank_off,
                                         e_cnt[right_pos] * txb, next_seq, 1u)) ok = false;
            if (ok) ok = wait_recvs(im, next_seq, 1u, exp1, 2, deadline);

            // Phase 2: Relay Left's S_right (in p0[pi_left]) -> Right (arrives at owner as opp's shard)
            int exp2[DSV41_MAX_PEERS] = {};
            exp2[pi_left] = rails_for_bytes(pl_left, e_cnt[my_pos] * txb, im->dual_min);
            if (ok && !send_peer_striped(im, pl_right,
                                         im->peer_p_buf(pi_left, 0, next_seq),
                                         pl_right.rails[0].remote_p2_sink + bank_off,
                                         pl_right.rails[1].remote_p2_sink + bank_off,
                                         e_cnt[right_pos] * txb, next_seq, 2u)) ok = false;
            if (ok) ok = wait_recvs(im, next_seq, 2u, exp2, 2, deadline);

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
                run_local_reduction(im, ctx, my_rx_len);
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
                if (!send_peer_striped(im, pl_right, local_rx + my_rx_off, rdst0, rdst1,
                                       my_rx_len, next_seq, 3u)) ok = false;
            }
            if (ok) {
                uint64_t ldst0 = pl_left.rails[0].remote_result_base +
                                 static_cast<uint64_t>(slot) * pl_left.rails[0].remote_stride + my_rx_off;
                uint64_t ldst1 = pl_left.rails[1].remote_result_base +
                                 static_cast<uint64_t>(slot) * pl_left.rails[1].remote_stride + my_rx_off;
                if (!send_peer_striped(im, pl_left, local_rx + my_rx_off, ldst0, ldst1,
                                       my_rx_len, next_seq, 3u)) ok = false;
            }
            if (ok) ok = wait_recvs(im, next_seq, 3u, exp3, 2, deadline);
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
                if (!send_peer_striped(im, pl_right, local_rx + left_rx_off, rdst0, rdst1,
                                       left_rx_len, next_seq, 4u)) ok = false;
            }
            if (ok) ok = wait_recvs(im, next_seq, 4u, exp4, 2, deadline);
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
// TCP bootstrap + NIC catalog exchange + Auto-Topology solver
// ----------------------------------------------------------------------------
struct CtrlMsgHeader {
    uint32_t type; // 1 = StepControlCmd, 2 = prefill tokens
    uint32_t nbytes;
};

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
    return 0;
}

static int tcp_barrier_char(RdmaCore* im, char tok) {
    const int W = im->world_size;
    if (im->rank == 0) {
        for (int r = 1; r < W; ++r) {
            char got = 0;
            if (tcp_recv_all(im->worker_fds[r], &got, 1) != 0 || got != tok) return -1;
        }
        for (int r = 1; r < W; ++r) {
            if (tcp_send_all(im->worker_fds[r], &tok, 1) != 0) return -1;
        }
    } else {
        char got = 0;
        if (tcp_send_all(im->ctrl_fd, &tok, 1) != 0 ||
            tcp_recv_all(im->ctrl_fd, &got, 1) != 0 || got != tok) return -1;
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

    // W == 4: Check full 6-edge mesh first, otherwise solve Hamiltonian 4-cycle!
    bool all6 = true;
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b)
            if (pair_links[a][b].num_rails <= 0) all6 = false;
    if (all6 && parse_env_int("DSV41_RDMA_FORCE_RING4", 0) == 0) {
        im->topo_mode = TOPO_MESH_4;
        return true;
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

bool Tp3RdmaComm::init(int rank, const char* head_ip, int tcp_port, bool sim_loopback, int tp_size) {
    if (impl_ != nullptr) shutdown();
    if ((tp_size != 3 && tp_size != 4) || rank < 0 || rank >= tp_size) return false;
    if (!sim_loopback && (!head_ip || !head_ip[0] || tcp_port <= 0 || tcp_port > 65535)) return false;

    rank_ = rank;
    sim_ = sim_loopback;
    impl_ = new Impl();
    Impl* im = impl_;
    im->sim = sim_loopback;
    im->rank = rank;
    im->world_size = tp_size;
    im->poller_cpu = parse_env_int("DSV41_RDMA_POLLER_CPU", 5);
    im->dual_min = static_cast<uint32_t>(parse_env_u64("DSV41_RDMA_DUAL_MIN", DSV41_DEFAULT_DUAL_MIN));
    if (im->dual_min == 0u) im->dual_min = DSV41_DEFAULT_DUAL_MIN;
    im->timeout_ns = parse_env_u64("DSV41_RDMA_TIMEOUT_MS", 5000ull) * 1000000ull;
    if (im->timeout_ns == 0ull) im->timeout_ns = DSV41_DEFAULT_TIMEOUT_NS;

    if (sim_loopback) return true;

    uint64_t slot_bytes = parse_env_u64("DSV41_RDMA_SLOT_BYTES", DSV41_DEFAULT_SLOT_BYTES);
    if (slot_bytes < 4096ull) slot_bytes = DSV41_DEFAULT_SLOT_BYTES;
    slot_bytes = (slot_bytes + 4095ull) & ~4095ull;
    if (slot_bytes > 0xffffffffull) slot_bytes = DSV41_DEFAULT_SLOT_BYTES;
    im->slot_bytes = static_cast<uint32_t>(slot_bytes);

    // 1. Auto-discover local active RoCE v2 NICs + IPv4 subnets and exchange across cluster
    std::vector<DiscoveredNic> local_nics;
    if (!probe_local_roce_nics(local_nics)) {
        fprintf(stderr, "[DSV41_RDMA] rank=%d found no active RoCE v2 IPv4 NICs\n", rank);
        shutdown();
        return false;
    }
    NodeNicCatalog local_cat{};
    local_cat.rank = static_cast<uint32_t>(rank);
    local_cat.world_size = static_cast<uint32_t>(tp_size);
    local_cat.num_nics = static_cast<uint32_t>(std::min<size_t>(local_nics.size(), DSV41_MAX_NICS));
    for (uint32_t i = 0; i < local_cat.num_nics; ++i) local_cat.nics[i] = local_nics[i];

    NodeNicCatalog all_cats[DSV41_MAX_WORLD]{};
    if (tcp_open_and_exchange_catalog(im, head_ip, tcp_port, &local_cat, all_cats) != 0) {
        fprintf(stderr, "[DSV41_RDMA] rank=%d catalog exchange failed\n", rank);
        shutdown();
        return false;
    }

    // 2. Solve optimal cluster topology & select only the local NICs actually used
    SolvedPairLink pair_links[DSV41_MAX_WORLD][DSV41_MAX_WORLD]{};
    if (!solve_cluster_topology(im, all_cats, pair_links)) {
        shutdown();
        return false;
    }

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
        im->peer_phase_bytes = static_cast<uint32_t>(sh_max);
        im->peer_bank_bytes = im->peer_phase_bytes * static_cast<uint32_t>(nphases);
        im->peer_stride_bytes = im->peer_bank_bytes * 2u; // 2 parity banks (seq & 1)
        peer_in_bytes = static_cast<size_t>(im->num_peers) * static_cast<size_t>(im->peer_stride_bytes);
    }
    const size_t total = peer_in_off + peer_in_bytes;
    im->total_bytes = total;

    (void)cudaSetDeviceFlags(cudaDeviceMapHost);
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
    for (int pi = 0; pi < im->num_peers && ok; ++pi) {
        PeerLink& pl = im->peers[pi];
        PeerConnBundle& bundle = local_hs.to_peer[pl.peer_rank];
        bundle.src_rank = static_cast<uint32_t>(rank);
        bundle.dst_rank = static_cast<uint32_t>(pl.peer_rank);
        bundle.num_rails = static_cast<uint32_t>(pl.num_rails);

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

    NodeHandshake all_hs[DSV41_MAX_WORLD]{};
    if (tcp_exchange_handshakes(im, &local_hs, all_hs) != 0) {
        shutdown();
        return false;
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
            attr.ah_attr.is_global = 1;
            attr.ah_attr.port_num = 1;
            attr.ah_attr.grh.dgid = rem.gid;
            attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(r.local_gid_index);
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
    fflush(stderr);
    return true;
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

    // 4-slice pipelined collective on TOPO_HUB_3 for >= 2 MiB eager prefill payloads
    if (im->topo_mode == TOPO_HUB_3 && tx_bytes >= (2u << 20) && stream_is_not_capturing(s)) {
        constexpr int NS = 4;
        uint32_t e_off[NS] = {}, e_cnt[NS] = {};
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
        constexpr int NS = 4;
        uint32_t e_off[NS] = {}, e_cnt[NS] = {};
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
    if (rank_ == 0) {
        for (int r = 1; r < im->world_size; ++r) {
            int fd = im->worker_fds[r];
            if (fd < 0) return false;
            if (tcp_send_all(fd, &hdr, sizeof(hdr)) != 0 ||
                tcp_send_all(fd, cmd, sizeof(StepControlCmd)) != 0) return false;
        }
        return true;
    } else {
        if (im->ctrl_fd < 0) return false;
        CtrlMsgHeader rh{};
        if (tcp_recv_all(im->ctrl_fd, &rh, sizeof(rh)) != 0) return false;
        if (rh.type != 1u || rh.nbytes != static_cast<uint32_t>(sizeof(StepControlCmd))) return false;
        if (tcp_recv_all(im->ctrl_fd, cmd, sizeof(StepControlCmd)) != 0) return false;
        return true;
    }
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

} // namespace aldrise_dsv41
