#pragma once
// ALDRISE DSV41 V2: CUDA kernels for token-owner SP-64 prefill plumbing.
#include "v2_tma_moe.cuh"
#include <cstdint>

namespace aldrise_dsv41 {
namespace v2_prefill_detail {

struct Route48 {
    int32_t ids[6];
    float w[6];
};
static_assert(sizeof(Route48) == 48);

// Pack local rows into the 5328-byte AllGather row:
//   [5120 E4M3][160 UE8M0][48 route bytes]
__global__ void k_pack_fp8_route(const uint8_t* __restrict__ fp8,
                                 const uint8_t* __restrict__ scale,
                                 const uint8_t* __restrict__ routes,
                                 uint8_t* __restrict__ dst,
                                 int local_valid, int local_pad,
                                 int src_row_off = 0, int dst_row_off = 0) {
    const int r = blockIdx.x;
    if (r >= local_pad) return;
    uint8_t* out = dst + (size_t)(r + dst_row_off) * 5328;
    if (r >= local_valid) {
        uint4* o = reinterpret_cast<uint4*>(out);
        for (int i = threadIdx.x; i < 5328 / 16; i += blockDim.x)
            o[i] = make_uint4(0, 0, 0, 0);
        return;
    }
    const int sr = r + src_row_off;
    const uint4* f = reinterpret_cast<const uint4*>(fp8 + (size_t)sr * 5120);
    const uint4* s = reinterpret_cast<const uint4*>(scale + (size_t)sr * 160);
    const uint4* rt = reinterpret_cast<const uint4*>(routes + (size_t)sr * 48);
    uint4* o = reinterpret_cast<uint4*>(out);
    for (int i = threadIdx.x; i < 320; i += blockDim.x) o[i] = f[i];
    for (int i = threadIdx.x; i < 10; i += blockDim.x) o[320 + i] = s[i];
    for (int i = threadIdx.x; i < 3; i += blockDim.x) o[330 + i] = rt[i];
}

// Split gathered 5328-byte rows into dense FP8 and UE8M0 tensors for the
// TMA W13 kernel. Route bytes remain at fp8_full + row*5328 + 5280.
__global__ void k_unpack_fp8_route(const uint8_t* __restrict__ full,
                                   uint8_t* __restrict__ xfp8,
                                   uint8_t* __restrict__ xscale,
                                   int rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint4* in = reinterpret_cast<const uint4*>(full + (size_t)r * 5328);
    uint4* fo = reinterpret_cast<uint4*>(xfp8 + (size_t)r * 5120);
    uint4* so = reinterpret_cast<uint4*>(xscale + (size_t)r * 160);
    for (int i = threadIdx.x; i < 320; i += blockDim.x) fo[i] = in[i];
    for (int i = threadIdx.x; i < 10; i += blockDim.x) so[i] = in[320 + i];
}

__global__ void k_count_experts(const uint8_t* __restrict__ full_pack,
                                int32_t* __restrict__ counts, int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * 6) return;
    const int row = p / 6, ord = p % 6;
    const Route48* rr = reinterpret_cast<const Route48*>(full_pack + (size_t)row * 5328 + 5280);
    const int e = rr->ids[ord];
    if (e >= 0 && e < v2_moe::E) atomicAdd(counts + e, 1);
}

// W6: count experts while compacting each 48-byte route into a contiguous
// [M,48] buffer; k_scatter_pairs_compact then reads it coalesced.
__global__ void k_count_experts_compact(const uint8_t* __restrict__ full_pack,
                                        uint8_t* __restrict__ routes_out,
                                        int32_t* __restrict__ counts, int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * 6) return;
    const int row = p / 6, ord = p % 6;
    const Route48* rr = reinterpret_cast<const Route48*>(full_pack + (size_t)row * 5328 + 5280);
    const int e = rr->ids[ord];
    if (e >= 0 && e < v2_moe::E) atomicAdd(counts + e, 1);
    if (ord == 0) {
        const uint4* src = reinterpret_cast<const uint4*>(rr);
        uint4* dst = reinterpret_cast<uint4*>(routes_out + (size_t)row * 48);
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
}

// Wave 72: zero-copy rank-major RX route compaction + expert counting for 5328 B rows.
__global__ void k_count_experts_compact_rx(const uint8_t* __restrict__ rx_tx,
                                           uint32_t rx_bank, const uint32_t* __restrict__ rx_seq,
                                           uint32_t rx_stride, int rx_rank,
                                           uint8_t* __restrict__ routes_out,
                                           int32_t* __restrict__ counts, int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * 6) return;
    uint32_t s;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(s) : "l"(rx_seq) : "memory");
    const uint8_t* rx = rx_tx + (size_t)rx_bank * (size_t)(1u + (s & 1u));
    const int row = p / 6, ord = p % 6;
    const int r = row & 3;
    const uint8_t* rbase = (r == rx_rank) ? rx_tx : (rx + (size_t)r * (size_t)rx_stride);
    const uint8_t* rrow = rbase + (size_t)(row >> 2) * 5328u;
    const Route48* rr = reinterpret_cast<const Route48*>(rrow + 5280);
    const int e = rr->ids[ord];
    if (e >= 0 && e < v2_moe::E) atomicAdd(counts + e, 1);
    if (ord == 0) {
        const uint4* src = reinterpret_cast<const uint4*>(rr);
        uint4* dst = reinterpret_cast<uint4*>(routes_out + (size_t)row * 48);
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
}

__global__ void k_scatter_pairs_compact(const uint8_t* __restrict__ routes,
                                        const int32_t* __restrict__ cursor,
                                        int32_t* __restrict__ tokens,
                                        float* __restrict__ weights,
                                        int32_t* __restrict__ pairs,
                                        int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * 6) return;
    const int row = p / 6, ord = p % 6;
    const Route48* rr = reinterpret_cast<const Route48*>(routes + (size_t)row * 48);
    const int e = rr->ids[ord];
    if (e < 0 || e >= v2_moe::E) return;
    const int slot = atomicAdd(const_cast<int32_t*>(cursor) + e, 1);
    tokens[slot] = row;
    weights[slot] = rr->w[ord];
    pairs[slot] = row * 6 + ord;
}

// Single block: pair offsets, tile list, and nt.
// Wave 18: parallel 512-lane Hillis-Steele prefix over the 384 experts and
// per-expert parallel tile emission (was a single-thread 384-expert loop).
__global__ void k_prefix_tiles(const int32_t* __restrict__ counts,
                               int32_t* __restrict__ pair_offsets,
                               int32_t* __restrict__ cursor,
                               int32_t* __restrict__ tile_offsets,
                               v2_moe::Tile* __restrict__ tiles,
                               int32_t* __restrict__ nt_dev) {
    const int tid = threadIdx.x;
    constexpr int NE = v2_moe::E, RT = v2_moe::Rows13, NT = 512;
    __shared__ int s_pair[2][NT];
    __shared__ int s_tile[2][NT];
    const int c0 = tid < NE ? counts[tid] : 0;
    const int t0 = tid < NE ? (c0 + RT - 1) / RT : 0;
    s_pair[0][tid] = c0;
    s_tile[0][tid] = t0;
    __syncthreads();
    int cur = 0, nxt = 1;
#pragma unroll
    for (int off = 1; off < NT; off <<= 1) {
        const int a = tid >= off ? s_pair[cur][tid - off] : 0;
        const int b = tid >= off ? s_tile[cur][tid - off] : 0;
        __syncthreads();
        s_pair[nxt][tid] = s_pair[cur][tid] + a;
        s_tile[nxt][tid] = s_tile[cur][tid] + b;
        __syncthreads();
        const int tmp = cur; cur = nxt; nxt = tmp;
    }
    const int sp = tid > 0 ? s_pair[cur][tid - 1] : 0;
    const int st = tid > 0 ? s_tile[cur][tid - 1] : 0;
    if (tid < NE) {
        pair_offsets[tid] = sp;
        cursor[tid] = sp;
        tile_offsets[tid] = st;
        const int c = c0, t = t0;
        for (int u = 0; u < t; ++u) {
            const int begin = sp + u * RT;
            const int cnt = c - u * RT;
            tiles[st + u] = {tid, begin, cnt > RT ? RT : cnt};
        }
    }
    if (tid == 0) {
        pair_offsets[NE] = s_pair[cur][NE - 1];
        tile_offsets[NE] = s_tile[cur][NE - 1];
        *nt_dev = s_tile[cur][NE - 1];
    }
}

__global__ void k_scatter_pairs(const uint8_t* __restrict__ full_pack,
                                const int32_t* __restrict__ cursor,
                                int32_t* __restrict__ tokens,
                                float* __restrict__ weights,
                                int32_t* __restrict__ pairs,
                                int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= M * 6) return;
    const int row = p / 6, ord = p % 6;
    const Route48* rr = reinterpret_cast<const Route48*>(full_pack + (size_t)row * 5328 + 5280);
    const int e = rr->ids[ord];
    if (e < 0 || e >= v2_moe::E) return;
    const int slot = atomicAdd(const_cast<int32_t*>(cursor) + e, 1);
    tokens[slot] = row;
    weights[slot] = rr->w[ord];
    pairs[slot] = row * 6 + ord;
}

// Wave 37B: packed multi-slot short-prompt embedding. Each local row j maps
// to slot s at local offset J_s; slot-local row r = j - J_s corresponds to
// global slot position 4*r + rank (rank = owner of that position). Padding
// rows past L_s are zeroed so the shared MoE sees finite zero activations.
struct PackedSlotDesc {
    int nslots;
    int G[8];
    int P[8];
    int L[8];
    int J[8];
    int tok_off[8];
};
__global__ void k_embed_packed_slots(const __nv_bfloat16* __restrict__ embed,
                                     const int32_t* __restrict__ tokens,
                                     PackedSlotDesc d, __nv_bfloat16* __restrict__ h,
                                     int rank, int total_local_rows) {
    const int j = blockIdx.x;
    if (j >= total_local_rows) return;
    int s = 0;
    while (s < d.nslots && j >= d.J[s] + d.P[s] / 4) ++s;
    if (s >= d.nslots) return;
    const int r = j - d.J[s];
    const int pos = 4 * r + rank;
    const int tid = threadIdx.x;
    const __nv_bfloat16* erow = nullptr;
    if (pos < d.L[s]) {
        const int tok = tokens[d.tok_off[s] + pos];
        erow = embed + (size_t)tok * 5120;
    }
    __nv_bfloat16* out = h + (size_t)j * (4 * 5120);
    for (int c = 0; c < 4; ++c) {
        __nv_bfloat16* dst = out + (size_t)c * 5120;
        for (int x = tid; x < 5120; x += blockDim.x)
            dst[x] = erow ? erow[x] : __float2bfloat16(0.0f);
    }
}

} // namespace v2_prefill_detail
} // namespace aldrise_dsv41
