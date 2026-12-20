#pragma once
// ALDRISE DSV41 V2: CUDA-graph-safe device builder for Module 3 decode plans.
// Builds the exact Plan layout that Plan::append/finish would produce. All
// scans and stable ordering run in shared memory with parallel threads.
// Wave 17: replaces the 9-step shared-memory prefix scans and per-class ballot
// loops (~50 __syncthreads, 5.2 us/layer on GB10) with a single-block two-level
// warp scan and one-pass rank scatter (~9 barriers). groups[]/order[] keep the
// exact expert-major order and tile split order of the original builder.
#include "v2_decode_moe.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace aldrise_dsv41 {
namespace v2_decode_plan_detail {
struct Route48 { int32_t ids[6]; float w[6]; };
static_assert(sizeof(Route48) == 48);
__device__ __forceinline__ int split_rows(int remaining, int width) {
    return v2_decode_moe::tile_rows(remaining, width);
}
__device__ __forceinline__ int tile_count_for(int count, int width) {
    return count > 0 ? (count + width - 1) / width : 0;
}
} // namespace v2_decode_plan_detail

// Wave 17 fast plan builder: same output layout, ~9 barriers instead of ~50.
__global__ void k_v2_build_decode_plan(v2_decode_moe::Plan* __restrict__ plan,
                                       const v2_decode_plan_detail::Route48* __restrict__ routes,
                                       int m) {
    constexpr int E = v2_moe::E, K = v2_moe::K, MaxPairs = v2_decode_moe::MaxPairs;
    constexpr int Classes = v2_decode_moe::MaxTileRows + 2;
    const int plan_w = (m > 16 && v2_decode_moe::MaxTileRows >= 8) ? 8 : 4;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    __shared__ int counts[E];
    __shared__ int cursor[E];
    __shared__ int warp_base_c[16], warp_base_t[16];
    __shared__ v2_decode_moe::Group sg[MaxPairs];
    __shared__ int key_of[MaxPairs];
    __shared__ int so[MaxPairs];
    __shared__ int class_base[Classes];
    __shared__ int class_count[Classes];
    __shared__ int s_tiles, s_active;

    if (tid < E) counts[tid] = 0;
    if (tid < Classes) class_count[tid] = 0;
    if (tid == 0) { s_tiles = 0; s_active = 0; }
    __syncthreads();
    const int pairs = m * K;
    for (int p = tid; p < pairs; p += blockDim.x) {
        int t = p / K, j = p % K;
        int e = routes[t].ids[j];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    // Two-level warp scan of counts and tile counts over E=384 experts.
    {
        const int c = tid < E ? counts[tid] : 0;
        const int tc = tid < E ? v2_decode_plan_detail::tile_count_for(c, plan_w) : 0;
        int ic = c, it = tc;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int pc = __shfl_up_sync(0xffffffffu, ic, off);
            const int pt = __shfl_up_sync(0xffffffffu, it, off);
            if (lane >= off) { ic += pc; it += pt; }
        }
        if (lane == 31) { warp_base_c[warp] = ic; warp_base_t[warp] = it; }
        const unsigned nz = __ballot_sync(0xffffffffu, tid < E && c > 0);
        if (lane == 0 && nz) atomicAdd(&s_active, __popc(nz));
        __syncthreads();
        if (warp == 0) {
            int wc = lane < 16 ? warp_base_c[lane] : 0;
            int wt = lane < 16 ? warp_base_t[lane] : 0;
            const int vc = wc, vt = wt;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int pc = __shfl_up_sync(0xffffffffu, wc, off);
                const int pt = __shfl_up_sync(0xffffffffu, wt, off);
                if (lane >= off) { wc += pc; wt += pt; }
            }
            if (lane < 16) { warp_base_c[lane] = wc - vc; warp_base_t[lane] = wt - vt; }
            if (lane == 15) s_tiles = wt;
        }
        __syncthreads();
        if (tid < E) {
            const int ps_excl = warp_base_c[warp] + (ic - c);
            const int ts_excl = warp_base_t[warp] + (it - tc);
            cursor[tid] = ps_excl;
            int at = ts_excl, off = ps_excl, rem = c;
            while (rem > 0) {
                const int rw = v2_decode_plan_detail::split_rows(rem, plan_w);
                sg[at++] = {tid, off, rw, 0};
                off += rw;
                rem -= rw;
            }
        }
    }
    __syncthreads();
    for (int p = tid; p < pairs; p += blockDim.x) {
        int t = p / K, j = p % K;
        int e = routes[t].ids[j];
        if (e >= 0 && e < E) {
            int slot = atomicAdd(&cursor[e], 1);
            plan->token[slot] = t;
            plan->route[slot] = routes[t].w[j];
        }
    }
    __syncthreads();
    const int tiles = s_tiles;
    if (tid < tiles) {
        const bool split = (tid && sg[tid].expert == sg[tid - 1].expert) ||
                           (tid + 1 < tiles && sg[tid].expert == sg[tid + 1].expert);
        const int key = split ? (v2_decode_moe::MaxTileRows + 1) : sg[tid].count;
        key_of[tid] = key;
        atomicAdd(&class_count[key], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int cum = 0;
        for (int k = Classes - 1; k >= 1; --k) {
            class_base[k] = cum;
            cum += class_count[k];
        }
        plan->active = s_active;
        plan->tile_count = tiles;
        plan->max_tile_rows = plan_w;
    }
    __syncthreads();
    // Stable scatter into order[] per key class (descending key, ascending tile).
    if (tid < tiles) {
        const int key = key_of[tid];
        int rank = 0;
        for (int j = 0; j < tid; ++j) rank += (key_of[j] == key);
        so[class_base[key] + rank] = tid;
    }
    __syncthreads();
    for (int i = tid; i < tiles; i += blockDim.x) {
        plan->groups[i] = sg[i];
        plan->order[i] = so[i];
    }
}
} // namespace aldrise_dsv41
