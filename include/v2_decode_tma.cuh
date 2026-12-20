#pragma once
// ALDRISE DSV41 V2: CUDA-graph-safe device builder for TMA decode MoE plans (M<=128).
// Reads M<=128 decode routes and writes the exact v2_tma_moe Tile/token/
// weight/pair arrays consumed by launch_v2_tma_w13_dev and
// launch_v2_flat_w2_dev. Single block, no host sync, no dynamic allocation.
#include "v2_tma_moe.cuh"
#include <cstdint>

namespace aldrise_dsv41 {
namespace v2_decode_tma {
struct Route48 { int32_t ids[6]; float w[6]; };
static_assert(sizeof(Route48) == 48);

__global__ void k_build_plan(const Route48* __restrict__ routes, int m,
                             v2_moe::Tile* __restrict__ tiles,
                             int32_t* __restrict__ tokens,
                             float* __restrict__ weights,
                             int32_t* __restrict__ pair,
                             int32_t* __restrict__ nt_dev) {
    constexpr int E = v2_moe::E, K = v2_moe::K;
    const int tid = threadIdx.x;
    const int pairs = m * K;
    __shared__ int counts[E];
    __shared__ int cursor[E];
    if (tid < E) counts[tid] = 0;
    __syncthreads();
    for (int p = tid; p < pairs; p += blockDim.x) {
        const int row = p / K, ord = p % K;
        const int e = routes[row].ids[ord];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int sp = 0, st = 0;
        for (int e = 0; e < E; ++e) {
            const int c = counts[e];
            cursor[e] = sp;
            if (c > 0) {
                for (int off = 0; off < c; off += v2_moe::Rows13) {
                    const int cnt = c - off;
                    tiles[st++] = {e, sp + off,
                                   cnt > v2_moe::Rows13 ? v2_moe::Rows13 : cnt};
                }
            }
            sp += c;
        }
        *nt_dev = st;
    }
    __syncthreads();
    for (int p = tid; p < pairs; p += blockDim.x) {
        const int row = p / K, ord = p % K;
        const int e = routes[row].ids[ord];
        if (e < 0 || e >= E) continue;
        const int slot = atomicAdd(&cursor[e], 1);
        tokens[slot] = row;
        weights[slot] = routes[row].w[ord];
        pair[slot] = row * K + ord;
    }
}
} // namespace v2_decode_tma
} // namespace aldrise_dsv41
