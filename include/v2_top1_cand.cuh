#pragma once
// ALDRISE DSV41 V2: Top1Pair (register/head layout, 16-byte stride) <->
// dsv41_v2::Candidate (Module 4 allmax wire layout, 8-byte stride) adapters.
#include "dsv41_aldrise.cuh"
#include "v2_lean_rdma.cuh"
#include <cuda_runtime.h>

namespace aldrise_dsv41 {
__global__ void k_v2_top1_to_cand(const Top1Pair* __restrict__ in,
                                  dsv41_v2::Candidate* __restrict__ out, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) { out[i].logit = in[i].logit; out[i].token_id = in[i].token_id; }
}
__global__ void k_v2_cand_to_top1(const dsv41_v2::Candidate* __restrict__ in,
                                  Top1Pair* __restrict__ out, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) { out[i].logit = in[i].logit; out[i].token_id = in[i].token_id; }
}
} // namespace aldrise_dsv41
