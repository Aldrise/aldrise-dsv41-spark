#pragma once
#include "dsv41_aldrise.cuh"

namespace aldrise_dsv41::packed_anchor {
// final_normed has MAX_VERIFY_ROWS rows. Reserve [0,kMaxBatch) for the
// head and snapshots, followed by the interleaved TP4 gather destination.
static_assert(5 * batch::kMaxBatch <= MAX_VERIFY_ROWS);
inline __nv_bfloat16* scratch(__nv_bfloat16* out) {
    return out + size_t(batch::kMaxBatch) * HIDDEN_DIM;
}
inline cudaError_t stage(NsaMhcState& state, int rank, int n, const int* lengths,
                         const int* starts, const __nv_bfloat16* hidden,
                         const float* mix, const __nv_bfloat16* weight,
                         __nv_bfloat16* local, cudaStream_t stream) {
    auto e = cudaMemsetAsync(local, 0, size_t(n) * HIDDEN_DIM * sizeof(*local), stream);
    if (e != cudaSuccess) return e;
    for (int s = 0; s < n; ++s) {
        const int pos = lengths[s] - 1;
        if (rank != (pos & 3)) continue;
        const size_t j = starts[s] + (pos >> 2);
        e = state.mhc_collapse_rmsnorm(hidden + j * HC_FLAT_DIM, mix + j * HC_MULT,
                                       weight, local + size_t(s) * HIDDEN_DIM, 1, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}
inline cudaError_t select(int n, const int* lengths, __nv_bfloat16* out, cudaStream_t stream) {
    for (int s = 0; s < n; ++s) {
        const int owner = (lengths[s] - 1) & 3;
        auto e = cudaMemcpyAsync(out + size_t(s) * HIDDEN_DIM,
                                 scratch(out) + size_t(4 * s + owner) * HIDDEN_DIM,
                                 HIDDEN_DIM * sizeof(*out), cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}
} // namespace aldrise_dsv41::packed_anchor
