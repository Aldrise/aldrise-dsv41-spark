#pragma once
// ALDRISE Wave-7: CUDA 13 programmatic dependent launch (PDL) helpers.
// Runtime toggle DSV41_PDL=0 disables programmatic launch attributes for A/B.
#include <cuda_runtime.h>
#include <cstdlib>

namespace aldrise_dsv41::pdl {

inline bool enabled() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_PDL");
        return !v || std::atoi(v) != 0;
    }();
    return on;
}

__device__ __forceinline__ void wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void trigger() {
    // Wave 72: hardware griddepcontrol.wait enforces global visibility after
    // producer grid exit; dropping __threadfence() removes a full L2 flush stall.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <typename... KArgs, typename... Args>
inline cudaError_t launch(dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                          void (*kernel)(KArgs...), Args... args) {
    if (!enabled()) {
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

} // namespace aldrise_dsv41::pdl
