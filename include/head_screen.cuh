#pragma once
#include "dsv41_aldrise.cuh"

namespace aldrise_dsv41 {

// Screening is auxiliary. The final logits always come from the BF16 head.
class HeadScreen {
  public:
    HeadScreen() = default;
    ~HeadScreen();
    HeadScreen(const HeadScreen&) = delete;
    HeadScreen& operator=(const HeadScreen&) = delete;
    cudaError_t init(const __nv_bfloat16* weight, int rows, int valid, int offset, cudaStream_t stream);
    cudaError_t top1(const __nv_bfloat16* x, Top1Pair* out, int m, cudaStream_t stream);
    const int* count() const;
    size_t bytes() const;
    void shutdown();

  private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace aldrise_dsv41
