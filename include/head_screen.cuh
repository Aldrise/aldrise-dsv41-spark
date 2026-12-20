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
    // Wave 57: two-stage global-threshold screen (0-ULP bit-exact across TP ranks).
    cudaError_t screen_tighten(const __nv_bfloat16* x, Top1Pair* local_lower, int m, cudaStream_t stream);
    cudaError_t collect_refine(const __nv_bfloat16* x, const Top1Pair* global_lower, Top1Pair* out, int m, cudaStream_t stream);
    const int* count() const;
    size_t bytes() const;
    void shutdown();

  private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace aldrise_dsv41
