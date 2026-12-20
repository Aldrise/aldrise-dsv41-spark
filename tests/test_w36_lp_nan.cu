// Wave 36: GPU verification that the prompt-logprob 4-shard combine stays
// finite for the exact long_32k idx=16510 NaN pattern (non-finite shard
// logits / sumexp / gmax) while matching the exact double-precision reference
// for normal rows.
#include "../include/dsv41_aldrise.cuh"
#include "../include/v2_lean_rdma.cuh"
#include "../include/v2_prompt_logprobs.cuh"
#include <cstdio>
#include <cmath>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("ERR %d %s: %s\n", __LINE__, #x, cudaGetErrorString(e_)); return 2; } } while(0)

int main() {
    const int rows = 5;
    std::vector<float> h((size_t)rows * 16, 0.0f);
    // row 0: normal 4-shard stats; target logit 2.5 on rank 1.
    // local max = 3.0, sumexp = 10.0 on each rank (values relative to max).
    for (int r = 0; r < 4; ++r) {
        h[0 * 16 + r * 4 + 0] = 3.0f + 0.1f * r;
        h[0 * 16 + r * 4 + 1] = 10.0f + r;
        h[0 * 16 + r * 4 + 2] = (r == 1) ? 2.5f : 0.0f;
    }
    // row 1: rank 0 has NaN sumexp/target (real long_32k idx=16510 signature).
    for (int r = 0; r < 4; ++r) {
        h[1 * 16 + r * 4 + 0] = 3.0f; h[1 * 16 + r * 4 + 1] = 10.0f; h[1 * 16 + r * 4 + 2] = 0.0f;
    }
    h[1 * 16 + 0] = NAN; h[1 * 16 + 1] = NAN; h[1 * 16 + 2] = NAN;
    // row 2: all shards -inf max + zero sumexp.
    for (int r = 0; r < 4; ++r) {
        h[2 * 16 + r * 4 + 0] = -INFINITY; h[2 * 16 + r * 4 + 1] = 0.0f;
        h[2 * 16 + r * 4 + 2] = -INFINITY;
    }
    // row 3: +inf max on one shard (inf - inf hazard).
    for (int r = 0; r < 4; ++r) {
        h[3 * 16 + r * 4 + 0] = INFINITY; h[3 * 16 + r * 4 + 1] = NAN;
        h[3 * 16 + r * 4 + 2] = 1.0f;
    }
    // row 4: normal identical shards, target 0 on all shards.
    for (int r = 0; r < 4; ++r) {
        h[4 * 16 + r * 4 + 0] = 0.5f; h[4 * 16 + r * 4 + 1] = 2.0f;
        h[4 * 16 + r * 4 + 2] = 0.0f;
    }
    float *d_in = nullptr, *d_out = nullptr;
    CK(cudaMalloc(&d_in, h.size() * sizeof(float)));
    CK(cudaMalloc(&d_out, rows * sizeof(float)));
    CK(cudaMemcpy(d_in, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    aldrise_dsv41::w31::k_prompt_lp_global<<<1, 128, 0>>>(d_in, rows, d_out);
    CK(cudaDeviceSynchronize());
    std::vector<float> out(rows);
    CK(cudaMemcpy(out.data(), d_out, rows * sizeof(float), cudaMemcpyDeviceToHost));

    // CPU reference for row 0.
    double gmax = -1e300, sum = 0.0, tgt = 0.0;
    for (int r = 0; r < 4; ++r) gmax = fmax(gmax, h[0 * 16 + r * 4 + 0]);
    for (int r = 0; r < 4; ++r) {
        double lm = h[0 * 16 + r * 4 + 0], ls = h[0 * 16 + r * 4 + 1];
        tgt += h[0 * 16 + r * 4 + 2];
        sum += ls * exp(lm - gmax);
    }
    double ref0 = tgt - (gmax + log(sum));
    double ref4 = 0.0 - (0.5 + log(8.0));
    int failures = 0;
    printf("row0 got=%.7f ref=%.7f\n", out[0], ref0);
    if (!std::isfinite(out[0]) || std::fabs(out[0] - ref0) > 1e-5) ++failures;
    printf("row4 got=%.7f ref=%.7f\n", out[4], ref4);
    if (!std::isfinite(out[4]) || std::fabs(out[4] - ref4) > 1e-5) ++failures;
    for (int r = 1; r <= 3; ++r) {
        printf("row%d (non-finite shard) got=%g finite=%d\n", r, out[r], (int)std::isfinite(out[r]));
        if (!std::isfinite(out[r])) ++failures;
    }
    if (failures) { printf("FAIL lp nan robustness failures=%d\n", failures); return 1; }
    printf("PASS prompt_logprobs finite-shard guard (normal exact + NaN/Inf/all-empty rows finite)\n");
    return 0;
}
