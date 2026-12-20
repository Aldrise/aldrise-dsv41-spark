#include "dsv41_aldrise.cuh"
#include "head_screen.cuh"
#include "shared_gumbel.cuh"
#include "v2_batch_scheduler.h"
#include <cuda_bf16.h>
#include <cstdlib>

namespace aldrise_dsv41 {
#include "../src/sample.inl"
}

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace aldrise_dsv41;

static int test_gumbel_batch_parity() {
    // 4-slot mixed batch (T=0.0, T=1.0, T=0.7, T=1.3), variable rows per slot,
    // 4 TP shards summed into ballot -> finish. Must be 100% bit-exact vs solo gumbel().
    constexpr int kTp = 4;
    constexpr int kShard = 4096;
    constexpr int kValid = 4000;
    constexpr int kSlots = 4;
    constexpr int kRowsPerSlot[kSlots] = {3, 4, 2, 5};
    constexpr float kTemps[kSlots] = {0.0f, 1.0f, 0.7f, 1.3f};
    constexpr uint64_t kSeeds[kSlots] = {0ull, 42ull, 20260905ull, 99999999999ull};
    constexpr int kPos[kSlots] = {100, 7680, 12817, 32768};
    constexpr int kBanks[kSlots] = {1, 3, 5, 0};

    int total_rows = 0;
    for (int s = 0; s < kSlots; ++s) total_rows += kRowsPerSlot[s];

    std::vector<DeviceStepState> h_steps(batch::kMaxBatch);
    std::vector<int32_t> h_row_slot(total_rows), h_row_local(total_rows);
    int off = 0;
    for (int s = 0; s < kSlots; ++s) {
        auto& st = h_steps[kBanks[s]];
        std::memset(&st, 0, sizeof(st));
        st.rows = kRowsPerSlot[s];
        st.start_pos = kPos[s];
        st.seed = kSeeds[s];
        st.temperature = kTemps[s];
        for (int r = 0; r < kRowsPerSlot[s]; ++r) {
            st.positions[r] = kPos[s] + r;
            h_row_slot[off + r] = kBanks[s];
            h_row_local[off + r] = r;
        }
        off += kRowsPerSlot[s];
    }

    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 4.0f);
    std::vector<float> h_logits((size_t)kTp * total_rows * kShard);
    for (float& x : h_logits) x = dist(rng);

    DeviceStepState *d_steps = nullptr, *d_solo = nullptr;
    int32_t *d_rslot = nullptr, *d_rloc = nullptr;
    float *d_logits = nullptr, *d_ballot_b = nullptr, *d_ballot_s = nullptr;
    coupled::Pick *d_draws_b = nullptr, *d_draws_s = nullptr;
    Top1Pair *d_out_b = nullptr, *d_out_s = nullptr;

    cudaMalloc(&d_steps, h_steps.size() * sizeof(DeviceStepState));
    cudaMalloc(&d_solo, sizeof(DeviceStepState));
    cudaMalloc(&d_rslot, total_rows * sizeof(int32_t));
    cudaMalloc(&d_rloc, total_rows * sizeof(int32_t));
    cudaMalloc(&d_logits, (size_t)total_rows * kShard * sizeof(float));
    cudaMalloc(&d_draws_b, (size_t)total_rows * coupled::panels * sizeof(coupled::Pick));
    cudaMalloc(&d_draws_s, (size_t)total_rows * coupled::panels * sizeof(coupled::Pick));
    cudaMalloc(&d_ballot_b, (size_t)total_rows * 5 * kTp * sizeof(float));
    cudaMalloc(&d_ballot_s, (size_t)total_rows * 5 * kTp * sizeof(float));
    cudaMalloc(&d_out_b, (size_t)total_rows * sizeof(Top1Pair));
    cudaMalloc(&d_out_s, (size_t)total_rows * sizeof(Top1Pair));

    cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(DeviceStepState), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rslot, h_row_slot.data(), total_rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rloc, h_row_local.data(), total_rows * sizeof(int32_t), cudaMemcpyHostToDevice);

    std::vector<float> ballot_sum_b((size_t)total_rows * 5 * kTp, 0.0f);
    std::vector<float> ballot_sum_s((size_t)total_rows * 5 * kTp, 0.0f);
    std::vector<float> tmp((size_t)total_rows * 5 * kTp, 0.0f);

    for (int rk = 0; rk < kTp; ++rk) {
        const float* shard_ptr = h_logits.data() + (size_t)rk * total_rows * kShard;
        cudaMemcpy(d_logits, shard_ptr, (size_t)total_rows * kShard * sizeof(float), cudaMemcpyHostToDevice);
        const int voff = rk * kShard;

        // Batched path: all rows in one gumbel_batch + wire
        coupled::gumbel_batch<<<dim3(coupled::panels, total_rows), 256>>>(
            d_steps, d_rslot, d_rloc, d_logits, d_draws_b, kShard, kValid, voff);
        coupled::wire<<<total_rows, 256>>>(d_draws_b, d_ballot_b, rk, kTp);
        cudaMemcpy(tmp.data(), d_ballot_b, tmp.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < tmp.size(); ++i) ballot_sum_b[i] += tmp[i];

        // Solo reference path: one slot at a time with coupled::gumbel
        int roff = 0;
        for (int s = 0; s < kSlots; ++s) {
            const int rcnt = kRowsPerSlot[s];
            cudaMemcpy(d_solo, &h_steps[kBanks[s]], sizeof(DeviceStepState), cudaMemcpyHostToDevice);
            coupled::gumbel<<<dim3(coupled::panels, rcnt), 256>>>(
                d_solo, d_logits + (size_t)roff * kShard, d_draws_s, kShard, kValid, voff);
            coupled::wire<<<rcnt, 256>>>(d_draws_s, d_ballot_s, rk, kTp);
            std::vector<float> stmp((size_t)rcnt * 5 * kTp, 0.0f);
            cudaMemcpy(stmp.data(), d_ballot_s, stmp.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < stmp.size(); ++i)
                ballot_sum_s[(size_t)roff * 5 * kTp + i] += stmp[i];
            roff += rcnt;
        }
    }

    cudaMemcpy(d_ballot_b, ballot_sum_b.data(), ballot_sum_b.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ballot_s, ballot_sum_s.data(), ballot_sum_s.size() * sizeof(float), cudaMemcpyHostToDevice);
    coupled::finish<<<total_rows, 1>>>(d_ballot_b, kTp, d_out_b);
    coupled::finish<<<total_rows, 1>>>(d_ballot_s, kTp, d_out_s);
    cudaDeviceSynchronize();

    std::vector<Top1Pair> out_b(total_rows), out_s(total_rows);
    cudaMemcpy(out_b.data(), d_out_b, total_rows * sizeof(Top1Pair), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_s.data(), d_out_s, total_rows * sizeof(Top1Pair), cudaMemcpyDeviceToHost);

    int diffs = 0;
    for (int r = 0; r < total_rows; ++r) {
        if (out_b[r].token_id != out_s[r].token_id ||
            std::memcmp(&out_b[r].logit, &out_s[r].logit, sizeof(float)) != 0) {
            fprintf(stderr, "FAIL row %d: batch=(%d, %.6f) solo=(%d, %.6f)\n",
                    r, out_b[r].token_id, out_b[r].logit, out_s[r].token_id, out_s[r].logit);
            ++diffs;
        }
    }

    cudaFree(d_steps); cudaFree(d_solo); cudaFree(d_rslot); cudaFree(d_rloc);
    cudaFree(d_logits); cudaFree(d_draws_b); cudaFree(d_draws_s);
    cudaFree(d_ballot_b); cudaFree(d_ballot_s); cudaFree(d_out_b); cudaFree(d_out_s);
    if (diffs == 0) printf("[PASS] coupled::gumbel_batch bit-exact vs solo gumbel across %d mixed-T rows x %d TP shards\n", total_rows, kTp);
    return diffs;
}

static int test_scheduler_prefix_and_lru() {
    batch::SchedulerConfig cfg;
    cfg.max_batch = 8;
    cfg.max_seq_len = 1048576;
    cfg.batch_slot_cap = 135168;
    cfg.prefill_chunk_rows = 16384;
    batch::BatchScheduler sched(cfg);
    batch::RequestQueue q;

    // 1. Cold request with protected_banks=0 gets Bank 1; a second cold
    //    unprotected request MUST reuse Bank 1 (preserving B=1 CUDA graph cache!).
    auto r0 = std::make_shared<batch::Request>();
    r0->id = 900;
    r0->prompt_ids.assign(500, 11);
    r0->cfg.max_tokens = 100;
    q.push(r0);
    auto d0 = sched.next_round(&q, 1, 50, 0u);
    if (d0.kind != batch::RoundDecision::kAdmitChunk || d0.bank != 1) {
        fprintf(stderr, "FAIL cold0 admit: bank=%d\n", d0.bank);
        return 1;
    }
    bool retired = false;
    std::string reason;
    sched.on_prefill_chunk_done(1, 500, 55, 60, retired, reason);
    sched.release_bank(1);

    // 1b. Cold Turn 1 with protected_banks=0 reuses Bank 1 (no graph churn!).
    auto r1 = std::make_shared<batch::Request>();
    r1->id = 1;
    r1->prompt_ids.assign(1000, 42);
    r1->cfg.max_tokens = 200;
    q.push(r1);
    auto d1 = sched.next_round(&q, 2, 100, 0u);
    if (d1.kind != batch::RoundDecision::kAdmitChunk || d1.bank != 1 ||
        d1.chunk_start != 0 || d1.chunk_rows != 1000 || !d1.first_chunk || !d1.last_chunk) {
        fprintf(stderr, "FAIL turn 1 cold admit (expected Bank 1 reuse, got %d)\n", d1.bank);
        return 1;
    }
    sched.on_prefill_chunk_done(1, 1000, 99, 150, retired, reason);
    sched.release_bank(1);

    // 2. Unrelated title-gen arrives while Bank 1 holds a protected cached
    //    prefix (bit 1 set) -> must pick Bank 2, NOT Bank 1!
    auto title = std::make_shared<batch::Request>();
    title->id = 2;
    title->prompt_ids.assign(300, 7);
    title->cfg.max_tokens = 64;
    q.push(title);
    auto dt = sched.next_round(&q, 3, 200, (1u << 1));
    if (dt.kind != batch::RoundDecision::kAdmitChunk || dt.bank != 2 || !dt.first_chunk) {
        fprintf(stderr, "FAIL LRU eviction protection: got bank=%d expected 2\n", dt.bank);
        return 1;
    }
    sched.on_prefill_chunk_done(2, 300, 88, 220, retired, reason);
    sched.release_bank(2);

    // 3. Growing Turn 2 matches Bank 1 at keep=1150 -> admit_with_prefix prefills ONLY 150 suffix tokens!
    auto r2 = std::make_shared<batch::Request>();
    r2->id = 3;
    r2->prompt_ids.assign(1300, 42);
    r2->cfg.max_tokens = 200;
    q.push(r2);
    auto d2 = sched.admit_with_prefix(&q, 1, 1150, /*prefix::live=*/3, 300);
    if (d2.kind != batch::RoundDecision::kAdmitChunk || d2.bank != 1 ||
        d2.chunk_start != 1150 || d2.chunk_rows != 150 || !d2.first_chunk || !d2.last_chunk ||
        d2.prefix_source != 3 || r2->metrics.prefix_cached_tokens != 1150) {
        fprintf(stderr, "FAIL partial-prefix admit: bank=%d start=%d rows=%d cached=%d\n",
                d2.bank, d2.chunk_start, d2.chunk_rows, r2->metrics.prefix_cached_tokens);
        return 1;
    }
    sched.on_prefill_chunk_done(1, 150, 77, 320, retired, reason);
    if (sched.slot(1).pos != 1300 || sched.slot(1).prefilling) {
        fprintf(stderr, "FAIL post-prefix pos=%d prefilling=%d\n", sched.slot(1).pos, int(sched.slot(1).prefilling));
        return 1;
    }
    sched.release_bank(1);

    // 4. Long >135K request still routes to Bank 0.
    int b0 = sched.find_free_bank_for(200000);
    if (b0 != 0) {
        fprintf(stderr, "FAIL long-context Bank 0 routing: got %d\n", b0);
        return 1;
    }

    printf("[PASS] BatchScheduler partial-prefix admission + LRU warm-bank protection\n");
    return 0;
}

__global__ void k_test_noise_cert(int* viol, double* max_f32_err, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t seed = 0x9e3779b97f4a7c15ull ^ (uint64_t(i >> 12) * 0xbf58476d1ce4e5b9ull);
    const unsigned pos = unsigned((i >> 6) & 63) + 17u;
    const unsigned id = unsigned(i & 131071);
    const double exact = coupled::noise(seed, pos, id);
    const float hi = coupled::noise_f32_hi(seed, pos, id);
    const float fast = coupled::noise_f32(seed, pos, id);
    if (double(hi) < exact) atomicAdd(viol, 1);
    const double err = fabs(double(fast) - exact);
    if (err > 0.01) atomicAdd(viol, 100000);
    (void)max_f32_err;
}

static int test_noise_f32_hi_certificate() {
    int* d_viol = nullptr;
    if (cudaMalloc(&d_viol, sizeof(int)) != cudaSuccess) return 1;
    cudaMemset(d_viol, 0, sizeof(int));
    constexpr int N = 524288;
    k_test_noise_cert<<<(N + 255) / 256, 256>>>(d_viol, nullptr, N);
    int h_viol = -1;
    cudaMemcpy(&h_viol, d_viol, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_viol);
    if (h_viol != 0) {
        fprintf(stderr, "FAIL noise_f32_hi certificate: viol=%d\n", h_viol);
        return 1;
    }
    printf("[PASS] coupled::noise_f32_hi certified >= exact FP64 across %d draws (0 violations)\n", N);
    return 0;
}

static int test_w60_head_gumbel_exact() {
    setenv("DSV41_W60_HEAD_PCA", "1", 1);
    constexpr int V = 4096;
    constexpr int VALID = 4000;
    constexpr int OFFSET = 32384;
    constexpr int M = 40;
    constexpr int K = HIDDEN_DIM;

    std::vector<__nv_bfloat16> hW(size_t(V) * K), hX(size_t(M) * K);
    std::mt19937 rng(20261220);
    std::normal_distribution<float> nd(0.0f, 0.03f);
    for (auto& v : hW) v = __float2bfloat16(nd(rng));
    for (auto& v : hX) v = __float2bfloat16(nd(rng) * 3.0f);
    // Inject strong peaked logit winners (realistic LLM distribution)
    for (int m = 0; m < M; ++m) {
        const int peak = (m * 97 + 13) % VALID;
        for (int k = 0; k < K; ++k) {
            float xk = __bfloat162float(hX[size_t(m) * K + k]);
            float wk = __bfloat162float(hW[size_t(peak) * K + k]);
            hW[size_t(peak) * K + k] = __float2bfloat16(wk + 0.04f * xk);
        }
    }

    __nv_bfloat16 *dW = nullptr, *dX = nullptr;
    float *dLogits = nullptr, *dBallotRef = nullptr, *dBallotW60 = nullptr;
    coupled::Pick* dDraws = nullptr;
    Top1Pair *dLower = nullptr, *dOutRef = nullptr, *dOutW60 = nullptr;
    DeviceStepState* dSteps = nullptr;
    int32_t *dSlot = nullptr, *dLocal = nullptr;
    cudaMalloc(&dW, size_t(V) * K * sizeof(__nv_bfloat16));
    cudaMalloc(&dX, size_t(M) * K * sizeof(__nv_bfloat16));
    cudaMalloc(&dLogits, size_t(M) * V * sizeof(float));
    cudaMalloc(&dDraws, size_t(M) * coupled::panels * sizeof(coupled::Pick));
    cudaMalloc(&dBallotRef, size_t(M) * 5 * sizeof(float));
    cudaMalloc(&dBallotW60, size_t(M) * 5 * sizeof(float));
    cudaMalloc(&dLower, size_t(M) * sizeof(Top1Pair));
    cudaMalloc(&dOutRef, size_t(M) * sizeof(Top1Pair));
    cudaMalloc(&dOutW60, size_t(M) * sizeof(Top1Pair));
    cudaMalloc(&dSteps, 8 * sizeof(DeviceStepState));
    cudaMalloc(&dSlot, size_t(M) * sizeof(int32_t));
    cudaMalloc(&dLocal, size_t(M) * sizeof(int32_t));

    cudaMemcpy(dW, hW.data(), size_t(V) * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(dX, hX.data(), size_t(M) * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    DeviceStepState hSteps[8] = {};
    const float temps[8] = {0.0f, 1.0f, 0.7f, 1.0f, 1.5f, 0.0f, 1.0f, 2.0f};
    for (int b = 0; b < 8; ++b) {
        hSteps[b].seed = 0x1111222233334444ull + uint64_t(b) * 99991ull;
        hSteps[b].temperature = temps[b];
        for (int j = 0; j < 8; ++j) hSteps[b].positions[j] = 100 + b * 20 + j;
    }
    std::vector<int32_t> hSlot(M), hLocal(M);
    for (int m = 0; m < M; ++m) { hSlot[m] = m / 5; hLocal[m] = m % 5; }
    cudaMemcpy(dSteps, hSteps, sizeof(hSteps), cudaMemcpyHostToDevice);
    cudaMemcpy(dSlot, hSlot.data(), size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dLocal, hLocal.data(), size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice);

    HeadScreen hs;
    if (hs.init(dW, V, VALID, OFFSET, 0) != cudaSuccess || !hs.w60_active()) {
        fprintf(stderr, "FAIL HeadScreen W60 init\n");
        return 1;
    }

    // Reference: full head_gemm_bf16_f32 (16-row chunks) + coupled::gumbel_batch
    for (int i = 0; i < M; i += 16) {
        if (head_gemm_bf16_f32(dX + size_t(i) * K, dW, V, dLogits + size_t(i) * V,
                               std::min(M - i, 16), 0) != cudaSuccess) {
            fprintf(stderr, "FAIL ref head_gemm_bf16_f32\n");
            return 1;
        }
    }
    coupled::gumbel_batch<<<dim3(coupled::panels, M), 256>>>(
        dSteps, dSlot, dLocal, dLogits, dDraws, V, VALID, OFFSET);
    coupled::wire<<<M, 256>>>(dDraws, dBallotRef, 0, 1);
    coupled::finish<<<M, 1>>>(dBallotRef, 1, dOutRef);

    // W60 Gumbel HeadScreen
    if (hs.screen_gumbel_tighten(dX, nullptr, dSteps, dSlot, dLocal, 0, dLower, M, 0) != cudaSuccess ||
        hs.collect_refine_gumbel(dX, dLower, dBallotW60, 0, 1, M, 0) != cudaSuccess) {
        fprintf(stderr, "FAIL HeadScreen W60 gumbel launch\n");
        return 1;
    }
    coupled::finish<<<M, 1>>>(dBallotW60, 1, dOutW60);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr, "FAIL CUDA sync in test_w60_head_gumbel_exact\n");
        return 1;
    }

    int surv_cnt = -1;
    cudaMemcpy(&surv_cnt, hs.count(), sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<Top1Pair> ref(M), got(M);
    cudaMemcpy(ref.data(), dOutRef, size_t(M) * sizeof(Top1Pair), cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), dOutW60, size_t(M) * sizeof(Top1Pair), cudaMemcpyDeviceToHost);

    int mismatches = 0;
    for (int m = 0; m < M; ++m) {
        uint32_t br = 0, bg = 0;
        std::memcpy(&br, &ref[m].logit, 4);
        std::memcpy(&bg, &got[m].logit, 4);
        if (ref[m].token_id != got[m].token_id || br != bg) {
            fprintf(stderr, "FAIL W60 gumbel mismatch row=%d T=%.1f ref=(%d,%.7f) got=(%d,%.7f)\n",
                    m, temps[hSlot[m]], ref[m].token_id, ref[m].logit, got[m].token_id, got[m].logit);
            ++mismatches;
        }
    }
    hs.shutdown();
    cudaFree(dW); cudaFree(dX); cudaFree(dLogits); cudaFree(dDraws);
    cudaFree(dBallotRef); cudaFree(dBallotW60); cudaFree(dLower);
    cudaFree(dOutRef); cudaFree(dOutW60); cudaFree(dSteps); cudaFree(dSlot); cudaFree(dLocal);
    if (mismatches > 0) return 1;
    printf("[PASS] W60 Gumbel HeadScreen 0-ULP bit-exact across %d mixed-T rows (survivors=%d/%d = %.1f%% pruned)\n",
           M, surv_cnt, VALID, 100.0 * (1.0 - double(surv_cnt) / double(VALID)));
    return 0;
}

int main() {
    int err = 0;
    err += test_gumbel_batch_parity();
    err += test_scheduler_prefix_and_lru();
    err += test_noise_f32_hi_certificate();
    err += test_w60_head_gumbel_exact();
    if (err == 0) printf("ALL WAVE 62 UNIT TESTS PASSED (4/4)\n");
    return err ? 1 : 0;
}
