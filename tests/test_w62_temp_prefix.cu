#include "dsv41_aldrise.cuh"
#include "head_screen.cuh"
#include "shared_gumbel.cuh"
#include "v2_batch_scheduler.h"
#include <cuda_bf16.h>
#include <cstdlib>

namespace aldrise_dsv41 {
#include "../src/sample.inl"
}

#include <algorithm>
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

__global__ void k_dump_noise(double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t seed = 0x123456789abcdef0ull ^ (uint64_t(i >> 10) * 0x9e3779b97f4a7c15ull);
    const unsigned pos = unsigned((i >> 4) & 63) + 1u;
    const unsigned id = unsigned((i * 131) & 129279);
    out[i] = coupled::noise(seed, pos, id);
}

static int test_noise_host_vs_device() {
    constexpr int N = 65536;
    double* d_out = nullptr;
    if (cudaMalloc(&d_out, (size_t)N * sizeof(double)) != cudaSuccess) return 1;
    k_dump_noise<<<(N + 255) / 256, 256>>>(d_out, N);
    std::vector<double> gpu(N);
    cudaMemcpy(gpu.data(), d_out, (size_t)N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(d_out);
    int bad = 0;
    double max_err = 0.0;
    for (int i = 0; i < N; ++i) {
        const uint64_t seed = 0x123456789abcdef0ull ^ (uint64_t(i >> 10) * 0x9e3779b97f4a7c15ull);
        const unsigned pos = unsigned((i >> 4) & 63) + 1u;
        const unsigned id = unsigned((i * 131) & 129279);
        const double h = coupled::noise_host(seed, pos, id);
        const double err = std::fabs(h - gpu[i]);
        if (err > max_err) max_err = err;
        if (err > 1e-14) ++bad;
    }
    if (bad > 0 || max_err > 1e-14) {
        fprintf(stderr, "FAIL noise_host vs device: bad=%d max_err=%.3e\n", bad, max_err);
        return 1;
    }
    printf("[PASS] coupled::noise_host matches GPU coupled::noise across %d draws (max_err=%.2e)\n",
           N, max_err);
    return 0;
}

static int test_top_p_top_k_tp4_exact() {
    // Full 129,280-vocab TP4 test covering peaked fast path, combined top_k+top_p,
    // top_k=1, T=0 greedy, unrestricted T=1, ultra-flat top_p bisection, and top_k=500 bisection.
    constexpr int kTp = 4;
    constexpr int kShard = 32768;
    constexpr int kValid = 32320; // 4 * 32320 = 129,280 exact DSV41 vocab!
    constexpr int kRows = 10;

    const float temps[kRows]  = {1.0f, 0.7f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f};
    const float top_ps[kRows] = {0.95f, 0.50f, 0.01f, 1.0f, 1.0f, 0.80f, 0.95f, 1.0f, 0.95f, 1.0f};
    const int   top_ks[kRows] = {0, 0, 0, 1, 40, 50, 40, 0, 0, 500};
    const uint64_t seeds[kRows] = {11, 22, 33, 44, 55, 66, 77, 88, 99, 101};
    const uint32_t pos1[kRows]  = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};

    std::mt19937 rng(20261221);
    std::vector<float> h_all((size_t)kTp * kRows * kShard, -1e9f);
    for (int m = 0; m < kRows; ++m) {
        const float sigma = (m == 8) ? 0.15f : 1.5f; // row 8 ultra-flat -> forces bisection!
        std::normal_distribution<float> nd(0.0f, sigma);
        for (int rk = 0; rk < kTp; ++rk) {
            float* dst = h_all.data() + ((size_t)rk * kRows + m) * kShard;
            for (int v = 0; v < kValid; ++v) dst[v] = nd(rng);
        }
        if (m != 8 && m != 9) {
            // Realistic peaked LLM logits (top 20 tokens carry >99% mass)
            for (int j = 0; j < 20; ++j) {
                const int gid = (m * 9973 + j * 13337 + 17) % (kTp * kValid);
                const int rk = gid / kValid;
                const int lv = gid % kValid;
                h_all[((size_t)rk * kRows + m) * kShard + lv] = 14.0f - 0.35f * float(j);
            }
        }
    }

    // 1. Exact FP64 CPU full-vocab reference
    struct Cand { float val; int id; };
    std::vector<int> ref_id(kRows, -1);
    for (int m = 0; m < kRows; ++m) {
        std::vector<Cand> all;
        all.reserve(kTp * kValid);
        for (int rk = 0; rk < kTp; ++rk) {
            const float* src = h_all.data() + ((size_t)rk * kRows + m) * kShard;
            const int voff = rk * kShard;
            for (int v = 0; v < kValid; ++v) all.push_back({src[v], voff + v});
        }
        std::sort(all.begin(), all.end(), [](const Cand& a, const Cand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        if (temps[m] <= 0.0f || top_ks[m] == 1) {
            ref_id[m] = all[0].id;
            continue;
        }
        const double inv_t = 1.0 / double(temps[m]);
        const double gmax = double(all[0].val);
        int keep = int(all.size());
        if (top_ks[m] > 0 && top_ks[m] < keep) keep = top_ks[m];
        if (top_ps[m] < 1.0f) {
            double Z = 0.0;
            for (int i = 0; i < keep; ++i) Z += std::exp((double(all[i].val) - gmax) * inv_t);
            double cum = 0.0;
            for (int i = 0; i < keep; ++i) {
                cum += std::exp((double(all[i].val) - gmax) * inv_t);
                if (cum >= double(top_ps[m]) * Z) { keep = i + 1; break; }
            }
        }
        double best_z = -INFINITY;
        int best_id = 0x7fffffff;
        for (int i = 0; i < keep; ++i) {
            const double z = double(all[i].val) + double(temps[m]) * coupled::noise_host(seeds[m], pos1[m], unsigned(all[i].id));
            if (z > best_z || (z == best_z && all[i].id < best_id)) { best_z = z; best_id = all[i].id; }
        }
        ref_id[m] = best_id;
    }

    // 2. Run our TP4 k_top64_stats + CPU merge + GPU bisection/k_gumbel_masked pipeline
    float *d_logits = nullptr, *d_inv_t = nullptr, *d_top64 = nullptr;
    int *d_fb_rows = nullptr;
    float *d_fb_max_l = nullptr, *d_fb_inv_t = nullptr, *d_fb_tau = nullptr, *d_fb_cnt = nullptr, *d_fb_temps = nullptr, *d_ballot = nullptr;
    uint64_t *d_fb_seeds = nullptr;
    unsigned *d_fb_pos = nullptr;
    coupled::Pick *d_draws = nullptr;
    Top1Pair *d_fb_top1 = nullptr;

    cudaMalloc(&d_logits, (size_t)kRows * kShard * sizeof(float));
    cudaMalloc(&d_inv_t, kRows * sizeof(float));
    cudaMalloc(&d_top64, (size_t)kRows * kTp * coupled::kTop64Stride * sizeof(float));
    cudaMalloc(&d_fb_rows, kRows * sizeof(int));
    cudaMalloc(&d_fb_max_l, kRows * sizeof(float));
    cudaMalloc(&d_fb_inv_t, kRows * sizeof(float));
    cudaMalloc(&d_fb_tau, kRows * sizeof(float));
    cudaMalloc(&d_fb_cnt, kRows * 4 * sizeof(float));
    cudaMalloc(&d_fb_seeds, kRows * sizeof(uint64_t));
    cudaMalloc(&d_fb_pos, kRows * sizeof(unsigned));
    cudaMalloc(&d_fb_temps, kRows * sizeof(float));
    cudaMalloc(&d_draws, (size_t)kRows * coupled::panels * sizeof(coupled::Pick));
    cudaMalloc(&d_ballot, (size_t)kRows * 5 * kTp * sizeof(float));
    cudaMalloc(&d_fb_top1, kRows * sizeof(Top1Pair));

    float h_inv_t[kRows];
    for (int m = 0; m < kRows; ++m) h_inv_t[m] = (temps[m] > 0.f) ? (1.f / temps[m]) : 0.f;
    cudaMemcpy(d_inv_t, h_inv_t, sizeof(h_inv_t), cudaMemcpyHostToDevice);

    std::vector<float> top64_sum((size_t)kRows * kTp * coupled::kTop64Stride, 0.f);
    std::vector<float> tmp(top64_sum.size(), 0.f);
    for (int rk = 0; rk < kTp; ++rk) {
        cudaMemcpy(d_logits, h_all.data() + (size_t)rk * kRows * kShard,
                   (size_t)kRows * kShard * sizeof(float), cudaMemcpyHostToDevice);
        coupled::k_top64_stats<<<kRows, 256>>>(d_logits, kShard, kValid, rk * kShard, d_inv_t, rk, kTp, d_top64);
        cudaMemcpy(tmp.data(), d_top64, tmp.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < tmp.size(); ++i) top64_sum[i] += tmp[i];
    }

    struct FbRow { int row; float max_l, inv_t, lo, hi, tau, top_p; double Z; int top_k; bool need_bisect; };
    std::vector<FbRow> fb;
    std::vector<int> got_id(kRows, -1);
    Cand cands[kTp * coupled::kTop64K];
    int cpu_exact_cnt = 0;
    for (int m = 0; m < kRows; ++m) {
        float gmax = -INFINITY, gmin = INFINITY, floor64 = -INFINITY;
        float rmax[kTp]{}, rsum[kTp]{};
        int nc = 0;
        for (int r = 0; r < kTp; ++r) {
            const float* s = top64_sum.data() + ((size_t)m * kTp + r) * coupled::kTop64Stride;
            rmax[r] = s[0]; rsum[r] = s[1];
            if (rmax[r] > gmax) gmax = rmax[r];
            if (s[130] < gmin) gmin = s[130];
            for (int j = 0; j < coupled::kTop64K; ++j) {
                const int gid = int(s[2 + 2 * j + 1]);
                if (gid >= 0) cands[nc++] = {s[2 + 2 * j], gid};
            }
            if (int(s[2 + 2 * 63 + 1]) >= 0 && s[2 + 2 * 63] > floor64) floor64 = s[2 + 2 * 63];
        }
        std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        if (temps[m] <= 0.f) { got_id[m] = cands[0].id; ++cpu_exact_cnt; continue; }
        if (top_ps[m] >= 1.f && top_ks[m] <= 0) {
            fb.push_back({m, gmax, h_inv_t[m], gmin, gmax, -INFINITY, 1.f, 1.0, 0, false});
            continue;
        }
        const double inv_t = 1.0 / double(temps[m]);
        double Z = 0.0;
        for (int r = 0; r < kTp; ++r) Z += double(rsum[r]) * std::exp((double(rmax[r]) - double(gmax)) * inv_t);
        int strict_cnt = 0;
        while (strict_cnt < nc && cands[strict_cnt].val > floor64) ++strict_cnt;
        int keep_n = 0;
        bool exact_cpu = false;
        if (top_ks[m] == 1) { keep_n = 1; exact_cpu = true; }
        else if (top_ks[m] > 0 && top_ks[m] <= strict_cnt) {
            if (top_ps[m] < 1.f) {
                double Zk = 0.0;
                for (int i = 0; i < top_ks[m]; ++i) Zk += std::exp((double(cands[i].val) - double(gmax)) * inv_t);
                double cum = 0.0; keep_n = top_ks[m];
                for (int i = 0; i < top_ks[m]; ++i) {
                    cum += std::exp((double(cands[i].val) - double(gmax)) * inv_t);
                    if (cum >= double(top_ps[m]) * Zk) { keep_n = i + 1; break; }
                }
            } else keep_n = top_ks[m];
            exact_cpu = true;
        } else if (top_ps[m] < 1.f) {
            double cum = 0.0;
            for (int i = 0; i < strict_cnt; ++i) {
                cum += std::exp((double(cands[i].val) - double(gmax)) * inv_t);
                if (cum >= double(top_ps[m]) * Z) {
                    keep_n = (top_ks[m] > 0) ? std::min(i + 1, top_ks[m]) : (i + 1);
                    exact_cpu = true;
                    break;
                }
            }
        }
        if (exact_cpu) {
            double best_z = -INFINITY; int best_id = 0x7fffffff;
            for (int i = 0; i < keep_n; ++i) {
                const double z = double(cands[i].val) + double(temps[m]) * coupled::noise_host(seeds[m], pos1[m], unsigned(cands[i].id));
                if (z > best_z || (z == best_z && cands[i].id < best_id)) { best_z = z; best_id = cands[i].id; }
            }
            got_id[m] = best_id;
            ++cpu_exact_cnt;
        } else {
            fb.push_back({m, gmax, h_inv_t[m], gmin, floor64, gmin, top_ps[m], Z, top_ks[m], true});
        }
    }

    // Fallback bisection + k_gumbel_masked across all 4 simulated TP shards
    if (!fb.empty()) {
        const int n_fb = int(fb.size());
        std::vector<int> frows(n_fb);
        std::vector<float> fmax(n_fb), finv(n_fb), ftau(n_fb), ftemps(n_fb);
        std::vector<uint64_t> fseeds(n_fb);
        std::vector<unsigned> fpos(n_fb);
        for (int fi = 0; fi < n_fb; ++fi) {
            const int r = fb[fi].row;
            frows[fi] = r; fmax[fi] = fb[fi].max_l; finv[fi] = fb[fi].inv_t;
            fseeds[fi] = seeds[r]; fpos[fi] = pos1[r]; ftemps[fi] = temps[r];
        }
        cudaMemcpy(d_fb_rows, frows.data(), n_fb * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_fb_max_l, fmax.data(), n_fb * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_fb_inv_t, finv.data(), n_fb * sizeof(float), cudaMemcpyHostToDevice);
        for (int it = 0; it < 24; ++it) {
            for (int fi = 0; fi < n_fb; ++fi)
                ftau[fi] = fb[fi].need_bisect ? 0.5f * (fb[fi].lo + fb[fi].hi) : -INFINITY;
            cudaMemcpy(d_fb_tau, ftau.data(), n_fb * sizeof(float), cudaMemcpyHostToDevice);
            std::vector<float> csum(n_fb * 4, 0.f), ctmp(n_fb * 4, 0.f);
            for (int rk = 0; rk < kTp; ++rk) {
                cudaMemcpy(d_logits, h_all.data() + (size_t)rk * kRows * kShard,
                           (size_t)kRows * kShard * sizeof(float), cudaMemcpyHostToDevice);
                coupled::k_count_mass_above_tau<<<n_fb, 256>>>(
                    d_logits, kShard, kValid, d_fb_rows, d_fb_max_l, d_fb_inv_t, d_fb_tau, d_fb_cnt);
                cudaMemcpy(ctmp.data(), d_fb_cnt, n_fb * 4 * sizeof(float), cudaMemcpyDeviceToHost);
                for (int i = 0; i < n_fb * 4; ++i) csum[i] += ctmp[i];
            }
            for (int fi = 0; fi < n_fb; ++fi) {
                if (!fb[fi].need_bisect) continue;
                const double cnt_ge = double(csum[fi * 4 + 0]) + double(csum[fi * 4 + 2]);
                const double mass_ge = double(csum[fi * 4 + 1]) + double(csum[fi * 4 + 3]);
                const bool ok_k = (fb[fi].top_k > 0) && (cnt_ge >= double(fb[fi].top_k));
                const bool ok_p = (fb[fi].top_p < 1.f) && (mass_ge >= double(fb[fi].top_p) * fb[fi].Z);
                if (ok_k || ok_p) fb[fi].lo = ftau[fi];
                else fb[fi].hi = ftau[fi];
            }
        }
        for (int fi = 0; fi < n_fb; ++fi) ftau[fi] = fb[fi].need_bisect ? fb[fi].lo : fb[fi].tau;
        cudaMemcpy(d_fb_tau, ftau.data(), n_fb * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_fb_seeds, fseeds.data(), n_fb * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_fb_pos, fpos.data(), n_fb * sizeof(unsigned), cudaMemcpyHostToDevice);
        cudaMemcpy(d_fb_temps, ftemps.data(), n_fb * sizeof(float), cudaMemcpyHostToDevice);
        std::vector<float> bsum((size_t)n_fb * 5 * kTp, 0.f), btmp(bsum.size(), 0.f);
        for (int rk = 0; rk < kTp; ++rk) {
            cudaMemcpy(d_logits, h_all.data() + (size_t)rk * kRows * kShard,
                       (size_t)kRows * kShard * sizeof(float), cudaMemcpyHostToDevice);
            coupled::k_gumbel_masked<<<dim3(coupled::panels, n_fb), 256>>>(
                d_logits, kShard, kValid, rk * kShard,
                d_fb_rows, d_fb_seeds, d_fb_pos, d_fb_temps, d_fb_tau, d_draws);
            coupled::wire<<<n_fb, 256>>>(d_draws, d_ballot, rk, kTp);
            cudaMemcpy(btmp.data(), d_ballot, btmp.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < btmp.size(); ++i) bsum[i] += btmp[i];
        }
        cudaMemcpy(d_ballot, bsum.data(), bsum.size() * sizeof(float), cudaMemcpyHostToDevice);
        coupled::finish<<<n_fb, 1>>>(d_ballot, kTp, d_fb_top1);
        std::vector<Top1Pair> fb_out(n_fb);
        cudaMemcpy(fb_out.data(), d_fb_top1, n_fb * sizeof(Top1Pair), cudaMemcpyDeviceToHost);
        for (int fi = 0; fi < n_fb; ++fi) got_id[fb[fi].row] = fb_out[fi].token_id;
    }

    int diffs = 0;
    for (int m = 0; m < kRows; ++m) {
        if (got_id[m] != ref_id[m]) {
            fprintf(stderr, "FAIL TP4 top_p/top_k row %d (T=%.1f top_p=%.2f top_k=%d): got=%d ref=%d\n",
                    m, temps[m], top_ps[m], top_ks[m], got_id[m], ref_id[m]);
            ++diffs;
        }
    }
    cudaFree(d_logits); cudaFree(d_inv_t); cudaFree(d_top64);
    cudaFree(d_fb_rows); cudaFree(d_fb_max_l); cudaFree(d_fb_inv_t); cudaFree(d_fb_tau);
    cudaFree(d_fb_cnt); cudaFree(d_fb_seeds); cudaFree(d_fb_pos); cudaFree(d_fb_temps);
    cudaFree(d_draws); cudaFree(d_ballot); cudaFree(d_fb_top1);
    if (diffs == 0) {
        printf("[PASS] TP4 exact top_p/top_k (129,280 vocab): %d/10 bit-exact vs FP64 CPU ref (fast_cpu=%d, gpu_fb=%zu)\n",
               kRows, cpu_exact_cnt, fb.size());
    }
    return diffs;
}

// Test 7: Issue #5 regression — B=1 -> pause -> B>=2 -> B=1 handoff must use
// s.anchor_emitted (NOT !first_decode_done) so the B>=2 bonus_token is never
// emitted a second time on returning to B=1 single-stream decode!
static int test_issue5_b1_b2_b1_anchor_handoff() {
    batch::SchedulerConfig cfg{};
    cfg.max_batch = 4;
    cfg.max_seq_len = 4096;
    cfg.batch_slot_cap = 4096;
    cfg.single_stream_fast_path = true;
    cfg.packed_short_prefill = false;
    batch::BatchScheduler sched(cfg);
    batch::RequestQueue q;

    auto mk = [&](uint64_t id, int max_toks) {
        auto r = std::make_shared<batch::Request>();
        r->id = id;
        r->prompt_ids = {10, 20, 30, 40};
        r->prompt_len = 4;
        r->cfg.max_tokens = max_toks;
        r->cfg.eos_token_id = 1;
        return r;
    };

    // 1) Admit req1 alone and complete prefill with anchor=100 (emitted immediately).
    auto r1 = mk(1, 8);
    q.push(r1);
    auto d = sched.next_round(&q, 1, 100, 0);
    if (d.kind != batch::RoundDecision::kAdmitChunk) {
        fprintf(stderr, "FAIL issue5: expected kAdmitChunk for r1\n");
        return 1;
    }
    const int b1 = d.bank;
    bool retired = false;
    std::string reason;
    sched.on_prefill_chunk_done(b1, 4, 100, 101, retired, reason);
    if (retired || !sched.slot(b1).anchor_emitted || r1->output_count != 1) {
        fprintf(stderr, "FAIL issue5: prefill anchor state mismatch\n");
        return 1;
    }

    // 2) B=1 round 1: starts with skip_first=s.anchor_emitted (true), simulates
    //    emitting 101, then pausing with un-emitted resume anchor 102.
    bool first_decode_done = false;
    d = sched.next_round(&q, 2, 102, 0);
    if (d.kind != batch::RoundDecision::kSingleStreamDecode || d.bank != b1) {
        fprintf(stderr, "FAIL issue5: expected kSingleStreamDecode\n");
        return 1;
    }
    const bool skip_first_r1 = sched.slot(b1).anchor_emitted;
    if (!skip_first_r1) {
        fprintf(stderr, "FAIL issue5: round 1 must skip prefill anchor\n");
        return 1;
    }
    // Simulate decode_loop emitting {100, 101} with skip_first=true -> pushes 101.
    r1->push_token(101, 103);
    r1->output_count++;
    first_decode_done = true;
    sched.record_single_stream_progress(b1, 0, 6, 102, /*finished=*/false, 104,
                                        /*eos=*/false, /*anchor_emitted=*/false);
    if (sched.slot(b1).anchor_emitted) {
        fprintf(stderr, "FAIL issue5: paused B=1 anchor must be un-emitted\n");
        return 1;
    }

    // 3) Admit req2 (max_tokens=2), run one B=2 batch round where req2 finishes
    //    and req1 emits un-emitted anchor 102 + draft 103 + bonus 104.
    auto r2 = mk(2, 2);
    q.push(r2);
    d = sched.next_round(&q, 3, 105, 0);
    if (d.kind != batch::RoundDecision::kAdmitChunk) {
        fprintf(stderr, "FAIL issue5: expected kAdmitChunk for r2\n");
        return 1;
    }
    const int b2 = d.bank;
    sched.on_prefill_chunk_done(b2, 4, 200, 106, retired, reason);

    d = sched.next_round(&q, 4, 107, 0);
    if (d.kind != batch::RoundDecision::kBatchDecode || d.plan.n_slots != 2) {
        fprintf(stderr, "FAIL issue5: expected kBatchDecode B=2\n");
        return 1;
    }
    std::vector<batch::DecodeOutcome> outs(2);
    for (int i = 0; i < 2; ++i) {
        outs[i].bank = d.plan.slots[i].bank;
        if (outs[i].bank == b1) {
            outs[i].accepted_rows = 2;
            outs[i].accepted_tokens[0] = 102;
            outs[i].accepted_tokens[1] = 103;
            outs[i].bonus_token = 104;
        } else {
            outs[i].accepted_rows = 1;
            outs[i].accepted_tokens[0] = 200;
            outs[i].bonus_token = 201; // hits max_tokens=2 -> r2 retires!
        }
    }
    sched.apply_decode_outcomes(d.plan, outs, 108);
    if (sched.slot(b2).active || !sched.slot(b1).active || !sched.slot(b1).anchor_emitted) {
        fprintf(stderr, "FAIL issue5: expected r2 retired and r1 anchor_emitted=true\n");
        return 1;
    }

    // 4) Return to B=1 for req1: old buggy code had !first_decode_done == false
    //    and re-emitted 104! Fixed code uses s.anchor_emitted == true.
    d = sched.next_round(&q, 5, 109, 0);
    if (d.kind != batch::RoundDecision::kSingleStreamDecode || d.bank != b1) {
        fprintf(stderr, "FAIL issue5: expected return to kSingleStreamDecode\n");
        return 1;
    }
    const bool old_buggy_skip = !first_decode_done;
    const bool fixed_skip = sched.slot(b1).anchor_emitted;
    if (old_buggy_skip != false || fixed_skip != true) {
        fprintf(stderr, "FAIL issue5: handoff skip mismatch old=%d fixed=%d\n",
                int(old_buggy_skip), int(fixed_skip));
        return 1;
    }
    const int rem = r1->cfg.max_tokens - r1->output_count; // 8 - 5 = 3
    const int budget = batch::single_stream_budget(r1->cfg.max_tokens, r1->output_count, fixed_skip);
    if (rem != 3 || budget != 4) {
        fprintf(stderr, "FAIL issue5: expected rem=3 budget=4, got rem=%d budget=%d\n", rem, budget);
        return 1;
    }
    // Simulate decode_loop returning {104, 105, 106, 107} with fixed_skip=true -> drops 104!
    const int32_t dec_toks[4] = {104, 105, 106, 107};
    for (int i = fixed_skip ? 1 : 0; i < 4; ++i) {
        r1->push_token(dec_toks[i], 110);
        r1->output_count++;
    }
    const std::vector<int32_t> want = {100, 101, 102, 103, 104, 105, 106, 107};
    if (r1->emitted_tokens != want) {
        fprintf(stderr, "FAIL issue5: emitted sequence mismatch (got %zu toks)\n",
                r1->emitted_tokens.size());
        return 1;
    }
    printf("[PASS] Issue #5 B=1->pause->B=2->B=1 anchor handoff: exact 8/8 tokens, 0 duplicates\n");
    return 0;
}

int main() {
    int err = 0;
    err += test_gumbel_batch_parity();
    err += test_scheduler_prefix_and_lru();
    err += test_noise_f32_hi_certificate();
    err += test_w60_head_gumbel_exact();
    err += test_noise_host_vs_device();
    err += test_top_p_top_k_tp4_exact();
    err += test_issue5_b1_b2_b1_anchor_handoff();
    if (err == 0) printf("ALL WAVE 62+63+64 UNIT TESTS PASSED (7/7)\n");
    return err ? 1 : 0;
}
