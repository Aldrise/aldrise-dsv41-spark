// ============================================================================
// Wave 61-B Verification: Exact First-Token top_logprobs (0..20) +
// Opt-in Thinking Token Budget & Loop Guard (DeepSeek-V4.1-Flash-1214)
// ============================================================================
#include "../include/dsv41_aldrise.cuh"
#include "../include/v2_lean_rdma.cuh"
#include "../include/v2_prompt_logprobs.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

using namespace aldrise_dsv41;

#define CK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_e)); \
        return 2; \
    } \
} while (0)

#define REQUIRE(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "ASSERT FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        return 1; \
    } \
} while (0)

namespace {

static uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rand_uniform(uint64_t& s, float lo, float hi) {
    const double u = static_cast<double>(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

struct CpuLogSoftmaxRef {
    double global_lse = 0.0;
    std::vector<int32_t> top_ids;
    std::vector<double>  top_logprobs;
    double chosen_logprob = 0.0;
};

static CpuLogSoftmaxRef cpu_fp64_reference(const std::vector<float>& all_logits,
                                           int32_t chosen_id, int top_k) {
    const int V = static_cast<int>(all_logits.size());
    double gmax = -1e300;
    for (int i = 0; i < V; ++i) {
        double v = static_cast<double>(all_logits[size_t(i)]);
        if (!std::isfinite(v)) v = (v > 0.0) ? 1e30 : -1e30;
        if (v > 1e30) v = 1e30;
        if (v < -1e30) v = -1e30;
        if (v > gmax) gmax = v;
    }
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
        double v = static_cast<double>(all_logits[size_t(i)]);
        if (!std::isfinite(v)) v = (v > 0.0) ? 1e30 : -1e30;
        if (v > 1e30) v = 1e30;
        if (v < -1e30) v = -1e30;
        sum += std::exp(v - gmax);
    }
    CpuLogSoftmaxRef ref;
    ref.global_lse = gmax + std::log(sum);

    auto clean_f = [](float x) -> float {
        if (!(x == x)) return -1e30f;
        if (x > 1e30f) return 1e30f;
        if (x < -1e30f) return -1e30f;
        return (x == 0.0f) ? 0.0f : x;
    };

    if (chosen_id >= 0 && chosen_id < V) {
        ref.chosen_logprob = static_cast<double>(clean_f(all_logits[size_t(chosen_id)])) - ref.global_lse;
    }

    std::vector<int32_t> idx(static_cast<size_t>(V));
    std::iota(idx.begin(), idx.end(), 0);
    const int K = std::min(top_k, V);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int32_t a, int32_t b) {
        const float la = clean_f(all_logits[size_t(a)]);
        const float lb = clean_f(all_logits[size_t(b)]);
        if (la != lb) return la > lb;
        return a < b;
    });
    ref.top_ids.resize(size_t(K));
    ref.top_logprobs.resize(size_t(K));
    for (int i = 0; i < K; ++i) {
        ref.top_ids[size_t(i)] = idx[size_t(i)];
        ref.top_logprobs[size_t(i)] = static_cast<double>(clean_f(all_logits[size_t(idx[size_t(i)])])) - ref.global_lse;
    }
    return ref;
}

// Test 1A: Full 129,280-vocab BF16 GEMM (compute_first_token_top21_local) across exact TP=4 shards
// (3 x 32384 + 1 x 32128, with poisoned padding rows 32128..32383 on Rank 3!) vs CPU FP64 exact.
static int test_first_token_bf16_gemm_tp4() {
    constexpr int tp_size = 4;
    constexpr int vocab_shard = VOCAB_TP4_SHARD; // 32384
    static_assert(3 * vocab_shard + 32128 == VOCAB_SIZE, "TP4 shard math");

    uint64_t rng = 0x61b0beef12345678ull;
    std::vector<__nv_bfloat16> h_x(HIDDEN_DIM);
    std::vector<float> h_xf(HIDDEN_DIM);
    for (int k = 0; k < HIDDEN_DIM; ++k) {
        float v = rand_uniform(rng, -0.35f, 0.35f);
        h_x[size_t(k)] = __float2bfloat16_rn(v);
        h_xf[size_t(k)] = __bfloat162float(h_x[size_t(k)]);
    }

    // Build 64 distinct base row patterns in BF16 (exact dyadic 1/16ths in [-2, 2] for x and
    // [-1/8, 1/8] for weights so BF16xBF16 FP32 accumulation over K=5120 is exact vs FP64!)
    // plus test random continuous BF16 logits below.
    for (int k = 0; k < HIDDEN_DIM; ++k) {
        int q = int(splitmix64(rng) % 9ull) - 4; // -4..+4 -> exact dyadic q / 16.0f
        float v = float(q) * 0.0625f;
        h_x[size_t(k)] = __float2bfloat16_rn(v);
        h_xf[size_t(k)] = __bfloat162float(h_x[size_t(k)]);
    }

    constexpr int kPatterns = 64;
    std::vector<__nv_bfloat16> pat_bf16(size_t(kPatterns) * HIDDEN_DIM);
    std::vector<double> pat_dot(kPatterns, 0.0);
    for (int p = 0; p < kPatterns; ++p) {
        double acc = 0.0;
        for (int k = 0; k < HIDDEN_DIM; ++k) {
            int q = int(splitmix64(rng) % 7ull) - 3; // -3..+3 -> exact q / 64.0f
            float w = float(q) * 0.015625f;
            if (p < 25 && (k & 7) == 0 && h_xf[size_t(k)] != 0.0f) {
                w += (h_xf[size_t(k)] > 0.0f ? 0.0078125f : -0.0078125f) * float((25 - p) & 7);
            }
            __nv_bfloat16 wb = __float2bfloat16_rn(w);
            pat_bf16[size_t(p) * HIDDEN_DIM + size_t(k)] = wb;
            acc += static_cast<double>(h_xf[size_t(k)]) * static_cast<double>(__bfloat162float(wb));
        }
        pat_dot[size_t(p)] = acc;
    }

    // Poison pattern with massive positive dot product for Rank 3 invalid padding rows [32128..32383].
    std::vector<__nv_bfloat16> poison_row(HIDDEN_DIM);
    for (int k = 0; k < HIDDEN_DIM; ++k) {
        float w = (h_xf[size_t(k)] >= 0.0f) ? 2.0f : -2.0f;
        poison_row[size_t(k)] = __float2bfloat16_rn(w);
    }

    // Assign each global token 0..129279 a pattern; put the top-25 unique patterns across all 4 ranks!
    std::vector<int> row_pat(VOCAB_SIZE);
    std::vector<float> all_logits_cpu(VOCAB_SIZE);
    for (int v = 0; v < VOCAB_SIZE; ++v) {
        int p = 25 + int(splitmix64(rng) % uint64_t(kPatterns - 25));
        row_pat[size_t(v)] = p;
        all_logits_cpu[size_t(v)] = static_cast<float>(pat_dot[size_t(p)]);
    }
    // Place the 25 highest-logit patterns at deterministic IDs spanning all 4 ranks (including near Rank 3 valid boundary 129279!).
    const int32_t hot_ids[25] = {
        7, 1024, 15000, 32383,             // Rank 0
        32384, 40000, 55555, 64767,        // Rank 1
        64768, 70001, 88888, 97151,        // Rank 2
        97152, 100000, 115000, 128821, 128822, 129200, 129270, 129279, // Rank 3
        12, 33000, 65000, 98000, 129278    // Extra 5 across all 4 ranks
    };
    for (int i = 0; i < 25; ++i) {
        row_pat[size_t(hot_ids[i])] = i;
        all_logits_cpu[size_t(hot_ids[i])] = static_cast<float>(pat_dot[size_t(i)]);
    }

    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_head = nullptr;
    float* d_logits = nullptr;
    w31::FirstTokShardLocal* d_shard_out = nullptr;
    CK(cudaMalloc(&d_x, size_t(HIDDEN_DIM) * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_head, size_t(vocab_shard) * HIDDEN_DIM * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_logits, size_t(vocab_shard) * sizeof(float)));
    CK(cudaMalloc(&d_shard_out, sizeof(w31::FirstTokShardLocal)));
    CK(cudaMemcpy(d_x, h_x.data(), size_t(HIDDEN_DIM) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_head(static_cast<size_t>(vocab_shard) * HIDDEN_DIM);

    // Test multiple chosen_ids: Rank 0 top-1 (hot_ids[0]=7), Rank 3 boundary (129279), Rank 2 tail (77777).
    const int32_t chosen_cases[3] = {hot_ids[0], 129279, 77777};
    for (int ci = 0; ci < 3; ++ci) {
        const int32_t chosen_id = chosen_cases[ci];
        w31::FirstTokShardLocal h_shards[tp_size]{};

        for (int r = 0; r < tp_size; ++r) {
            const int vocab_offset = r * vocab_shard;
            const int valid_cols = std::min(vocab_shard, VOCAB_SIZE - vocab_offset);
            for (int row = 0; row < vocab_shard; ++row) {
                const __nv_bfloat16* src = (row < valid_cols)
                    ? (pat_bf16.data() + size_t(row_pat[size_t(vocab_offset + row)]) * HIDDEN_DIM)
                    : poison_row.data();
                std::memcpy(h_head.data() + size_t(row) * HIDDEN_DIM,
                            src, size_t(HIDDEN_DIM) * sizeof(__nv_bfloat16));
            }
            CK(cudaMemcpy(d_head, h_head.data(),
                          size_t(vocab_shard) * HIDDEN_DIM * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
            CK(w31::compute_first_token_top21_local(
                d_x, d_head, vocab_shard, vocab_offset, valid_cols, chosen_id,
                d_logits, d_shard_out, 0));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(&h_shards[r], d_shard_out, sizeof(w31::FirstTokShardLocal),
                          cudaMemcpyDeviceToHost));
        }

        // Verify top_k = 20 and top_k = 0
        for (int top_k : {0, 5, 20}) {
            FirstTokenLogprobs got = w31::merge_first_token_logprobs(h_shards, tp_size, chosen_id, top_k);
            CpuLogSoftmaxRef ref = cpu_fp64_reference(all_logits_cpu, chosen_id, top_k);
            REQUIRE(got.valid, "case %d top_k=%d: valid=false", ci, top_k);
            REQUIRE(got.chosen_id == chosen_id, "chosen_id mismatch");
            REQUIRE(got.num_top == top_k, "num_top got=%d want=%d", got.num_top, top_k);
            const double chosen_err = std::fabs(static_cast<double>(got.chosen_logprob) - ref.chosen_logprob);
            REQUIRE(std::isfinite(got.chosen_logprob) && chosen_err < 1e-5,
                    "case %d top_k=%d chosen_logprob err=%.3e (got=%.7f ref=%.7f)",
                    ci, top_k, chosen_err, got.chosen_logprob, ref.chosen_logprob);
            double max_top_err = 0.0;
            for (int k = 0; k < top_k; ++k) {
                REQUIRE(got.top_ids[k] == ref.top_ids[size_t(k)],
                        "case %d top_k=%d rank %d id got=%d want=%d (got_lp=%.6f ref_lp=%.6f)",
                        ci, top_k, k, got.top_ids[k], ref.top_ids[size_t(k)],
                        got.top_logprobs[k], ref.top_logprobs[size_t(k)]);
                const double e = std::fabs(static_cast<double>(got.top_logprobs[k]) - ref.top_logprobs[size_t(k)]);
                if (e > max_top_err) max_top_err = e;
            }
            REQUIRE(max_top_err < 1e-5, "case %d top_k=%d max_top_err=%.3e", ci, top_k, max_top_err);
            if (top_k == 20) {
                printf("  [PASS] BF16 GEMM TP4 case=%d chosen=%d chosen_err=%.2e top20_max_err=%.2e (20/20 exact)\n",
                       ci, chosen_id, chosen_err, max_top_err);
            }
        }
    }

    cudaFree(d_x);
    cudaFree(d_head);
    cudaFree(d_logits);
    cudaFree(d_shard_out);
    return 0;
}

// Test 1B: Tie-breaking (lowest global ID across all 4 ranks + -0.0f/+0.0f), Rank 3 valid=32128,
// NaN/+Inf robustness, AND bit-exact 16-bit ballot pack/unpack round-trip.
static int test_first_token_ties_and_ballot() {
    constexpr int tp_size = 4;
    constexpr int vocab_shard = VOCAB_TP4_SHARD; // 32384
    uint64_t rng = 0xdeadbeefcafebabeull;

    std::vector<float> all_logits(VOCAB_SIZE);
    for (int i = 0; i < VOCAB_SIZE; ++i) {
        all_logits[size_t(i)] = rand_uniform(rng, -8.0f, 3.0f);
    }

    // Plant 25 exact ties at +12.5f spanning all 4 ranks, plus +12.5f/-0.0f edge cases!
    const int32_t tie_ids[25] = {
        129279, 97152, 64768, 32384, 0,
        129200, 97151, 64767, 32383, 5,
        100001, 70000, 40000, 10000, 42,
        111111, 80000, 50000, 20000, 99,
        120000, 90000, 60000, 30000, 1
    };
    for (int i = 0; i < 25; ++i) all_logits[size_t(tie_ids[i])] = 12.5f;

    // Plant 2 higher ties at +15.0f (IDs 97152 and 17 -> 17 must beat 97152!).
    all_logits[97152] = 15.0f;
    all_logits[17]    = 15.0f;

    // Plant -0.0f and +0.0f (both below ties, verifying signed-zero safety) and one NaN row.
    all_logits[100] = -0.0f;
    all_logits[101] = +0.0f;
    all_logits[500] = NAN;

    float* d_logits = nullptr;
    w31::FirstTokShardLocal* d_shard = nullptr;
    float* d_ballot = nullptr;
    float* d_ballot_sum = nullptr;
    CK(cudaMalloc(&d_logits, size_t(vocab_shard) * sizeof(float)));
    CK(cudaMalloc(&d_shard, sizeof(w31::FirstTokShardLocal)));
    CK(cudaMalloc(&d_ballot, size_t(tp_size * w31::kFirstTokBallotFloatsPerRank) * sizeof(float)));
    CK(cudaMalloc(&d_ballot_sum, size_t(tp_size * w31::kFirstTokBallotFloatsPerRank) * sizeof(float)));

    std::vector<float> h_ballot_acc(static_cast<size_t>(tp_size * w31::kFirstTokBallotFloatsPerRank), 0.0f);
    std::vector<float> h_ballot_rank(static_cast<size_t>(tp_size * w31::kFirstTokBallotFloatsPerRank), 0.0f);
    w31::FirstTokShardLocal h_shards[tp_size]{};

    const int32_t chosen_id = 97152; // on Rank 3!
    for (int r = 0; r < tp_size; ++r) {
        const int vocab_offset = r * vocab_shard;
        const int valid_cols = std::min(vocab_shard, VOCAB_SIZE - vocab_offset);
        std::vector<float> shard_buf(static_cast<size_t>(vocab_shard), 999.0f); // poison padding [valid_cols..vocab_shard)!
        std::memcpy(shard_buf.data(), all_logits.data() + vocab_offset,
                    size_t(valid_cols) * sizeof(float));
        CK(cudaMemcpy(d_logits, shard_buf.data(), size_t(vocab_shard) * sizeof(float), cudaMemcpyHostToDevice));
        CK(w31::first_token_top21_from_logits(d_logits, valid_cols, vocab_offset, chosen_id, d_shard, 0));
        w31::k_first_tok_pack_ballot<<<1, 128, 0, 0>>>(d_shard, d_ballot, r, tp_size);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&h_shards[r], d_shard, sizeof(w31::FirstTokShardLocal), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_ballot_rank.data(), d_ballot,
                      h_ballot_rank.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_ballot_acc.size(); ++i) h_ballot_acc[i] += h_ballot_rank[i];
    }

    // Verify 16-bit ballot pack/unpack is BIT-IDENTICAL to raw FirstTokShardLocal on all 4 ranks!
    w31::FirstTokShardLocal unpacked[tp_size]{};
    w31::unpack_first_tok_ballot(h_ballot_acc.data(), tp_size, unpacked);
    for (int r = 0; r < tp_size; ++r) {
        REQUIRE(std::memcmp(&h_shards[r], &unpacked[r], sizeof(w31::FirstTokShardLocal)) == 0,
                "ballot round-trip bit mismatch on rank %d", r);
    }

    FirstTokenLogprobs got = w31::merge_first_token_logprobs(unpacked, tp_size, chosen_id, 20);
    CpuLogSoftmaxRef ref = cpu_fp64_reference(all_logits, chosen_id, 20);

    REQUIRE(got.valid, "tie test valid=false");
    REQUIRE(got.num_top == 20, "tie test num_top=%d", got.num_top);
    REQUIRE(got.top_ids[0] == 17 && got.top_ids[1] == 97152,
            "top-2 tie break failed: got (%d, %d), want (17, 97152)", got.top_ids[0], got.top_ids[1]);

    double max_err = std::fabs(static_cast<double>(got.chosen_logprob) - ref.chosen_logprob);
    for (int k = 0; k < 20; ++k) {
        REQUIRE(got.top_ids[k] == ref.top_ids[size_t(k)],
                "tie rank %d got=%d want=%d", k, got.top_ids[k], ref.top_ids[size_t(k)]);
        max_err = std::max(max_err,
                           std::fabs(static_cast<double>(got.top_logprobs[k]) - ref.top_logprobs[size_t(k)]));
    }
    REQUIRE(max_err < 1e-5, "tie test max_err=%.3e", max_err);

    // Also test -0.0f vs +0.0f tie breaking directly (all logits zero, alternating -0.0f/+0.0f).
    std::vector<float> zeros(1024, 0.0f);
    for (int i = 0; i < 1024; i += 2) zeros[size_t(i)] = -0.0f;
    CK(cudaMemcpy(d_logits, zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(w31::first_token_top21_from_logits(d_logits, 1024, 0, 0, d_shard, 0));
    CK(cudaDeviceSynchronize());
    w31::FirstTokShardLocal zshard{};
    CK(cudaMemcpy(&zshard, d_shard, sizeof(zshard), cudaMemcpyDeviceToHost));
    FirstTokenLogprobs zgot = w31::merge_first_token_logprobs(&zshard, 1, 0, 20);
    for (int k = 0; k < 20; ++k) {
        REQUIRE(zgot.top_ids[k] == k, "signed-zero tie-break failed at k=%d: got=%d", k, zgot.top_ids[k]);
    }

    printf("  [PASS] Exact 25-way cross-shard tie-break + Rank3 padding poison + NaN + +/-0.0f + ballot bit-exact (max_err=%.2e)\n",
           max_err);

    cudaFree(d_logits);
    cudaFree(d_shard);
    cudaFree(d_ballot);
    cudaFree(d_ballot_sum);
    return 0;
}

// Test 2: detect_dsv41_think_guard + ThinkGuardState (all 6 scenarios + batch wire check)
static int test_think_guard() {
    // (a) Default OFF (no env vars set, req_max_think_tokens = 0) MUST return nullptr even on heavy loop!
    {
        std::vector<int32_t> loop(1000);
        for (int i = 0; i < 1000; ++i) loop[size_t(i)] = 100 + (i % 24);
        const char* w = detect_dsv41_think_guard(loop, true, 1000, 1000, 0, 0, nullptr);
        REQUIRE(w == nullptr, "(a) default OFF unexpectedly triggered: %s", w ? w : "null");
        printf("  [PASS] (a) Default OFF returns nullptr on 1000-tok looping <think>\n");
    }

    // (b) max_think_tokens cap triggers at exact threshold (both per-request and env cap, and min of both)
    {
        ThinkGuardConfig off_cfg{}; // env off
        std::vector<int32_t> seq(100);
        std::iota(seq.begin(), seq.end(), 1000);

        REQUIRE(detect_dsv41_think_guard(seq, true, 63, 63, 0, 64, &off_cfg) == nullptr,
                "(b) per-request cap triggered early at 63/64");
        const char* hit = detect_dsv41_think_guard(seq, true, 64, 64, 0, 64, &off_cfg);
        REQUIRE(hit != nullptr && std::strcmp(hit, "max_think_cap") == 0,
                "(b) per-request cap missed at 64/64 (got=%s)", hit ? hit : "null");

        ThinkGuardConfig env_cap{};
        env_cap.max_think_toks = 50;
        REQUIRE(detect_dsv41_think_guard(seq, true, 49, 49, 0, 0, &env_cap) == nullptr,
                "(b) env cap triggered early at 49/50");
        hit = detect_dsv41_think_guard(seq, true, 50, 50, 0, 0, &env_cap);
        REQUIRE(hit != nullptr && std::strcmp(hit, "max_think_cap") == 0,
                "(b) env cap missed at 50/50");
        // Tighter per-request cap overrides looser env cap
        hit = detect_dsv41_think_guard(seq, true, 30, 30, 0, 30, &env_cap);
        REQUIRE(hit != nullptr && std::strcmp(hit, "max_think_cap") == 0,
                "(b) tighter req cap missed at 30/(env50,req30)");
        printf("  [PASS] (b) max_think_tokens cap triggers at exact threshold (per-request & env)\n");
    }

    // (c) 24-gram exact loop triggers on 4th copy (silent on 3 copies)
    {
        ThinkGuardConfig lb_cfg{};
        lb_cfg.loop_break = true;
        lb_cfg.min_think_break = 640;

        std::vector<int32_t> seq;
        for (int i = 0; i < 40; ++i) seq.push_back(5000 + i);
        // 3 copies of a 24-token block -> must NOT trigger
        for (int c = 0; c < 3; ++c)
            for (int j = 0; j < 24; ++j) seq.push_back(2000 + j);
        const char* w3 = detect_dsv41_think_guard(seq, true, int(seq.size()), int(seq.size()), 0, 0, &lb_cfg);
        REQUIRE(w3 == nullptr, "(c) 24-gram triggered prematurely on 3 copies: %s", w3 ? w3 : "null");

        // 4th copy -> MUST trigger exact_24g_think
        for (int j = 0; j < 24; ++j) seq.push_back(2000 + j);
        const char* w4 = detect_dsv41_think_guard(seq, true, int(seq.size()), int(seq.size()), 0, 0, &lb_cfg);
        REQUIRE(w4 != nullptr && std::strcmp(w4, "exact_24g_think") == 0,
                "(c) 24-gram missed on 4th copy (got=%s)", w4 ? w4 : "null");
        printf("  [PASS] (c) 24-gram exact loop silent at 3 copies, triggers exact_24g_think at 4 copies\n");
    }

    // (d) 4-gram cycle & tight_4g triggers (>= min_think_break=640, non-24-gram-identical cycling phrases)
    {
        ThinkGuardConfig lb_cfg{};
        lb_cfg.loop_break = true;
        lb_cfg.min_think_break = 640;

        // 1) cycle_4g: 30-token cycle with unique separator at pos 29 (breaks exact 24-gram
        //    only if we put separator every 20 tokens -> 20-token period with unique token at pos 19:
        //    in W=512, 25 reps -> max4=25; use 26-token period with unique tokens at pos 12 and 25 so
        //    no 24-gram ever matches AND 512/26 = 19 reps -> max4 = 19 (<24 so tight_4g=false),
        //    repeated 4-grams = 18/26 = 69% >= 62% -> triggers cycle_4g specifically!)
        std::vector<int32_t> seq_cycle;
        for (int rep = 0; rep < 25; ++rep) {
            for (int j = 0; j < 12; ++j) seq_cycle.push_back(3000 + j);
            seq_cycle.push_back(40000 + rep * 2);
            for (int j = 0; j < 12; ++j) seq_cycle.push_back(3100 + j);
            seq_cycle.push_back(40000 + rep * 2 + 1);
        }
        // Below min_think_break (639 tokens) -> must stay silent
        const char* w_pre = detect_dsv41_think_guard(seq_cycle.data(), 639, true, 639, 639, 0, 0, &lb_cfg);
        REQUIRE(w_pre == nullptr, "(d) 4-gram cycle triggered before min_think_break: %s", w_pre ? w_pre : "null");

        // At 640 tokens -> MUST trigger cycle_4g
        const char* w_cyc = detect_dsv41_think_guard(seq_cycle.data(), 640, true, 640, 640, 0, 0, &lb_cfg);
        REQUIRE(w_cyc != nullptr && std::strcmp(w_cyc, "cycle_4g") == 0,
                "(d) cycle_4g failed to trigger at 640 (got=%s)", w_cyc ? w_cyc : "null");

        // 2) tight_4g: 16-token period with unique separator at pos 15 (32 reps in W=512 -> max4=32 >= 24,
        //    uniq4 = 12 + 32*4 = 140 < 193 -> triggers tight_4g!)
        std::vector<int32_t> seq_tight;
        for (int rep = 0; rep < 40; ++rep) {
            for (int j = 0; j < 15; ++j) seq_tight.push_back(3200 + j);
            seq_tight.push_back(50000 + rep);
        }
        const char* w_tight = detect_dsv41_think_guard(seq_tight.data(), 640, true, 640, 640, 0, 0, &lb_cfg);
        REQUIRE(w_tight != nullptr && std::strcmp(w_tight, "tight_4g") == 0,
                "(d) tight_4g failed to trigger at 640 (got=%s)", w_tight ? w_tight : "null");

        printf("  [PASS] (d) 4-gram cycle silent at 639, triggers %s and %s at 640\n", w_cyc, w_tight);
    }

    // (e) Code-fence 9854 (```) grace suppresses premature break inside open code blocks!
    {
        ThinkGuardConfig lb_cfg{};
        lb_cfg.loop_break = true;
        lb_cfg.min_think_break = 640;

        // Open fence with token 9854, then emit 700 tokens including 4+ identical 24-grams
        std::vector<int32_t> seq;
        seq.push_back(9854); // ``` opens code fence
        for (int rep = 0; rep < 30; ++rep)
            for (int j = 0; j < 24; ++j) seq.push_back(6000 + j); // 720 tokens inside fence (<1536 grace)
        const char* w_open = detect_dsv41_think_guard(seq, true, int(seq.size()), int(seq.size()), 0, 0, &lb_cfg);
        REQUIRE(w_open == nullptr, "(e) code-fence 9854 failed to suppress premature break: %s",
                w_open ? w_open : "null");

        // Also test BPE variant 28986 ("```\n")
        seq[0] = 28986;
        const char* w_open2 = detect_dsv41_think_guard(seq, true, int(seq.size()), int(seq.size()), 0, 0, &lb_cfg);
        REQUIRE(w_open2 == nullptr, "(e) code-fence 28986 failed to suppress premature break: %s",
                w_open2 ? w_open2 : "null");

        // Close fence with 9854 + 4 copies of 24-gram outside fence -> MUST trigger now!
        seq[0] = 9854;
        seq.push_back(9854); // closes fence
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < 24; ++j) seq.push_back(7000 + j);
        const char* w_closed = detect_dsv41_think_guard(seq, true, int(seq.size()), int(seq.size()), 0, 0, &lb_cfg);
        REQUIRE(w_closed != nullptr && std::strcmp(w_closed, "exact_24g_think") == 0,
                "(e) loop after closed fence failed to trigger (got=%s)", w_closed ? w_closed : "null");
        printf("  [PASS] (e) Code-fence 9854/28986 grace suppresses premature break, triggers after close\n");
    }

    // (f) After </think> (128822), ThinkGuardState flips in_think=false and guard stays silent!
    {
        ThinkGuardConfig both_cfg{};
        both_cfg.max_think_toks = 16;
        both_cfg.loop_break = true;
        both_cfg.min_think_break = 128;

        ThinkGuardState st;
        st.reset(/*starts_in_think=*/true);
        std::vector<int32_t> seq;
        for (int i = 0; i < 16; ++i) {
            st.observe(1000 + i);
            seq.push_back(1000 + i);
        }
        REQUIRE(st.in_think && st.toks_cur == 16 && st.toks_total == 16, "(f) state tracking mismatch");
        const char* w_hit = detect_dsv41_think_guard(seq, st.in_think, st.toks_cur, st.toks_total, st.breaks_cnt, 0, &both_cfg);
        REQUIRE(w_hit != nullptr && std::strcmp(w_hit, "max_think_cap") == 0, "(f) expected cap hit");

        // Inject </think> (128822)
        st.observe(THINK_CLOSE_TOKEN_ID);
        seq.push_back(THINK_CLOSE_TOKEN_ID);
        REQUIRE(!st.in_think && st.toks_cur == 0 && st.toks_total == 16, "(f) close state mismatch");

        // Now emit 500 looping tokens outside <think> -> MUST stay silent!
        for (int i = 0; i < 500; ++i) {
            const int32_t tk = 8000 + (i % 10);
            st.observe(tk);
            seq.push_back(tk);
            const char* w_post = detect_dsv41_think_guard(seq, st.in_think, st.toks_cur, st.toks_total, st.breaks_cnt, 0, &both_cfg);
            REQUIRE(w_post == nullptr, "(f) guard fired after </think>: %s", w_post ? w_post : "null");
        }

        // Re-opening <think> (128821) after budget exhausted must immediately hit max_think_cap via toks_total!
        st.observe(THINK_OPEN_TOKEN_ID);
        seq.push_back(THINK_OPEN_TOKEN_ID);
        REQUIRE(st.in_think && st.toks_cur == 0 && st.toks_total == 16, "(f) reopen state mismatch");
        const char* w_reopen = detect_dsv41_think_guard(seq, st.in_think, st.toks_cur, st.toks_total, st.breaks_cnt, 0, &both_cfg);
        REQUIRE(w_reopen != nullptr && std::strcmp(w_reopen, "max_think_cap") == 0,
                "(f) reopened <think> bypassed toks_total cap");
        printf("  [PASS] (f) After </think> (128822) guard stays silent; reopened <think> respects toks_total\n");
    }

    // (g) Batch wire round-trip check (BatchSlotPlan stays 160B and preserves think fields)
    {
        static_assert(sizeof(batch::BatchSlotPlan) == 160, "BatchSlotPlan wire size changed");
        batch::BatchDecodePlan plan;
        plan.epoch = 42;
        plan.n_slots = 1;
        plan.total_rows = 1;
        batch::SlotDecodePlan sp;
        sp.bank = 2;
        sp.rows = 1;
        sp.valid_drafts = 0;
        sp.pos = 128;
        sp.anchor = 500;
        sp.flags = batch::kPlanFlagUseDspark | batch::kPlanFlagStartsInThink;
        sp.max_think_tokens = 2048;
        plan.slots.push_back(sp);

        std::vector<std::array<int32_t, batch::kMaxDraftPerSlot>> drafts(1);
        drafts[0].fill(0);
        std::vector<int> vd(1, 0);
        batch::BatchStepCmd cmd = batch::make_decode_cmd(plan, 42, drafts, vd);
        REQUIRE(batch::validate_batch_cmd(cmd), "(g) BatchStepCmd CRC validation failed");
        batch::BatchDecodePlan dec = batch::plan_from_decode_cmd(cmd);
        REQUIRE(dec.slots.size() == 1, "(g) decoded slot count");
        REQUIRE((dec.slots[0].flags & batch::kPlanFlagStartsInThink) != 0, "(g) starts_in_think flag lost");
        REQUIRE(dec.slots[0].max_think_tokens == 2048, "(g) max_think_tokens got=%d", dec.slots[0].max_think_tokens);
        printf("  [PASS] (g) BatchStepCmd 160B wire round-trip preserves kPlanFlagStartsInThink + max_think_tokens\n");
    }

    return 0;
}

} // namespace

int main() {
    printf("=== Wave 61-B Engine Serving Hooks Verification ===\n");
    int rc = 0;
    rc |= test_first_token_bf16_gemm_tp4();
    rc |= test_first_token_ties_and_ballot();
    rc |= test_think_guard();
    if (rc != 0) {
        printf("=== FAIL (rc=%d) ===\n", rc);
        return rc;
    }
    printf("=== ALL WAVE 61-B SERVING HOOK TESTS PASSED ===\n");
    return 0;
}
