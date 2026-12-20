// Wave 37B: packed short-prompt prefill verification.
//  (1) CPU scheduler: kAdmitPackedShort admission, bank/length packing, caps,
//      and DSV41_BATCH_K_TABLE override.
//  (2) GPU V2 per-slot packed attention: two slots packed at local offsets
//      J_s with disjoint candidate-mask regions produce 0-diff outputs vs
//      independent single-slot V2 attention (covering KV 544B allgather
//      unpack, compressor allgather, indexer topk and sparse attention).
#include "../src/kernels_nsa_mhc.cu"
#include "../include/v2_batch_scheduler.h"
#include "v2_packed_anchor.cuh"
#include <cstdio>
#include <cstring>
#include <vector>

using namespace aldrise_dsv41;
using bf16 = __nv_bfloat16;

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t count) { check(cudaMalloc(&p, count * sizeof(T)), "malloc"); n = count; }
    ~Dev() { if (p) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void fill_from(const std::vector<T>& v) {
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    }
    std::vector<T> get() const {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "readback");
        return v;
    }
};

static uint32_t g_state = 0x12345678u;
static uint32_t rng() {
    g_state ^= g_state << 13; g_state ^= g_state >> 17; g_state ^= g_state << 5;
    return g_state;
}
static std::vector<bf16> rand_bf16(size_t n, float scale) {
    std::vector<bf16> v(n);
    for (size_t i = 0; i < n; ++i) {
        const int r = int(rng() % 2001) - 1000;
        v[i] = __float2bfloat16(scale * float(r) / 1000.0f);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Scheduler unit checks (CPU)
// ---------------------------------------------------------------------------
static void scheduler_checks() {
    using namespace aldrise_dsv41::batch;
    auto mk = [](uint64_t id, int len, int max_tok, bool excl = false) {
        auto r = std::make_shared<Request>();
        r->id = id;
        r->cfg.max_tokens = max_tok;
        r->cfg.ignore_eos = true;
        r->cfg.use_dspark = true;
        r->prompt_ids.assign(size_t(len), 100);
        r->prompt_len = len;
        r->enqueue_ms = 0;
        r->exclusive = excl;
        return r;
    };
    SchedulerConfig cfg;
    cfg.packed_short_prefill = true;
    {
        auto q = std::make_shared<RequestQueue>();
        for (int i = 0; i < 3; ++i) q->push(mk(10 + i, 150, 64));
        BatchScheduler sched(cfg);
        RoundDecision d = sched.next_round(q.get(), 1, 1000);
        if (d.kind != RoundDecision::kAdmitPackedShort || d.packed.n != 3 ||
            d.packed.lens[0] != 150 || d.packed.banks[0] == d.packed.banks[1]) {
            printf("FAIL scheduler packed admission n=%d kind=%d\n", d.packed.n, int(d.kind));
            std::exit(1);
        }
        printf("PASS scheduler: 3x150 packed in one round (banks %d,%d,%d)\n",
               d.packed.banks[0], d.packed.banks[1], d.packed.banks[2]);
    }
    {
        // Single short prompt keeps the legacy single-chunk admission.
        auto q = std::make_shared<RequestQueue>();
        q->push(mk(20, 150, 64));
        BatchScheduler sched(cfg);
        RoundDecision d = sched.next_round(q.get(), 1, 1000);
        if (d.kind != RoundDecision::kAdmitChunk) {
            printf("FAIL scheduler single short not kAdmitChunk\n");
            std::exit(1);
        }
    }
    {
        // Long prompts (>1024) stay legacy.
        auto q = std::make_shared<RequestQueue>();
        q->push(mk(30, 4096, 64));
        q->push(mk(31, 4096, 64));
        BatchScheduler sched(cfg);
        RoundDecision d = sched.next_round(q.get(), 1, 1000);
        if (d.kind != RoundDecision::kAdmitChunk) {
            printf("FAIL scheduler long prompts packed unexpectedly\n");
            std::exit(1);
        }
    }
    {
        // Total budget cap: 1024+1024 = 2048 packs; a third 1024 stays queued.
        auto q = std::make_shared<RequestQueue>();
        for (int i = 0; i < 3; ++i) q->push(mk(40 + i, 1024, 16));
        BatchScheduler sched(cfg);
        RoundDecision d = sched.next_round(q.get(), 1, 1000);
        if (d.kind != RoundDecision::kAdmitPackedShort || d.packed.n != 2 ||
            q->size() != 1) {
            printf("FAIL scheduler total budget n=%d q=%zu\n", d.packed.n, q->size());
            std::exit(1);
        }
    }
    {
        // DSV41_BATCH_K_TABLE override.
        setenv("DSV41_BATCH_K_TABLE", "3,3,4,2,2,2,2", 1);
        BatchScheduler sched(cfg);
        int k2 = choose_batch_k(2, cfg), k4 = choose_batch_k(4, cfg), k8 = choose_batch_k(8, cfg);
        unsetenv("DSV41_BATCH_K_TABLE");
        if (k2 != 3 || k4 != 4 || k8 != 2) {
            printf("FAIL scheduler K_TABLE k2=%d k4=%d k8=%d\n", k2, k4, k8);
            std::exit(1);
        }
        printf("PASS scheduler: DSV41_BATCH_K_TABLE k(B=2,4,8)=%d,%d,%d\n", k2, k4, k8);
    }
}

// ---------------------------------------------------------------------------
// GPU V2 packed attention offsets / mask-region exactness
// ---------------------------------------------------------------------------
struct V2Layer {
    int layer;
    LayerAttnWeights attn{};
    Dev<uint8_t> wqkv_w, wqkv_s, wqb_w, wqb_s, woa_w, woa_s, wob_w, wob_s, iwq_w, iwq_s;
    Dev<bf16> idx_wproj, comp_wkv, comp_wgate, idx_wk;
    Dev<bf16> qn, kvn, cn, ikn;
    Dev<float> sink;
    explicit V2Layer(int l)
        : layer(l),
          wqkv_w(size_t(Q_LORA_RANK + HEAD_DIM) * HIDDEN_DIM),
          wqkv_s(size_t((Q_LORA_RANK + HEAD_DIM + 31) / 32) * ((HIDDEN_DIM + 31) / 32)),
          wqb_w(size_t(NUM_HEADS * HEAD_DIM) * Q_LORA_RANK),
          wqb_s(size_t((NUM_HEADS * HEAD_DIM + 31) / 32) * ((Q_LORA_RANK + 31) / 32)),
          woa_w(size_t(O_GROUPS * O_LORA_RANK) * 4096),
          woa_s(size_t((O_GROUPS * O_LORA_RANK + 31) / 32) * (4096 / 32)),
          wob_w(size_t(HIDDEN_DIM) * O_GROUPS * O_LORA_RANK),
          wob_s(size_t((HIDDEN_DIM + 31) / 32) * ((O_GROUPS * O_LORA_RANK + 31) / 32)),
          iwq_w(size_t(INDEX_HEADS * INDEX_HEAD_DIM) * Q_LORA_RANK),
          iwq_s(size_t((INDEX_HEADS * INDEX_HEAD_DIM + 31) / 32) * ((Q_LORA_RANK + 31) / 32)),
          idx_wproj(size_t(INDEX_HEADS) * HIDDEN_DIM),
          comp_wkv(size_t(HEAD_DIM) * HIDDEN_DIM),
          comp_wgate(size_t(HEAD_DIM) * HIDDEN_DIM),
          idx_wk(size_t(INDEX_HEAD_DIM) * HEAD_DIM),
          qn(Q_LORA_RANK), kvn(HEAD_DIM), cn(HEAD_DIM), ikn(INDEX_HEAD_DIM),
          sink(NUM_HEADS) {
        auto fw = [](Dev<uint8_t>& w, Dev<uint8_t>& s, uint8_t wb, uint8_t sb) {
            w.fill_from(std::vector<uint8_t>(w.n, wb));
            s.fill_from(std::vector<uint8_t>(s.n, sb));
        };
        fw(wqkv_w, wqkv_s, 0x30, 119);
        fw(wqb_w, wqb_s, 0x30, 119);
        fw(woa_w, woa_s, 0x30, 119);
        fw(wob_w, wob_s, 0x30, 119);
        fw(iwq_w, iwq_s, 0x30, 119);
        idx_wproj.fill_from(rand_bf16(idx_wproj.n, 0.02f));
        comp_wkv.fill_from(rand_bf16(comp_wkv.n, 0.02f));
        comp_wgate.fill_from(rand_bf16(comp_wgate.n, 0.02f));
        idx_wk.fill_from(rand_bf16(idx_wk.n, 0.05f));
        qn.fill_from(std::vector<bf16>(qn.n, __float2bfloat16(1.0f)));
        kvn.fill_from(std::vector<bf16>(kvn.n, __float2bfloat16(1.0f)));
        cn.fill_from(std::vector<bf16>(cn.n, __float2bfloat16(1.0f)));
        ikn.fill_from(std::vector<bf16>(ikn.n, __float2bfloat16(1.0f)));
        sink.fill_from(std::vector<float>(sink.n, 0.0f));
        attn.wqkv_a = {wqkv_w.p, wqkv_s.p, nullptr, Q_LORA_RANK + HEAD_DIM, HIDDEN_DIM, 0, 0};
        attn.wq_b_full = {wqb_w.p, wqb_s.p, nullptr, NUM_HEADS * HEAD_DIM, Q_LORA_RANK, 0, 0};
        attn.wo_a_full = {woa_w.p, woa_s.p, nullptr, O_GROUPS * O_LORA_RANK, 4096, 0, 0};
        attn.wo_b_full = {wob_w.p, wob_s.p, nullptr, HIDDEN_DIM, O_GROUPS * O_LORA_RANK, 0, 0};
        attn.idx_wq_b = {iwq_w.p, iwq_s.p, nullptr, INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA_RANK, 0, 0};
        attn.q_norm = qn.p;
        attn.kv_norm = kvn.p;
        attn.attn_sink_full = sink.p;
        attn.attn_sink = sink.p;
        attn.compress_ratio = layer_compress_ratio(l);
        attn.has_compressor = layer_is_kv_source(l);
        attn.has_indexer = layer_is_index_source(l);
        attn.owns_index_k = layer_is_kv_source(l);
        attn.comp_norm = cn.p;
        attn.comp_wkv = comp_wkv.p;
        attn.comp_wgate = (attn.compress_ratio == 2) ? comp_wgate.p : nullptr;
        attn.idx_weights_proj = idx_wproj.p;
        attn.idx_wk = idx_wk.p;
        attn.idx_k_norm = ikn.p;
    }
};

// Emulate the 4-rank packed allgather on one device: rank r's local rows are
// copied from `tx` (width bytes/row) into full global rows 4*j + r.
static void replicate_allgather(const uint8_t* tx, uint8_t* full, int lp, int width) {
    for (int r = 0; r < 4; ++r)
        for (int j = 0; j < lp; ++j)
            check(cudaMemcpy(full + (size_t)(4 * j + r) * width,
                             tx + (size_t)j * width, (size_t)width,
                             cudaMemcpyDeviceToDevice), "replicate ag");
}

static int run_packed_slot_case(int layer, int L0, int L1) {
    const int max_rows = 2048, max_seq = 4096;
    V2Layer L(layer);
    Fp8GemmWorkspace fp8;
    check(fp8.init(max_rows, 32768, 32768), "fp8 init");
    NsaMhcState sp, sref[2];
    check(sp.init(0, max_seq, max_rows, 4, false, nullptr, 2, max_seq), "init packed");
    for (int i = 0; i < 2; ++i)
        check(sref[i].init(0, max_seq, max_rows, 4), "init ref");
    check(sp.reset(0), "reset p");
    check(sref[0].reset(0), "reset r0");
    check(sref[1].reset(0), "reset r1");
    const int Ls[2] = {L0, L1};
    int P[2], J[2], lp[2], Mpack = 0;
    for (int s = 0; s < 2; ++s) {
        P[s] = (Ls[s] + 3) & ~3;
        J[s] = Mpack / 4;
        Mpack += P[s];
        lp[s] = P[s] / 4;
    }
    const int J_total = Mpack / 4;
    const NsaMhcState::V2Buffers nvp = sp.v2_buffers();
    std::vector<NsaMhcState::V2Buffers> nvr(2);
    nvr[0] = sref[0].v2_buffers();
    nvr[1] = sref[1].v2_buffers();
    const size_t tx_bytes = (size_t)512 * 4096; // generous
    Dev<uint8_t> txp(tx_bytes), txr[2] = {Dev<uint8_t>(tx_bytes), Dev<uint8_t>(tx_bytes)};
    Dev<bf16> xp((size_t)J_total * HIDDEN_DIM), out_p((size_t)J_total * HIDDEN_DIM);
    Dev<bf16> xr[2] = {Dev<bf16>((size_t)J_total * HIDDEN_DIM),
                       Dev<bf16>((size_t)J_total * HIDDEN_DIM)};
    Dev<bf16> out_r[2] = {Dev<bf16>((size_t)J_total * HIDDEN_DIM),
                          Dev<bf16>((size_t)J_total * HIDDEN_DIM)};
    // Same deterministic input rows in both layouts (at slot offsets vs 0).
    std::vector<bf16> hx = rand_bf16((size_t)J_total * HIDDEN_DIM, 0.5f);
    xp.fill_from(hx);
    for (int s = 0; s < 2; ++s) {
        // Copy slot s rows [J[s], J[s]+lp[s]) to row 0 of reference buffer.
        check(cudaMemcpy(xr[s].p, xp.p + (size_t)J[s] * HIDDEN_DIM,
                         (size_t)lp[s] * HIDDEN_DIM * sizeof(bf16),
                         cudaMemcpyDeviceToDevice), "copy xr");
    }
    // Packed mask base offsets (same formula as batch_run_packed_short_prefill).
    int mask_skip[2] = {};
    {
        long long cur = 0;
        for (int s = 0; s < 2; ++s) {
            const int mb = ((Ls[s] + 127) / 128) * 16;
            mask_skip[s] = int((cur + mb - 1) / mb);
            cur = (long long)(mask_skip[s] + Ls[s] + 4) * mb + 16;
        }
    }
    // Use the production hoisted path here. The single-slot reference
    // below is independent of both PACK_VISIBLE and PACK_TRIM. On rank 0
    // every local padded row of these lengths contains a token.
    check(sp.v2_packed_attn_dense(layer, L.attn, fp8, 0, 2, J, lp,
                                  J_total, xp.p, 0), "packed dense");
    check(sp.v2_packed_attn_wq_b(layer, L.attn, fp8, J_total, 0), "packed wq_b");
    for (int s = 0; s < 2; ++s) {
        const int Lsl = Ls[s], Psl = P[s], Jsl = J[s];
        const int local_v = (Lsl + 3) / 4; // balanced local_rows(rank 0, L)
        const int local_p = Psl / 4;
        sp.select_slot(s);
        check(sp.v2_packed_attn_kv_pack(layer, L.attn, local_v, local_p,
                                        Jsl, txp.p, 0), "packed kv");
        if (layer >= 2 && layer <= 38) {
            const int width = 544;
            replicate_allgather(txp.p, reinterpret_cast<uint8_t*>(nvp.kv_full),
                                local_p, width);
        } else {
            replicate_allgather(txp.p, reinterpret_cast<uint8_t*>(nvp.kv_full),
                                local_p, 1024);
        }
        if (L.attn.has_compressor) {
            const int ratio = L.attn.compress_ratio;
            const int cw = ratio == 2 ? 4096 : 2048;
            check(sp.v2_comp_pack4(ratio, local_v, local_p, txp.p, 0, Jsl), "packed comp pack");
            replicate_allgather(txp.p, reinterpret_cast<uint8_t*>(nvp.ag_full),
                                local_p, cw);
            check(sp.v2_comp_unpack4(ratio, Lsl, Psl, 0, 0), "packed comp unpack");
        }
        check(sp.v2_attn_state(layer, L.attn, fp8, 0, 0, Lsl, Psl, local_v, local_p,
                               false, true, 0), "packed state");
        if (L.attn.has_indexer && local_v > 0)
            check(sp.v2_index_legacy(layer, L.attn, 0, 0, Lsl, local_v, false, true, 0,
                                     mask_skip[s], Lsl, Jsl), "packed index");
        check(sp.v2_packed_attn_sparse(layer, L.attn, fp8, local_v, Jsl, 0),
              "packed sparse");
    }
    check(sp.v2_packed_attn_out_hoisted(L.attn, fp8, 2, J, lp, lp,
                                         J_total, out_p.p, 0), "packed output");
    for (int s = 0; s < 2; ++s) {
        const int Lsl = Ls[s], Psl = P[s], local_v = lp[s], local_p = lp[s];
        // Reference single-slot pass with J=0, mask base 0.
        sref[s].select_slot(0);
        check(sref[s].v2_attn_prep(layer, L.attn, fp8, 0, 0, local_v, local_p, false,
                                   xr[s].p, 0,
                                   reinterpret_cast<bf16*>(txr[s].p), 0, nullptr, nullptr),
              "ref prep");
        if (layer >= 2 && layer <= 38)
            replicate_allgather(txr[s].p, reinterpret_cast<uint8_t*>(nvr[s].kv_full),
                                local_p, 544);
        else
            replicate_allgather(txr[s].p, reinterpret_cast<uint8_t*>(nvr[s].kv_full),
                                local_p, 1024);
        if (L.attn.has_compressor) {
            const int ratio = L.attn.compress_ratio;
            const int cw = ratio == 2 ? 4096 : 2048;
            check(sref[s].v2_comp_pack4(ratio, local_v, local_p, txr[s].p, 0, 0), "ref comp pack");
            replicate_allgather(txr[s].p, reinterpret_cast<uint8_t*>(nvr[s].ag_full),
                                local_p, cw);
            check(sref[s].v2_comp_unpack4(ratio, Lsl, Psl, 0, 0), "ref comp unpack");
        }
        check(sref[s].v2_attn_state(layer, L.attn, fp8, 0, 0, Lsl, Psl, local_v, local_p,
                                    false, true, 0), "ref state");
        if (L.attn.has_indexer && local_v > 0)
            check(sref[s].v2_index_legacy(layer, L.attn, 0, 0, Lsl, local_v, false, true, 0,
                                          0, Lsl, 0), "ref index");
        check(sref[s].v2_attn_apply(layer, L.attn, fp8, 0, 0, local_v,
                                    out_r[s].p, 0, 0, false), "ref apply");
    }
    check(cudaDeviceSynchronize(), "sync");
    int failures = 0;
    for (int s = 0; s < 2; ++s) {
        std::vector<bf16> a((size_t)lp[s] * HIDDEN_DIM), b((size_t)lp[s] * HIDDEN_DIM);
        check(cudaMemcpy(a.data(), out_p.p + (size_t)J[s] * HIDDEN_DIM,
                         a.size() * sizeof(bf16), cudaMemcpyDeviceToHost), "read a");
        check(cudaMemcpy(b.data(), out_r[s].p, b.size() * sizeof(bf16),
                         cudaMemcpyDeviceToHost), "read b");
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            diff += __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]);
        printf("layer=%d slot=%d L=%d P=%d J=%d bf16_diff=%zu/%zu%s\n",
               layer, s, Ls[s], P[s], J[s], diff, a.size(), diff ? "  <-- FAIL" : "");
        if (diff) ++failures;
    }
    return failures;
}

// Run the production final-normalization, staging and selection code. Only
// the transport is emulated. Independent single-prompt rows are selected
// from each prompt's unpadded sequence before rank partitioning.
static int anchor_case(const std::vector<int>& lengths) {
    const int n = int(lengths.size());
    std::vector<int> starts(n);
    int local_rows = 0;
    for (int s = 0; s < n; ++s) {
        starts[s] = local_rows;
        local_rows += (lengths[s] + 3) / 4;
    }
    NsaMhcState state;
    Dev<bf16> weight(HIDDEN_DIM), final_rows(size_t(MAX_VERIFY_ROWS) * HIDDEN_DIM);
    Dev<bf16> ref(size_t(n) * HIDDEN_DIM), stage(size_t(n) * HIDDEN_DIM);
    Dev<bf16> packed(size_t(local_rows) * HC_FLAT_DIM), solo(HC_FLAT_DIM);
    Dev<float> mix(size_t(local_rows) * HC_MULT);
    weight.fill_from(std::vector<bf16>(HIDDEN_DIM, __float2bfloat16(1.f)));
    mix.fill_from(std::vector<float>(mix.n, 0.25f));
    std::vector<std::vector<bf16>> inputs;
    for (int s = 0; s < n; ++s) {
        inputs.emplace_back(rand_bf16(size_t(lengths[s]) * HC_FLAT_DIM, .5f));
        const auto* last = inputs.back().data() + size_t(lengths[s] - 1) * HC_FLAT_DIM;
        check(cudaMemcpy(solo.p, last, HC_FLAT_DIM * sizeof(bf16), cudaMemcpyHostToDevice),
              "solo last hidden");
        check(state.mhc_collapse_rmsnorm(solo.p, mix.p, weight.p,
              ref.p + size_t(s) * HIDDEN_DIM, 1, 0), "solo final norm");
    }
    for (int rank = 0; rank < 4; ++rank) {
        std::vector<bf16> shard(packed.n, __float2bfloat16(0.f));
        for (int s = 0; s < n; ++s)
            for (int p = rank; p < lengths[s]; p += 4)
                std::copy_n(inputs[s].data() + size_t(p) * HC_FLAT_DIM, HC_FLAT_DIM,
                            shard.data() + size_t(starts[s] + p / 4) * HC_FLAT_DIM);
        packed.fill_from(shard);
        check(packed_anchor::stage(state, rank, n, lengths.data(), starts.data(),
                                   packed.p, mix.p, weight.p, stage.p, 0), "stage");
        const size_t bytes = HIDDEN_DIM * sizeof(bf16);
        check(cudaMemcpy2DAsync(packed_anchor::scratch(final_rows.p) + rank * HIDDEN_DIM,
                                4 * bytes, stage.p, bytes, bytes, n,
                                cudaMemcpyDeviceToDevice, 0), "interleaved gather");
    }
    check(packed_anchor::select(n, lengths.data(), final_rows.p, 0), "select");
    const auto actual = final_rows.get(), expected = ref.get();
    size_t diff = 0;
    for (size_t i = 0; i < expected.size(); ++i)
        diff += __bfloat16_as_ushort(actual[i]) != __bfloat16_as_ushort(expected[i]);
    printf("anchor L=[");
    for (int i = 0; i < n; ++i) printf("%s%d", i ? "," : "", lengths[i]);
    printf("] vs solo final hidden bf16_diff=%zu/%zu\n", diff, expected.size());
    return diff != 0;
}

int main() {
    scheduler_checks();
    int failures = 0;
    setenv("DSV41_V2_KV_AG_FP8", "1", 1);
    failures += run_packed_slot_case(2, 150, 91);   // compressor+indexer ratio2
    failures += run_packed_slot_case(20, 700, 513); // compressor+indexer ratio1
    failures += run_packed_slot_case(2, 148, 148);
    failures += anchor_case({148,148,148,148});
    failures += anchor_case({147,145,148,148,146,147,149,148});
    if (failures) {
        printf("FAIL: %d packed-slot mismatches\n", failures);
        return 1;
    }
    printf("PASS: packed short-prefill scheduler + V2 per-slot offset/mask 0-diff\n");
    return 0;
}
