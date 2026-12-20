// Wave 35 (BUG 5.1): bit-exactness test for hoisted batched dense attention.
// Compares the untouched single-slot attention_decode_graph against
// attention_decode_qkv_batch + attention_decode_core_slot +
// attention_decode_out_batch at M = 4, 8, 16 on synthetic TP4 weights for
// compressor+indexer (layer 2), indexer-only (layer 24) and ratio-0 (layer 0).
#include "../src/kernels_nsa_mhc.cu"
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

struct SynthLayer {
    int layer = 2;
    LayerAttnWeights attn{};
    std::vector<Dev<uint8_t>> mats;
    std::vector<Dev<bf16>> bf;
    std::vector<Dev<float>> fl;
    Dev<uint8_t> wqkv_w, wqkv_s, wqb_w, wqb_s, woa_w, woa_s, wob_w, wob_s;
    Dev<uint8_t> iwq_w, iwq_s;
    Dev<bf16> idx_wproj, comp_wkv, comp_wgate, idx_wk;
    Dev<bf16> qn, kvn, cn, ikn;
    Dev<float> sink;

    explicit SynthLayer(int layer_id) : layer(layer_id),
        wqkv_w(size_t(Q_LORA_RANK + HEAD_DIM) * HIDDEN_DIM),
        wqkv_s(size_t((Q_LORA_RANK + HEAD_DIM + 31) / 32) * ((HIDDEN_DIM + 31) / 32)),
        wqb_w(size_t(tp_heads_count(0, 4) * HEAD_DIM) * Q_LORA_RANK),
        wqb_s(size_t((tp_heads_count(0, 4) * HEAD_DIM + 31) / 32) * ((Q_LORA_RANK + 31) / 32)),
        woa_w(size_t(tp_o_groups_count(0, 4) * O_LORA_RANK) * 4096),
        woa_s(size_t((tp_o_groups_count(0, 4) * O_LORA_RANK + 31) / 32) * (4096 / 32)),
        wob_w(size_t(HIDDEN_DIM) * tp_o_groups_count(0, 4) * O_LORA_RANK),
        wob_s(size_t((HIDDEN_DIM + 31) / 32) * ((tp_o_groups_count(0, 4) * O_LORA_RANK + 31) / 32)),
        iwq_w(size_t(INDEX_HEADS * INDEX_HEAD_DIM) * Q_LORA_RANK),
        iwq_s(size_t((INDEX_HEADS * INDEX_HEAD_DIM + 31) / 32) * ((Q_LORA_RANK + 31) / 32)),
        idx_wproj(size_t(INDEX_HEADS) * HIDDEN_DIM),
        comp_wkv(size_t(HEAD_DIM) * HIDDEN_DIM),
        comp_wgate(size_t(HEAD_DIM) * HIDDEN_DIM),
        idx_wk(size_t(INDEX_HEAD_DIM) * HEAD_DIM),
        qn(Q_LORA_RANK), kvn(HEAD_DIM), cn(HEAD_DIM), ikn(INDEX_HEAD_DIM),
        sink(tp_heads_count(0, 4)) {
        auto fill_w = [](Dev<uint8_t>& w, Dev<uint8_t>& s, uint8_t wb, uint8_t sb) {
            std::vector<uint8_t> vw(w.n, wb), vs(s.n, sb);
            w.fill_from(vw); s.fill_from(vs);
        };
        fill_w(wqkv_w, wqkv_s, 0x30, 119);
        fill_w(wqb_w, wqb_s, 0x30, 119);
        fill_w(woa_w, woa_s, 0x30, 119);
        fill_w(wob_w, wob_s, 0x30, 119);
        fill_w(iwq_w, iwq_s, 0x30, 119);
        idx_wproj.fill_from(rand_bf16(idx_wproj.n, 0.02f));
        comp_wkv.fill_from(rand_bf16(comp_wkv.n, 0.02f));
        comp_wgate.fill_from(rand_bf16(comp_wgate.n, 0.02f));
        idx_wk.fill_from(rand_bf16(idx_wk.n, 0.05f));
        qn.fill_from(std::vector<bf16>(qn.n, __float2bfloat16(1.0f)));
        kvn.fill_from(std::vector<bf16>(kvn.n, __float2bfloat16(1.0f)));
        cn.fill_from(std::vector<bf16>(cn.n, __float2bfloat16(1.0f)));
        ikn.fill_from(std::vector<bf16>(ikn.n, __float2bfloat16(1.0f)));
        sink.fill_from(std::vector<float>(sink.n, 0.0f));

        const int ratio = layer_compress_ratio(layer_id);
        attn.wqkv_a = {wqkv_w.p, wqkv_s.p, nullptr, Q_LORA_RANK + HEAD_DIM, HIDDEN_DIM, 0, 0};
        attn.wq_b = {wqb_w.p, wqb_s.p, nullptr, tp_heads_count(0, 4) * HEAD_DIM, Q_LORA_RANK, 0, 0};
        attn.wo_a = {woa_w.p, woa_s.p, nullptr, tp_o_groups_count(0, 4) * O_LORA_RANK, 4096, 0, 0};
        attn.wo_b = {wob_w.p, wob_s.p, nullptr, HIDDEN_DIM, tp_o_groups_count(0, 4) * O_LORA_RANK, 0, 0};
        attn.idx_wq_b = {iwq_w.p, iwq_s.p, nullptr, INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA_RANK, 0, 0};
        attn.q_norm = qn.p;
        attn.kv_norm = kvn.p;
        attn.attn_sink = sink.p;
        attn.compress_ratio = ratio;
        attn.has_compressor = layer_is_kv_source(layer_id);
        attn.has_indexer = layer_is_index_source(layer_id);
        attn.owns_index_k = layer_is_kv_source(layer_id);
        attn.comp_norm = cn.p;
        attn.comp_wkv = comp_wkv.p;
        attn.comp_wgate = (ratio == 2) ? comp_wgate.p : nullptr;
        attn.idx_weights_proj = idx_wproj.p;
        attn.idx_wk = idx_wk.p;
        attn.idx_k_norm = ikn.p;
    }
};

static void w44_checksum(const char* tag, const std::vector<bf16>& v, size_t used) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < used; ++i) {
        h ^= (uint64_t)__bfloat16_as_ushort(v[i]);
        h *= 1099511628211ull;
    }
    printf("HASH %s %016llx\n", tag, (unsigned long long)h);
    const char* dir = std::getenv("W44_DUMP_DIR");
    if (dir && *dir) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/%s.bin", dir, tag);
        FILE* f = std::fopen(path, "wb");
        if (f) {
            std::fwrite(v.data(), sizeof(uint16_t), used, f);
            std::fclose(f);
        }
    }
}

static int run_layer(int layer, int Mpre) {
    const int max_rows = 4096, max_seq = 8192;
    SynthLayer L(layer);
    Fp8GemmWorkspace fp8;
    check(fp8.init(max_rows, 15360, 32768), "fp8 init");
    NsaMhcState s_ref, s_new;
    check(s_ref.init(0, max_seq, max_rows, 4), "init ref");
    check(s_new.init(0, max_seq, max_rows, 4), "init new");
    check(s_ref.reset(0), "reset ref");
    check(s_new.reset(0), "reset new");

    // Populate identical committed KV/ring state with a V1 prefill pass.
    std::vector<bf16> hpre = rand_bf16((size_t)Mpre * HIDDEN_DIM, 0.5f);
    Dev<bf16> xpre(hpre.size()), opre((size_t)Mpre * HIDDEN_DIM);
    xpre.fill_from(hpre);
    check(s_ref.attention_prefill(layer, xpre.p, L.attn, fp8, 0, Mpre, opre.p, 0), "prefill ref");
    check(s_new.attention_prefill(layer, xpre.p, L.attn, fp8, 0, Mpre, opre.p, 0), "prefill new");
    check(cudaDeviceSynchronize(), "prefill sync");

    std::vector<bf16> hx = rand_bf16((size_t)16 * HIDDEN_DIM, 0.7f);
    Dev<bf16> xstep(hx.size()), out_ref((size_t)16 * HIDDEN_DIM), out_new((size_t)16 * HIDDEN_DIM);
    xstep.fill_from(hx);
    Dev<DeviceStepState> d_step(1);
    int failures = 0;
    for (int MS : {4, 8, 16}) {
        DeviceStepState hs{};
        hs.start_pos = Mpre;
        hs.rows = MS;
        for (int r = 0; r < MS; ++r) {
            hs.tokens[r] = 100 + r;
            hs.positions[r] = Mpre + r;
            hs.parent[r] = r - 1;
            hs.anc_mask[r] = (r == 63) ? ~0ull : ((1ull << (r + 1)) - 1ull);
        }
        d_step.fill_from(std::vector<DeviceStepState>{hs});
        check(cudaMemset(out_ref.p, 0x5a, out_ref.n * 2), "memset ref");
        check(cudaMemset(out_new.p, 0x5a, out_new.n * 2), "memset new");
        check(s_ref.attention_decode_graph(layer, xstep.p, L.attn, fp8, d_step.p, MS,
                                           out_ref.p, 0), "ref decode");
        check(s_new.attention_decode_qkv_batch(layer, xstep.p, L.attn, fp8, d_step.p, MS, 0),
              "new qkv batch");
        check(s_new.attention_decode_core_slot(layer, L.attn, fp8, d_step.p, 0, MS, 0,
                                               true, Mpre + MS - 1),
              "new core slot");
        check(s_new.attention_decode_out_batch(layer, L.attn, fp8, d_step.p, MS, out_new.p, 0),
              "new out batch");
        check(cudaDeviceSynchronize(), "decode sync");
        const auto a = out_ref.get();
        const auto b = out_new.get();
        size_t diff = 0;
        for (size_t i = 0; i < (size_t)MS * HIDDEN_DIM; ++i)
            diff += __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]);
        printf("layer=%d Mpre=%d M=%d bf16_diff=%zu/%zu%s\n", layer, Mpre, MS, diff,
               (size_t)MS * HIDDEN_DIM, diff ? "  <-- FAIL" : "");
        {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "layer%d_pre%d_M%d", layer, Mpre, MS);
            w44_checksum(tag, b, (size_t)MS * HIDDEN_DIM);
        }
        if (diff) ++failures;
    }
    s_ref.shutdown();
    s_new.shutdown();
    fp8.shutdown();
    return failures;
}


// Multi-bank packed test: two active slots (banks 0/1) with distinct positions
// and row offsets. Each slot's output must match its own single-slot
// attention_decode_graph reference.
static int run_multislot(int layer) {
    const int max_rows = 4096, max_seq = 8192;
    SynthLayer L(layer);
    Fp8GemmWorkspace fp8;
    check(fp8.init(max_rows, 15360, 32768), "fp8 init");
    NsaMhcState s_ref, s_new;
    check(s_ref.init(0, max_seq, max_rows, 4, false, nullptr, 2, max_seq), "init ref");
    check(s_new.init(0, max_seq, max_rows, 4, false, nullptr, 2, max_seq), "init new");
    check(s_ref.reset(0), "reset ref");
    check(s_new.reset(0), "reset new");
    const int Mpre[2] = {256, 512};
    for (int sl = 0; sl < 2; ++sl) {
        std::vector<bf16> hpre = rand_bf16((size_t)Mpre[sl] * HIDDEN_DIM, 0.4f + 0.1f * sl);
        Dev<bf16> xpre(hpre.size()), opre((size_t)Mpre[sl] * HIDDEN_DIM);
        xpre.fill_from(hpre);
        s_ref.select_slot(sl);
        s_new.select_slot(sl);
        check(s_ref.attention_prefill(layer, xpre.p, L.attn, fp8, 0, Mpre[sl], opre.p, 0), "prefill ref");
        check(s_new.attention_prefill(layer, xpre.p, L.attn, fp8, 0, Mpre[sl], opre.p, 0), "prefill new");
    }
    check(cudaDeviceSynchronize(), "prefill sync");
    int failures = 0;
    for (int MS : {4, 8, 16}) {
        const int T = 2 * MS;
        std::vector<bf16> hx = rand_bf16((size_t)T * HIDDEN_DIM, 0.6f);
        Dev<bf16> xpacked(hx.size()), opack((size_t)T * HIDDEN_DIM);
        xpacked.fill_from(hx);
        Dev<DeviceStepState> dpack(1), dstep0(1), dstep1(1);
        DeviceStepState comb{};
        comb.start_pos = max_seq; // disable indexer skip in hoisted projections
        comb.rows = T;
        DeviceStepState ss[2];
        for (int sl = 0; sl < 2; ++sl) {
            ss[sl] = DeviceStepState{};
            ss[sl].start_pos = Mpre[sl];
            ss[sl].rows = MS;
            for (int r = 0; r < MS; ++r) {
                ss[sl].tokens[r] = 200 + sl * 50 + r;
                ss[sl].positions[r] = Mpre[sl] + r;
                ss[sl].parent[r] = r - 1;
                ss[sl].anc_mask[r] = (r == 63) ? ~0ull : ((1ull << (r + 1)) - 1ull);
                comb.tokens[sl * MS + r] = ss[sl].tokens[r];
                comb.positions[sl * MS + r] = ss[sl].positions[r];
                comb.parent[sl * MS + r] = (r == 0) ? -1 : (sl * MS + r - 1);
            }
        }
        dpack.fill_from(std::vector<DeviceStepState>{comb});
        dstep0.fill_from(std::vector<DeviceStepState>{ss[0]});
        dstep1.fill_from(std::vector<DeviceStepState>{ss[1]});
        Dev<bf16> outref((size_t)T * HIDDEN_DIM), outnew((size_t)T * HIDDEN_DIM);
        check(cudaMemset(outnew.p, 0x5a, (size_t)T * HIDDEN_DIM * 2), "memset");
        for (int sl = 0; sl < 2; ++sl) {
            s_ref.select_slot(sl);
            check(s_ref.attention_decode_graph(layer, xpacked.p + (size_t)sl * MS * HIDDEN_DIM,
                                               L.attn, fp8, sl == 0 ? dstep0.p : dstep1.p, MS,
                                               outref.p + (size_t)sl * MS * HIDDEN_DIM, 0),
                  "ref decode");
        }
        check(s_new.attention_decode_qkv_batch(layer, xpacked.p, L.attn, fp8, dpack.p, T, 0),
              "new qkv batch");
        for (int sl = 0; sl < 2; ++sl) {
            s_new.select_slot(sl);
            check(s_new.attention_decode_core_slot(layer, L.attn, fp8,
                                                   sl == 0 ? dstep0.p : dstep1.p,
                                                   sl * MS, MS, 0, true,
                                                   Mpre[sl] + MS - 1), "new core slot");
        }
        check(s_new.attention_decode_out_batch(layer, L.attn, fp8, dpack.p, T, outnew.p, 0),
              "new out batch");
        check(cudaDeviceSynchronize(), "decode sync");
        const auto a = outref.get();
        const auto b = outnew.get();
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            diff += __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]);
        printf("multislot layer=%d slots=2 M=%d bf16_diff=%zu/%zu%s\n", layer, MS, diff,
               a.size(), diff ? "  <-- FAIL" : "");
        {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "multislot_L%d_M%d", layer, MS);
            w44_checksum(tag, b, a.size());
        }
        if (diff) ++failures;
        // Wave 45: batched multi-slot core (attention_decode_core_batch_slots)
        // must match the per-slot reference bit-for-bit on every layer.
        Dev<bf16> outmulti((size_t)T * HIDDEN_DIM);
        check(cudaMemset(outmulti.p, 0x33, (size_t)T * HIDDEN_DIM * 2), "memset multi");
        check(s_new.attention_decode_qkv_batch(layer, xpacked.p, L.attn, fp8, dpack.p, T, 0),
              "new qkv batch (multi)");
        DecodeCoreSlotArg cargs[2]{};
        for (int sl = 0; sl < 2; ++sl) {
            cargs[sl].bank = sl;
            cargs[sl].row_offset = sl * MS;
            cargs[sl].rows = MS;
            cargs[sl].max_slot_pos = Mpre[sl] + MS - 1;
            cargs[sl].step = sl == 0 ? dstep0.p : dstep1.p;
        }
        check(s_new.attention_decode_core_batch_slots(layer, L.attn, fp8, cargs, 2, 0),
              "new core batch slots");
        check(s_new.attention_decode_out_batch(layer, L.attn, fp8, dpack.p, T, outmulti.p, 0),
              "new out batch (multi)");
        check(cudaDeviceSynchronize(), "decode multi sync");
        const auto md = outmulti.get();
        size_t mdiff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            mdiff += __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(md[i]);
        printf("multislot_multi layer=%d slots=2 M=%d bf16_diff=%zu/%zu%s\n", layer, MS, mdiff,
               a.size(), mdiff ? "  <-- FAIL" : "");
        if (mdiff) ++failures;
    }
    s_ref.shutdown();
    s_new.shutdown();
    fp8.shutdown();
    return failures;
}


static void bench_b4_ctx16k() {
    for (int layer : {2, 24}) {
        const int Mpre = 16384, CH = 4096;
        const int max_rows = CH, max_seq = 32768;
        SynthLayer L(layer);
        Fp8GemmWorkspace fp8;
        check(fp8.init(max_rows, 15360, 32768), "fp8 init");
        NsaMhcState s;
        check(s.init(0, max_seq, max_rows, 4, false, nullptr, 4, max_seq), "init b4");
        check(s.reset(0), "reset b4");
        std::vector<bf16> hpre = rand_bf16((size_t)CH * HIDDEN_DIM, 0.4f);
        Dev<bf16> xpre(hpre.size()), opre((size_t)CH * HIDDEN_DIM);
        xpre.fill_from(hpre);
        for (int sl = 0; sl < 4; ++sl) {
            s.select_slot(sl);
            for (int at = 0; at < Mpre; at += CH)
                check(s.attention_prefill(layer, xpre.p, L.attn, fp8, at, CH, opre.p, 0),
                      "prefill chunk b4");
        }
        check(cudaDeviceSynchronize(), "b4 prefill sync");
        for (int MS : {1, 2, 4}) {
            const int NS = 4, T = NS * MS;
            std::vector<bf16> hx = rand_bf16((size_t)T * HIDDEN_DIM, 0.6f);
            Dev<bf16> xp(hx.size()), op((size_t)T * HIDDEN_DIM);
            xp.fill_from(hx);
            DeviceStepState comb{};
            comb.start_pos = max_seq; comb.rows = T;
            DeviceStepState ss[4];
            for (int sl = 0; sl < NS; ++sl) {
                ss[sl] = DeviceStepState{};
                ss[sl].start_pos = Mpre; ss[sl].rows = MS;
                for (int r = 0; r < MS; ++r) {
                    const int idx = sl * MS + r;
                    ss[sl].tokens[r] = 300 + sl * 50 + r;
                    ss[sl].positions[r] = Mpre + r;
                    ss[sl].parent[r] = r - 1;
                    ss[sl].anc_mask[r] = (r == 63) ? ~0ull : ((1ull << (r + 1)) - 1ull);
                    comb.tokens[idx] = ss[sl].tokens[r];
                    comb.positions[idx] = ss[sl].positions[r];
                    comb.parent[idx] = (r == 0) ? -1 : (idx - 1);
                }
            }
            Dev<DeviceStepState> dp(5);
            dp.fill_from(std::vector<DeviceStepState>{comb, ss[0], ss[1], ss[2], ss[3]});
            Dev<DeviceStepState> dpack(1); dpack.fill_from(std::vector<DeviceStepState>{comb});
            auto time_us = [&](auto fn, int reps) {
                fn(); check(cudaDeviceSynchronize(), "warm");
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
                cudaEventRecord(a);
                for (int i = 0; i < reps; ++i) fn();
                cudaEventRecord(b); cudaEventSynchronize(b);
                float ms = 0; cudaEventElapsedTime(&ms, a, b);
                cudaEventDestroy(a); cudaEventDestroy(b);
                return double(ms) * 1000.0 / reps;
            };
            const int reps = 5;
            double us = time_us([&] {
                check(s.attention_decode_qkv_batch(layer, xp.p, L.attn, fp8, dpack.p, T, 0), "q4");
                for (int sl = 0; sl < NS; ++sl) {
                    s.select_slot(sl);
                    check(s.attention_decode_core_slot(layer, L.attn, fp8, dp.p + 1 + sl,
                                                       sl * MS, MS, 0, true,
                                                       Mpre + MS - 1), "c4");
                }
                check(s.attention_decode_out_batch(layer, L.attn, fp8, dpack.p, T, op.p, 0), "o4");
            }, reps);
            printf("bench B=4 ctx=16K layer=%d M/slot=%d: %.1f us/L (40L=%.2f ms)\n",
                   layer, MS, us, us * 40.0 / 1000.0);
            {
                check(cudaDeviceSynchronize(), "b4 dump sync");
                const auto o = op.get();
                char tag[96];
                std::snprintf(tag, sizeof(tag), "b4_L%d_MS%d", layer, MS);
                w44_checksum(tag, o, (size_t)T * HIDDEN_DIM);
            }
        }
        s.shutdown();
        fp8.shutdown();
    }
}


// Wave 37B: verify attention_decode_save_rings_batch (one kernel per layer
// across all slots) is 0-diff vs per-slot D2D saved-ring copies.
static int run_save_rings_batch(int layer) {
    const int max_rows = 4096, max_seq = 8192, MS = 4;
    SynthLayer L(layer);
    Fp8GemmWorkspace fp8;
    check(fp8.init(max_rows, 32768, 32768), "fp8 init2");
    NsaMhcState a, b;
    check(a.init(0, max_seq, max_rows, 4, false, nullptr, 2, max_seq), "init a");
    check(b.init(0, max_seq, max_rows, 4, false, nullptr, 2, max_seq), "init b");
    const int Mpre[2] = {256, 512};
    for (int s = 0; s < 2; ++s) {
        std::vector<bf16> hp = rand_bf16((size_t)Mpre[s] * HIDDEN_DIM, 0.4f + 0.1f * s);
        Dev<bf16> xp(hp.size()), op((size_t)Mpre[s] * HIDDEN_DIM);
        xp.fill_from(hp);
        a.select_slot(s); b.select_slot(s);
        check(a.attention_prefill(layer, xp.p, L.attn, fp8, 0, Mpre[s], op.p, 0), "pre a");
        check(b.attention_prefill(layer, xp.p, L.attn, fp8, 0, Mpre[s], op.p, 0), "pre b");
    }
    check(cudaDeviceSynchronize(), "pre sync");
    const int T = 2 * MS;
    DeviceStepState ss[2]{};
    for (int s = 0; s < 2; ++s) {
        ss[s].start_pos = Mpre[s]; ss[s].rows = MS;
        for (int r = 0; r < MS; ++r) {
            ss[s].tokens[r] = 100 + s * 10 + r;
            ss[s].positions[r] = Mpre[s] + r;
            ss[s].parent[r] = r - 1;
            ss[s].anc_mask[r] = (1ull << (r + 1)) - 1ull;
        }
    }
    DeviceStepState comb{};
    comb.start_pos = max_seq; comb.rows = T;
    for (int s = 0; s < 2; ++s)
        for (int r = 0; r < MS; ++r) {
            const int idx = s * MS + r;
            comb.tokens[idx] = ss[s].tokens[r];
            comb.positions[idx] = ss[s].positions[r];
            comb.parent[idx] = (r == 0) ? -1 : (idx - 1);
        }
    Dev<DeviceStepState> dcomb(1), dss0(1), dss1(1), dss[2] = {Dev<DeviceStepState>(1), Dev<DeviceStepState>(1)};
    dcomb.fill_from(std::vector<DeviceStepState>{comb});
    dss0.fill_from(std::vector<DeviceStepState>{ss[0]});
    dss1.fill_from(std::vector<DeviceStepState>{ss[1]});
    const DeviceStepState* dsp[2] = {dss0.p, dss1.p};
    std::vector<int32_t> row_slot(T), row_local(T);
    for (int s = 0; s < 2; ++s)
        for (int r = 0; r < MS; ++r) {
            row_slot[s * MS + r] = s;
            row_local[s * MS + r] = r;
        }
    Dev<int32_t> d_rs(T), d_rl(T);
    d_rs.fill_from(row_slot);
    d_rl.fill_from(row_local);
    auto run_step = [&](NsaMhcState& st, const std::vector<bf16>& hx,
                        bool batched_save, std::vector<bf16>& out_host) {
        Dev<bf16> xp(hx.size()), op((size_t)T * HIDDEN_DIM);
        xp.fill_from(hx);
        check(st.attention_decode_qkv_batch(layer, xp.p, L.attn, fp8, dcomb.p, T, 0), "qkv");
        for (int s = 0; s < 2; ++s) {
            st.select_slot(s);
            check(st.attention_decode_core_slot(layer, L.attn, fp8, dsp[s],
                                               s * MS, MS, 0, !batched_save,
                                               Mpre[s] + MS - 1), "core");
        }
        if (batched_save)
            check(st.attention_decode_save_rings_batch(layer, d_rs.p, d_rl.p, T, 0), "save batch");
        check(st.attention_decode_out_batch(layer, L.attn, fp8, dcomb.p, T, op.p, 0), "out");
        check(cudaDeviceSynchronize(), "step sync");
        out_host = op.get();
    };
    std::vector<bf16> hx1 = rand_bf16((size_t)T * HIDDEN_DIM, 0.5f);
    std::vector<bf16> oa, ob;
    run_step(a, hx1, true, oa);
    run_step(b, hx1, false, ob);
    size_t d1 = 0;
    for (size_t i = 0; i < oa.size(); ++i)
        d1 += __bfloat16_as_ushort(oa[i]) != __bfloat16_as_ushort(ob[i]);
    // Commit each slot then run a second step: window rings now hold the
    // committed rows copied from saved_rings.
    for (int s = 0; s < 2; ++s) {
        a.select_slot(s); b.select_slot(s);
        check(a.commit_verified_chain(Mpre[s], MS, MS, 0), "commit a");
        check(b.commit_verified_chain(Mpre[s], MS, MS, 0), "commit b");
    }
    check(cudaDeviceSynchronize(), "commit sync");
    std::vector<bf16> hx2 = rand_bf16((size_t)T * HIDDEN_DIM, 0.6f);
    run_step(a, hx2, false, oa);
    run_step(b, hx2, false, ob);
    size_t d2 = 0;
    for (size_t i = 0; i < oa.size(); ++i)
        d2 += __bfloat16_as_ushort(oa[i]) != __bfloat16_as_ushort(ob[i]);
    printf("save_rings_batch layer=%d step1_diff=%zu step2(post-commit)_diff=%zu%s\n",
           layer, d1, d2, (d1 || d2) ? "  <-- FAIL" : "");
    a.shutdown(); b.shutdown(); fp8.shutdown();
    return (d1 || d2) ? 1 : 0;
}

// Wave 46: dynamic-row (water-filled) decode core parity + single CUDA graph
// reuse across a second bank/row permutation. 4 banks with rows [1,7,2,6]
// (total 16), then reuse the SAME captured graph on [6,1,5,4] on different
// banks. Covers layers 0, 2, 10, 20 at short and 15,500-token long context.
static int run_dyn_parity(int layer, bool long_ctx) {
    const int max_rows = 4096;
    const int max_seq = long_ctx ? 16384 : 8192;
    const int NB = 4;
    SynthLayer L(layer);
    Fp8GemmWorkspace fp8;
    check(fp8.init(max_rows, 15360, 32768), "fp8 init");
    NsaMhcState s_ref, s_new;
    check(s_ref.init(0, max_seq, max_rows, 4, false, nullptr, NB, max_seq), "init ref");
    check(s_new.init(0, max_seq, max_rows, 4, false, nullptr, NB, max_seq), "init new");
    int Mpre[NB];
    for (int b = 0; b < NB; ++b)
        Mpre[b] = long_ctx ? 15500 : (200 + 40 * b);
    for (int b = 0; b < NB; ++b) {
        s_ref.select_slot(b);
        s_new.select_slot(b);
        for (int at = 0; at < Mpre[b]; at += max_rows) {
            const int rows = std::min(max_rows, Mpre[b] - at);
            std::vector<bf16> hpre = rand_bf16((size_t)rows * HIDDEN_DIM, 0.4f + 0.05f * b);
            Dev<bf16> xpre(hpre.size()), opre(hpre.size());
            xpre.fill_from(hpre);
            check(s_ref.attention_prefill(layer, xpre.p, L.attn, fp8, at, rows, opre.p, 0),
                  "prefill ref");
            check(s_new.attention_prefill(layer, xpre.p, L.attn, fp8, at, rows, opre.p, 0),
                  "prefill new");
        }
    }
    check(cudaDeviceSynchronize(), "prefill sync");

    const int T = 16;
    const int p1_banks[NB] = {0, 1, 2, 3};
    const int p1_rows[NB] = {1, 7, 2, 6};
    const int p2_banks[NB] = {3, 1, 0, 2};
    const int p2_rows[NB] = {6, 1, 5, 4};
    Dev<DeviceStepState> d_steps(8);
    Dev<DeviceStepState> d_comb(1);
    Dev<int32_t> d_rs(T), d_rl(T);
    Dev<bf16> xpacked((size_t)T * HIDDEN_DIM), outnew((size_t)T * HIDDEN_DIM);
    Dev<bf16> outref((size_t)T * HIDDEN_DIM);
    cudaStream_t gs = nullptr;
    check(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking), "graph stream");
    cudaGraphExec_t gexec = nullptr;

    auto fill_tokens = [&](DeviceStepState& hs, int bank, int M) {
        hs.rows = M;
        hs.start_pos = Mpre[bank];
        for (int r = 0; r < M; ++r) {
            hs.tokens[r] = 600 + bank * 40 + r;
            hs.positions[r] = Mpre[bank] + r;
            hs.parent[r] = r - 1;
            hs.anc_mask[r] = (1ull << (r + 1)) - 1ull;
        }
    };

    auto setup_perm = [&](const int banks[NB], const int rows[NB],
                          const std::vector<bf16>& hx) {
        DeviceStepState steps_host[8]{};
        std::vector<int32_t> rs(T), rl(T);
        DeviceStepState comb{};
        comb.rows = T;
        int off = 0, max_row_end = 0;
        for (int j = 0; j < NB; ++j) {
            const int bank = banks[j], M = rows[j];
            DeviceStepState& hs = steps_host[bank];
            hs = DeviceStepState{};
            fill_tokens(hs, bank, M);
            for (int r = 0; r < M; ++r) {
                comb.tokens[off + r] = hs.tokens[r];
                comb.positions[off + r] = hs.positions[r];
                comb.parent[off + r] = (r == 0) ? -1 : (off + r - 1);
                comb.anc_mask[off + r] = 0;
                comb.anc_mask_hi[off + r] = 0;
                rs[off + r] = bank;
                rl[off + r] = r;
            }
            max_row_end = std::max(max_row_end, hs.start_pos + M);
            off += M;
        }
        comb.start_pos = max_row_end - T;
        check(cudaMemcpy(d_steps.p, steps_host, sizeof(steps_host), cudaMemcpyHostToDevice), "steps");
        check(cudaMemcpy(d_comb.p, &comb, sizeof(comb), cudaMemcpyHostToDevice), "comb");
        check(cudaMemcpy(d_rs.p, rs.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice), "rs");
        check(cudaMemcpy(d_rl.p, rl.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice), "rl");
        check(cudaMemcpy(xpacked.p, hx.data(), hx.size() * sizeof(bf16),
                         cudaMemcpyHostToDevice), "x");
    };

    auto run_reference = [&](const int banks[NB], const int rows[NB],
                             const std::vector<bf16>& hx, std::vector<bf16>& out_host) {
        Dev<bf16> xr(hx.size());
        xr.fill_from(hx);
        out_host.assign((size_t)T * HIDDEN_DIM, __float2bfloat16(0.f));
        int off = 0;
        for (int j = 0; j < NB; ++j) {
            const int bank = banks[j], M = rows[j];
            DeviceStepState hs{};
            fill_tokens(hs, bank, M);
            Dev<DeviceStepState> ds(1);
            ds.fill_from(std::vector<DeviceStepState>{hs});
            s_ref.select_slot(bank);
            check(s_ref.attention_decode_graph(layer,
                    xr.p + (size_t)off * HIDDEN_DIM, L.attn, fp8, ds.p, M,
                    outref.p + (size_t)off * HIDDEN_DIM, 0), "ref decode graph");
            (void)out_host;
            off += M;
        }
        check(cudaDeviceSynchronize(), "ref sync");
        out_host = outref.get();
    };

    auto compare = [&](const char* tag, const std::vector<bf16>& a,
                       const std::vector<bf16>& b) -> size_t {
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            diff += __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]);
        printf("dyn_parity %s layer=%d %s bf16_diff=%zu/%zu%s\n",
               long_ctx ? "long" : "short", layer, tag, diff, a.size(),
               diff ? "  <-- FAIL" : "");
        return diff;
    };

    int failures = 0;
    for (int perm = 0; perm < 2; ++perm) {
        const int* banks = perm == 0 ? p1_banks : p2_banks;
        const int* rows = perm == 0 ? p1_rows : p2_rows;
        std::vector<bf16> hx = rand_bf16((size_t)T * HIDDEN_DIM, 0.6f + 0.1f * perm);
        std::vector<bf16> ref_host, dyn_host;
        run_reference(banks, rows, hx, ref_host);
        if (perm == 0) {
            setup_perm(banks, rows, hx);
            check(s_new.attention_decode_qkv_batch(layer, xpacked.p, L.attn, fp8, d_comb.p, T, 0),
                  "dyn qkv");
            check(s_new.attention_decode_core_batch_dyn(layer, L.attn, fp8,
                    d_steps.p, d_rs.p, d_rl.p, T, long_ctx, 0), "dyn core");
            check(s_new.attention_decode_out_batch(layer, L.attn, fp8, d_comb.p, T, outnew.p, 0),
                  "dyn out");
            check(cudaDeviceSynchronize(), "dyn eager sync");
            dyn_host = outnew.get();
            failures += compare("eager_perm1", ref_host, dyn_host) ? 1 : 0;

            // Capture ONE graph for this (total_rows, any_long_ctx) layout.
            check(cudaStreamSynchronize(0), "pre capture");
            check(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal), "begin capture");
            check(s_new.attention_decode_qkv_batch(layer, xpacked.p, L.attn, fp8,
                                                   d_comb.p, T, gs), "cap qkv");
            check(s_new.attention_decode_core_batch_dyn(layer, L.attn, fp8,
                    d_steps.p, d_rs.p, d_rl.p, T, long_ctx, gs), "cap core");
            check(s_new.attention_decode_out_batch(layer, L.attn, fp8, d_comb.p, T,
                                                   outnew.p, gs), "cap out");
            cudaGraph_t g = nullptr;
            check(cudaStreamEndCapture(gs, &g), "end capture");
            check(cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0), "instantiate");
            cudaGraphDestroy(g);
            check(cudaMemsetAsync(outnew.p, 0, outnew.n * sizeof(bf16), gs), "clear graph out");
            check(cudaGraphLaunch(gexec, gs), "graph launch p1");
            check(cudaStreamSynchronize(gs), "graph sync p1");
            dyn_host = outnew.get();
            failures += compare("graph_perm1", ref_host, dyn_host) ? 1 : 0;
        } else {
            // Replay the SAME captured graph on a different bank/row permutation.
            setup_perm(banks, rows, hx);
            check(cudaMemsetAsync(outnew.p, 0, outnew.n * sizeof(bf16), gs), "clear graph out2");
            check(cudaGraphLaunch(gexec, gs), "graph launch p2");
            check(cudaStreamSynchronize(gs), "graph sync p2");
            dyn_host = outnew.get();
            failures += compare("graph_perm2", ref_host, dyn_host) ? 1 : 0;
        }
    }
    if (gexec) cudaGraphExecDestroy(gexec);
    cudaStreamDestroy(gs);
    s_ref.shutdown();
    s_new.shutdown();
    fp8.shutdown();
    return failures;
}

static void bench_attention() {
    const int layer = 2, Mpre = 2048;
    const int max_rows = 4096, max_seq = 8192;
    SynthLayer L(layer);
    Fp8GemmWorkspace fp8;
    check(fp8.init(max_rows, 15360, 32768), "fp8 init");
    NsaMhcState s;
    check(s.init(0, max_seq, max_rows, 4), "init");
    check(s.reset(0), "reset");
    std::vector<bf16> hpre = rand_bf16((size_t)Mpre * HIDDEN_DIM, 0.5f);
    Dev<bf16> xpre(hpre.size()), opre((size_t)Mpre * HIDDEN_DIM);
    xpre.fill_from(hpre);
    check(s.attention_prefill(layer, xpre.p, L.attn, fp8, 0, Mpre, opre.p, 0), "prefill");
    check(cudaDeviceSynchronize(), "sync");
    for (int MS : {4, 8, 16}) {
        std::vector<bf16> hx = rand_bf16((size_t)MS * HIDDEN_DIM, 0.7f);
        Dev<bf16> xstep(hx.size()), out((size_t)MS * HIDDEN_DIM);
        xstep.fill_from(hx);
        DeviceStepState hs{};
        hs.start_pos = Mpre; hs.rows = MS;
        for (int r = 0; r < MS; ++r) {
            hs.tokens[r] = 100 + r; hs.positions[r] = Mpre + r; hs.parent[r] = r - 1;
            hs.anc_mask[r] = (r == 63) ? ~0ull : ((1ull << (r + 1)) - 1ull);
        }
        Dev<DeviceStepState> dstep(1);
        dstep.fill_from(std::vector<DeviceStepState>{hs});
        auto time_us = [&](auto fn, int reps) {
            fn(); check(cudaDeviceSynchronize(), "warm");
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a);
            for (int i = 0; i < reps; ++i) fn();
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0; cudaEventElapsedTime(&ms, a, b);
            cudaEventDestroy(a); cudaEventDestroy(b);
            return double(ms) * 1000.0 / reps;
        };
        const int reps = 20;
        double us_single = time_us([&] {
            check(s.attention_decode_graph(layer, xstep.p, L.attn, fp8, dstep.p, MS, out.p, 0), "single");
        }, reps);
        double us_hoist = time_us([&] {
            check(s.attention_decode_qkv_batch(layer, xstep.p, L.attn, fp8, dstep.p, MS, 0), "qkv");
            check(s.attention_decode_core_slot(layer, L.attn, fp8, dstep.p, 0, MS, 0), "core");
            check(s.attention_decode_out_batch(layer, L.attn, fp8, dstep.p, MS, out.p, 0), "out");
        }, reps);
        printf("bench layer=%d M=%d single=%.1f us hoisted=%.1f us (40L single=%.2f ms hoisted=%.2f ms)\n",
               layer, MS, us_single, us_hoist, us_single * 40.0 / 1000.0,
               us_hoist * 40.0 / 1000.0);
    }
    // B=8 shared-weight win: time 8 x single-slot M=4 vs one packed T=32 pass.
    {
        const int MS = 4, NS = 8, T = NS * MS;
        std::vector<bf16> hx = rand_bf16((size_t)T * HIDDEN_DIM, 0.7f);
        Dev<bf16> xpacked(hx.size()), outpack((size_t)T * HIDDEN_DIM), outsingle((size_t)MS * HIDDEN_DIM);
        xpacked.fill_from(hx);
        DeviceStepState hs{};
        hs.start_pos = Mpre; hs.rows = MS;
        for (int r = 0; r < MS; ++r) {
            hs.tokens[r] = 100 + r; hs.positions[r] = Mpre + r; hs.parent[r] = r - 1;
            hs.anc_mask[r] = (r == 63) ? ~0ull : ((1ull << (r + 1)) - 1ull);
        }
        Dev<DeviceStepState> dstep(1), dpack(1);
        dstep.fill_from(std::vector<DeviceStepState>{hs});
        DeviceStepState comb{};
        comb.start_pos = max_seq; comb.rows = T;
        for (int sl = 0; sl < NS; ++sl)
            for (int r = 0; r < MS; ++r) {
                comb.tokens[sl * MS + r] = 100 + r;
                comb.positions[sl * MS + r] = Mpre + r;
                comb.parent[sl * MS + r] = (r == 0) ? -1 : (sl * MS + r - 1);
            }
        dpack.fill_from(std::vector<DeviceStepState>{comb});
        auto time_us = [&](auto fn, int reps) {
            fn(); check(cudaDeviceSynchronize(), "warm");
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a);
            for (int i = 0; i < reps; ++i) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms = 0; cudaEventElapsedTime(&ms, a, b);
            cudaEventDestroy(a); cudaEventDestroy(b);
            return double(ms) * 1000.0 / reps;
        };
        const int reps = 10;
        double us_8single = time_us([&] {
            for (int sl = 0; sl < NS; ++sl)
                check(s.attention_decode_graph(layer, xpacked.p + (size_t)sl * MS * HIDDEN_DIM,
                                               L.attn, fp8, dstep.p, MS, outsingle.p, 0), "s8");
        }, reps);
        double us_b8 = time_us([&] {
            check(s.attention_decode_qkv_batch(layer, xpacked.p, L.attn, fp8, dpack.p, T, 0), "q8");
            for (int sl = 0; sl < NS; ++sl)
                check(s.attention_decode_core_slot(layer, L.attn, fp8, dstep.p,
                                                   sl * MS, MS, 0), "c8");
            check(s.attention_decode_out_batch(layer, L.attn, fp8, dpack.p, T, outpack.p, 0), "o8");
        }, reps);
        printf("bench B=8 layer=%d M=4: 8x single=%.1f us (40L=%.2f ms) hoisted=%.1f us "
               "(40L=%.2f ms) speedup=%.2fx\n",
               layer, us_8single, us_8single * 40.0 / 1000.0, us_b8,
               us_b8 * 40.0 / 1000.0, us_8single / (us_b8 > 1e-9 ? us_b8 : 1e-9));
    }
    s.shutdown();
    fp8.shutdown();
}

int main() {
    int failures = 0;
    failures += run_layer(2, 256);   // compressor+indexer (skip regime)
    failures += run_layer(2, 2048);  // compressor+indexer (non-skip indexer regime)
    failures += run_layer(24, 256);  // indexer-only, ratio 1 (skip regime)
    failures += run_layer(24, 2048); // indexer-only, ratio 1
    failures += run_layer(0, 256);   // ratio 0 (no compressor/indexer)
    failures += run_multislot(2);    // 2 packed slots / 2 banks
    failures += run_multislot(0);    // ratio-0 multi-slot
    failures += run_save_rings_batch(2);
    failures += run_save_rings_batch(0);
    failures += run_dyn_parity(0, false);
    failures += run_dyn_parity(2, false);
    failures += run_dyn_parity(10, false);
    failures += run_dyn_parity(20, false);
    failures += run_dyn_parity(0, true);
    failures += run_dyn_parity(2, true);
    failures += run_dyn_parity(10, true);
    failures += run_dyn_parity(20, true);
    bench_attention();
    bench_b4_ctx16k();
    if (failures) {
        printf("FAIL: %d hoisted-vs-single bit-exact mismatches\n", failures);
        return 1;
    }
    printf("PASS: hoisted attention_decode_qkv_batch + core_slot + out_batch is 0-diff "
           "bit-identical to attention_decode_graph at M=4,8,16\n");
    return 0;
}
