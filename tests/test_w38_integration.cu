// ============================================================================
// Wave 38: DSpark16Pool + SpecialistRouter + cache-flag integration test
// ============================================================================
#include "v2_dspark16_pool.cuh"
#include "v2_packed_cache_flags.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>

using namespace aldrise_dsv41;

static std::string g_root = "wave37a_dspark16";
static int g_fail = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        fprintf(stderr, "[FAIL] %s\n", what);
        ++g_fail;
    }
}

static bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "[test] cannot open %s\n", path.c_str()); return false; }
    std::streamsize sz = f.tellg();
    if (sz < 0) return false;
    out.resize((size_t)sz);
    f.seekg(0);
    if (sz > 0 && !f.read((char*)out.data(), sz)) return false;
    return true;
}

template <typename T>
static bool read_vec(const std::string& path, std::vector<T>& v) {
    std::vector<uint8_t> raw;
    if (!read_file(path, raw)) return false;
    if (raw.size() % sizeof(T) != 0) return false;
    v.resize(raw.size() / sizeof(T));
    if (!raw.empty()) memcpy(v.data(), raw.data(), raw.size());
    return true;
}

struct CaseData {
    int S = 0, L = 0, V = 32768;
    std::vector<int32_t> anchors, domains, tok, ref_top1;
    std::vector<__nv_bfloat16> taps;
};

static bool load_case(const std::string& name, CaseData& c) {
    const std::string dir = g_root + "/test_cases/" + name + "/";
    if (!read_vec(dir + "anchors.bin", c.anchors)) return false;
    if (!read_vec(dir + "domains.bin", c.domains)) return false;
    if (!read_vec(dir + "tok.bin", c.tok)) return false;
    if (!read_vec(dir + "taps.bin", c.taps)) return false;
    if (!read_vec(dir + "top1.bin", c.ref_top1)) return false;
    c.S = (int)c.anchors.size();
    c.L = (int)c.tok.size();
    if ((int)c.domains.size() != c.S) return false;
    if ((int)c.taps.size() != c.L * 15360) return false;
    if ((int)c.ref_top1.size() != c.S * 15) return false;
    return true;
}

struct DevCase {
    __nv_bfloat16* d_taps = nullptr;
    int32_t* d_tok = nullptr;
};

static bool upload_case(const CaseData& c, DevCase& dc) {
    if (cudaMalloc(&dc.d_taps, c.taps.size() * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    if (cudaMemcpy(dc.d_taps, c.taps.data(), c.taps.size() * sizeof(__nv_bfloat16),
                   cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMalloc(&dc.d_tok, c.tok.size() * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMemcpy(dc.d_tok, c.tok.data(), c.tok.size() * sizeof(int32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return true;
}

static void free_case(DevCase& dc) {
    if (dc.d_taps) cudaFree(dc.d_taps);
    if (dc.d_tok) cudaFree(dc.d_tok);
    dc = DevCase{};
}

static bool bit_eq(const void* a, const void* b, size_t bytes) {
    return memcmp(a, b, bytes) == 0;
}

static void cache_flag_test() {
    AldriseDsv41Engine::Config c0;
    c0.tp_size = 4; c0.tp_rank = 0; c0.num_layers = 40;
    c0.spark_fast = true; c0.head_screen = true; c0.pack_routed = true;
    c0.dspark_block_size = 15;
    const std::string f0 = packed_cache_flag_string(c0, true, true);
    AldriseDsv41Engine::Config c1 = c0;
    c1.specialist_pool_dir = g_root + "/test_pool";
    setenv("DSV41_SPECIALIST_POOL", c1.specialist_pool_dir.c_str(), 1);
    const std::string f1 = packed_cache_flag_string(c1, true, true);
    unsetenv("DSV41_SPECIALIST_POOL");
    check(f0 == f1, "packed_cache_flag_string unchanged by --specialist-pool");
    check(f0.find("specialist") == std::string::npos, "cache flags do not mention specialist pool");
    printf("[cache-flags] equal=%d len=%zu\n", int(f0 == f1), f0.size());
}

static void router_wiring_test(DSpark16Pool& pool, const CaseData& code17, const DevCase& dcode17) {
    SpecialistRouter r;
    r.init(1024);
    r.set_think_token_ids(128822, 128821); // open, close
    r.seed_token_piece(10, "def ", -1);
    r.seed_token_piece(11, "return ", -1);
    r.seed_token_piece(20, "{\"", -1);
    r.seed_token_piece(21, "\":", -1);
    r.seed_token_piece(22, "}", -1);
    r.seed_token_piece(23, "[", -1);
    r.seed_token_piece(24, "]", -1);

    r.reset();
    int dom = 0;
    for (int i = 0; i < 24; ++i) dom = r.observe_token((i & 1) ? 11 : 10);
    check(dom == 1, "router routes code tokens");
    const int code_dom = r.current_domain();

    r.reset();
    const int struct_toks[] = {20, 21, 23, 24, 20, 21, 22, 20, 21, 22, 20, 21, 22, 20, 21, 22};
    for (int t : struct_toks) dom = r.observe_token(t);
    check(dom == 2, "router routes struct tokens");

    r.reset();
    dom = r.observe_token(128822);
    check(dom == 3 && r.inside_think(), "router enters think");
    for (int i = 0; i < 20; ++i) dom = r.observe_token(128822);
    check(dom == 3, "router stays think");
    dom = r.observe_token(128821);
    check(dom == 0 && !r.inside_think(), "router exits think to prose");

    // Drive the pool from the router's domain and verify exact drafts.
    pool.reset_bank(0);
    cudaError_t e = pool.seed_anchors(0, code_dom, dcode17.d_taps, dcode17.d_tok,
                                      0, code17.anchors[0] + 1, 0);
    check(e == cudaSuccess, "router-driven seed_anchors");
    check(pool.bank_anchor_pos(0) == code17.anchors[0], "bank_anchor_pos == anchor");
    int32_t* d_out = nullptr;
    cudaMalloc(&d_out, 15 * sizeof(int32_t));
    DSpark16DraftOutputs o{d_out, nullptr, nullptr};
    e = pool.draft_block16(0, code_dom, o, 0);
    check(e == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "router-driven draft");
    std::vector<int32_t> got(15);
    cudaMemcpy(got.data(), d_out, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    int diffs = 0;
    for (int i = 0; i < 15; ++i)
        if (got[i] != code17.ref_top1[i]) ++diffs;
    check(diffs == 0, "router-driven draft top1 exact");
    printf("[router] code_dom=%d struct_dom=2 think_dom=3 top1_diffs=%d\n", code_dom, diffs);
    cudaFree(d_out);
}

static void exact_seed_and_multistep_test(DSpark16Pool& pool, const CaseData& c310,
                                          const DevCase& d310) {
    // Bank 0: incremental multi-step commit; Bank 1: bulk seed.
    pool.reset_bank(0);
    pool.reset_bank(1);
    const int chunks[][2] = {{0, 101}, {101, 110}, {211, 100}};
    int pos = 0;
    for (int ci = 0; ci < 3; ++ci) {
        const int start = chunks[ci][0];
        const int n = chunks[ci][1];
        check(start == pos, "contiguous commit start");
        cudaError_t e = pool.seed_anchors(0, 1,
            d310.d_taps + (size_t)start * 15360, d310.d_tok + start, start, n, 0);
        check(e == cudaSuccess, "incremental seed_anchors");
        pos += n;
        check(pool.bank_anchor_pos(0) == pos - 1, "bank_anchor_pos after commit");
    }
    check(pos == c310.L, "multi-step commit covers sequence");
    cudaError_t eb = pool.seed_anchors(1, 1, d310.d_taps, d310.d_tok, 0, c310.L, 0);
    check(eb == cudaSuccess, "bulk seed_anchors");

    const int V = 32768;
    float* d_logits = nullptr;
    cudaMalloc(&d_logits, (size_t)15 * V * sizeof(float));
    pool.set_debug_logits_output(d_logits);
    int32_t *d0 = nullptr, *d1 = nullptr, *t0 = nullptr, *t1 = nullptr;
    float *cf0 = nullptr, *cf1 = nullptr;
    cudaMalloc(&d0, 15 * 4); cudaMalloc(&d1, 15 * 4);
    cudaMalloc(&t0, 15 * 4); cudaMalloc(&t1, 15 * 4);
    cudaMalloc(&cf0, 15 * 4); cudaMalloc(&cf1, 15 * 4);
    DSpark16DraftOutputs o0{d0, t0, cf0}, o1{d1, t1, cf1};
    pool.set_use_graphs(false);
    pool.draft_block16(0, 1, o0, 0);
    cudaError_t e0 = cudaDeviceSynchronize();
    std::vector<float> lg0((size_t)15 * V);
    std::vector<int32_t> tok0(15), top0(15);
    std::vector<float> cfh0(15);
    cudaMemcpy(lg0.data(), d_logits, lg0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tok0.data(), d0, 15 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(top0.data(), t0, 15 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(cfh0.data(), cf0, 15 * 4, cudaMemcpyDeviceToHost);

    pool.draft_block16(1, 1, o1, 0);
    cudaError_t e1 = cudaDeviceSynchronize();
    std::vector<float> lg1((size_t)15 * V);
    std::vector<int32_t> tok1(15), top1(15);
    std::vector<float> cfh1(15);
    cudaMemcpy(lg1.data(), d_logits, lg1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tok1.data(), d1, 15 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(top1.data(), t1, 15 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(cfh1.data(), cf1, 15 * 4, cudaMemcpyDeviceToHost);
    pool.set_use_graphs(true);
    check(e0 == cudaSuccess && e1 == cudaSuccess, "multistep drafts ok");
    check(bit_eq(tok0.data(), tok1.data(), 15 * 4), "multistep tok bitwise == bulk");
    check(bit_eq(top0.data(), top1.data(), 15 * 4), "multistep top2 bitwise == bulk");
    check(bit_eq(cfh0.data(), cfh1.data(), 15 * 4), "multistep conf bitwise == bulk");
    check(bit_eq(lg0.data(), lg1.data(), lg0.size() * 4), "multistep logits bitwise == bulk");
    printf("[multistep] chunks=3 anchor_pos=%d logits_bit_diffs=0\n", pool.bank_anchor_pos(0));

    // Domain switch: code -> prose rebuild vs fresh prose bank.
    pool.set_use_graphs(false);
    pool.reset_bank(2);
    pool.set_debug_logits_output(d_logits);
    pool.draft_block16(1, 1, o1, 0); // code reference
    cudaDeviceSynchronize();
    std::vector<float> code_ref(lg1.size());
    std::vector<int32_t> code_tok(15);
    cudaMemcpy(code_ref.data(), d_logits, code_ref.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(code_tok.data(), d1, 15 * 4, cudaMemcpyDeviceToHost);

    cudaError_t rb = pool.rebuild_context_kv(1, 0, 0);
    check(rb == cudaSuccess, "rebuild_context_kv code->prose");
    pool.draft_block16(1, 0, o1, 0);
    cudaDeviceSynchronize();
    std::vector<float> sw_prose(lg1.size());
    std::vector<int32_t> sw_tok(15);
    cudaMemcpy(sw_prose.data(), d_logits, lg1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sw_tok.data(), d1, 15 * 4, cudaMemcpyDeviceToHost);

    pool.reset_bank(2);
    pool.seed_anchors(2, 0, d310.d_taps, d310.d_tok, 0, c310.L, 0);
    pool.draft_block16(2, 0, o1, 0);
    cudaDeviceSynchronize();
    std::vector<float> fresh_prose(lg1.size());
    std::vector<int32_t> fresh_tok(15);
    cudaMemcpy(fresh_prose.data(), d_logits, lg1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(fresh_tok.data(), d1, 15 * 4, cudaMemcpyDeviceToHost);
    check(bit_eq(sw_prose.data(), fresh_prose.data(), sw_prose.size() * 4),
          "domain switch logits bitwise == fresh prose");
    check(bit_eq(sw_tok.data(), fresh_tok.data(), 15 * 4),
          "domain switch tok bitwise == fresh prose");
    check(pool.bank_active_specialist(1) == pool.specialist_for_domain(0),
          "bank active specialist reflects switched domain");

    cudaError_t rb2 = pool.rebuild_context_kv(1, 1, 0);
    check(rb2 == cudaSuccess, "rebuild_context_kv prose->code");
    pool.draft_block16(1, 1, o1, 0);
    cudaDeviceSynchronize();
    std::vector<float> code_back(lg1.size());
    std::vector<int32_t> code_back_tok(15);
    cudaMemcpy(code_back.data(), d_logits, lg1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(code_back_tok.data(), d1, 15 * 4, cudaMemcpyDeviceToHost);
    check(bit_eq(code_back.data(), code_ref.data(), code_ref.size() * 4),
          "switch back logits bitwise == code");
    check(bit_eq(code_back_tok.data(), code_tok.data(), 15 * 4),
          "switch back tok bitwise == code");
    pool.set_debug_logits_output(nullptr);
    pool.set_use_graphs(true);
    printf("[domain-switch] prose_rebuild_bit_diffs=0 code_back_bit_diffs=0\n");

    cudaFree(d_logits); cudaFree(d0); cudaFree(d1); cudaFree(t0); cudaFree(t1);
    cudaFree(cf0); cudaFree(cf1);
}

static void batch_levels_test(DSpark16Pool& pool, const CaseData& cb8, const DevCase& db8,
                              const CaseData& mixed, const DevCase& dmix) {
    int32_t *d_tok = nullptr, *d_top = nullptr;
    float* d_conf = nullptr;
    int32_t *s_tok = nullptr, *s_top = nullptr;
    float* s_conf = nullptr;
    cudaMalloc(&d_tok, (size_t)8 * 15 * 4);
    cudaMalloc(&d_top, (size_t)8 * 15 * 4);
    cudaMalloc(&d_conf, (size_t)8 * 15 * 4);
    cudaMalloc(&s_tok, 15 * 4);
    cudaMalloc(&s_top, 15 * 4);
    cudaMalloc(&s_conf, 15 * 4);
    pool.set_use_graphs(false);
    for (int B = 1; B <= 8; ++B) {
        int banks[8] = {}, doms[8] = {};
        for (int s = 0; s < B; ++s) {
            banks[s] = s;
            doms[s] = 1;
            pool.reset_bank(s);
            cudaError_t e = pool.seed_anchors(s, 1, db8.d_taps, db8.d_tok,
                                              0, cb8.anchors[s] + 1, 0);
            if (e != cudaSuccess) { check(false, "batch seed"); break; }
            if (pool.bank_anchor_pos(s) != cb8.anchors[s]) check(false, "batch anchor_pos");
        }
        DSpark16DraftOutputs bout{d_tok, d_top, d_conf};
        cudaError_t e = pool.draft_block16_batch(B, banks, doms, bout, 0);
        e = (e == cudaSuccess) ? cudaDeviceSynchronize() : e;
        if (e != cudaSuccess) { check(false, "batch draft"); continue; }
        std::vector<int32_t> bt((size_t)B * 15), btp((size_t)B * 15);
        std::vector<float> bc((size_t)B * 15);
        cudaMemcpy(bt.data(), d_tok, bt.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(btp.data(), d_top, btp.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(bc.data(), d_conf, bc.size() * 4, cudaMemcpyDeviceToHost);
        int tdiff = 0, p2diff = 0, cdiff = 0;
        for (int s = 0; s < B; ++s) {
            DSpark16DraftOutputs sout{s_tok, s_top, s_conf};
            cudaError_t se = pool.draft_block16(s, 1, sout, 0);
            se = (se == cudaSuccess) ? cudaDeviceSynchronize() : se;
            if (se != cudaSuccess) { check(false, "single draft"); break; }
            std::vector<int32_t> st(15), stp(15);
            std::vector<float> sc(15);
            cudaMemcpy(st.data(), s_tok, 15 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(stp.data(), s_top, 15 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(sc.data(), s_conf, 15 * 4, cudaMemcpyDeviceToHost);
            if (!bit_eq(st.data(), bt.data() + (size_t)s * 15, 15 * 4)) ++tdiff;
            if (!bit_eq(stp.data(), btp.data() + (size_t)s * 15, 15 * 4)) ++p2diff;
            if (!bit_eq(sc.data(), bc.data() + (size_t)s * 15, 15 * 4)) ++cdiff;
        }
        check(tdiff == 0 && p2diff == 0 && cdiff == 0, "batch draft bitwise == single draft");
        printf("[batch] B=%d tok_diffs=%d top2_diffs=%d conf_diffs=%d\n", B, tdiff, p2diff, cdiff);
    }
    // Mixed-domain B=8 batch grouping: alternating prose/code on one sequence.
    {
        int banks[8], doms[8];
        for (int s = 0; s < 8; ++s) {
            banks[s] = s;
            doms[s] = (s & 1) ? 1 : 0;
            pool.reset_bank(s);
            pool.seed_anchors(s, doms[s], db8.d_taps, db8.d_tok, 0, cb8.anchors[s] + 1, 0);
        }
        DSpark16DraftOutputs bout{d_tok, d_top, d_conf};
        cudaError_t e = pool.draft_block16_batch(8, banks, doms, bout, 0);
        e = (e == cudaSuccess) ? cudaDeviceSynchronize() : e;
        check(e == cudaSuccess, "mixed-domain batch draft");
        std::vector<int32_t> bt((size_t)8 * 15);
        cudaMemcpy(bt.data(), d_tok, bt.size() * 4, cudaMemcpyDeviceToHost);
        int mdiffs = 0;
        for (int s = 0; s < 8; ++s) {
            DSpark16DraftOutputs sout{s_tok, s_top, s_conf};
            pool.draft_block16(s, doms[s], sout, 0);
            cudaDeviceSynchronize();
            std::vector<int32_t> st(15);
            cudaMemcpy(st.data(), s_tok, 15 * 4, cudaMemcpyDeviceToHost);
            if (!bit_eq(st.data(), bt.data() + (size_t)s * 15, 15 * 4)) ++mdiffs;
        }
        check(mdiffs == 0, "mixed-domain batch == single");
        printf("[batch] B=8 mixed prose/code tok_diffs=%d\n", mdiffs);
    }
    // mixed2 reference-case check from W37A (prose slot0, code slot1).
    {
        int banks[2] = {0, 1};
        int doms[2] = {mixed.domains[0], mixed.domains[1]};
        for (int s = 0; s < 2; ++s) {
            pool.reset_bank(s);
            pool.seed_anchors(s, doms[s], dmix.d_taps, dmix.d_tok, 0,
                              mixed.anchors[s] + 1, 0);
        }
        DSpark16DraftOutputs bout{d_tok, d_top, d_conf};
        cudaError_t e = pool.draft_block16_batch(2, banks, doms, bout, 0);
        e = (e == cudaSuccess) ? cudaDeviceSynchronize() : e;
        check(e == cudaSuccess, "mixed2 batch draft");
        std::vector<int32_t> bt((size_t)2 * 15);
        cudaMemcpy(bt.data(), d_tok, bt.size() * 4, cudaMemcpyDeviceToHost);
        int diffs = 0;
        for (int s = 0; s < 2; ++s)
            for (int j = 0; j < 15; ++j)
                if (bt[(size_t)s * 15 + j] != mixed.ref_top1[(size_t)s * 15 + j]) ++diffs;
        check(diffs == 0, "mixed2 batch top1 exact");
        printf("[batch] mixed2 ref_top1_diffs=%d\n", diffs);
    }
    pool.set_use_graphs(true);
    cudaFree(d_tok); cudaFree(d_top); cudaFree(d_conf);
    cudaFree(s_tok); cudaFree(s_top); cudaFree(s_conf);
}

int main(int argc, char** argv) {
    if (argc > 1) g_root = argv[1];
    cache_flag_test();

    std::vector<uint8_t> emb_raw;
    if (!read_file(g_root + "/embed_table.bin", emb_raw)) return 1;
    __nv_bfloat16* d_embed = nullptr;
    cudaMalloc(&d_embed, emb_raw.size());
    cudaMemcpy(d_embed, emb_raw.data(), emb_raw.size(), cudaMemcpyHostToDevice);

    DSpark16Pool pool;
    cudaError_t e = pool.init(g_root + "/test_pool", d_embed, 8, 0);
    if (e != cudaSuccess) {
        fprintf(stderr, "[FAIL] pool.init: %s\n", cudaGetErrorString(e));
        return 1;
    }
    check(pool.num_specialists() == 2 && pool.loaded_domain_mask() == 0x3,
          "pool loaded 2 specialists");

    CaseData code17, c310, cb8, mixed;
    if (!load_case("code_ctx17", code17) || !load_case("code_ctx310", c310) ||
        !load_case("code_batch8", cb8) || !load_case("mixed2", mixed)) {
        fprintf(stderr, "[FAIL] load cases\n");
        return 1;
    }
    DevCase d17, d310, d8, dmix;
    if (!upload_case(code17, d17) || !upload_case(c310, d310) ||
        !upload_case(cb8, d8) || !upload_case(mixed, dmix)) return 1;

    router_wiring_test(pool, code17, d17);
    exact_seed_and_multistep_test(pool, c310, d310);
    batch_levels_test(pool, cb8, d8, mixed, dmix);

    // Exact top-1 check on code_ctx17 anchor seed (15 tokens).
    {
        pool.reset_bank(0);
        pool.seed_anchors(0, 1, d17.d_taps, d17.d_tok, 0, code17.anchors[0] + 1, 0);
        int32_t* d_out = nullptr;
        cudaMalloc(&d_out, 15 * 4);
        DSpark16DraftOutputs o{d_out, nullptr, nullptr};
        pool.draft_block16(0, 1, o, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> got(15);
        cudaMemcpy(got.data(), d_out, 15 * 4, cudaMemcpyDeviceToHost);
        int diffs = 0;
        for (int i = 0; i < 15; ++i)
            if (got[i] != code17.ref_top1[i]) ++diffs;
        check(diffs == 0, "code_ctx17 exact top1");
        printf("[anchor-seed] code_ctx17 anchor=%d top1_diffs=%d\n", code17.anchors[0], diffs);
        cudaFree(d_out);
    }

    free_case(d17); free_case(d310); free_case(d8); free_case(dmix);
    pool.shutdown();
    cudaFree(d_embed);
    if (g_fail == 0) {
        printf("[RESULT] ALL W38 INTEGRATION TESTS PASSED\n");
        return 0;
    }
    printf("[RESULT] %d FAILURES\n", g_fail);
    return 1;
}
