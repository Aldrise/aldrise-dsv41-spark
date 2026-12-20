// ============================================================================
// W37A: DSpark16 MXFP4 Pool GPU correctness + benchmark suite
// ============================================================================
#include "v2_dspark16_pool.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <algorithm>

using namespace aldrise_dsv41;

static std::string g_root = "wave37a_dspark16";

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

static double cosine_and_diff(const std::vector<float>& a, const std::vector<float>& b,
                              double* out_maxdiff) {
    double dot = 0, na = 0, nb = 0;
    double maxd = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        double d = std::fabs(x - y);
        if (d > maxd) maxd = d;
    }
    *out_maxdiff = maxd;
    if (na <= 0 || nb <= 0) return 0.0;
    return dot / std::sqrt(na * nb);
}

struct CaseData {
    int S = 0;
    int L = 0;
    int V = 0;
    std::vector<int32_t> anchors;
    std::vector<int32_t> domains;
    std::vector<__nv_bfloat16> taps;
    std::vector<int32_t> tok;
    std::vector<float> ref_logits;
    std::vector<int32_t> ref_top1;
};

static bool load_case(const std::string& name, CaseData& c, int V_expected) {
    const std::string dir = g_root + "/test_cases/" + name + "/";
    if (!read_vec(dir + "anchors.bin", c.anchors)) return false;
    if (!read_vec(dir + "domains.bin", c.domains)) return false;
    if (!read_vec(dir + "tok.bin", c.tok)) return false;
    if (!read_vec(dir + "taps.bin", c.taps)) return false;
    if (!read_vec(dir + "logits.bin", c.ref_logits)) return false;
    if (!read_vec(dir + "top1.bin", c.ref_top1)) return false;
    c.S = (int)c.anchors.size();
    c.L = (int)c.tok.size();
    c.V = V_expected;
    if ((int)c.domains.size() != c.S) return false;
    if ((int)c.taps.size() != c.L * 15360) return false;
    if ((size_t)c.ref_logits.size() != (size_t)c.S * 15 * c.V) return false;
    if ((size_t)c.ref_top1.size() != (size_t)c.S * 15) return false;
    return true;
}

struct DevCase {
    __nv_bfloat16* d_taps = nullptr;
    int32_t* d_tok = nullptr;
    int32_t* d_tok_out = nullptr;
    int32_t* d_top2 = nullptr;
    float* d_conf = nullptr;
    float* d_logits = nullptr;
};

static bool upload_case(const CaseData& c, DevCase& dc, const float* existing_logits_buf = nullptr) {
    cudaError_t e;
    e = cudaMalloc(&dc.d_taps, c.taps.size() * sizeof(__nv_bfloat16));
    if (e != cudaSuccess) return false;
    e = cudaMemcpy(dc.d_taps, c.taps.data(), c.taps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return false;
    e = cudaMalloc(&dc.d_tok, c.tok.size() * sizeof(int32_t));
    if (e != cudaSuccess) return false;
    e = cudaMemcpy(dc.d_tok, c.tok.data(), c.tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return false;
    e = cudaMalloc(&dc.d_tok_out, (size_t)c.S * 15 * sizeof(int32_t));
    if (e != cudaSuccess) return false;
    e = cudaMalloc(&dc.d_top2, (size_t)c.S * 15 * sizeof(int32_t));
    if (e != cudaSuccess) return false;
    e = cudaMalloc(&dc.d_conf, (size_t)c.S * 15 * sizeof(float));
    if (e != cudaSuccess) return false;
    if (existing_logits_buf) {
        dc.d_logits = const_cast<float*>(existing_logits_buf);
    } else {
        e = cudaMalloc(&dc.d_logits, (size_t)c.S * 15 * c.V * sizeof(float));
        if (e != cudaSuccess) return false;
    }
    return true;
}

static void free_dev_case(DevCase& dc, bool free_logits = true) {
    if (dc.d_taps) cudaFree(dc.d_taps);
    if (dc.d_tok) cudaFree(dc.d_tok);
    if (dc.d_tok_out) cudaFree(dc.d_tok_out);
    if (dc.d_top2) cudaFree(dc.d_top2);
    if (dc.d_conf) cudaFree(dc.d_conf);
    if (free_logits && dc.d_logits) cudaFree(dc.d_logits);
    dc = DevCase{};
}

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) { fprintf(stderr, "[FAIL] %s\n", what); ++g_fail; }
}

static bool run_case_and_verify(DSpark16Pool& pool, const std::string& name,
                                int V_head, bool expect_batch_graph) {
    CaseData c;
    if (!load_case(name, c, V_head)) { fprintf(stderr, "[FAIL] load case %s\n", name.c_str()); ++g_fail; return false; }
    DevCase dc;
    if (!upload_case(c, dc)) { fprintf(stderr, "[FAIL] upload case %s\n", name.c_str()); ++g_fail; return false; }

    // Seed banks 0..S-1 (each bank uses the sequence prefix 0..anchor)
    for (int s = 0; s < c.S; ++s) {
        pool.reset_bank(s);
        cudaError_t e = pool.seed_anchors(s, c.domains[s], dc.d_taps, dc.d_tok, 0, c.anchors[s] + 1, 0);
        if (e != cudaSuccess) {
            fprintf(stderr, "[FAIL] seed %s slot %d: %s\n", name.c_str(), s, cudaGetErrorString(e));
            ++g_fail; free_dev_case(dc); return false;
        }
    }
    std::vector<int> banks(c.S);
    for (int s = 0; s < c.S; ++s) banks[s] = s;
    pool.set_debug_logits_output(dc.d_logits);
    DSpark16DraftOutputs out{dc.d_tok_out, dc.d_top2, dc.d_conf};
    cudaError_t e = pool.draft_block16_batch(c.S, banks.data(), c.domains.data(), out, 0);
    e = cudaDeviceSynchronize();
    pool.set_debug_logits_output(nullptr);
    if (e != cudaSuccess) {
        fprintf(stderr, "[FAIL] draft %s: %s\n", name.c_str(), cudaGetErrorString(e));
        ++g_fail; free_dev_case(dc); return false;
    }

    std::vector<int32_t> got_tok((size_t)c.S * 15), got_top2((size_t)c.S * 15);
    std::vector<float> got_conf((size_t)c.S * 15), got_logits((size_t)c.S * 15 * c.V);
    cudaMemcpy(got_tok.data(), dc.d_tok_out, got_tok.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_top2.data(), dc.d_top2, got_top2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_conf.data(), dc.d_conf, got_conf.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_logits.data(), dc.d_logits, got_logits.size() * 4, cudaMemcpyDeviceToHost);

    int top1_mismatch = 0;
    for (size_t i = 0; i < got_tok.size(); ++i) {
        if (got_tok[i] != c.ref_top1[i]) {
            if (top1_mismatch < 5)
                fprintf(stderr, "[diff] %s slot %zu: got_tok=%d ref_tok=%d conf=%g\n",
                        name.c_str(), i, got_tok[i], c.ref_top1[i], got_conf[i]);
            ++top1_mismatch;
        }
    }
    double maxdiff = 0;
    double cos = cosine_and_diff(got_logits, c.ref_logits, &maxdiff);
    printf("[case] %-16s S=%d L=%d top1_mismatch=%d max_abs_logit_diff=%.6g cosine=%.8f\n",
           name.c_str(), c.S, c.L, top1_mismatch, maxdiff, cos);
    check(top1_mismatch == 0, "top1 match");
    check(cos > 0.9999, "logit cosine > 0.9999");
    (void)expect_batch_graph;
    free_dev_case(dc);
    return top1_mismatch == 0 && cos > 0.9999;
}

static bool graph_vs_eager(DSpark16Pool& pool, const std::string& name, int V_head, int S) {
    CaseData c;
    if (!load_case(name, c, V_head)) return false;
    DevCase dc;
    if (!upload_case(c, dc)) return false;
    for (int s = 0; s < S; ++s) {
        pool.reset_bank(s);
        cudaError_t e = pool.seed_anchors(s, c.domains[s], dc.d_taps, dc.d_tok, 0, c.anchors[s] + 1, 0);
        if (e != cudaSuccess) { free_dev_case(dc); return false; }
    }
    std::vector<int> banks(S);
    for (int s = 0; s < S; ++s) banks[s] = s;
    std::vector<int32_t> dt((size_t)S * 15);
    std::vector<float> lg((size_t)S * 15 * c.V);
    DSpark16DraftOutputs out{dc.d_tok_out, dc.d_top2, dc.d_conf};

    pool.set_debug_logits_output(dc.d_logits);
    pool.set_use_graphs(true);
    if (pool.draft_block16_batch(S, banks.data(), c.domains.data(), out, 0) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr, "[FAIL] graph launch %s\n", name.c_str()); ++g_fail; free_dev_case(dc); return false;
    }
    std::vector<float> l_graph((size_t)S * 15 * c.V);
    cudaMemcpy(l_graph.data(), dc.d_logits, l_graph.size() * 4, cudaMemcpyDeviceToHost);

    pool.set_use_graphs(false);
    if (pool.draft_block16_batch(S, banks.data(), c.domains.data(), out, 0) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr, "[FAIL] eager launch %s\n", name.c_str()); ++g_fail; free_dev_case(dc); return false;
    }
    std::vector<float> l_eager((size_t)S * 15 * c.V);
    cudaMemcpy(l_eager.data(), dc.d_logits, l_eager.size() * 4, cudaMemcpyDeviceToHost);
    pool.set_debug_logits_output(nullptr);
    pool.set_use_graphs(true);

    int diffs = 0;
    for (size_t i = 0; i < l_graph.size(); ++i) {
        uint32_t a, b;
        memcpy(&a, &l_graph[i], 4);
        memcpy(&b, &l_eager[i], 4);
        if (a != b) ++diffs;
    }
    printf("[graph-vs-eager] %-12s S=%d bit_diffs=%d\n", name.c_str(), S, diffs);
    check(diffs == 0, "graph == eager bitwise");
    free_dev_case(dc);
    return diffs == 0;
}

static bool domain_switch_test(DSpark16Pool& pool, int V_head) {
    CaseData c;
    if (!load_case("prose_ctx310", c, V_head)) return false;
    DevCase dc;
    if (!upload_case(c, dc)) return false;

    // Reference outputs for both domains at same sequence
    CaseData cc;
    if (!load_case("code_ctx310", cc, V_head)) return false;
    // use same taps/tok: prose_ctx310 & code_ctx310 have different random sequences;
    // For switch test, we compare bank0 rebuilt prose vs fresh bank1 seeded prose on same seq.
    pool.set_debug_logits_output(dc.d_logits);

    auto run_single = [&](int bank, int domain, std::vector<float>* out_logits,
                          std::vector<int32_t>* out_tok) -> bool {
        int32_t* d_tok = nullptr;
        cudaMalloc(&d_tok, 15 * sizeof(int32_t));
        DSpark16DraftOutputs o{d_tok, nullptr, nullptr};
        pool.set_debug_logits_output(dc.d_logits);
        cudaError_t e = pool.draft_block16(bank, domain, o, 0);
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { fprintf(stderr, "[FAIL] draft bank=%d dom=%d: %s\n", bank, domain, cudaGetErrorString(e)); cudaFree(d_tok); return false; }
        out_logits->resize((size_t)15 * c.V);
        out_tok->resize(15);
        cudaMemcpy(out_logits->data(), dc.d_logits, out_logits->size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(out_tok->data(), d_tok, 15 * 4, cudaMemcpyDeviceToHost);
        cudaFree(d_tok);
        return true;
    };

    // bank0 seeded code, draft code -> A
    pool.reset_bank(0);
    if (pool.seed_anchors(0, 1, dc.d_taps, dc.d_tok, 0, 311, 0) != cudaSuccess) return false;
    std::vector<float> code_a, code_b;
    std::vector<int32_t> tok_a, tok_b;
    if (!run_single(0, 1, &code_a, &tok_a)) return false;
    // switch bank0 to prose (auto rebuild) -> B
    if (!run_single(0, 0, &code_b, &tok_b)) return false;
    // fresh bank1 seeded prose -> C
    pool.reset_bank(1);
    if (pool.seed_anchors(1, 0, dc.d_taps, dc.d_tok, 0, 311, 0) != cudaSuccess) return false;
    std::vector<float> prose_fresh;
    std::vector<int32_t> tok_fresh;
    if (!run_single(1, 0, &prose_fresh, &tok_fresh)) return false;

    int diffs = 0;
    for (size_t i = 0; i < code_b.size(); ++i) {
        uint32_t x, y; memcpy(&x, &code_b[i], 4); memcpy(&y, &prose_fresh[i], 4);
        if (x != y) ++diffs;
    }
    printf("[domain-switch] switch->prose vs fresh prose bit_diffs=%d\n", diffs);
    check(diffs == 0, "domain switch rebuild == fresh seed bitwise");

    // Snapshot context state compare
    size_t xan_n = 256 * 1536, kv_n = 4 * 4 * 256 * 128;
    float *xa0, *xa1; __half *k0, *k1, *v0, *v1;
    cudaMalloc(&xa0, xan_n * 4); cudaMalloc(&xa1, xan_n * 4);
    cudaMalloc(&k0, kv_n * 2); cudaMalloc(&k1, kv_n * 2);
    cudaMalloc(&v0, kv_n * 2); cudaMalloc(&v1, kv_n * 2);
    pool.debug_copy_bank_context(0, xa0, k0, v0, 0);
    pool.debug_copy_bank_context(1, xa1, k1, v1, 0);
    cudaDeviceSynchronize();
    std::vector<uint8_t> h0(xan_n * 4), h1(xan_n * 4), hk0(kv_n * 2), hk1(kv_n * 2), hv0(kv_n * 2), hv1(kv_n * 2);
    cudaMemcpy(h0.data(), xa0, h0.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(h1.data(), xa1, h1.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hk0.data(), k0, hk0.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hk1.data(), k1, hk1.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hv0.data(), v0, hv0.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hv1.data(), v1, hv1.size(), cudaMemcpyDeviceToHost);
    int cdiff = 0;
    if (memcmp(h0.data(), h1.data(), h0.size()) != 0) cdiff += 1;
    if (memcmp(hk0.data(), hk1.data(), hk0.size()) != 0) cdiff += 1;
    if (memcmp(hv0.data(), hv1.data(), hv0.size()) != 0) cdiff += 1;
    printf("[domain-switch] xanchor/kv ring byte-diffs=%d\n", cdiff);
    check(cdiff == 0, "domain switch ring state identical to fresh");

    // Switch back to code -> compare against original code_a
    std::vector<float> code_back;
    std::vector<int32_t> tok_back;
    if (!run_single(0, 1, &code_back, &tok_back)) return false;
    int bdiff = 0;
    for (size_t i = 0; i < code_a.size(); ++i) {
        uint32_t x, y; memcpy(&x, &code_a[i], 4); memcpy(&y, &code_back[i], 4);
        if (x != y) ++bdiff;
    }
    printf("[domain-switch] switch-back code vs initial code bit_diffs=%d\n", bdiff);
    check(bdiff == 0, "domain switch back identical");

    cudaFree(xa0); cudaFree(xa1); cudaFree(k0); cudaFree(k1); cudaFree(v0); cudaFree(v1);
    pool.set_debug_logits_output(nullptr);
    free_dev_case(dc);
    return diffs == 0 && cdiff == 0 && bdiff == 0;
}

static bool incremental_seed_test(DSpark16Pool& pool, int V_head) {
    CaseData c;
    if (!load_case("code_ctx310", c, V_head)) return false;
    DevCase dc;
    if (!upload_case(c, dc)) return false;

    pool.reset_bank(0);
    // incremental: 0..100 then 101..310
    cudaError_t e = pool.seed_anchors(0, 1, dc.d_taps, dc.d_tok, 0, 101, 0);
    if (e == cudaSuccess)
        e = pool.seed_anchors(0, 1, dc.d_taps + (size_t)101 * 15360, dc.d_tok + 101, 101, 210, 0);
    if (e != cudaSuccess) { fprintf(stderr, "[FAIL] incremental seed: %s\n", cudaGetErrorString(e)); free_dev_case(dc); return false; }
    pool.reset_bank(1);
    e = pool.seed_anchors(1, 1, dc.d_taps, dc.d_tok, 0, 311, 0);
    if (e != cudaSuccess) { free_dev_case(dc); return false; }
    std::vector<float> l0((size_t)15 * c.V), l1((size_t)15 * c.V);
    std::vector<int32_t> t0(15), t1(15);
    int32_t* d_tok_out = nullptr;
    cudaMalloc(&d_tok_out, 15 * 4);
    DSpark16DraftOutputs o{d_tok_out, nullptr, nullptr};
    pool.set_debug_logits_output(dc.d_logits);
    pool.draft_block16(0, 1, o, 0);
    cudaDeviceSynchronize();
    cudaMemcpy(l0.data(), dc.d_logits, l0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(t0.data(), d_tok_out, 15 * 4, cudaMemcpyDeviceToHost);
    pool.draft_block16(1, 1, o, 0);
    cudaDeviceSynchronize();
    cudaMemcpy(l1.data(), dc.d_logits, l1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(t1.data(), d_tok_out, 15 * 4, cudaMemcpyDeviceToHost);
    pool.set_debug_logits_output(nullptr);
    int diffs = 0;
    for (size_t i = 0; i < l0.size(); ++i) {
        uint32_t a, b; memcpy(&a, &l0[i], 4); memcpy(&b, &l1[i], 4);
        if (a != b) ++diffs;
    }
    int tdiff = 0;
    for (int i = 0; i < 15; ++i) if (t0[i] != t1[i]) ++tdiff;
    printf("[incremental-seed] logits bit_diffs=%d top1_diffs=%d\n", diffs, tdiff);
    check(diffs == 0, "incremental seed == bulk seed bitwise");
    cudaFree(d_tok_out);
    free_dev_case(dc);
    return diffs == 0 && tdiff == 0;
}

static bool fallback_test(DSpark16Pool& pool, int V_head) {
    CaseData c;
    if (!load_case("prose_ctx17", c, V_head)) return false;
    DevCase dc;
    if (!upload_case(c, dc)) return false;
    std::vector<float> la((size_t)15 * c.V), lb((size_t)15 * c.V);
    int32_t* d_tok_out = nullptr; cudaMalloc(&d_tok_out, 15 * 4);
    DSpark16DraftOutputs o{d_tok_out, nullptr, nullptr};
    pool.set_debug_logits_output(dc.d_logits);
    pool.reset_bank(0);
    pool.seed_anchors(0, 2, dc.d_taps, dc.d_tok, 0, 18, 0); // struct not loaded -> fallback
    pool.draft_block16(0, 2, o, 0);
    cudaDeviceSynchronize();
    cudaMemcpy(la.data(), dc.d_logits, la.size() * 4, cudaMemcpyDeviceToHost);
    pool.reset_bank(1);
    pool.seed_anchors(1, 0, dc.d_taps, dc.d_tok, 0, 18, 0); // prose
    pool.draft_block16(1, 0, o, 0);
    cudaDeviceSynchronize();
    cudaMemcpy(lb.data(), dc.d_logits, lb.size() * 4, cudaMemcpyDeviceToHost);
    pool.set_debug_logits_output(nullptr);
    int diffs = 0;
    for (size_t i = 0; i < la.size(); ++i) {
        uint32_t a, b; memcpy(&a, &la[i], 4); memcpy(&b, &lb[i], 4);
        if (a != b) ++diffs;
    }
    printf("[fallback] domain2 -> first loaded specialist bit_diffs=%d specialist(struct)=%d\n",
           diffs, pool.specialist_for_domain(2));
    check(diffs == 0, "missing domain fallback bitwise");
    cudaFree(d_tok_out);
    free_dev_case(dc);
    return diffs == 0;
}

static void router_tests() {
    SpecialistRouter r;
    r.init(1024);
    check(SpecialistRouter::parse_domain_name("prose") == 0, "parse prose");
    check(SpecialistRouter::parse_domain_name("CODE") == 1, "parse CODE");
    check(SpecialistRouter::parse_domain_name("struct") == 2, "parse struct");
    check(SpecialistRouter::parse_domain_name("think") == 3, "parse think");
    check(SpecialistRouter::parse_domain_name("bogus") == -1, "parse bogus");

    r.set_think_token_ids(100, 101);
    r.reset();
    // Prose
    const char* prose_parts[] = {"The", " quick", " brown", " fox", " jumps", " over", " the", " lazy", " dog", " ."};
    int dom = 0;
    for (int i = 0; i < 40; ++i) dom = r.observe(-1, prose_parts[i % 10]);
    check(dom == 0, "prose routing");

    // JSON/STRUCT
    const char* json_parts[] = {"{\"", "name\":", " \"x\",", "\"vals\":", "[", "1,", "2,", "3", "]", "}", "{\"", "a\":", "1}", "{\"",
                                "\"b\":", "2}", "{\"", "\"c\":", "3}", "{\"", "\"d\":", "4}"};
    r.reset();
    for (int i = 0; i < 24; ++i) dom = r.observe(-1, json_parts[i % 22]);
    check(dom == 2, "struct routing");

    // Code + hysteresis
    const char* code_parts[] = {"def ", " foo", "(", "x", "):", "\n", "    ", "return ", " x", " +", " 1", "\n"};
    r.reset();
    // minimal struct evidence (sum_s=10) -> STRUCT
    dom = r.observe(-1, "{");
    dom = r.observe(-1, "\"name\":");
    dom = r.observe(-1, "[");
    dom = r.observe(-1, "]");
    check(dom == 2, "pre-hysteresis struct");
    for (int i = 0; i < 8; ++i) dom = r.observe(-1, code_parts[i % 12]);
    check(dom == 2, "hysteresis holds struct <16 tokens");
    for (int i = 8; i < 16; ++i) dom = r.observe(-1, code_parts[i % 12]);
    check(dom == 1, "switches to code after >=16 tokens");

    // Code from reset
    r.reset();
    for (int i = 0; i < 30; ++i) dom = r.observe(-1, code_parts[i % 12]);
    check(dom == 1, "code routing");

    // Think tags
    r.reset();
    dom = r.observe(100);
    check(dom == 3 && r.inside_think(), "think open");
    for (int i = 0; i < 20; ++i) dom = r.observe(-1, json_parts[i % 22]);
    check(dom == 3 && r.inside_think(), "stay think");
    dom = r.observe(101);
    check(!r.inside_think(), "think close");
    // After close, code/prose routing resumes
    for (int i = 0; i < 20; ++i) dom = r.observe(-1, code_parts[i % 12]);
    check(dom == 1, "post-think code");

    // token-id preclassification
    r.reset();
    r.seed_token_piece(7, "def ", -1);
    r.seed_token_piece(8, "return ", -1);
    for (int i = 0; i < 20; ++i) dom = r.observe_token((i & 1) ? 8 : 7);
    check(dom == 1, "seeded token code");

    // forced domain + env parse
    r.set_forced_domain(3);
    dom = r.observe(-1, prose_parts[0]);
    check(dom == 3, "forced domain");
    r.set_forced_domain(-1);
    setenv("DSV41_SPECIALIST_FORCE_DOMAIN", "struct", 1);
    SpecialistRouter r2;
    check(r2.forced_domain() == 2, "env force struct");
    check(r2.observe(-1, "hello") == 2, "env force output");
    unsetenv("DSV41_SPECIALIST_FORCE_DOMAIN");

    printf("[router] unit tests done\n");
}

static double bench_ms(DSpark16Pool& pool, int S, int* banks, int* domains,
                       int32_t* d_tok, int32_t* d_top2, float* d_conf, int iters = 50) {
    DSpark16DraftOutputs out{d_tok, d_top2, d_conf};
    for (int i = 0; i < 10; ++i) {
        cudaError_t e = (S == 1) ? pool.draft_block16(banks[0], domains[0], out, 0)
                                 : pool.draft_block16_batch(S, banks, domains, out, 0);
        (void)e;
    }
    cudaDeviceSynchronize();
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    float best_ms = 1e30f;
    for (int trial = 0; trial < 3; ++trial) {
        cudaEventRecord(ev0, 0);
        for (int i = 0; i < iters; ++i) {
            cudaError_t e = (S == 1) ? pool.draft_block16(banks[0], domains[0], out, 0)
                                     : pool.draft_block16_batch(S, banks, domains, out, 0);
            if (e != cudaSuccess) { fprintf(stderr, "[bench err] %s\n", cudaGetErrorString(e)); break; }
        }
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms / iters < best_ms) best_ms = ms / iters;
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return (double)best_ms;
}

int main(int argc, char** argv) {
    if (argc > 1) g_root = argv[1];
    bool bench1_only = (argc > 2 && std::string(argv[2]).rfind("bench", 0) == 0);
    bool rebuild_only = (argc > 2 && std::string(argv[2]) == "rebuild");

    if (rebuild_only) {
        std::vector<uint8_t> emb_raw;
        if (!read_file(g_root + "/embed_table.bin", emb_raw)) return 1;
        __nv_bfloat16* d_embed = nullptr;
        cudaMalloc(&d_embed, emb_raw.size());
        cudaMemcpy(d_embed, emb_raw.data(), emb_raw.size(), cudaMemcpyHostToDevice);
        DSpark16Pool pool;
        if (pool.init(g_root + "/test_pool", d_embed, 8, 0) != cudaSuccess) return 1;
        CaseData c;
        if (!load_case("code_ctx310", c, 32768)) return 1;
        DevCase dc;
        if (!upload_case(c, dc)) return 1;
        pool.reset_bank(0);
        pool.seed_anchors(0, 1, dc.d_taps, dc.d_tok, 0, 311, 0);
        cudaDeviceSynchronize();
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        for (int i = 0; i < 5; ++i) pool.rebuild_context_kv(0, 1, 0);
        cudaDeviceSynchronize();
        cudaEventRecord(a, 0);
        pool.rebuild_context_kv(0, 1, 0);
        cudaEventRecord(b, 0);
        cudaEventSynchronize(b);
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        printf("rebuild single warm: %.4f ms\n", ms);
        pool.shutdown();
        return 0;
    }

    if (bench1_only) {
        int BS = std::atoi(argv[2] + 5);
        if (BS != 4 && BS != 8) BS = 1;
        std::vector<uint8_t> emb_raw;
        if (!read_file(g_root + "/embed_table.bin", emb_raw)) return 1;
        __nv_bfloat16* d_embed = nullptr;
        cudaMalloc(&d_embed, emb_raw.size());
        cudaMemcpy(d_embed, emb_raw.data(), emb_raw.size(), cudaMemcpyHostToDevice);
        DSpark16Pool pool;
        if (pool.init(g_root + "/test_pool", d_embed, 8, 0) != cudaSuccess) return 1;
        CaseData c;
        const char* cname = (BS == 8) ? "code_batch8" : (BS == 4 ? "code_batch4" : "code_ctx310");
        if (!load_case(cname, c, 32768)) return 1;
        DevCase dc;
        if (!upload_case(c, dc)) return 1;
        for (int s = 0; s < BS; ++s) {
            pool.reset_bank(s);
            pool.seed_anchors(s, c.domains[s], dc.d_taps, dc.d_tok, 0, c.anchors[s] + 1, 0);
        }
        cudaDeviceSynchronize();
        std::vector<int> banks(BS), doms(BS);
        for (int s = 0; s < BS; ++s) { banks[s] = s; doms[s] = c.domains[s]; }
        DSpark16DraftOutputs out{dc.d_tok_out, dc.d_top2, dc.d_conf};
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        pool.set_use_graphs(false);
        for (int i = 0; i < 5; ++i) pool.draft_block16_batch(BS, banks.data(), doms.data(), out, 0);
        cudaDeviceSynchronize();
        cudaEventRecord(a, 0);
        pool.draft_block16_batch(BS, banks.data(), doms.data(), out, 0);
        cudaEventRecord(b, 0);
        cudaEventSynchronize(b);
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        printf("bench%d eager: %.4f ms\n", BS, ms);
        pool.shutdown();
        return 0;
    }

    // ---- Router unit tests ----
    router_tests();

    // ---- Load synthetic stock embed table [512,5120] bf16 ----
    std::vector<uint8_t> emb_raw;
    if (!read_file(g_root + "/embed_table.bin", emb_raw)) { fprintf(stderr, "[FAIL] embed_table.bin\n"); return 1; }
    __nv_bfloat16* d_embed = nullptr;
    cudaMalloc(&d_embed, emb_raw.size());
    cudaMemcpy(d_embed, emb_raw.data(), emb_raw.size(), cudaMemcpyHostToDevice);

    DSpark16Pool pool;
    cudaError_t e = pool.init(g_root + "/test_pool", d_embed, 8, 0);
    if (e != cudaSuccess) {
        fprintf(stderr, "[FAIL] pool.init: %s\n", cudaGetErrorString(e));
        return 1;
    }
    printf("[info] pool initialized: specialists=%d loaded_mask=0x%x head_vocab=%d\n",
           pool.num_specialists(), pool.loaded_domain_mask(), pool.config().head_vocab_size);
    check(pool.num_specialists() == 2, "2 specialists loaded");
    check(pool.loaded_domain_mask() == 0x3, "loaded mask prose+code");

    // Read V_head from first case logits size
    const int V_head = 32768;

    // ---- Correctness cases ----
    const char* cases[] = {"code_ctx0", "code_ctx17", "code_ctx256", "code_ctx310",
                           "prose_ctx17", "prose_ctx310", "code_batch4", "code_batch8", "mixed2"};
    for (const char* cname : cases) {
        run_case_and_verify(pool, cname, V_head, false);
    }

    // ---- CUDA graph == eager ----
    graph_vs_eager(pool, "code_ctx310", V_head, 1);
    graph_vs_eager(pool, "code_batch4", V_head, 4);

    // ---- Domain switch KV rebuild ----
    domain_switch_test(pool, V_head);

    // ---- Incremental seed == bulk seed ----
    incremental_seed_test(pool, V_head);

    // ---- Missing domain fallback ----
    fallback_test(pool, V_head);

    // ---- Benchmark ----
    pool.set_use_graphs(true);
    pool.set_debug_logits_output(nullptr);
    CaseData cb8, cb4, cb1;
    load_case("code_batch8", cb8, V_head);
    load_case("code_batch4", cb4, V_head);
    load_case("code_ctx310", cb1, V_head);
    DevCase d8, d4, d1;
    upload_case(cb8, d8); upload_case(cb4, d4); upload_case(cb1, d1);

    // Seed banks for B=8
    for (int s = 0; s < 8; ++s) {
        pool.reset_bank(s);
        pool.seed_anchors(s, cb8.domains[s], d8.d_taps, d8.d_tok, 0, cb8.anchors[s] + 1, 0);
    }
    cudaDeviceSynchronize();
    int banks8[8] = {0,1,2,3,4,5,6,7};
    int dom8[8] = {1,1,1,1,1,1,1,1};
    // warm graph + bench B=8
    double ms8 = bench_ms(pool, 8, banks8, dom8, d8.d_tok_out, d8.d_top2, d8.d_conf, 50);

    // Seed banks for B=4 (anchors 10,45,130,255)
    for (int s = 0; s < 4; ++s) {
        pool.reset_bank(s);
        pool.seed_anchors(s, cb4.domains[s], d4.d_taps, d4.d_tok, 0, cb4.anchors[s] + 1, 0);
    }
    cudaDeviceSynchronize();
    int banks4[4] = {0,1,2,3};
    int dom4[4] = {1,1,1,1};
    double ms4 = bench_ms(pool, 4, banks4, dom4, d4.d_tok_out, d4.d_top2, d4.d_conf, 50);

    // Seed bank0 for B=1 code_ctx310
    pool.reset_bank(0);
    pool.seed_anchors(0, 1, d1.d_taps, d1.d_tok, 0, 311, 0);
    cudaDeviceSynchronize();
    int banks1[1] = {0};
    int dom1[1] = {1};
    double ms1 = bench_ms(pool, 1, banks1, dom1, d1.d_tok_out, d1.d_top2, d1.d_conf, 50);

    // B=1 eager for info
    pool.set_use_graphs(false);
    double ms1_eager = bench_ms(pool, 1, banks1, dom1, d1.d_tok_out, d1.d_top2, d1.d_conf, 20);
    pool.set_use_graphs(true);

    // seed incremental 8 rows timing
    pool.reset_bank(5);
    pool.seed_anchors(5, 1, d1.d_taps, d1.d_tok, 0, 256, 0);
    cudaDeviceSynchronize();
    {
        cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        const int nit = 50;
        cudaEventRecord(ev0, 0);
        for (int i = 0; i < nit; ++i) {
            int src_row = (i * 8) % 200;
            const __nv_bfloat16* tp = d1.d_taps + (size_t)src_row * 15360;
            const int32_t* tk = d1.d_tok + src_row;
            pool.seed_anchors(5, 1, tp, tk, 256 + i * 8, 8, 0);
        }
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
        printf("[bench] seed_anchors incremental 8 rows: %.4f ms\n", ms / nit);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
    // rebuild 256 rows timing
    {
        pool.reset_bank(6);
        pool.seed_anchors(6, 1, d1.d_taps, d1.d_tok, 0, 311, 0);
        cudaDeviceSynchronize();
        cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        const int nit = 30;
        cudaEventRecord(ev0, 0);
        for (int i = 0; i < nit; ++i) pool.rebuild_context_kv(6, 1, 0);
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
        printf("[bench] rebuild_context_kv 256 rows: %.4f ms\n", ms / nit);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }

    printf("[bench] draft B=1: %.4f ms (eager %.4f ms)  target <= 0.80 ms\n", ms1, ms1_eager);
    printf("[bench] draft B=4: %.4f ms  target <= 1.20 ms\n", ms4);
    printf("[bench] draft B=8: %.4f ms  target <= 1.60 ms\n", ms8);
    check(ms1 <= 0.80, "B=1 latency <= 0.80 ms");
    check(ms4 <= 1.20, "B=4 latency <= 1.20 ms");
    check(ms8 <= 1.60, "B=8 latency <= 1.60 ms");

    free_dev_case(d8); free_dev_case(d4); free_dev_case(d1);
    pool.shutdown();
    cudaFree(d_embed);
    if (g_fail == 0) {
        printf("[RESULT] ALL TESTS PASSED\n");
        return 0;
    } else {
        printf("[RESULT] %d FAILURES\n", g_fail);
        return 1;
    }
}
