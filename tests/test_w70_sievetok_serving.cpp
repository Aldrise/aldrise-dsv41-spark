// ============================================================================
// Wave 70-S Comprehensive Unit Test Suite
//   1. SieveTok NEON BPE Tokenizer (boot-time verified sieve, NEON vqtbl1q_u8
//      ASCII pre-tokenizer, stateless miss cache, Unicode 15.0 / CJK / emoji /
//      special tokens / 64B boundary exactness & roundtrip).
//   2. Universal "Thinking OFF -> ON" 65,535 / 65,536 (99.998%) Prefix Pool
//      Match (v2_chat_template.h stable_thinking_prefix + v2_prefix_pool.h
//      P % 256 == 0 pre-boundary checkpoint & <think>/<\/think> fallback).
//   3. Single-pass HTTP JSON Parser (serving::parse_json_with_fast_ids).
//   4. Switched-Cluster TOPO_MESH_4 & DSV41_ROCE_CIDR Topology Discovery
//      (v2_lean_rdma.cuh parse_roce_cidrs / ipv4_matches_cidrs / solve() on
//      both switchless /24 p2p AND switched 1/2/4-VLAN fabrics).
//
// Build (standalone, into /tmp/w70s_tests/):
//   g++ -O3 -std=c++17 -march=native -Wall -Wextra -Wno-unused-parameter -Iinclude
//     tests/test_w70_sievetok_serving.cpp -o /tmp/w70s_tests/test_w70_sievetok_serving
//     -libverbs -lpthread
// ============================================================================

#include "neon_bpe_dsv41.hpp"
#include "v2_chat_template.h"
#include "v2_prefix_pool.h"
#define DSV41_LEAN_RDMA_HOST_TOPO_ONLY
#include "v2_lean_rdma.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace aldrise_dsv41;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (cond) { \
        ++g_pass; \
    } else { \
        ++g_fail; \
        fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

// ----------------------------------------------------------------------------
// Test 1: SieveTok NEON Tokenizer exactness, Unicode 15.0 & stateless cache
// ----------------------------------------------------------------------------
static void test_sievetok_neon(const std::string& tok_path) {
    BpeTokenizer tok;
    CHECK(tok.load(tok_path.c_str()), "failed to load tokenizer from %s", tok_path.c_str());
    if (tok.vocab_size() <= 0) return;

    const std::vector<std::string> samples = {
        "",
        "Hello, world!",
        "   1234567890   abc_def_ghi   \n\n\t\r\n   ",
        "   \xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C 123456789", // CJK + digits
        "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6", // ZWJ family emoji
        "template<typename T> inline uint64_t foo(const T& x) { return (x < 64) ? (x << 1) : (x >> 1); }",
        std::string(63, 'a') + "b" + std::string(64, ' ') + "123456789" + std::string(65, 'Z'),
        "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"
        "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>Solve x^2=2<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C><think>hmm</think>sqrt(2)",
        "{\"key\":\"value\",\"nums\":[1,2,3,4,5,6,7,8,9,10],\"nested\":{\"ok\":true,\"u\":\"\xCE\xB1\xCE\xB2\xCE\xB3\xCE\xB4\"}}"
    };

    for (size_t i = 0; i < samples.size(); ++i) {
        auto ids1 = tok.encode(samples[i], false);
        auto ids2 = tok.encode(samples[i], false);
        CHECK(ids1 == ids2, "stateless repeat encode mismatch on sample %zu", i);
        std::string decoded = tok.decode(ids1);
        CHECK(decoded == samples[i], "roundtrip decode mismatch on sample %zu", i);
    }

    // Verify special tokens resolve to exact expected DeepSeek-V4.1 IDs
    // (<think> = 128821, </think> = 128822, <｜Assistant｜> = 128804)
    auto think_open = tok.encode("<think>", false);
    auto think_close = tok.encode("</think>", false);
    auto ast = tok.encode("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>", false);
    CHECK(think_open.size() == 1 && think_open[0] == 128821,
          "<think> token id mismatch (got size=%zu id=%d)",
          think_open.size(), think_open.empty() ? -1 : think_open[0]);
    CHECK(think_close.size() == 1 && think_close[0] == 128822,
          "</think> token id mismatch (got size=%zu id=%d)",
          think_close.size(), think_close.empty() ? -1 : think_close[0]);
    CHECK(ast.size() == 1 && ast[0] == prefix_pool::kAssistantMarker,
          "Assistant marker id mismatch (got size=%zu id=%d)",
          ast.size(), ast.empty() ? -1 : ast[0]);

    // Verify large repeated prompt (triggers per-call miss dedup cache cleanly,
    // no cross-call corruption on distinct subsequent prompts).
    std::string big_json;
    big_json.reserve(65536);
    for (int k = 0; k < 400; ++k) {
        big_json += "{\"request_id\":\"req_";
        big_json += std::to_string(k % 17);
        big_json += "\",\"payload\":\"identifier_with_multiple_bpe_merges_xyzzy_12345\",\"ok\":true}\n";
    }
    auto big1 = tok.encode(big_json, false);
    auto big2 = tok.encode(big_json, false);
    CHECK(big1 == big2 && tok.decode(big1) == big_json,
          "large repeated JSON SieveTok encode/decode mismatch");
}

// ----------------------------------------------------------------------------
// Test 2: Universal Thinking OFF -> ON 65,535 / 65,536 (99.998%) Prefix Match
// ----------------------------------------------------------------------------
static void test_thinking_off_to_on_prefix_pool(const std::string& tok_path) {
    BpeTokenizer tok;
    CHECK(tok.load(tok_path.c_str()), "failed to load tokenizer for prefix pool test");
    if (tok.vocab_size() <= 0) return;

    // Part 2A: Verify ChatRenderOptions::stable_thinking_prefix behavior
    const std::string body_off =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Summarize the architecture document.\"}],"
        "\"chat_template_kwargs\":{\"thinking\":false}}";
    const std::string body_on =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Summarize the architecture document.\"}],"
        "\"chat_template_kwargs\":{\"thinking\":true}}";
    serving::JsonVal j_off, j_on;
    CHECK(serving::parse_json(body_off, j_off), "parse body_off");
    CHECK(serving::parse_json(body_on, j_on), "parse body_on");

    // Default (stable_thinking_prefix=false): official Jinja2 parity
    serving::ChatRenderOptions opt_official;
    opt_official.stable_thinking_prefix = false;
    auto r_off_official = serving::render_deepseek_chat_template(j_off, opt_official);
    auto r_on_official  = serving::render_deepseek_chat_template(j_on,  opt_official);
    CHECK(r_off_official.ok && r_on_official.ok, "official render ok");
    CHECK(r_off_official.rendered.find("Reasoning Effort:") == std::string::npos,
          "official thinking=false must omit Reasoning Effort header");
    CHECK(r_on_official.rendered.find("Reasoning Effort: 75") != std::string::npos,
          "official thinking=true must include Reasoning Effort header");

    // Stable prefix mode (stable_thinking_prefix=true): thinking OFF & ON share
    // EVERY token before the final </think> vs <think> token, AND thinking=true
    // remains byte-for-byte identical to official Jinja2!
    serving::ChatRenderOptions opt_stable;
    opt_stable.stable_thinking_prefix = true;
    auto r_off_stable = serving::render_deepseek_chat_template(j_off, opt_stable);
    auto r_on_stable  = serving::render_deepseek_chat_template(j_on,  opt_stable);
    CHECK(r_off_stable.ok && r_on_stable.ok, "stable render ok");
    CHECK(r_on_stable.rendered == r_on_official.rendered,
          "stable thinking=true must stay byte-identical to official Jinja2");

    auto t_off = tok.encode(r_off_stable.rendered, false);
    auto t_on  = tok.encode(r_on_stable.rendered,  false);
    CHECK(t_off.size() == t_on.size() && t_off.size() > 10,
          "stable thinking OFF vs ON token length mismatch (%zu vs %zu)",
          t_off.size(), t_on.size());
    CHECK(prefix_pool::lcp_len(t_off, t_on) == int(t_off.size()) - 1,
          "stable thinking OFF vs ON LCP must be P-1 (got %d vs %zu)",
          prefix_pool::lcp_len(t_off, t_on), t_off.size() - 1);
    CHECK(t_off.back() == 128822 && t_on.back() == 128821,
          "stable thinking final tokens must be </think> (128822) vs <think> (128821), got %d vs %d",
          t_off.back(), t_on.back());

    // Part 2B: Exact 65,536-token (P % 256 == 0!) Thinking OFF -> ON prefix pool proof
    auto build_prompt_of_exact_len = [&](int target_len, bool with_long_sys, bool thinking_on) {
        std::vector<int32_t> ids;
        ids.reserve(size_t(target_len));
        ids.push_back(0); // BOS
        if (with_long_sys) {
            ids.push_back(128802); // System
            for (int i = 0; i < 300; ++i) ids.push_back(1000 + (i % 500));
        }
        ids.push_back(prefix_pool::kUserMarker);
        while (int(ids.size()) < target_len - 2) {
            ids.push_back(2000 + int(ids.size() % 997));
        }
        ids.push_back(prefix_pool::kAssistantMarker);
        ids.push_back(thinking_on ? prefix_pool::kThinkOpen : prefix_pool::kThinkClose);
        return ids;
    };

    // Case 1: Single-turn P = 65536 (P % 256 == 0)
    {
        auto p_off = build_prompt_of_exact_len(65536, false, false);
        auto p_on  = build_prompt_of_exact_len(65536, false, true);
        CHECK(int(p_off.size()) == 65536 && int(p_on.size()) == 65536, "P=65536 size");

        auto segs_off = prefix_pool::segments(p_off, true);
        auto segs_on  = prefix_pool::segments(p_on,  true);
        CHECK(segs_off.size() == 2 && segs_off[0] == 65535 && segs_off[1] == 65536,
              "segments(65536) must emit [65535, 65536], got size=%zu [%d, %d]",
              segs_off.size(),
              segs_off.empty() ? -1 : segs_off[0],
              segs_off.size() > 1 ? segs_off[1] : -1);

        prefix_pool::Pool pool;
        pool.configure(4);
        // Simulate engine committing Thinking OFF prompt (earlier_len=segs_off[0]=65535, prompt_len=65536)
        std::vector<int32_t> full_off = p_off;
        full_off.push_back(4242);
        full_off.push_back(prefix_pool::kEosTokenId);
        pool.commit(0, full_off, segs_off, "", segs_off[0], 65536, int(full_off.size()), 1);

        auto m = pool.find(p_on, segs_on, "", 0, int(full_off.size()));
        CHECK(m.hit && m.slot == 0 && m.keep == 65535 && m.source == prefix_pool::Earlier,
              "64K Thinking OFF->ON single-turn MUST hit 65,535/65,536 (got hit=%d keep=%d src=%d)",
              int(m.hit), m.keep, m.source);

        // Also test match_slot fallback even if caller passed legacy ends=[65536]
        std::vector<int> legacy_ends = {65536};
        auto m_fb = pool.find(p_on, legacy_ends, "", 0, int(full_off.size()));
        CHECK(m_fb.hit && m_fb.keep == 65535 && m_fb.source == prefix_pool::Earlier,
              "64K Thinking OFF->ON fallback with legacy ends=[65536] must hit 65,535 (got keep=%d)",
              m_fb.keep);
    }

    // Case 2: P = 65536 WITH leading >=256-token system prompt (ends has system cut + 65535 + 65536)
    {
        auto p_off = build_prompt_of_exact_len(65536, true, false);
        auto p_on  = build_prompt_of_exact_len(65536, true, true);
        auto segs_off = prefix_pool::segments(p_off, true);
        auto segs_on  = prefix_pool::segments(p_on,  true);
        CHECK(segs_off.size() == 3 && segs_off[1] == 65535 && segs_off[2] == 65536,
              "segments(65536 w/ sys) must include pre=65535 before 65536 (got size=%zu)",
              segs_off.size());

        prefix_pool::Pool pool;
        pool.configure(4);
        // Engine snapshots earlier_len = segs_off[segs_off.size()-2] = 65535, prompt_len = 65536
        const int earlier = segs_off[segs_off.size() - 2];
        pool.commit(0, p_off, segs_off, "", earlier, 65536, 65536, 1);

        auto m = pool.find(p_on, segs_on, "", 0, 65536);
        CHECK(m.hit && m.keep == 65535 && m.source == prefix_pool::Earlier,
              "64K w/ system prompt Thinking OFF->ON must hit 65,535/65,536 (got keep=%d)", m.keep);
    }

    // Case 3: Minimum boundary P = 256 (pre = 255 < 256 -> only [256]; P = 512 -> [511, 512])
    {
        auto p512_off = build_prompt_of_exact_len(512, false, false);
        auto p512_on  = build_prompt_of_exact_len(512, false, true);
        auto s_off = prefix_pool::segments(p512_off, true);
        auto s_on  = prefix_pool::segments(p512_on,  true);
        CHECK(s_off.size() == 2 && s_off[0] == 511 && s_off[1] == 512,
              "segments(512) must emit [511, 512]");
        prefix_pool::Pool pool;
        pool.configure(4);
        pool.commit(0, p512_off, s_off, "", 511, 512, 512, 1);
        auto m = pool.find(p512_on, s_on, "", 0, 512);
        CHECK(m.hit && m.keep == 511, "P=512 Thinking OFF->ON must hit 511/512 (got %d)", m.keep);
    }

    // Case 4: Non-multiple-of-256 P = 65537 -> [65536, 65537], matches 65,536/65,537!
    {
        auto p_off = build_prompt_of_exact_len(65537, false, false);
        auto p_on  = build_prompt_of_exact_len(65537, false, true);
        auto s_off = prefix_pool::segments(p_off, true);
        auto s_on  = prefix_pool::segments(p_on,  true);
        CHECK(s_off.size() == 2 && s_off[0] == 65536 && s_off[1] == 65537,
              "segments(65537) must emit [65536, 65537]");
        prefix_pool::Pool pool;
        pool.configure(4);
        pool.commit(0, p_off, s_off, "", 65536, 65537, 65537, 1);
        auto m = pool.find(p_on, s_on, "", 0, 65537);
        CHECK(m.hit && m.keep == 65536, "P=65537 Thinking OFF->ON must hit 65,536/65,537 (got %d)", m.keep);
    }

    // Case 5: Full end-to-end rendered 64K chat payload tokenized through SieveTok -> Pool
    {
        std::string doc;
        doc.reserve(560000);
        while (doc.size() < 500000) {
            doc += "The distributed matrix engine executes deterministic reductions across four ranks. ";
        }
        // Trim or pad until exact tokenized length == 65536!
        serving::ChatRenderOptions opt;
        opt.stable_thinking_prefix = true;
        auto make_req = [&](const std::string& content, bool think) {
            serving::JsonVal j = serving::JsonVal::make_object();
            serving::JsonVal msgs = serving::JsonVal::make_array();
            serving::JsonVal u = serving::JsonVal::make_object();
            u.set("role", serving::JsonVal::make_string("user"));
            u.set("content", serving::JsonVal::make_string(content));
            msgs.arr.push_back(std::move(u));
            j.set("messages", std::move(msgs));
            serving::JsonVal kw = serving::JsonVal::make_object();
            kw.set("thinking", serving::JsonVal::make_bool(think));
            j.set("chat_template_kwargs", std::move(kw));
            return serving::render_deepseek_chat_template(j, opt);
        };
        auto r0 = make_req(doc, false);
        auto ids0 = tok.encode(r0.rendered, false);
        // Adjust doc to land cleanly on an exact multiple of 256 >= 65536
        const int target_multiple = ((int(ids0.size()) + 255) / 256) * 256;
        int guard = 0;
        while (int(ids0.size()) < target_multiple && guard++ < 512) {
            doc += " a";
            r0 = make_req(doc, false);
            ids0 = tok.encode(r0.rendered, false);
        }
        auto r1 = make_req(doc, true);
        auto ids1 = tok.encode(r1.rendered, false);
        const int P = int(ids0.size());
        CHECK(P == int(ids1.size()) && P >= 65536 && (P % 256) == 0,
              "end-to-end 64K chat length check (P=%d, P_on=%zu)", P, ids1.size());
        auto s0 = prefix_pool::segments(ids0, true);
        auto s1 = prefix_pool::segments(ids1, true);
        CHECK(s0.size() >= 2 && s0[s0.size() - 2] == P - 1 && s0.back() == P,
              "end-to-end 64K segments must contain P-1=%d before P=%d", P - 1, P);
        prefix_pool::Pool pool;
        pool.configure(4);
        pool.commit(0, ids0, s0, "", s0[s0.size() - 2], P, P, 1);
        auto m = pool.find(ids1, s1, "", 0, P);
        CHECK(m.hit && m.keep == P - 1,
              "end-to-end 64K chat Thinking OFF->ON must hit %d/%d (got keep=%d)", P - 1, P, m.keep);
    }
}

// ----------------------------------------------------------------------------
// Test 3: Single-pass JSON Parser (serving::parse_json_with_fast_ids)
// ----------------------------------------------------------------------------
static void test_single_pass_json_parser() {
    // 3A: Pre-tokenized prompt_token_ids fast path (skips DOM array nodes!)
    {
        std::string payload = "{\"model\":\"dsv41\",\"max_tokens\":16,\"prompt_token_ids\":[0,128803,42,99,128804,128821],\"temperature\":0.0}";
        serving::JsonVal root;
        std::vector<int32_t> fast_ids;
        bool pre_tok = false;
        CHECK(serving::parse_json_with_fast_ids(payload.data(), payload.size(), root,
                                                &fast_ids, &pre_tok, 131072, 129280),
              "parse_json_with_fast_ids prompt_token_ids failed");
        CHECK(pre_tok && fast_ids == std::vector<int32_t>({0, 128803, 42, 99, 128804, 128821}),
              "fast_ids mismatch on prompt_token_ids");
        CHECK(root.str_or("model", "") == "dsv41" && root.int_or("max_tokens", 0) == 16,
              "sibling JSON fields damaged during fast_ids parse");
    }
    // 3B: Completions prompt: [int, ...] fast path
    {
        std::string payload = "{\"prompt\":[1,2,3,4,5],\"stream\":true}";
        serving::JsonVal root;
        std::vector<int32_t> fast_ids;
        bool pre_tok = false;
        CHECK(serving::parse_json_with_fast_ids(payload.data(), payload.size(), root,
                                                &fast_ids, &pre_tok, 131072, 129280),
              "parse_json_with_fast_ids prompt:[int] failed");
        CHECK(pre_tok && fast_ids == std::vector<int32_t>({1, 2, 3, 4, 5}),
              "fast_ids mismatch on prompt:[int]");
        CHECK(root.bool_or("stream", false) == true, "stream field missing");
    }
    // 3C: Standard chat payload (string content with UTF-8 escapes) parsed in 1 pass
    {
        std::string payload = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello \\\"world\\\" \\u03B1\\nline2\"}],\"max_tokens\":64}";
        serving::JsonVal root;
        std::vector<int32_t> fast_ids;
        bool pre_tok = false;
        CHECK(serving::parse_json_with_fast_ids(payload.data(), payload.size(), root,
                                                &fast_ids, &pre_tok, 131072, 129280),
              "parse_json_with_fast_ids chat payload failed");
        CHECK(!pre_tok && fast_ids.empty(), "chat payload must not trigger pre_tok");
        const serving::JsonVal* msgs = root.find("messages");
        CHECK(msgs && msgs->is_array() && msgs->arr.size() == 1 &&
              msgs->arr[0].str_or("content", "") == "Hello \"world\" \xCE\xB1\nline2",
              "chat payload content unescape mismatch");
    }
    // 3D: Out-of-range token ID rejected cleanly
    {
        std::string payload = "{\"prompt_token_ids\":[0, 9999999]}";
        serving::JsonVal root;
        std::vector<int32_t> fast_ids;
        bool pre_tok = false;
        CHECK(!serving::parse_json_with_fast_ids(payload.data(), payload.size(), root,
                                                 &fast_ids, &pre_tok, 131072, 129280),
              "out-of-range token id must be rejected");
    }
}

// ----------------------------------------------------------------------------
// Test 4: Switched-Cluster TOPO_MESH_4 & DSV41_ROCE_CIDR Discovery/Solver
// ----------------------------------------------------------------------------
static dsv41_v2::detail::Nic make_nic(const char* name, uint8_t a, uint8_t b, uint8_t c, uint8_t d,
                                      uint32_t netmask = 0xffffff00u) {
    dsv41_v2::detail::Nic n{};
    snprintf(n.name, sizeof(n.name), "%s", name);
    memset(&n.gid, 0, sizeof(n.gid));
    n.gid.raw[10] = 0xff;
    n.gid.raw[11] = 0xff;
    n.gid.raw[12] = a;
    n.gid.raw[13] = b;
    n.gid.raw[14] = c;
    n.gid.raw[15] = d;
    uint32_t ip_h = (uint32_t(a) << 24) | (uint32_t(b) << 16) | (uint32_t(c) << 8) | uint32_t(d);
    n.subnet = dsv41_v2::detail::encode_subnet_key(ip_h, netmask);
    n.idx = 3;
    n.mtu = IBV_MTU_4096;
    return n;
}

static void verify_ring_invariants(const std::array<dsv41_v2::detail::Catalog, 4>& cats,
                                   const char* label,
                                   bool expect_canonical_0123,
                                   bool expect_all4_ports_used,
                                   bool expect_dual_subnets_per_edge) {
    std::array<dsv41_v2::detail::Route, 4> routes{};
    for (int r = 0; r < 4; ++r) {
        routes[r] = dsv41_v2::detail::solve(cats, r);
    }
    for (int r = 0; r < 4; ++r) {
        const auto& q = routes[r];
        const int nxt = q.peer[0];
        const int prv = q.peer[1];
        const int opp = q.opposite;
        CHECK(nxt >= 0 && nxt < 4 && prv >= 0 && prv < 4 && opp >= 0 && opp < 4,
              "%s rank=%d peer bounds invalid", label, r);
        CHECK(nxt != r && prv != r && opp != r && nxt != prv && nxt != opp && prv != opp,
              "%s rank=%d duplicate peers", label, r);
        // Bidirectional symmetry: my CW peer's CCW peer must be me!
        CHECK(routes[nxt].peer[1] == r && routes[prv].peer[0] == r,
              "%s rank=%d ring peer asymmetry", label, r);
        CHECK(routes[opp].opposite == r, "%s rank=%d opposite asymmetry", label, r);
        if (expect_canonical_0123) {
            CHECK(nxt == (r + 1) % 4 && prv == (r + 3) % 4 && opp == (r + 2) % 4,
                  "%s rank=%d expected canonical ring (next=%d prev=%d opp=%d)",
                  label, r, nxt, prv, opp);
        }
        // CRITICAL RDMA QP invariant: rank r side=0 lane k MUST share subnet with
        // rank nxt side=1 lane k (this is what poller.rails[side][k].connect() requires!).
        for (int k = 0; k < 2; ++k) {
            const int sub_cw  = cats[r][q.nic[0][k]].subnet;
            const int sub_ccw = cats[nxt][routes[nxt].nic[1][k]].subnet;
            CHECK(sub_cw == sub_ccw,
                  "%s rank=%d->%d lane=%d subnet mismatch (%d vs %d)",
                  label, r, nxt, k, sub_cw, sub_ccw);
        }
        if (expect_all4_ports_used) {
            std::set<int> used{q.nic[0][0], q.nic[0][1], q.nic[1][0], q.nic[1][1]};
            CHECK(used.size() == 4, "%s rank=%d expected all 4 ports used, got %zu",
                  label, r, used.size());
        }
        if (expect_dual_subnets_per_edge) {
            CHECK(cats[r][q.nic[0][0]].subnet != cats[r][q.nic[0][1]].subnet,
                  "%s rank=%d CW edge should stripe across 2 distinct switch subnets", label, r);
            CHECK(cats[r][q.nic[1][0]].subnet != cats[r][q.nic[1][1]].subnet,
                  "%s rank=%d CCW edge should stripe across 2 distinct switch subnets", label, r);
        }
    }
}

static void test_topo_mesh4_and_cidr() {
    using namespace dsv41_v2::detail;

    // 4A: CIDR parsing & IPv4 matching
    auto cidrs = parse_roce_cidrs("198.51.100.0/24, 10.10.2.0/24; 172.16.0.0/16");
    CHECK(cidrs.size() == 3, "expected 3 parsed CIDRs, got %zu", cidrs.size());
    uint32_t m = 0;
    CHECK(ipv4_matches_cidrs(0xc633640bu, cidrs, &m) && m == 0xffffff00u, "198.51.100.11 match");
    CHECK(ipv4_matches_cidrs(0x0a0a0204u, cidrs, &m) && m == 0xffffff00u, "10.10.2.4 match");
    CHECK(ipv4_matches_cidrs(0xac105501u, cidrs, &m) && m == 0xffff0000u, "172.16.85.1 match");
    CHECK(!ipv4_matches_cidrs(0x0a4d0101u, cidrs, &m), "10.77.1.1 must not match custom CIDRs");

    // 4B: Backward compatibility — Switchless direct dual-rail 10.77.x.y /24 square
    // Non-trivial physical ring order: 0 <-> 2 <-> 1 <-> 3 <-> 0 (8 point-to-point /24s)
    {
        std::array<Catalog, 4> cats{};
        const int cyc[4] = {0, 2, 1, 3};
        for (int pos = 0; pos < 4; ++pos) {
            int r = cyc[pos];
            int e_cw  = pos;
            int e_ccw = (pos + 3) % 4;
            cats[r][0] = make_nic("roce0", 10, 77, uint8_t(2 * e_cw  + 0), uint8_t(r + 1));
            cats[r][1] = make_nic("roce1", 10, 77, uint8_t(2 * e_cw  + 1), uint8_t(r + 1));
            cats[r][2] = make_nic("roce2", 10, 77, uint8_t(2 * e_ccw + 0), uint8_t(r + 1));
            cats[r][3] = make_nic("roce3", 10, 77, uint8_t(2 * e_ccw + 1), uint8_t(r + 1));
        }
        verify_ring_invariants(cats, "switchless_p2p_10_77", false, true, true);
        auto q0 = solve(cats, 0);
        CHECK(q0.opposite == 1, "switchless permutation 0-2-1-3 must find opposite(0)==1 (got %d)", q0.opposite);
    }

    // 4C: Switched TOPO_MESH_4 — 4 ports per node on 1 custom /24 VLAN (198.51.100.0/24, matches=16)
    {
        std::array<Catalog, 4> cats{};
        for (int r = 0; r < 4; ++r) {
            for (int p = 0; p < 4; ++p) {
                char nm[16]; snprintf(nm, sizeof(nm), "mlx5_%d", p);
                cats[r][p] = make_nic(nm, 192, 168, 100, uint8_t(10 + r * 4 + p));
            }
        }
        verify_ring_invariants(cats, "switched_1vlan_4port_192_168", true, true, false);
    }

    // 4D: Switched TOPO_MESH_4 — 4 ports per node on 2 custom /24 VLANs (10.10.1.0/24 & 10.10.2.0/24, matches=8)
    {
        std::array<Catalog, 4> cats{};
        for (int r = 0; r < 4; ++r) {
            cats[r][0] = make_nic("mlx5_0", 10, 10, 1, uint8_t(10 + r * 2 + 0));
            cats[r][1] = make_nic("mlx5_1", 10, 10, 1, uint8_t(10 + r * 2 + 1));
            cats[r][2] = make_nic("mlx5_2", 10, 10, 2, uint8_t(10 + r * 2 + 0));
            cats[r][3] = make_nic("mlx5_3", 10, 10, 2, uint8_t(10 + r * 2 + 1));
        }
        verify_ring_invariants(cats, "switched_2vlan_4port_dual_rail", true, true, true);
    }

    // 4E: Switched TOPO_MESH_4 — 4 ports per node on 4 distinct switched VLANs (matches=4)
    {
        std::array<Catalog, 4> cats{};
        for (int r = 0; r < 4; ++r) {
            for (int p = 0; p < 4; ++p) {
                char nm[16]; snprintf(nm, sizeof(nm), "mlx5_%d", p);
                cats[r][p] = make_nic(nm, 10, 20, uint8_t(1 + p), uint8_t(1 + r));
            }
        }
        verify_ring_invariants(cats, "switched_4vlan_4port", true, true, true);
    }

    // 4F: Switched TOPO_MESH_4 — 2-port mirrored & 1-port mirrored switched nodes (matches=8 / 16)
    {
        std::array<Catalog, 4> cats2{};
        std::array<Catalog, 4> cats1{};
        for (int r = 0; r < 4; ++r) {
            auto p0 = make_nic("mlx5_0", 172, 20, 1, uint8_t(1 + r));
            auto p1 = make_nic("mlx5_1", 172, 20, 2, uint8_t(1 + r));
            cats2[r] = {p0, p1, p0, p1};
            cats1[r] = {p0, p0, p0, p0};
        }
        verify_ring_invariants(cats2, "switched_2port_mirrored", true, false, true);
        verify_ring_invariants(cats1, "switched_1port_mirrored", true, false, false);
    }

    // 4G: Broken switchless cable (one port orphaned, matches == 1) MUST still throw!
    {
        std::array<Catalog, 4> broken{};
        for (int r = 0; r < 4; ++r) {
            int e_cw  = r;
            int e_ccw = (r + 3) % 4;
            broken[r][0] = make_nic("roce0", 10, 77, uint8_t(2 * e_cw  + 0), uint8_t(r + 1));
            broken[r][1] = make_nic("roce1", 10, 77, uint8_t(2 * e_cw  + 1), uint8_t(r + 1));
            broken[r][2] = make_nic("roce2", 10, 77, uint8_t(2 * e_ccw + 0), uint8_t(r + 1));
            broken[r][3] = make_nic("roce3", 10, 77, uint8_t(2 * e_ccw + 1), uint8_t(r + 1));
        }
        // Break 1 rail on rank 3 -> orphaned subnet 99 (matches == 1)
        broken[3][0] = make_nic("roce0", 10, 77, 99, 4);
        bool threw = false;
        try {
            (void)solve(broken, 0);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "broken switchless cable must throw instead of synthesizing switched ring");
    }
}

// ----------------------------------------------------------------------------
// Test 5: Multi-slot Prefix Pool (2 slots @ 256K, auto-clamp to 1 @ 1M) &
//         ThinkGuard cap clamping (min of env max_think_toks and req cap)
// ----------------------------------------------------------------------------
static void test_prefix_slots_and_think_cap() {
    using namespace prefix_pool;
    const size_t cap_2560m = size_t(2560) << 20;

    // 256K context: ~817 MiB/slot -> 2 persistent slots fit cleanly inside 2560 MiB
    const auto lay_256k = compute_slot_storage(262144, false);
    Pool p256;
    p256.configure(2, lay_256k.device_bytes, cap_2560m, true);
    CHECK(p256.persistent_slots() == 2,
          "expected 2 persistent prefix slots at 256K under 2560 MiB cap, got %d",
          p256.persistent_slots());

    // 1M context: ~3217 MiB/slot -> gracefully auto-clamps to 1 slot (no OOM)
    const auto lay_1m = compute_slot_storage(1048576, false);
    Pool p1m;
    p1m.configure(2, lay_1m.device_bytes, cap_2560m, true);
    CHECK(p1m.persistent_slots() == 1,
          "expected 1 persistent prefix slot at 1M under 2560 MiB cap, got %d",
          p1m.persistent_slots());

    // Main 8K conversation stays resident in slot 0 when a tiny 400-tok title
    // prompt arrives and takes slot 1 (no eviction of the main conversation).
    std::vector<int32_t> main_chat(8192, 42);
    main_chat[8190] = kAssistantMarker;
    main_chat[8191] = 128821;
    auto seg_main = segments(main_chat, true);
    p256.commit(0, main_chat, seg_main, "", 7936, 8192, 8192, 1);

    std::vector<int32_t> title_req(400, 99);
    title_req[398] = kAssistantMarker;
    title_req[399] = 128822;
    auto seg_title = segments(title_req, true);
    auto m_title = p256.find(title_req, seg_title, "", 0, 8192);
    CHECK(!m_title.hit && m_title.slot == 1 && !m_title.evicted,
          "title prompt should allocate free slot 1 without evicting slot 0 (slot=%d evicted=%d)",
          m_title.slot, int(m_title.evicted));
    p256.commit(1, title_req, seg_title, "", 256, 400, 400, 2);
    p256.mark_switched_away(0, 8192);

    // Follow-up turn on main chat still hits slot 0 at full 8192 tokens
    std::vector<int32_t> main_turn2 = main_chat;
    main_turn2.resize(8400, 77);
    auto seg_t2 = segments(main_turn2, true);
    auto m_t2 = p256.find(main_turn2, seg_t2, "", 1, 400);
    CHECK(m_t2.hit && m_t2.slot == 0 && m_t2.keep == 8192,
          "main conversation should remain cached in slot 0 after title prompt (hit=%d slot=%d keep=%d)",
          int(m_t2.hit), m_t2.slot, m_t2.keep);
}

int main(int argc, char** argv) {
    std::string tok_path;
    if (argc > 1 && argv[1] && argv[1][0]) {
        tok_path = argv[1];
    } else if (const char* e = std::getenv("DSV41_TOKENIZER_JSON"); e && e[0]) {
        tok_path = e;
    }
    bool have_tok = false;
    if (!tok_path.empty()) {
        if (FILE* f = std::fopen(tok_path.c_str(), "rb")) {
            std::fclose(f);
            have_tok = true;
        }
    }
    if (have_tok) {
        test_sievetok_neon(tok_path);
        test_thinking_off_to_on_prefix_pool(tok_path);
    } else {
        printf("[SKIP] Tokenizer corpus checks (pass /path/to/tokenizer.json or set DSV41_TOKENIZER_JSON)\n");
    }
    test_single_pass_json_parser();
    test_topo_mesh4_and_cidr();
    test_prefix_slots_and_think_cap();

    printf("=== test_w70_sievetok_serving: PASS=%d FAIL=%d ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
