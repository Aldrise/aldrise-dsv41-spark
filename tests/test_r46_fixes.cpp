// Wave 35 (r46) surgical-fix unit tests (CPU only):
//  1. UTF-8 safe JSON escaping for logprobs.tokens (lone 0xE2/0x80/0xFF)
//  2. B=4 -> B=1 remaining-budget exactness (output_count == 400 exactly)
//  3. Staggered C4 smooth interleaving: max inter-token visible gap <= 0.70 s
#include "v2_batch_scheduler.h"
#include "v2_json_utf8.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace aldrise_dsv41;
using namespace aldrise_dsv41::batch;

static int g_checks = 0, g_failures = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { ++g_failures; \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)
#define CHECK_EQ(a, b) do { ++g_checks; auto va=(a); auto vb=(b); if (!(va==vb)) { ++g_failures; \
    std::fprintf(stderr, "FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__, __LINE__, #a, #b, \
                 (long long)va, (long long)vb); } } while (0)

// ---------------------------------------------------------------------------
// 1. UTF-8 JSON escaping
// ---------------------------------------------------------------------------
static bool valid_utf8(const std::string& s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        const unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { ++i; continue; }
        size_t len = 0;
        if (c >= 0xC2 && c <= 0xDF) len = 2;
        else if (c >= 0xE0 && c <= 0xEF) len = 3;
        else if (c >= 0xF0 && c <= 0xF4) len = 4;
        else return false;
        if (i + len > n) return false;
        const unsigned char c1 = (unsigned char)s[i + 1];
        if (len == 2) {
            if (!(c1 >= 0x80 && c1 <= 0xBF)) return false;
        } else if (len == 3) {
            const unsigned char c2 = (unsigned char)s[i + 2];
            bool c1ok = (c1 >= 0x80 && c1 <= 0xBF);
            if (c == 0xE0) c1ok = (c1 >= 0xA0 && c1 <= 0xBF);
            else if (c == 0xED) c1ok = (c1 >= 0x80 && c1 <= 0x9F);
            if (!c1ok || !(c2 >= 0x80 && c2 <= 0xBF)) return false;
        } else {
            const unsigned char c2 = (unsigned char)s[i + 2];
            const unsigned char c3 = (unsigned char)s[i + 3];
            bool c1ok = (c1 >= 0x80 && c1 <= 0xBF);
            if (c == 0xF0) c1ok = (c1 >= 0x90 && c1 <= 0xBF);
            else if (c == 0xF4) c1ok = (c1 >= 0x80 && c1 <= 0x8F);
            if (!c1ok || !(c2 >= 0x80 && c2 <= 0xBF) || !(c3 >= 0x80 && c3 <= 0xBF)) return false;
        }
        i += len;
    }
    return true;
}

static void test_utf8_json() {
    // Lone continuation/lead/invalid bytes >= 0x80.
    CHECK(json_escape_utf8_safe(std::string(1, '\xE2')) == std::string("\\uFFFD"));
    CHECK(json_escape_utf8_safe(std::string(1, '\x80')) == std::string("\\uFFFD"));
    CHECK(json_escape_utf8_safe(std::string(1, '\xFF')) == std::string("\\uFFFD"));
    // Truncated multi-byte sequence: each invalid byte replaced (valid UTF-8).
    const std::string trunc = std::string("\xE2\x82", 2);
    const std::string et = json_escape_utf8_safe(trunc);
    CHECK(valid_utf8(et));
    CHECK(et.find("\\uFFFD") != std::string::npos);
    CHECK(et.find('\xE2') == std::string::npos);
    // Mixed valid ASCII/UTF-8 + lone bytes + JSON special chars.
    std::string mixed = "tok:";
    mixed.push_back('"');
    mixed += "caf\xC3\xA9";                     // valid 2-byte
    mixed += "\xE2\x82\xAC";                     // valid 3-byte euro
    mixed += "\xF0\x9F\x98\x80";                 // valid 4-byte emoji
    mixed.push_back('\xE2');                     // lone 3-byte lead
    mixed.push_back('\x80');                     // lone continuation
    mixed.push_back('\xFF');                     // invalid byte
    mixed += "\\\n";
    const std::string e = json_escape_utf8_safe(mixed);
    CHECK(valid_utf8(e));
    CHECK(e.find("caf\xC3\xA9") != std::string::npos);
    CHECK(e.find("\xE2\x82\xAC") != std::string::npos);
    CHECK(e.find("\xF0\x9F\x98\x80") != std::string::npos);
    CHECK(e.find("\\\"") != std::string::npos);
    CHECK(e.find("\\\\") != std::string::npos);
    CHECK(e.find("\\n") != std::string::npos);
    size_t repl = 0, pos = 0;
    while ((pos = e.find("\\uFFFD", pos)) != std::string::npos) { ++repl; pos += 6; }
    CHECK_EQ(repl, size_t(3));
    // Token array JSON wrapper stays valid UTF-8.
    std::string json = "\"tokens\":[\"";
    json += json_escape_utf8_safe(std::string(1, '\xE2'));
    json += "\",\"";
    json += json_escape_utf8_safe(std::string(1, '\x80'));
    json += "\",\"";
    json += json_escape_utf8_safe(std::string(1, '\xFF'));
    json += "\"]";
    CHECK(valid_utf8(json));
    CHECK(json.find("\"tokens\"") != std::string::npos);
    std::printf("PASS BUG1 UTF-8 safe logprobs.tokens escaping\n");
}

// ---------------------------------------------------------------------------
// 2. BUG 3: B=4 -> B=1 transition exact max_tokens budget
// ---------------------------------------------------------------------------
// Mirror decode_loop's emission loop + batch_single_token_cb guard.
static int simulate_single_stream_decode(Request& req, bool skip_first) {
    const int budget = single_stream_budget(req.cfg.max_tokens, req.output_count, skip_first);
    if (budget <= 0) return 0;
    int internal_count = 0; // decode_loop output_count starts at 0 (anchor not pre-emitted flag)
    bool skip_preemitted = skip_first;
    int calls = 0;
    while (internal_count < budget) {
        const int32_t tok = 4242 + internal_count;
        if (skip_preemitted) {
            skip_preemitted = false;
        } else {
            // batch_single_token_cb guard: never exceed cfg.max_tokens.
            if (req.output_count < req.cfg.max_tokens) {
                req.push_token(tok, 1000 + internal_count);
                req.output_count++;
                req.metrics.output_tokens = req.output_count;
            }
        }
        ++internal_count;
        ++calls;
    }
    return calls;
}

static void test_single_stream_budget() {
    {
        // B=4 -> B=1 at output_count = 385 / 400 (anchor already emitted).
        auto req = std::make_shared<Request>();
        req->cfg.max_tokens = 400;
        req->output_count = 385;
        req->prompt_ids.assign(64, 7);
        CHECK_EQ(single_stream_budget(400, 385, true), 16); // 15 remaining + skipped anchor
        const int calls = simulate_single_stream_decode(*req, true);
        CHECK_EQ(calls, 16);
        CHECK_EQ(req->output_count, 400);
        CHECK_EQ(req->emitted_tokens.size(), size_t(15));
    }
    {
        // Resumed paused anchor not emitted (skip_first=false).
        auto req = std::make_shared<Request>();
        req->cfg.max_tokens = 400;
        req->output_count = 390;
        CHECK_EQ(single_stream_budget(400, 390, false), 10);
        simulate_single_stream_decode(*req, false);
        CHECK_EQ(req->output_count, 400);
    }
    {
        // Already at budget: remaining <= 0 -> retire immediately.
        auto req = std::make_shared<Request>();
        req->cfg.max_tokens = 400;
        req->output_count = 400;
        CHECK_EQ(single_stream_budget(400, 400, true), 0);
        const int calls = simulate_single_stream_decode(*req, true);
        CHECK_EQ(calls, 0);
        CHECK_EQ(req->output_count, 400);
    }
    {
        // Guard: callback can never push past max_tokens.
        auto req = std::make_shared<Request>();
        req->cfg.max_tokens = 400;
        req->output_count = 399;
        simulate_single_stream_decode(*req, false);
        CHECK_EQ(req->output_count, 400);
        CHECK_EQ(req->emitted_tokens.size(), size_t(1));
    }
    std::printf("PASS BUG3 B=4->B=1 budget exactness (400/400)\n");
}

// ---------------------------------------------------------------------------
// 3. BUG 4.2: staggered C4 smooth interleaving simulation
// ---------------------------------------------------------------------------
static RequestPtr make_request(uint64_t id, int prompt_len, int max_tokens, int64_t arrival_ms) {
    auto r = std::make_shared<Request>();
    r->id = id;
    r->cfg.max_tokens = max_tokens;
    r->cfg.ignore_eos = true;
    r->cfg.eos_token_id = 1;
    r->cfg.temperature = 0.0f;
    r->cfg.seed = 0x5000 + id;
    r->cfg.use_dspark = true;
    r->cfg.use_dual_sam = true;
    r->cfg.adaptive_draft = true;
    r->cfg.min_draft = 1;
    r->cfg.max_draft = 12;
    r->cfg.prefix_cache = true;
    r->prompt_ids.resize(size_t(prompt_len));
    for (int i = 0; i < prompt_len; ++i)
        r->prompt_ids[size_t(i)] = 1000 + ((i * 131 + int(id) * 977) % 120000);
    r->prompt_len = prompt_len;
    r->enqueue_ms = arrival_ms;
    return r;
}

static int32_t sim_tok(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t x = a * 0x9E3779B97F4A7C15ull ^ b * 0xBF58476D1CE4E5B9ull ^
                 c * 0x94D049BB133111EBull;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return int32_t(x % 120000u) + 100;
}

static int deterministic_accept_count(uint64_t seed, int bank, int round, int valid, double p) {
    if (valid <= 0) return 0;
    uint64_t x = seed ^ (uint64_t(bank + 1) * 0x9E3779B97F4A7C15ull) ^
                 (uint64_t(round + 1) * 0xA24BAED4963EE407ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    const double u = double(x % 100000u) / 100000.0;
    int acc = 0; double prob = p;
    for (int j = 1; j <= valid; ++j) { if (u < prob) acc = j; else break; prob *= p; }
    return acc;
}

struct C4Result {
    int64_t wall_ms = 0;
    int64_t max_inter_gap_ms = 0;
    int64_t max_first_ms = 0;
    int prefills = 0, batch_rounds = 0, single_rounds = 0;
    std::vector<RequestPtr> reqs;
};

static C4Result run_c4() {
    SchedulerConfig cfg;
    cfg.prefill_chunk_rows = kMaxPromptChunk;
    cfg.interleave_chunk_rows = batch_interleave_chunk_default();
    cfg.single_stream_fast_path = true;
    BatchScheduler sched(cfg);
    RequestQueue queue;
    struct Arrival { int64_t t; RequestPtr r; };
    std::vector<Arrival> arrivals;
    C4Result res;
    for (int i = 0; i < 4; ++i) {
        auto r = make_request(200 + i, 16384, 400, i * 1000);
        arrivals.push_back({i * 1000, r});
        res.reqs.push_back(r);
    }
    const double prefill_ms_16k = 850.0;
    const double single_tok_ms = 10.5;
    const double batch_base_ms = 22.0;
    const double batch_row_ms = 1.0;
    const double draft_ms_slot = 1.5;
    const double accept_p = 0.80;
    size_t next = 0;
    int64_t now = 0;
    uint32_t epoch = 1;
    int finished = 0;
    for (int iter = 0; iter < 2000000 && finished < 4; ++iter) {
        while (next < arrivals.size() && arrivals[next].t <= now) {
            arrivals[next].r->enqueue_ms = arrivals[next].t;
            arrivals[next].r->admit_ms = 0;
            queue.push(arrivals[next].r);
            ++next;
        }
        if (sched.active_count() == 0 && queue.empty()) {
            if (next < arrivals.size()) { now = std::max(now, arrivals[next].t); continue; }
            break;
        }
        RoundDecision d = sched.next_round(&queue, epoch++, now);
        if (d.kind == RoundDecision::kIdle) {
            if (next < arrivals.size()) now = std::max(now, arrivals[next].t);
            else break;
            continue;
        }
        if (d.kind == RoundDecision::kAdmitChunk) {
            SlotState& s = sched.slot(d.bank);
            Request& req = *s.req;
            now += int64_t(std::llround(double(d.chunk_rows) * prefill_ms_16k / 16384.0));
            res.prefills++;
            const int32_t anchor = sim_tok(req.cfg.seed, uint64_t(req.id),
                                           uint64_t(req.prompt_len) + 11);
            bool retired = false; std::string reason;
            sched.on_prefill_chunk_done(d.bank, d.chunk_rows, anchor, now, retired, reason);
            if (retired) { /* counted at loop top */ }
            continue;
        }
        if (d.kind == RoundDecision::kSingleStreamDecode) {
            res.single_rounds++;
            SlotState& s = sched.slot(d.bank);
            Request& req = *s.req;
            int emitted = 0;
            int32_t last_tok = req.anchor;
            while (req.output_count < req.cfg.max_tokens && !req.is_finished()) {
                const int64_t next_t = now + int64_t(std::llround(single_tok_ms));
                if (next < arrivals.size() && arrivals[next].t < next_t) {
                    now = arrivals[next].t;
                    break;
                }
                now = next_t;
                const int32_t tok = sim_tok(req.cfg.seed, uint64_t(req.id),
                                            uint64_t(req.output_count) + 5);
                req.push_token(tok, now);
                req.output_count++;
                emitted++;
                last_tok = tok;
            }
            const bool fin = req.output_count >= req.cfg.max_tokens;
            if (emitted > 0 || fin) {
                sched.record_single_stream_progress(d.bank, emitted, s.pos + emitted,
                                                    last_tok, fin, now);
            }
            continue;
        }
        CHECK(d.kind == RoundDecision::kBatchDecode);
        const BatchDecodePlan& plan = d.plan;
        res.batch_rounds++;
        now += int64_t(std::llround(draft_ms_slot * double(plan.n_slots) +
                                    batch_base_ms + batch_row_ms * double(plan.total_rows)));
        std::vector<std::array<int32_t, kMaxDraftPerSlot>> drafts(size_t(plan.n_slots));
        for (int i = 0; i < plan.n_slots; ++i) {
            drafts[size_t(i)].fill(0);
            const SlotDecodePlan& sp = plan.slots[size_t(i)];
            for (int j = 0; j < sp.rows - 1; ++j)
                drafts[size_t(i)][size_t(j)] = sim_draft_token(sp.seed, sp.bank,
                                                                sp.req ? sp.req->rounds : 0, j);
        }
        BatchStepCmd dcmd = sched.build_decode_cmd(const_cast<BatchDecodePlan&>(plan),
                                                   epoch++, drafts);
        std::vector<int32_t> top1(size_t(plan.total_rows), 0);
        for (int i = 0; i < plan.n_slots; ++i) {
            const SlotDecodePlan& sp = plan.slots[size_t(i)];
            const int rnd = sp.req ? sp.req->rounds : 0;
            const int valid = std::min(sp.valid_drafts, dcmd.slots[i].valid_drafts);
            const int acc = deterministic_accept_count(sp.seed, sp.bank, rnd, valid, accept_p);
            const int off = sp.row_offset;
            for (int r = 0; r < sp.rows; ++r) {
                if (r < acc) top1[size_t(off + r)] = dcmd.slots[i].draft_tokens[r];
                else top1[size_t(off + r)] = sim_tok(sp.seed, uint64_t(sp.bank),
                                                     uint64_t(rnd * 32 + r + 900));
            }
        }
        auto outcomes = sched.verify_decode_plan(plan, top1);
        sched.apply_decode_outcomes(plan, outcomes, now);
        finished = 0;
        for (const auto& r : res.reqs) if (r->is_finished()) ++finished;
    }
    for (const auto& r : res.reqs) {
        if (!r->is_finished()) r->finish("stop", false, now);
        res.wall_ms = std::max(res.wall_ms, r->finish_ms);
    }
    GapStats g = compute_gap_stats(res.reqs);
    res.max_inter_gap_ms = g.max_inter_token_gap_ms;
    res.max_first_ms = g.max_first_token_ms;
    return res;
}

static void test_c4_interleaving() {
    C4Result r = run_c4();
    std::printf("[C4 sim] wall=%.3f s max_inter_token_gap=%lld ms max_first=%lld ms "
                "prefills=%d batch_rounds=%d single_rounds=%d\n",
                double(r.wall_ms) / 1000.0, (long long)r.max_inter_gap_ms,
                (long long)r.max_first_ms, r.prefills, r.batch_rounds, r.single_rounds);
    CHECK(r.prefills >= 4);
    for (const auto& q : r.reqs) {
        CHECK_EQ(q->output_count, 400);
        CHECK(q->is_finished());
    }
    CHECK(r.max_inter_gap_ms <= 700);
    CHECK(r.wall_ms <= 13500);
    CHECK(r.batch_rounds > 0);
    std::printf("PASS BUG4.2 C4 smooth interleaving (max inter-token gap %lld ms <= 700 ms)\n",
                (long long)r.max_inter_gap_ms);
}

int main() {
    test_utf8_json();
    test_single_stream_budget();
    test_c4_interleaving();
    std::printf("r46 fixes: checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
