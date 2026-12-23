#if !defined(__CUDACC__)
#include <cstdint>
#include <cstring>
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }
static inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t sel = (s >> (4 * i)) & 7u;
        uint32_t byte = (sel < 4) ? ((a >> (8 * sel)) & 0xffu) : ((b >> (8 * (sel - 4))) & 0xffu);
        r |= byte << (8 * i);
    }
    return r;
}
#endif

#include "dsv41_aldrise.cuh"
#define ALDRISE_DSV41_BPE_CLASS_PROVIDED
#include "neon_bpe_dsv41.hpp"
#include "v2_json_utf8.h"
#include "v2_chat_template.h"
#undef ALDRISE_DSV41_BPE_CLASS_PROVIDED

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <fcntl.h>
#include <chrono>
#include <cmath>
#include <csignal>
#include <sys/random.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <sched.h>
#include <pthread.h>

namespace aldrise_dsv41 {

// ============================================================================
// Environment helpers (JSON parsing unified on serving::JsonVal — single pass!)
// ============================================================================
namespace {

static float default_request_temperature() {
    static const float v = []() {
        const char* e = std::getenv("DSV41_DEFAULT_TEMPERATURE");
        if (!e || !*e) return 0.0f;
        float x = std::strtof(e, nullptr);
        return (std::isfinite(x) && x >= 0.0f) ? x : 0.0f;
    }();
    return v;
}

static float forced_request_temperature() {
    static const float v = []() {
        const char* e = std::getenv("DSV41_FORCE_TEMPERATURE");
        if (!e || !*e) return -1.0f;
        float x = std::strtof(e, nullptr);
        return (std::isfinite(x) && x >= 0.0f) ? x : -1.0f;
    }();
    return v;
}

static serving::ChatRenderOptions default_chat_render_options() {
    serving::ChatRenderOptions opts;
    static const bool stable_prefix = []() {
        const char* e = std::getenv("DSV41_STABLE_THINKING_PREFIX");
        return e && e[0] == '1' && !e[1];
    }();
    opts.stable_thinking_prefix = stable_prefix;
    return opts;
}

// ============================================================================
// Global Prometheus Metrics (Wave 61, Qwen4 V8.2 /metrics parity)
// ============================================================================
struct ServerMetrics {
    std::atomic<uint64_t> prompt_tokens{0};
    std::atomic<uint64_t> generation_tokens{0};
    std::atomic<uint64_t> prefix_queries{0};
    std::atomic<uint64_t> prefix_hits{0};
    std::atomic<uint64_t> draft_steps{0};
    std::atomic<uint64_t> draft_tokens{0};
    std::atomic<uint64_t> accepted_tokens{0};
    std::atomic<uint64_t> sam_hits{0};
    std::atomic<int> active_requests{0};
    std::atomic<int> peak_concurrency{0};
    std::atomic<uint64_t> completed_requests{0};
    std::atomic<uint64_t> batched_requests{0};

    void record(const GenerationMetrics& gm, bool saw_concurrent) {
        if (gm.prompt_tokens > 0) {
            prompt_tokens.fetch_add((uint64_t)gm.prompt_tokens, std::memory_order_relaxed);
            prefix_queries.fetch_add((uint64_t)gm.prompt_tokens, std::memory_order_relaxed);
        }
        if (gm.prefix_cached_tokens > 0)
            prefix_hits.fetch_add((uint64_t)gm.prefix_cached_tokens, std::memory_order_relaxed);
        if (gm.output_tokens > 0)
            generation_tokens.fetch_add((uint64_t)gm.output_tokens, std::memory_order_relaxed);
        if (gm.decode_rounds > 0)
            draft_steps.fetch_add((uint64_t)gm.decode_rounds, std::memory_order_relaxed);
        if (gm.drafted_tokens > 0)
            draft_tokens.fetch_add((uint64_t)gm.drafted_tokens, std::memory_order_relaxed);
        if (gm.accepted_tokens > 0)
            accepted_tokens.fetch_add((uint64_t)gm.accepted_tokens, std::memory_order_relaxed);
        if (gm.sam_hits > 0)
            sam_hits.fetch_add((uint64_t)gm.sam_hits, std::memory_order_relaxed);
        completed_requests.fetch_add(1, std::memory_order_relaxed);
        if (saw_concurrent)
            batched_requests.fetch_add(1, std::memory_order_relaxed);
    }

    serving::PrometheusMetricsSnapshot snapshot(const char* model_name, int max_batch) const {
        serving::PrometheusMetricsSnapshot s;
        s.model_name = model_name ? model_name : "deepseek-v4.1-flash-1214";
        s.prompt_tokens = prompt_tokens.load(std::memory_order_relaxed);
        s.generation_tokens = generation_tokens.load(std::memory_order_relaxed);
        s.prefix_queries = prefix_queries.load(std::memory_order_relaxed);
        s.prefix_hits = prefix_hits.load(std::memory_order_relaxed);
        s.draft_steps = draft_steps.load(std::memory_order_relaxed);
        s.draft_tokens = draft_tokens.load(std::memory_order_relaxed);
        s.accepted_tokens = accepted_tokens.load(std::memory_order_relaxed);
        s.sam_hits = sam_hits.load(std::memory_order_relaxed);
        s.max_batch = max_batch;
        s.active_requests = active_requests.load(std::memory_order_relaxed);
        s.waiting_requests = std::max(0, s.active_requests - max_batch);
        s.peak_concurrency = peak_concurrency.load(std::memory_order_relaxed);
        s.completed_requests = completed_requests.load(std::memory_order_relaxed);
        s.batched_requests = batched_requests.load(std::memory_order_relaxed);
        return s;
    }
};

static ServerMetrics g_metrics;

struct ActiveReqGuard {
    bool saw_concurrent = false;
    ActiveReqGuard() {
        int cur = g_metrics.active_requests.fetch_add(1, std::memory_order_relaxed) + 1;
        saw_concurrent = (cur >= 2);
        int prev = g_metrics.peak_concurrency.load(std::memory_order_relaxed);
        while (cur > prev && !g_metrics.peak_concurrency.compare_exchange_weak(
                                 prev, cur, std::memory_order_relaxed)) {}
    }
    ~ActiveReqGuard() {
        g_metrics.active_requests.fetch_sub(1, std::memory_order_relaxed);
    }
};

static std::atomic<bool> g_http_stop{false};

static void http_signal_handler(int) { g_http_stop.store(true); }

static long long unix_time_now() {
    return (long long)std::time(nullptr);
}

static std::string json_escape(const std::string& s) {
    return aldrise_dsv41::json_escape_utf8_safe(s);
}

static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    bool have_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                const auto now = std::chrono::steady_clock::now();
                if (!have_deadline) {
                    deadline = now + std::chrono::seconds(30);
                    have_deadline = true;
                }
                const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - now).count();
                if (rem_ms > 0) {
                    pollfd pfd{fd, POLLOUT, 0};
                    int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(rem_ms, 5000)));
                    if (pr > 0 && (pfd.revents & POLLOUT) &&
                        !(pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
                        continue;
                    }
                    if (pr == 0) continue;
                }
            }
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
        have_deadline = false;
    }
    return true;
}

static bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

static bool send_json(int fd, int status, const char* status_text, const std::string& body) {
    char hdr[320];
    int n = std::snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 %d %s\r\n"
                          "Content-Type: application/json; charset=utf-8\r\n"
                          "Content-Length: %zu\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "Connection: close\r\n\r\n",
                          status, status_text, body.size());
    if (n <= 0) return false;
    return send_all(fd, hdr, (size_t)n) && send_str(fd, body);
}

static bool send_text(int fd, int status, const char* status_text, const char* content_type,
                      const std::string& body) {
    char hdr[320];
    int n = std::snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 %d %s\r\n"
                          "Content-Type: %s\r\n"
                          "Content-Length: %zu\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "Connection: close\r\n\r\n",
                          status, status_text, content_type, body.size());
    if (n <= 0) return false;
    return send_all(fd, hdr, (size_t)n) && send_str(fd, body);
}

static bool send_sse_headers(int fd) {
    const char* hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache, no-transform\r\n"
        "X-Accel-Buffering: no\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n\r\n";
    return send_str(fd, hdr);
}

static bool send_sse_chunk(int fd, const char* data, size_t len) {
    if (len == 0) return true;
    char hdr[32];
    int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", len);
    if (n <= 0) return false;
    std::string frame;
    frame.reserve((size_t)n + len + 2);
    frame.append(hdr, (size_t)n);
    frame.append(data, len);
    frame.append("\r\n", 2);
    return send_all(fd, frame.data(), frame.size());
}

static bool send_sse_chunk(int fd, const std::string& s) {
    return send_sse_chunk(fd, s.data(), s.size());
}

static bool send_sse_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

static std::string lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    std::string query;
};

static bool parse_http_request(int fd, HttpRequest& req) {
    std::string buf;
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20)) return false;
    }
    std::string head = buf.substr(0, hdr_end);
    std::string body = buf.substr(hdr_end + 4);

    size_t line_end = head.find("\r\n");
    std::string req_line = head.substr(0, line_end == std::string::npos ? head.size() : line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    size_t sp2 = req_line.find(' ', sp1 + 1);
    std::string target = req_line.substr(sp1 + 1, sp2 == std::string::npos ? std::string::npos : sp2 - sp1 - 1);
    size_t qpos = target.find('?');
    if (qpos == std::string::npos) {
        req.path = target;
        req.query.clear();
    } else {
        req.path = target.substr(0, qpos);
        req.query = target.substr(qpos + 1);
    }

    size_t content_length = 0;
    bool expect_100 = false;
    bool is_chunked = false;
    size_t pos = (line_end == std::string::npos) ? head.size() : line_end + 2;
    while (pos < head.size()) {
        size_t next = head.find("\r\n", pos);
        std::string line = head.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string key = lower_ascii(line.substr(0, colon));
            std::string val = line.substr(colon + 1);
            while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
            while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.pop_back();
            if (key == "content-length") {
                content_length = (size_t)std::strtoull(val.c_str(), nullptr, 10);
            } else if (key == "expect") {
                if (lower_ascii(val).find("100-continue") != std::string::npos)
                    expect_100 = true;
            } else if (key == "transfer-encoding") {
                if (lower_ascii(val).find("chunked") != std::string::npos)
                    is_chunked = true;
            }
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }
    // 64 MiB body cap so full 1M-context JSON payloads are never rejected.
    constexpr size_t kMaxBody = 64u << 20;
    if (!is_chunked && content_length > kMaxBody) return false;

    if (expect_100 && (is_chunked ? body.empty() : body.size() < content_length)) {
        if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25)) return false;
    }

    if (is_chunked) {
        std::string decoded;
        size_t cursor = 0;
        auto recv_more = [&]() -> bool {
            if (cursor > 65536) {
                body.erase(0, cursor);
                cursor = 0;
            }
            while (true) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (n == 0) return false;
                body.append(tmp, (size_t)n);
                return true;
            }
        };
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = body.find("\r\n", cursor)) == std::string::npos) {
                if (body.size() - cursor > 1024) return false;
                if (!recv_more()) return false;
            }
            std::string sz_line = body.substr(cursor, crlf - cursor);
            cursor = crlf + 2;
            size_t semi = sz_line.find(';');
            if (semi != std::string::npos) sz_line.resize(semi);
            while (!sz_line.empty() && (sz_line.front() == ' ' || sz_line.front() == '\t')) sz_line.erase(sz_line.begin());
            while (!sz_line.empty() && (sz_line.back() == ' ' || sz_line.back() == '\t')) sz_line.pop_back();
            if (sz_line.empty()) return false;
            char* endp = nullptr;
            unsigned long long chunk_len = std::strtoull(sz_line.c_str(), &endp, 16);
            if (endp != sz_line.c_str() + sz_line.size()) return false;
            if (chunk_len == 0) {
                // Consume optional trailer headers terminated by CRLF
                while (true) {
                    size_t tcrlf = std::string::npos;
                    while ((tcrlf = body.find("\r\n", cursor)) == std::string::npos) {
                        if (body.size() - cursor > 65536) return false;
                        if (!recv_more()) return false;
                    }
                    if (tcrlf == cursor) {
                        cursor = tcrlf + 2;
                        break;
                    }
                    cursor = tcrlf + 2;
                }
                break;
            }
            if (chunk_len > kMaxBody || decoded.size() + (size_t)chunk_len > kMaxBody) return false;
            while (body.size() - cursor < (size_t)chunk_len + 2) {
                if (!recv_more()) return false;
            }
            decoded.append(body.data() + cursor, (size_t)chunk_len);
            cursor += (size_t)chunk_len;
            if (body[cursor] != '\r' || body[cursor + 1] != '\n') return false;
            cursor += 2;
        }
        req.body = std::move(decoded);
        return true;
    }

    while (body.size() < content_length) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        body.append(tmp, (size_t)n);
    }
    if (body.size() > content_length) body.resize(content_length);
    req.body = std::move(body);
    return true;
}

static size_t valid_utf8_prefix(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char b = (unsigned char)s[i];
        size_t need = 1;
        if (b < 0x80) need = 1;
        else if ((b & 0xE0) == 0xC0) need = 2;
        else if ((b & 0xF0) == 0xE0) need = 3;
        else if ((b & 0xF8) == 0xF0) need = 4;
        else { need = 1; }
        if (i + need > s.size()) break;
        i += need;
    }
    return i;
}

static int apply_think_budget_cap(int req_cap, bool starts_in_think, int max_tokens) {
    const auto& cfg = dsv41_think_guard_env_cfg();
    int cap = req_cap;
    if (starts_in_think && cfg.max_think_toks > 0) {
        if (cap <= 0 || cfg.max_think_toks < cap) cap = cfg.max_think_toks;
    }
    if (cfg.budget_cap && starts_in_think && max_tokens >= 2048) {
        const int bcap = (max_tokens >= 4096) ? (max_tokens / 2) : (max_tokens * 3 / 4);
        if (cap <= 0 || bcap < cap) cap = bcap;
    }
    return cap;
}

static bool req_log_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DSV41_REQ_LOG");
        return !e || (std::strcmp(e, "0") != 0 && std::atoi(e) != 0);
    }();
    return on;
}

static void log_req_start(const std::string& id, const char* path, bool stream,
                          int ptok, int max_tok, float temp, bool tools,
                          bool think, int think_cap) {
    if (!req_log_enabled()) return;
    std::fprintf(stderr,
                 "[dsv41-req] id=%s path=%s stream=%d ptok=%d max_tok=%d T=%.2f tools=%d think=%d think_cap=%d\n",
                 id.c_str(), path, (int)stream, ptok, max_tok, temp, (int)tools, (int)think, think_cap);
    std::fflush(stderr);
}

static void log_req_done(const std::string& id, const char* fin, const GenerationMetrics& gm,
                         double ttft_ms = -1.0) {
    if (!req_log_enabled()) return;
    const double tps = gm.decode_ms > 1e-6 ? (gm.output_tokens * 1000.0 / gm.decode_ms) : 0.0;
    if (ttft_ms >= 0.0) {
        std::fprintf(stderr,
                     "[dsv41-done] id=%s fin=%s ptok=%d cached=%d ctok=%d tok_ms=%.1f pf=%.1fms ttft=%.1fms dec=%.1fms tok/s=%.1f\n",
                     id.c_str(), fin ? fin : "done", gm.prompt_tokens, gm.prefix_cached_tokens,
                     gm.output_tokens, gm.tokenize_ms, gm.prefill_ms, ttft_ms, gm.decode_ms, tps);
    } else {
        std::fprintf(stderr,
                     "[dsv41-done] id=%s fin=%s ptok=%d cached=%d ctok=%d tok_ms=%.1f pf=%.1fms dec=%.1fms tok/s=%.1f\n",
                     id.c_str(), fin ? fin : "done", gm.prompt_tokens, gm.prefix_cached_tokens,
                     gm.output_tokens, gm.tokenize_ms, gm.prefill_ms, gm.decode_ms, tps);
    }
    std::fflush(stderr);
}

static std::string timings_json(const aldrise_dsv41::GenerationMetrics& m) {
    double prefill_tok_s = m.prefill_ms > 1e-6 ? ((m.prompt_tokens - m.prefix_cached_tokens) * 1000.0 / m.prefill_ms) : 0.0;
    double decode_tok_s = m.decode_ms > 1e-6 ? (m.output_tokens * 1000.0 / m.decode_ms) : 0.0;
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "\"timings\":{\"prefill_ms\":%.3f,\"decode_ms\":%.3f,"
                  "\"prefix_cached_tokens\":%d,\"tokenize_ms\":%.3f,\"cache_prepare_ms\":%.3f,"
                  "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,"
                  "\"draft_steps\":%d,\"accepted_tokens\":%d,\"sam_hits\":%d,"
                  "\"drafted_tokens\":%d,\"verify_ms\":%.3f,\"draft_ms\":%.3f,\"pruned_rows\":%d,\"fork_rows\":%d,\"fork_accepts\":%d}",
                  m.prefill_ms, m.decode_ms, m.prefix_cached_tokens, m.tokenize_ms, m.cache_prepare_ms,
                  prefill_tok_s, decode_tok_s,
                  m.decode_rounds, m.accepted_tokens, m.sam_hits,
                  m.drafted_tokens, m.verify_ms, m.draft_ms, m.pruned_rows, m.fork_rows, m.fork_accepts);
    return std::string(buf);
}

static std::string format_first_lp_json(const FirstTokenLogprobs& lp, const BpeTokenizer& tok) {
    std::vector<std::pair<std::string, float>> top;
    top.reserve(lp.num_top > 0 ? (size_t)lp.num_top : 0);
    for (int i = 0; i < lp.num_top && i < 20; ++i) {
        top.emplace_back(tok.decode_token(lp.top_ids[i]), lp.top_logprobs[i]);
    }
    return serving::format_chat_first_token_logprobs_json(
        tok.decode_token(lp.chosen_id), lp.chosen_logprob, top);
}

// ============================================================================
// Unified OpenAI + Anthropic Streaming Context
// ============================================================================
struct SseContext {
    int fd = -1;
    bool chat = false;
    bool anthropic = false;
    bool ok = true;
    bool got_first = false;
    bool include_usage = true;
    bool starts_in_think = false;
    bool has_tools = false;
    bool has_stops = false;
    bool stopped_by_seq = false;
    bool saw_tool_calls = false;
    std::string matched_stop;
    std::string id;
    std::string model;
    long long created = 0;
    const BpeTokenizer* tok = nullptr;
    std::string pending;
    std::chrono::steady_clock::time_point req_start{};
    bool has_first_wire = false;
    double first_wire_ttft_ms = -1.0;

    // Optional first-token chat logprobs (Wave 61-B)
    const FirstTokenLogprobs* first_lp = nullptr;
    bool first_lp_emitted = false;

    // Incremental filters (Wave 61-A)
    std::unique_ptr<serving::ThinkStreamSplitter> think_split;
    std::unique_ptr<serving::StopSequenceFilter> stop_filter;
    std::unique_ptr<serving::DsmlToolStreamFilter> dsml_filter;
    std::unique_ptr<serving::AnthropicSseWriter> anth_writer;
};

static bool client_gone(void* user) {
    auto& ctx = *static_cast<SseContext*>(user);
    if (!ctx.ok || ctx.stopped_by_seq || g_http_stop.load()) return true;
    pollfd pfd{ctx.fd, POLLRDHUP, 0};
    int n = ::poll(&pfd, 1, 0);
    if ((n < 0 && errno != EINTR) || (pfd.revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)))
        ctx.ok = false;
    return !ctx.ok;
}

static bool sse_emit_openai_chunk(SseContext& ctx,
                                  const std::string& text,
                                  bool is_reasoning,
                                  const std::string* raw_tool_calls_delta_json,
                                  const char* finish_reason,
                                  const aldrise_dsv41::GenerationMetrics* metrics) {
    if (!ctx.ok) return false;
    std::string lp_json;
    if (ctx.chat && ctx.first_lp && ctx.first_lp->valid && !ctx.first_lp_emitted) {
        lp_json = format_first_lp_json(*ctx.first_lp, *ctx.tok);
        ctx.first_lp_emitted = true;
    }

    std::string obj;
    obj.reserve(text.size() + lp_json.size() + (raw_tool_calls_delta_json ? raw_tool_calls_delta_json->size() : 0) + 320);
    obj += "data: {\"id\":\"";
    obj += json_escape(ctx.id);
    obj += "\",\"object\":\"";
    obj += ctx.chat ? "chat.completion.chunk" : "text_completion";
    obj += "\",\"created\":";
    obj += std::to_string(ctx.created);
    obj += ",\"model\":\"";
    obj += json_escape(ctx.model);
    obj += "\",\"choices\":[{";
    if (ctx.chat && finish_reason && !raw_tool_calls_delta_json) {
        obj += "\"index\":0,\"delta\":{},";
    } else if (ctx.chat) {
        obj += "\"index\":0,\"delta\":{";
        bool need_comma = false;
        if (!ctx.got_first) {
            obj += "\"role\":\"assistant\"";
            ctx.got_first = true;
            need_comma = true;
        }
        if (raw_tool_calls_delta_json) {
            if (need_comma) obj.push_back(',');
            obj += "\"tool_calls\":";
            obj += *raw_tool_calls_delta_json;
            need_comma = true;
        } else if (is_reasoning) {
            if (need_comma) obj.push_back(',');
            obj += "\"reasoning_content\":\"";
            obj += json_escape(text);
            obj.push_back('"');
            need_comma = true;
        } else if (!text.empty() || !finish_reason) {
            if (need_comma) obj.push_back(',');
            obj += "\"content\":\"";
            obj += json_escape(text);
            obj.push_back('"');
            need_comma = true;
        }
        obj += "},";
    } else {
        obj += "\"index\":0,\"text\":\"";
        obj += json_escape(text);
        obj += "\",";
    }
    if (!lp_json.empty()) {
        obj += "\"logprobs\":";
        obj += lp_json;
        obj.push_back(',');
    }
    obj += "\"finish_reason\":";
    if (finish_reason) {
        obj.push_back('"');
        obj += finish_reason;
        obj.push_back('"');
    } else {
        obj += "null";
    }
    if (finish_reason && metrics && ctx.include_usage) {
        obj += "}],\"usage\":{\"prompt_tokens\":";
        obj += std::to_string(metrics->prompt_tokens);
        obj += ",\"completion_tokens\":";
        obj += std::to_string(metrics->output_tokens);
        obj += ",\"total_tokens\":";
        obj += std::to_string(metrics->prompt_tokens + metrics->output_tokens);
        obj += ",\"prompt_tokens_details\":{\"cached_tokens\":";
        obj += std::to_string(metrics->prefix_cached_tokens);
        obj += "}},";
        obj += timings_json(*metrics);
        obj += "}\n\n";
    } else {
        obj += "}]}\n\n";
    }
    ctx.ok = send_sse_chunk(ctx.fd, obj);
    if (ctx.ok && !ctx.has_first_wire && !finish_reason) {
        ctx.has_first_wire = true;
        ctx.first_wire_ttft_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ctx.req_start).count();
    }
    return ctx.ok;
}

static void sse_emit_dsml_events(SseContext& ctx, const std::vector<serving::DsmlStreamEvent>& evs) {
    for (const auto& ev : evs) {
        if (!ctx.ok) break;
        if (ev.kind == serving::DsmlStreamEvent::Kind::Text) {
            if (ev.text.empty()) continue;
            if (ctx.anthropic && ctx.anth_writer) {
                std::string s = ctx.anth_writer->emit_text_delta(ev.text);
                if (!s.empty()) {
                    ctx.ok = send_sse_chunk(ctx.fd, s);
                    if (ctx.ok && !ctx.has_first_wire) {
                        ctx.has_first_wire = true;
                        ctx.first_wire_ttft_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ctx.req_start).count();
                    }
                }
            } else {
                sse_emit_openai_chunk(ctx, ev.text, false, nullptr, nullptr, nullptr);
            }
        } else if (ev.kind == serving::DsmlStreamEvent::Kind::ToolStart) {
            ctx.saw_tool_calls = true;
            if (ctx.anthropic && ctx.anth_writer) {
                std::string s = ctx.anth_writer->emit_tool_use_start(ev.id, ev.name);
                if (!s.empty()) {
                    ctx.ok = send_sse_chunk(ctx.fd, s);
                    if (ctx.ok && !ctx.has_first_wire) {
                        ctx.has_first_wire = true;
                        ctx.first_wire_ttft_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ctx.req_start).count();
                    }
                }
            } else {
                std::string d = serving::format_openai_tool_call_start_delta_json(ev.index, ev.id, ev.name);
                sse_emit_openai_chunk(ctx, "", false, &d, nullptr, nullptr);
            }
        } else if (ev.kind == serving::DsmlStreamEvent::Kind::ToolArgsDelta) {
            if (ev.text.empty()) continue;
            if (ctx.anthropic && ctx.anth_writer) {
                std::string s = ctx.anth_writer->emit_tool_use_input_delta(ev.text);
                if (!s.empty()) ctx.ok = send_sse_chunk(ctx.fd, s);
            } else {
                std::string d = serving::format_openai_tool_call_args_delta_json(ev.index, ev.text);
                sse_emit_openai_chunk(ctx, "", false, &d, nullptr, nullptr);
            }
        } else if (ev.kind == serving::DsmlStreamEvent::Kind::ToolEnd) {
            if (ctx.anthropic && ctx.anth_writer) {
                std::string s = ctx.anth_writer->close_open_block();
                if (!s.empty()) ctx.ok = send_sse_chunk(ctx.fd, s);
            }
        }
    }
}

static void sse_emit_visible_piece(SseContext& ctx, const std::string& vis) {
    if (!ctx.ok || vis.empty()) return;
    std::string safe = vis;
    if (ctx.has_stops && ctx.stop_filter) {
        safe = ctx.stop_filter->feed(vis);
        if (ctx.stop_filter->stopped) {
            ctx.stopped_by_seq = true;
            ctx.matched_stop = ctx.stop_filter->matched_stop;
        }
    }
    if (safe.empty()) return;
    if (ctx.has_tools && ctx.dsml_filter) {
        sse_emit_dsml_events(ctx, ctx.dsml_filter->feed_events(safe));
        return;
    }
    if (ctx.anthropic && ctx.anth_writer) {
        std::string ev = ctx.anth_writer->emit_text_delta(safe);
        if (!ev.empty()) {
            ctx.ok = send_sse_chunk(ctx.fd, ev);
            if (ctx.ok && !ctx.has_first_wire) {
                ctx.has_first_wire = true;
                ctx.first_wire_ttft_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ctx.req_start).count();
            }
        }
    } else {
        sse_emit_openai_chunk(ctx, safe, /*is_reasoning=*/false, nullptr, nullptr, nullptr);
    }
}

static void sse_emit_reasoning_piece(SseContext& ctx, const std::string& piece) {
    if (!ctx.ok || piece.empty()) return;
    if (ctx.anthropic && ctx.anth_writer) {
        std::string ev = ctx.anth_writer->emit_thinking_delta(piece);
        if (!ev.empty()) {
            ctx.ok = send_sse_chunk(ctx.fd, ev);
            if (ctx.ok && !ctx.has_first_wire) {
                ctx.has_first_wire = true;
                ctx.first_wire_ttft_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ctx.req_start).count();
            }
        }
    } else {
        sse_emit_openai_chunk(ctx, piece, /*is_reasoning=*/true, nullptr, nullptr, nullptr);
    }
}

static void sse_feed_utf8_text(SseContext& ctx, const std::string& text) {
    if (!ctx.ok || text.empty() || ctx.stopped_by_seq) return;
    if ((ctx.chat || ctx.anthropic) && ctx.think_split) {
        auto parts = ctx.think_split->feed(text);
        for (const auto& kv : parts) {
            if (!ctx.ok || ctx.stopped_by_seq) break;
            if (kv.first) sse_emit_reasoning_piece(ctx, kv.second);
            else sse_emit_visible_piece(ctx, kv.second);
        }
    } else {
        sse_emit_visible_piece(ctx, text);
    }
}

static void sse_flush_filters(SseContext& ctx) {
    if (!ctx.ok) return;
    if (!ctx.pending.empty() && !ctx.stopped_by_seq) {
        std::string rem = std::move(ctx.pending);
        ctx.pending.clear();
        sse_feed_utf8_text(ctx, rem);
    }
    if ((ctx.chat || ctx.anthropic) && ctx.think_split && !ctx.stopped_by_seq) {
        auto parts = ctx.think_split->flush();
        for (const auto& kv : parts) {
            if (!ctx.ok || ctx.stopped_by_seq) break;
            if (kv.first) sse_emit_reasoning_piece(ctx, kv.second);
            else sse_emit_visible_piece(ctx, kv.second);
        }
    }
    if (ctx.has_stops && ctx.stop_filter) {
        std::string tail = ctx.stop_filter->flush();
        if (ctx.stop_filter->stopped) {
            ctx.stopped_by_seq = true;
            ctx.matched_stop = ctx.stop_filter->matched_stop;
        }
        if (!tail.empty() && ctx.ok) {
            if (ctx.has_tools && ctx.dsml_filter) {
                sse_emit_dsml_events(ctx, ctx.dsml_filter->feed_events(tail));
            } else if (ctx.anthropic && ctx.anth_writer) {
                std::string ev = ctx.anth_writer->emit_text_delta(tail);
                if (!ev.empty()) ctx.ok = send_sse_chunk(ctx.fd, ev);
            } else {
                sse_emit_openai_chunk(ctx, tail, false, nullptr, nullptr, nullptr);
            }
        }
    }
    if (ctx.has_tools && ctx.dsml_filter && ctx.ok) {
        sse_emit_dsml_events(ctx, ctx.dsml_filter->flush_events());
    }
}

static void sse_on_token(int32_t token_id, void* user) {
    SseContext* ctx = reinterpret_cast<SseContext*>(user);
    if (!ctx || !ctx->ok || ctx->stopped_by_seq) return;
    ctx->pending += ctx->tok->decode_token(token_id);
    size_t good = valid_utf8_prefix(ctx->pending);
    if (good > 0) {
        std::string text = ctx->pending.substr(0, good);
        ctx->pending.erase(0, good);
        sse_feed_utf8_text(*ctx, text);
    }
}

static void batch_metrics_to_gen(const batch::BatchMetrics& b, GenerationMetrics& g) {
    g.prompt_tokens = b.prompt_tokens;
    g.output_tokens = b.output_tokens;
    g.decode_rounds = b.decode_rounds;
    g.drafted_tokens = b.drafted_tokens;
    g.accepted_tokens = b.accepted_tokens;
    g.sam_hits = b.sam_hits;
    g.prefill_ms = b.prefill_ms;
    g.decode_ms = b.decode_ms;
    g.draft_ms = b.draft_ms;
    g.verify_ms = b.verify_ms;
    g.tokenize_ms = b.tokenize_ms;
    g.cache_prepare_ms = b.cache_prepare_ms;
    g.prefix_cached_tokens = b.prefix_cached_tokens;
}

static int64_t steady_ms_now() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::string extract_cache_salt_json(const serving::JsonVal& root) {
    const serving::JsonVal* cs = root.find("cache_salt");
    if (!cs) return {};
    if (cs->is_string()) return cs->sv;
    if (cs->is_number()) {
        if (cs->is_int) return std::to_string(cs->iv);
        char sb[64];
        std::snprintf(sb, sizeof(sb), "%.17g", cs->dv);
        return sb;
    }
    if (cs->is_bool()) return cs->bv ? "true" : "false";
    return {};
}

static std::string build_openai_chat_json(const std::string& id,
                                          long long created,
                                          const std::string& model,
                                          const std::string& raw_text,
                                          bool starts_in_think,
                                          bool has_tools,
                                          const std::vector<std::string>& stop_seqs,
                                          const char* base_finish_reason,
                                          const FirstTokenLogprobs* first_lp,
                                          const BpeTokenizer& tokenizer,
                                          const GenerationMetrics& gm) {
    std::string matched_stop;
    bool did_stop = false;
    auto split = serving::split_think_text(raw_text, starts_in_think);
    std::string visible = split.content;
    if (!stop_seqs.empty()) {
        visible = serving::apply_stop_sequences(visible, stop_seqs, matched_stop, &did_stop);
    }
    std::vector<serving::ParsedToolCall> tool_calls;
    if (has_tools) {
        auto dp = serving::parse_dsml_tool_calls(visible);
        visible = std::move(dp.cleaned_content);
        tool_calls = std::move(dp.tool_calls);
    }

    const char* finish = base_finish_reason;
    if (!tool_calls.empty()) finish = "tool_calls";
    else if (did_stop) finish = "stop";

    std::string body;
    body.reserve(split.reasoning.size() + visible.size() + 640);
    body += "{\"id\":\"";
    body += json_escape(id);
    body += "\",\"object\":\"chat.completion\",\"created\":";
    body += std::to_string(created);
    body += ",\"model\":\"";
    body += json_escape(model);
    body += "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",";
    if (!tool_calls.empty() && visible.empty()) {
        body += "\"content\":null";
    } else {
        body += "\"content\":\"";
        body += json_escape(visible);
        body.push_back('"');
    }
    if (split.has_reasoning && !split.reasoning.empty()) {
        body += ",\"reasoning_content\":\"";
        body += json_escape(split.reasoning);
        body.push_back('"');
    }
    if (!tool_calls.empty()) {
        body += ",\"tool_calls\":";
        body += serving::format_openai_tool_calls_json(tool_calls);
    }
    body += "},";
    if (first_lp && first_lp->valid) {
        body += "\"logprobs\":";
        body += format_first_lp_json(*first_lp, tokenizer);
        body.push_back(',');
    }
    body += "\"finish_reason\":\"";
    body += finish;
    body += "\"}],\"usage\":{\"prompt_tokens\":";
    body += std::to_string(gm.prompt_tokens);
    body += ",\"completion_tokens\":";
    body += std::to_string(gm.output_tokens);
    body += ",\"total_tokens\":";
    body += std::to_string(gm.prompt_tokens + gm.output_tokens);
    body += ",\"prompt_tokens_details\":{\"cached_tokens\":";
    body += std::to_string(gm.prefix_cached_tokens);
    body += "}},";
    body += timings_json(gm);
    body += "}";
    return body;
}

static std::string build_anthropic_json(const std::string& id,
                                        const std::string& model,
                                        bool want_thinking,
                                        bool starts_in_think,
                                        bool has_tools,
                                        const std::vector<std::string>& stop_seqs,
                                        const std::string& raw_text,
                                        bool hit_max_tokens,
                                        const GenerationMetrics& gm) {
    auto split = serving::split_think_text(raw_text, starts_in_think);
    std::string visible = split.content;
    std::string matched_stop;
    bool did_stop = false;
    if (!stop_seqs.empty()) {
        visible = serving::apply_stop_sequences(visible, stop_seqs, matched_stop, &did_stop);
    }
    std::vector<serving::ParsedToolCall> tool_calls;
    if (has_tools) {
        auto dp = serving::parse_dsml_tool_calls(visible);
        visible = std::move(dp.cleaned_content);
        tool_calls = std::move(dp.tool_calls);
    }

    serving::AnthropicResponseParams p;
    p.id = id;
    p.model = model;
    p.want_thinking = want_thinking;
    p.reasoning = std::move(split.reasoning);
    p.content = std::move(visible);
    p.tool_calls = std::move(tool_calls);
    if (!p.tool_calls.empty()) p.stop_reason = "tool_use";
    else if (did_stop) { p.stop_reason = "stop_sequence"; p.has_stop_sequence = true; p.stop_sequence = matched_stop; }
    else if (hit_max_tokens) p.stop_reason = "max_tokens";
    else p.stop_reason = "end_turn";

    const int cached = std::min(gm.prompt_tokens, std::max(0, gm.prefix_cached_tokens));
    p.usage.input_tokens = std::max(0, gm.prompt_tokens - cached);
    p.usage.cache_creation_input_tokens = 0;
    p.usage.cache_read_input_tokens = cached;
    p.usage.output_tokens = gm.output_tokens;
    return serving::format_anthropic_json_response(p);
}

static void serve_connections(int listen_fd, AldriseDsv41Engine& engine,
                              const BpeTokenizer& tokenizer, std::timed_mutex& slot) {
    const char* model_name = "deepseek-v4.1-flash-1214";

    while (!g_http_stop.load()) {
        struct pollfd pfd;
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;
        if (!(pfd.revents & POLLIN)) continue;

        int cfd = ::accept(listen_fd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            continue;
        }
        struct timeval tv;
        tv.tv_sec = 5;
        tv.tv_usec = 0;
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        // Wave 70-S: 30s send timeout (up from 1s) so slow WAN clients and
        // large echo_logprobs / thinking pauses never trigger spurious aborts.
        tv.tv_sec = 30;
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        HttpRequest req;
        if (!parse_http_request(cfd, req)) {
            ::close(cfd);
            continue;
        }

        if (req.method == "OPTIONS") {
            const char* hdr =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
                "Connection: close\r\n\r\n";
            send_str(cfd, hdr);
            ::close(cfd);
            continue;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            std::string body = "{\"status\":\"ok\",\"model\":\"";
            body += model_name;
            body += "\",\"engine\":\"aldrise-dsv41\"}";
            send_json(cfd, 200, "OK", body);
            ::close(cfd);
            continue;
        }

        if (req.method == "GET" && req.path == "/metrics") {
            const int max_b = engine.batch_service_enabled() ? engine.batch_max_slots() : 1;
            auto snap = g_metrics.snapshot(model_name, max_b);
            send_text(cfd, 200, "OK", "text/plain; version=0.0.4; charset=utf-8",
                      serving::format_prometheus_metrics(snap));
            ::close(cfd);
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"";
            body += model_name;
            body += "\",\"object\":\"model\",\"owned_by\":\"aldrise\"}]}";
            send_json(cfd, 200, "OK", body);
            ::close(cfd);
            continue;
        }

        if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
            serving::JsonVal root;
            if (!serving::parse_json(req.body, root) || !root.is_object()) {
                send_json(cfd, 400, "Bad Request",
                          "{\"error\":{\"message\":\"invalid JSON body\",\"type\":\"invalid_request_error\"}}");
                ::close(cfd);
                continue;
            }
            std::vector<int32_t> ids;
            if (root.has("messages")) {
                auto cr = serving::render_deepseek_chat_template(root, default_chat_render_options());
                if (!cr.ok) {
                    send_json(cfd, 400, "Bad Request",
                              "{\"error\":{\"message\":\"" + json_escape(cr.error) + "\",\"type\":\"invalid_request_error\"}}");
                    ::close(cfd);
                    continue;
                }
                ids = tokenizer.encode(cr.rendered, /*add_bos=*/false);
            } else {
                std::string prompt = root.str_or("prompt", root.str_or("text", ""));
                bool add_special = root.bool_or("add_special_tokens", false);
                ids = tokenizer.encode(prompt, add_special);
            }
            std::string body;
            body.reserve(ids.size() * 7 + 64);
            body += "{\"count\":";
            body += std::to_string(ids.size());
            body += ",\"tokens\":[";
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) body.push_back(',');
                body += std::to_string(ids[i]);
            }
            body += "]}";
            send_json(cfd, 200, "OK", body);
            ::close(cfd);
            continue;
        }

        // ---- Native Anthropic token counting: POST /v1/messages/count_tokens ----
        if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
            auto conv = serving::convert_anthropic_to_deepseek_chat(req.body, default_chat_render_options());
            if (!conv.ok) {
                send_json(cfd, 400, "Bad Request",
                          serving::format_anthropic_error_json("invalid_request_error", conv.error));
                ::close(cfd);
                continue;
            }
            auto ids = tokenizer.encode(conv.rendered.rendered, /*add_bos=*/false);
            send_json(cfd, 200, "OK", serving::format_anthropic_count_tokens_json((int)ids.size()));
            ::close(cfd);
            continue;
        }

        // ---- Native Anthropic Messages API: POST /v1/messages ----
        if (req.method == "POST" && req.path == "/v1/messages") {
            ActiveReqGuard active_guard;
            const auto tokenize_start = std::chrono::steady_clock::now();
            auto conv = serving::convert_anthropic_to_deepseek_chat(req.body, default_chat_render_options());
            if (!conv.ok) {
                send_json(cfd, 400, "Bad Request",
                          serving::format_anthropic_error_json("invalid_request_error", conv.error));
                ::close(cfd);
                continue;
            }
            std::string model = conv.model.empty() ? std::string(model_name) : conv.model;
            auto gp = engine.request_defaults();
            gp.prefix_cache = true;
            gp.cache_salt = conv.cache_salt;
            gp.cancelled = client_gone;
            gp.starts_in_think = conv.rendered.starts_in_think;
            gp.max_think_tokens = conv.max_think_tokens;
            gp.temperature = conv.has_temperature ? (float)conv.temperature : default_request_temperature();
            if (forced_request_temperature() >= 0.0f) gp.temperature = forced_request_temperature();
            gp.top_p = (float)conv.top_p;
            gp.top_k = conv.top_k;
            if (!std::isfinite(gp.temperature) || gp.temperature < 0.0f ||
                !std::isfinite(gp.top_p) || gp.top_p <= 0.0f || gp.top_p > 1.0f || gp.top_k < 0) {
                send_json(cfd, 400, "Bad Request",
                          serving::format_anthropic_error_json("invalid_request_error",
                              "Expected finite temperature>=0, top_p in (0,1], and integer top_k>=0"));
                ::close(cfd);
                continue;
            }
            if (gp.temperature > 0.0f &&
                getrandom(&gp.seed, sizeof(gp.seed), 0) != sizeof(gp.seed)) {
                send_json(cfd, 500, "Server Error",
                          serving::format_anthropic_error_json("api_error", "no sampling entropy"));
                ::close(cfd);
                continue;
            }
            const int max_out_cap = engine.max_seq_len() > 0 ? engine.max_seq_len() : 1048576;
            gp.max_tokens = std::max(1, std::min(conv.max_tokens, max_out_cap));
            if (conv.is_title_gen) gp.max_tokens = std::min(gp.max_tokens, 64);

            std::vector<int32_t> prompt_ids = tokenizer.encode(conv.rendered.rendered, /*add_bos=*/false);
            const double tokenize_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tokenize_start).count();
            const int max_seq = engine.max_seq_len();
            if (prompt_ids.empty() || (max_seq > 0 && prompt_ids.size() >= (size_t)max_seq)) {
                char msg[256];
                std::snprintf(msg, sizeof(msg), "prompt is %zu tokens; maximum context is %d",
                              prompt_ids.size(), max_seq);
                send_json(cfd, 400, "Bad Request",
                          serving::format_anthropic_error_json("invalid_request_error", msg));
                ::close(cfd);
                continue;
            }
            const int prompt_len = (int)prompt_ids.size();
            if (max_seq > 0 && gp.max_tokens > max_seq - prompt_len) {
                gp.max_tokens = std::max(1, max_seq - prompt_len);
            }
            gp.max_think_tokens = apply_think_budget_cap(gp.max_think_tokens, gp.starts_in_think, gp.max_tokens);

            std::string msg_id;
            {
                char buf[64];
                static std::atomic<unsigned long long> aseq{0};
                std::snprintf(buf, sizeof(buf), "msg_%lld_%llu", unix_time_now(),
                              aseq.fetch_add(1, std::memory_order_relaxed));
                msg_id = buf;
            }
            log_req_start(msg_id, "/v1/messages", conv.stream, prompt_len, gp.max_tokens,
                          gp.temperature, conv.has_tools, gp.starts_in_think, gp.max_think_tokens);

            SseContext ctx;
            ctx.fd = cfd;
            ctx.anthropic = true;
            ctx.id = msg_id;
            ctx.model = model;
            ctx.tok = &tokenizer;
            ctx.starts_in_think = conv.rendered.starts_in_think;
            ctx.has_tools = conv.has_tools;
            ctx.has_stops = !conv.stop_sequences.empty();
            ctx.req_start = tokenize_start;
            if (conv.stream) {
                ctx.think_split = std::make_unique<serving::ThinkStreamSplitter>(ctx.starts_in_think);
                if (ctx.has_stops)
                    ctx.stop_filter = std::make_unique<serving::StopSequenceFilter>(conv.stop_sequences);
                if (ctx.has_tools)
                    ctx.dsml_filter = std::make_unique<serving::DsmlToolStreamFilter>();
                ctx.anth_writer = std::make_unique<serving::AnthropicSseWriter>(
                    msg_id, model, prompt_len, conv.want_thinking);
                ctx.ok = send_sse_headers(cfd);
                if (ctx.ok) ctx.ok = send_sse_chunk(cfd, ctx.anth_writer->emit_message_start(0, 0));
            }

            if (engine.batch_service_enabled()) {
                auto breq = std::make_shared<batch::Request>();
                static std::atomic<unsigned long long> bseq{0};
                breq->id = bseq.fetch_add(1, std::memory_order_relaxed);
                breq->exclusive = false;
                breq->prompt_ids = std::move(prompt_ids);
                breq->cfg.max_tokens = gp.max_tokens;
                breq->cfg.ignore_eos = gp.ignore_eos;
                breq->cfg.eos_token_id = gp.eos_token_id;
                breq->cfg.temperature = gp.temperature;
                breq->cfg.top_p = gp.top_p;
                breq->cfg.top_k = gp.top_k;
                breq->cfg.seed = gp.seed;
                breq->cfg.min_draft = gp.min_draft;
                breq->cfg.max_draft = gp.max_draft;
                breq->cfg.use_dspark = gp.use_dspark;
                breq->cfg.use_dual_sam = gp.use_dual_sam;
                breq->cfg.adaptive_draft = gp.adaptive_draft;
                breq->cfg.confidence_threshold = gp.confidence_threshold;
                breq->cfg.prefix_cache = gp.prefix_cache;
                breq->cfg.fork_depth = gp.fork_depth;
                breq->cfg.verify_cut = gp.verify_cut;
                breq->cfg.draft_svd = gp.draft_svd;
                breq->cfg.cache_salt = gp.cache_salt;
                breq->cfg.starts_in_think = gp.starts_in_think;
                breq->cfg.max_think_tokens = gp.max_think_tokens;
                breq->metrics.tokenize_ms = tokenize_ms;
                breq->prompt_len = prompt_len;
                breq->enqueue_ms = steady_ms_now();
                if (!engine.batch_submit(breq)) {
                    if (conv.stream) {
                        if (send_sse_chunk(cfd, "event: error\ndata: " +
                                           serving::format_anthropic_error_json("api_error", "batch submit failed") + "\n\n"))
                            send_sse_end(cfd);
                    } else {
                        send_json(cfd, 500, "Internal Server Error",
                                  serving::format_anthropic_error_json("api_error", "batch submit failed"));
                    }
                    ::close(cfd);
                    continue;
                }
                if (conv.stream) {
                    std::vector<int32_t> batch_toks;
                    batch_toks.reserve(32);
                    while (true) {
                        batch_toks.clear();
                        if (breq->wait_tokens(batch_toks, 50)) {
                            if (ctx.ok && !ctx.stopped_by_seq) {
                                for (int32_t t : batch_toks) ctx.pending += tokenizer.decode_token(t);
                                size_t good = valid_utf8_prefix(ctx.pending);
                                if (good > 0) {
                                    std::string text = ctx.pending.substr(0, good);
                                    ctx.pending.erase(0, good);
                                    sse_feed_utf8_text(ctx, text);
                                }
                            }
                            if (!ctx.ok || ctx.stopped_by_seq) { breq->cancel(); break; }
                            continue;
                        }
                        if (client_gone(&ctx)) { breq->cancel(); break; }
                        if (breq->is_finished()) break;
                    }
                    if (ctx.ok && (breq->is_finished() || ctx.stopped_by_seq)) {
                        while (!breq->is_finished()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        GenerationMetrics gm;
                        batch_metrics_to_gen(breq->metrics, gm);
                        g_metrics.record(gm, active_guard.saw_concurrent);
                        sse_flush_filters(ctx);
                        std::string stop_reason = "end_turn";
                        if (ctx.saw_tool_calls) stop_reason = "tool_use";
                        else if (ctx.stopped_by_seq) stop_reason = "stop_sequence";
                        else if (breq->finish_reason == "length") stop_reason = "max_tokens";
                        if (ctx.ok) {
                            if (send_sse_chunk(cfd, ctx.anth_writer->emit_finish(
                                stop_reason, ctx.stopped_by_seq, ctx.matched_stop,
                                gm.output_tokens, std::min(gm.prompt_tokens, std::max(0, gm.prefix_cached_tokens)))))
                                send_sse_end(cfd);
                        }
                        log_req_done(msg_id, stop_reason.c_str(), gm, ctx.first_wire_ttft_ms);
                    } else {
                        while (!breq->is_finished()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        GenerationMetrics gm;
                        batch_metrics_to_gen(breq->metrics, gm);
                        log_req_done(msg_id, "cancelled", gm);
                    }
                } else {
                    while (!breq->is_finished()) {
                        if (client_gone(&ctx)) { breq->cancel(); break; }
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    if (!client_gone(&ctx)) {
                        if (breq->failed) {
                            send_json(cfd, 500, "Internal Server Error",
                                      serving::format_anthropic_error_json("api_error", "generation failed"));
                        } else {
                            GenerationMetrics gm;
                            batch_metrics_to_gen(breq->metrics, gm);
                            g_metrics.record(gm, active_guard.saw_concurrent);
                            log_req_done(msg_id, breq->finish_reason.c_str(), gm);
                            std::string raw = tokenizer.decode(breq->emitted_tokens);
                            send_json(cfd, 200, "OK",
                                      build_anthropic_json(msg_id, model, conv.want_thinking,
                                                           ctx.starts_in_think, ctx.has_tools,
                                                           conv.stop_sequences, raw,
                                                           breq->finish_reason == "length", gm));
                        }
                    }
                }
            } else {
                std::unique_lock<std::timed_mutex> lock(slot, std::defer_lock);
                while (!client_gone(&ctx) && !lock.try_lock_for(std::chrono::milliseconds(50))) {}
                if (!lock || client_gone(&ctx)) { ::close(cfd); continue; }
                std::vector<int32_t> out_ids;
                GenerationMetrics gm;
                const bool ok = engine.generate(prompt_ids, gp, &out_ids, &gm,
                                                conv.stream ? sse_on_token : nullptr, &ctx);
                lock.unlock();
                gm.tokenize_ms = tokenize_ms;
                g_metrics.record(gm, active_guard.saw_concurrent);
                if (!ok && !ctx.stopped_by_seq) {
                    if (conv.stream) {
                        if (send_sse_chunk(cfd, "event: error\ndata: " +
                                           serving::format_anthropic_error_json("api_error", "generation failed") + "\n\n"))
                            send_sse_end(cfd);
                    } else {
                        send_json(cfd, 500, "Internal Server Error",
                                  serving::format_anthropic_error_json("api_error", "generation failed"));
                    }
                } else if (conv.stream && ctx.ok) {
                    sse_flush_filters(ctx);
                    std::string stop_reason = "end_turn";
                    if (ctx.saw_tool_calls) stop_reason = "tool_use";
                    else if (ctx.stopped_by_seq) stop_reason = "stop_sequence";
                    else if (gm.output_tokens >= gp.max_tokens && gp.max_tokens > 0) stop_reason = "max_tokens";
                    if (send_sse_chunk(cfd, ctx.anth_writer->emit_finish(
                        stop_reason, ctx.stopped_by_seq, ctx.matched_stop,
                        gm.output_tokens, std::min(gm.prompt_tokens, std::max(0, gm.prefix_cached_tokens)))))
                        send_sse_end(cfd);
                } else if (!conv.stream && ctx.ok) {
                    std::string raw = tokenizer.decode(out_ids);
                    send_json(cfd, 200, "OK",
                              build_anthropic_json(msg_id, model, conv.want_thinking,
                                                   ctx.starts_in_think, ctx.has_tools,
                                                   conv.stop_sequences, raw,
                                                   gm.output_tokens >= gp.max_tokens && gp.max_tokens > 0, gm));
                }
            }
            ::close(cfd);
            continue;
        }

        // ---- OpenAI /v1/completions & /v1/chat/completions ----
        if (req.method == "POST" &&
            (req.path == "/v1/completions" || req.path == "/v1/chat/completions")) {
            ActiveReqGuard active_guard;
            bool is_chat = (req.path == "/v1/chat/completions");
            serving::JsonVal root;
            std::vector<int32_t> prompt_ids;
            bool pre_tokenized = false;
            const size_t max_ids_cap = engine.max_seq_len() > 0 ? static_cast<size_t>(engine.max_seq_len()) : 0u;
            if (!serving::parse_json_with_fast_ids(req.body.data(), req.body.size(), root,
                                                   &prompt_ids, &pre_tokenized,
                                                   max_ids_cap, VOCAB_SIZE) ||
                !root.is_object()) {
                send_json(cfd, 400, "Bad Request",
                          "{\"error\":{\"message\":\"invalid JSON body or prompt_token_ids\",\"type\":\"invalid_request_error\"}}");
                ::close(cfd);
                continue;
            }
            std::string model = root.str_or("model", model_name);
            auto gp = engine.request_defaults();
            gp.prefix_cache = root.bool_or("prefix_cache", true);
            gp.cache_salt = extract_cache_salt_json(root);
            gp.cancelled = client_gone;

            bool logprobs_requested = false;
            if (const serving::JsonVal* lpj = root.find("logprobs")) {
                if (lpj->is_number()) logprobs_requested = lpj->dv >= 1.0;
                else if (lpj->is_bool()) logprobs_requested = lpj->bv;
            }
            const bool echo_flag = root.bool_or("echo", false);
            const bool echo_logprobs = echo_flag && logprobs_requested && !is_chat;
            gp.echo_logprobs = echo_logprobs;

            const double raw_max_tok = root.num_or("max_tokens", root.num_or("max_completion_tokens", 256.0));
            const int max_out_cap = engine.max_seq_len() > 0 ? engine.max_seq_len() : 1048576;
            if (!std::isfinite(raw_max_tok) || raw_max_tok <= 0.0) gp.max_tokens = 0;
            else if (raw_max_tok >= static_cast<double>(max_out_cap)) gp.max_tokens = max_out_cap;
            else gp.max_tokens = static_cast<int>(raw_max_tok);

            const serving::JsonVal* temp_v = root.find("temperature");
            const bool has_temp = temp_v && !temp_v->is_null();
            gp.temperature = has_temp ? (float)root.num_or("temperature", 0.0)
                                      : default_request_temperature();
            if (!echo_logprobs && forced_request_temperature() >= 0.0f)
                gp.temperature = forced_request_temperature();
            const serving::JsonVal* seed_v = root.find("seed");
            const bool has_seed = seed_v && !seed_v->is_null();
            double seed = has_seed ? root.num_or("seed", 0) : 0.0;
            double depth = root.num_or("fork_depth", gp.fork_depth);
            const serving::JsonVal* top_p_v = root.find("top_p");
            const bool has_top_p = top_p_v && !top_p_v->is_null();
            const double top_p_d = has_top_p ? root.num_or("top_p", 1.0) : 1.0;
            const serving::JsonVal* top_k_v = root.find("top_k");
            const bool has_top_k = top_k_v && !top_k_v->is_null();
            const double top_k_d = has_top_k ? root.num_or("top_k", 0.0) : 0.0;
            const auto bad_number = [&](const char* key) {
                const auto* v = root.find(key);
                return v && !v->is_number() && !v->is_null();
            };
            if (bad_number("seed") || bad_number("temperature") || bad_number("fork_depth") ||
                bad_number("top_p") || bad_number("top_k") ||
                !std::isfinite(gp.temperature) || gp.temperature < 0 ||
                !std::isfinite(top_p_d) || top_p_d <= 0.0 || top_p_d > 1.0 ||
                !std::isfinite(top_k_d) || top_k_d < 0.0 || top_k_d != std::floor(top_k_d) || top_k_d > 2147483647.0 ||
                !(seed >= 0 && seed <= 9007199254740991.0)
                || seed != std::floor(seed) || !(depth >= 0 && depth <= 3) || depth != std::floor(depth)) {
                send_json(cfd, 400, "Bad Request",
                          R"({"error":{"message":"Expected finite T>=0, top_p in (0,1], integer top_k>=0, integer seed 0..2^53-1, and fork_depth 0..3"}})");
                ::close(cfd);
                continue;
            }
            gp.top_p = (float)top_p_d;
            gp.top_k = (int)top_k_d;
            gp.fork_depth = int(depth);
            gp.verify_cut = root.bool_or("verify_cut", gp.verify_cut);
            gp.draft_svd = root.bool_or("draft_svd", gp.draft_svd);
            gp.seed = uint64_t(seed);
            if (gp.temperature > 0 && !has_seed &&
                getrandom(&gp.seed, sizeof(gp.seed), 0) != sizeof(gp.seed)) {
                send_json(cfd, 500, "Server Error", R"({"error":{"message":"No sampling entropy"}})");
                ::close(cfd);
                continue;
            }
            bool stream = root.bool_or("stream", false);
            bool spec_default = root.bool_or("speculative", true);
            gp.use_dspark = root.bool_or("use_dspark", spec_default);
            gp.use_dual_sam = root.bool_or("use_dual_sam", spec_default);
            gp.adaptive_draft = root.bool_or("adaptive_draft", gp.adaptive_draft);
            gp.confidence_threshold = (float)root.num_or("confidence_threshold", 0.35);
            gp.min_draft = (int)root.num_or("min_draft", 1);
            gp.max_draft = (int)root.num_or("max_draft", gp.max_draft);
            if (gp.max_draft < 0) gp.max_draft = 0;
            if (gp.max_draft > MAX_VERIFY_ROWS - 1) gp.max_draft = MAX_VERIFY_ROWS - 1;
            if (gp.min_draft < 0) gp.min_draft = 0;
            gp.ignore_eos = root.bool_or("ignore_eos", false);
            gp.eos_token_id = (int)root.num_or("eos_token_id", (double)EOS_TOKEN_ID);

            const auto tokenize_start = std::chrono::steady_clock::now();
            bool starts_in_think = false;
            bool has_tools = false;
            bool include_usage = true;
            std::vector<std::string> stop_seqs;

            // Extract stop sequences (works for both /v1/completions and /v1/chat/completions)
            if (const serving::JsonVal* stj = root.find("stop")) {
                if (stj->is_string() && !stj->sv.empty()) {
                    stop_seqs.push_back(stj->sv);
                } else if (stj->is_array()) {
                    for (const auto& s : stj->arr) {
                        if (s.is_string() && !s.sv.empty() && stop_seqs.size() < 8)
                            stop_seqs.push_back(s.sv);
                    }
                }
            }
            if (const serving::JsonVal* soj = root.find("stream_options")) {
                if (soj->is_object() && soj->has("include_usage")) {
                    include_usage = soj->bool_or("include_usage", true);
                }
            }

            if (pre_tokenized) {
                // Fast pre-tokenized path (/v1/completions prompt:[int,...] or prompt_token_ids).
                // Reuses the single already-parsed `root` DOM (zero double parse!).
                if (is_chat) {
                    int chat_top_lp = -1;
                    std::string lp_err;
                    if (!serving::validate_chat_logprobs_params(root, chat_top_lp, lp_err)) {
                        send_json(cfd, 400, "Bad Request",
                                  "{\"error\":{\"message\":\"" + json_escape(lp_err) + "\",\"type\":\"invalid_request_error\"}}");
                        ::close(cfd);
                        continue;
                    }
                    gp.chat_top_logprobs = chat_top_lp;
                }
            } else if (is_chat) {
                // Wave 70-S: Reuse the single already-parsed `root` directly!
                int chat_top_lp = -1;
                std::string lp_err;
                if (!serving::validate_chat_logprobs_params(root, chat_top_lp, lp_err)) {
                    send_json(cfd, 400, "Bad Request",
                              "{\"error\":{\"message\":\"" + json_escape(lp_err) + "\",\"type\":\"invalid_request_error\"}}");
                    ::close(cfd);
                    continue;
                }
                gp.chat_top_logprobs = chat_top_lp;

                // Optional per-request max_think_tokens or thinking.budget_tokens
                int req_think_cap = (int)root.int_or("max_think_tokens", 0);
                if (req_think_cap <= 0) {
                    if (const serving::JsonVal* tj = root.find("thinking")) {
                        if (tj->is_object()) req_think_cap = (int)tj->int_or("budget_tokens", 0);
                    }
                }
                if (req_think_cap > 0) gp.max_think_tokens = req_think_cap;

                auto cr = serving::render_deepseek_chat_template(root, default_chat_render_options());
                if (!cr.ok) {
                    send_json(cfd, 400, "Bad Request",
                              "{\"error\":{\"message\":\"" + json_escape(cr.error) + "\",\"type\":\"invalid_request_error\"}}");
                    ::close(cfd);
                    continue;
                }
                starts_in_think = cr.starts_in_think;
                has_tools = cr.has_tools;
                gp.starts_in_think = starts_in_think;
                prompt_ids = tokenizer.encode(cr.rendered, /*add_bos=*/false);
            } else {
                const serving::JsonVal* pj = root.find("prompt");
                std::string prompt;
                if (pj) {
                    if (pj->is_string()) prompt = pj->sv;
                    else if (pj->is_array() && !pj->arr.empty() && pj->arr[0].is_string())
                        prompt = pj->arr[0].sv;
                }
                bool add_bos = root.bool_or("add_bos", root.bool_or("add_special_tokens", false));
                prompt_ids = tokenizer.encode(prompt, add_bos);
            }

            const double tokenize_ms = pre_tokenized ? 0.0 :
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tokenize_start).count();
            if (prompt_ids.empty()) {
                send_json(cfd, 400, "Bad Request",
                          "{\"error\":{\"message\":\"empty or invalid prompt/messages\",\"type\":\"invalid_request_error\"}}");
                ::close(cfd);
                continue;
            }

            const int max_seq = engine.max_seq_len();
            if (max_seq > 0 &&
                (prompt_ids.size() > static_cast<size_t>(max_seq) ||
                 (gp.max_tokens > 0 && prompt_ids.size() >= static_cast<size_t>(max_seq)))) {
                char msg[320];
                std::snprintf(msg, sizeof(msg),
                              "{\"error\":{\"message\":\"prompt is %zu tokens; this server's limit is %d tokens "
                              "including the reply (start the server with a larger --max-seq-len)\","
                              "\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
                              prompt_ids.size(), max_seq);
                send_json(cfd, 400, "Bad Request", msg);
                ::close(cfd);
                continue;
            }

            long long created = unix_time_now();
            std::string id;
            {
                char buf[64];
                static std::atomic<unsigned long long> sequence{0};
                std::snprintf(buf, sizeof(buf), "%s-%lld-%llu", is_chat ? "chatcmpl" : "cmpl",
                              created, sequence.fetch_add(1, std::memory_order_relaxed));
                id = buf;
            }
            {
                const int eff_room = max_seq > 0 ? std::max(0, max_seq - (int)prompt_ids.size()) : gp.max_tokens;
                const int eff_mt = std::min(gp.max_tokens, eff_room);
                gp.max_think_tokens = apply_think_budget_cap(gp.max_think_tokens, gp.starts_in_think, eff_mt);
                log_req_start(id, req.path.c_str(), stream, (int)prompt_ids.size(), eff_mt,
                              gp.temperature, has_tools, gp.starts_in_think, gp.max_think_tokens);
            }

            std::vector<int32_t> out_ids;
            std::vector<float> prompt_logprobs;
            FirstTokenLogprobs first_lp;
            if (echo_logprobs) gp.out_logprobs = &prompt_logprobs;
            if (gp.chat_top_logprobs >= 0) gp.out_first_logprobs = &first_lp;
            GenerationMetrics metrics;

            SseContext ctx;
            ctx.fd = cfd;
            ctx.chat = is_chat;
            ctx.id = id;
            ctx.model = model;
            ctx.created = created;
            ctx.tok = &tokenizer;
            ctx.include_usage = include_usage;
            ctx.starts_in_think = starts_in_think;
            ctx.has_tools = has_tools;
            ctx.has_stops = !stop_seqs.empty();
            ctx.req_start = tokenize_start;
            if (stream) {
                if (is_chat)
                    ctx.think_split = std::make_unique<serving::ThinkStreamSplitter>(starts_in_think);
                if (ctx.has_stops)
                    ctx.stop_filter = std::make_unique<serving::StopSequenceFilter>(stop_seqs);
                if (is_chat && has_tools)
                    ctx.dsml_filter = std::make_unique<serving::DsmlToolStreamFilter>();
                ctx.ok = send_sse_headers(cfd);
            }

            // ---- Wave 30 + FIX A + Wave 61: continuous-batching path ----
            if (engine.batch_service_enabled()) {
                auto breq = std::make_shared<batch::Request>();
                static std::atomic<unsigned long long> bseq{0};
                breq->id = bseq.fetch_add(1, std::memory_order_relaxed);
                breq->exclusive = (echo_logprobs || gp.chat_top_logprobs >= 0);
                if (echo_logprobs) breq->prompt_ids = prompt_ids;
                else breq->prompt_ids = std::move(prompt_ids);
                breq->cfg.max_tokens = gp.max_tokens;
                breq->cfg.ignore_eos = gp.ignore_eos;
                breq->cfg.eos_token_id = gp.eos_token_id;
                breq->cfg.temperature = gp.temperature;
                breq->cfg.top_p = gp.top_p;
                breq->cfg.top_k = gp.top_k;
                breq->cfg.seed = gp.seed;
                breq->cfg.min_draft = gp.min_draft;
                breq->cfg.max_draft = gp.max_draft;
                breq->cfg.use_dspark = gp.use_dspark;
                breq->cfg.use_dual_sam = gp.use_dual_sam;
                breq->cfg.adaptive_draft = gp.adaptive_draft;
                breq->cfg.confidence_threshold = gp.confidence_threshold;
                breq->cfg.prefix_cache = gp.prefix_cache;
                breq->cfg.fork_depth = gp.fork_depth;
                breq->cfg.verify_cut = gp.verify_cut;
                breq->cfg.draft_svd = gp.draft_svd;
                breq->cfg.cache_salt = gp.cache_salt;
                breq->cfg.echo_logprobs = echo_logprobs;
                breq->cfg.chat_top_logprobs = gp.chat_top_logprobs;
                breq->cfg.starts_in_think = gp.starts_in_think;
                breq->cfg.max_think_tokens = gp.max_think_tokens;
                {
                    const int room = engine.max_seq_len() - int(breq->prompt_ids.size());
                    if (breq->cfg.max_tokens > room) breq->cfg.max_tokens = std::max(0, room);
                }
                breq->metrics.tokenize_ms = tokenize_ms;
                breq->prompt_len = int(breq->prompt_ids.size());
                breq->enqueue_ms = steady_ms_now();
                if (gp.chat_top_logprobs >= 0) ctx.first_lp = &breq->first_logprobs;

                if (!engine.batch_submit(breq)) {
                    if (stream) {
                        if (send_sse_chunk(cfd, R"(data: {"error":{"message":"batch submit failed","type":"server_error"}})" "\n\n"))
                            send_sse_end(cfd);
                    } else {
                        send_json(cfd, 500, "Internal Server Error",
                                  R"({"error":{"message":"batch submit failed","type":"server_error"}})");
                    }
                    ::close(cfd);
                    continue;
                }
                if (stream) {
                    std::vector<int32_t> batch_toks;
                    batch_toks.reserve(32);
                    while (true) {
                        batch_toks.clear();
                        if (breq->wait_tokens(batch_toks, 50)) {
                            if (ctx.ok && !ctx.stopped_by_seq) {
                                for (int32_t t : batch_toks) ctx.pending += tokenizer.decode_token(t);
                                size_t good = valid_utf8_prefix(ctx.pending);
                                if (good > 0) {
                                    std::string text = ctx.pending.substr(0, good);
                                    ctx.pending.erase(0, good);
                                    sse_feed_utf8_text(ctx, text);
                                }
                            }
                            if (!ctx.ok || ctx.stopped_by_seq) { breq->cancel(); break; }
                            continue;
                        }
                        if (client_gone(&ctx)) { breq->cancel(); break; }
                        if (breq->is_finished()) break;
                    }
                    if (ctx.ok && (breq->is_finished() || ctx.stopped_by_seq)) {
                        while (!breq->is_finished()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        if (breq->failed && !ctx.stopped_by_seq) {
                            if (send_sse_chunk(cfd, R"(data: {"error":{"message":"generation failed","type":"server_error"}})" "\n\n"))
                                send_sse_end(cfd);
                        } else {
                            GenerationMetrics gm;
                            batch_metrics_to_gen(breq->metrics, gm);
                            g_metrics.record(gm, active_guard.saw_concurrent);
                            sse_flush_filters(ctx);
                            const char* finish = breq->finish_reason.empty() ? "stop"
                                                : breq->finish_reason.c_str();
                            if (ctx.saw_tool_calls) finish = "tool_calls";
                            else if (ctx.stopped_by_seq) finish = "stop";
                            if (!ctx.got_first && is_chat)
                                sse_emit_openai_chunk(ctx, "", false, nullptr, nullptr, nullptr);
                            if (sse_emit_openai_chunk(ctx, "", false, nullptr, finish, &gm)) {
                                if (send_sse_chunk(cfd, "data: [DONE]\n\n"))
                                    send_sse_end(cfd);
                            }
                            log_req_done(id, finish, gm, ctx.first_wire_ttft_ms);
                        }
                    } else {
                        while (!breq->is_finished()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        GenerationMetrics gm;
                        batch_metrics_to_gen(breq->metrics, gm);
                        log_req_done(id, "cancelled", gm);
                    }
                } else {
                    while (!breq->is_finished()) {
                        if (client_gone(&ctx)) { breq->cancel(); break; }
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    if (!client_gone(&ctx)) {
                        if (breq->failed) {
                            send_json(cfd, 500, "Internal Server Error",
                                      R"({"error":{"message":"generation failed","type":"server_error"}})");
                        } else {
                            GenerationMetrics gm;
                            batch_metrics_to_gen(breq->metrics, gm);
                            g_metrics.record(gm, active_guard.saw_concurrent);
                            log_req_done(id, breq->finish_reason.c_str(), gm);
                            std::vector<int32_t> btok;
                            breq->drain_tokens(btok);
                            btok = breq->emitted_tokens;
                            std::string text = tokenizer.decode(btok);
                            const char* finish = breq->finish_reason.empty() ? "stop"
                                                : breq->finish_reason.c_str();
                            if (is_chat) {
                                send_json(cfd, 200, "OK",
                                          build_openai_chat_json(id, created, model, text,
                                                                 starts_in_think, has_tools, stop_seqs,
                                                                 finish,
                                                                 gp.chat_top_logprobs >= 0 ? &breq->first_logprobs : nullptr,
                                                                 tokenizer, gm));
                            } else {
                                std::string matched_stop;
                                bool did_stop = false;
                                if (!stop_seqs.empty()) {
                                    text = serving::apply_stop_sequences(text, stop_seqs, matched_stop, &did_stop);
                                    if (did_stop) finish = "stop";
                                }
                                std::string body;
                                body.reserve(text.size() * 2 + 512);
                                body += "{\"id\":\"";
                                body += json_escape(id);
                                body += "\",\"object\":\"text_completion\",\"created\":";
                                body += std::to_string(created);
                                body += ",\"model\":\"";
                                body += json_escape(model);
                                body += "\",\"choices\":[{\"index\":0,\"text\":\"";
                                body += json_escape(text);
                                body += "\",";
                                if (echo_logprobs) {
                                    body += "\"logprobs\":{\"tokens\":[";
                                    for (size_t i = 0; i < prompt_ids.size(); ++i) {
                                        if (i) body.push_back(',');
                                        body.push_back('"');
                                        body += aldrise_dsv41::json_escape_utf8_safe(tokenizer.decode_token(prompt_ids[i]));
                                        body.push_back('"');
                                    }
                                    body += "],\"token_logprobs\":[";
                                    int nf_logged = 0;
                                    for (size_t i = 0; i < prompt_ids.size(); ++i) {
                                        if (i) body.push_back(',');
                                        if (i == 0) {
                                            body += "null";
                                        } else {
                                            char lb[48];
                                            const double lp = i < breq->prompt_logprobs.size()
                                                ? (double)breq->prompt_logprobs[i] : 0.0;
                                            if (!std::isfinite(lp)) {
                                                if (nf_logged < 5) {
                                                    std::fprintf(stderr, "[dsv41-http] WARN non-finite prompt_logprob idx=%zu/%zu val=%g\n",
                                                                 i, prompt_ids.size(), lp);
                                                    ++nf_logged;
                                                }
                                                body += "null";
                                            } else {
                                                std::snprintf(lb, sizeof(lb), "%.9f", lp);
                                                body += lb;
                                            }
                                        }
                                    }
                                    body += "],\"top_logprobs\":[";
                                    for (size_t i = 0; i < prompt_ids.size(); ++i) {
                                        if (i) body.push_back(',');
                                        body += "{}";
                                    }
                                    body += "]},";
                                }
                                body += "\"finish_reason\":\"";
                                body += finish;
                                body += "\"}],\"usage\":{\"prompt_tokens\":";
                                body += std::to_string(gm.prompt_tokens);
                                body += ",\"completion_tokens\":";
                                body += std::to_string(gm.output_tokens);
                                body += ",\"total_tokens\":";
                                body += std::to_string(gm.prompt_tokens + gm.output_tokens);
                                body += ",\"prompt_tokens_details\":{\"cached_tokens\":";
                                body += std::to_string(gm.prefix_cached_tokens);
                                body += "}},";
                                body += timings_json(gm);
                                body += "}";
                                send_json(cfd, 200, "OK", body);
                            }
                        }
                    }
                }
                ::close(cfd);
                continue;
            }

            // ---- Legacy single-stream path ----
            if (gp.chat_top_logprobs >= 0) ctx.first_lp = &first_lp;
            std::unique_lock<std::timed_mutex> lock(slot, std::defer_lock);
            while (!client_gone(&ctx) && !lock.try_lock_for(std::chrono::milliseconds(50))) {}
            if (!lock || client_gone(&ctx)) {
                ::close(cfd);
                continue;
            }
            const bool ok = engine.generate(prompt_ids, gp, &out_ids, &metrics,
                                            stream ? sse_on_token : nullptr, &ctx);
            lock.unlock();
            metrics.tokenize_ms = tokenize_ms;
            g_metrics.record(metrics, active_guard.saw_concurrent);
            if (!ctx.ok) {
                ::close(cfd);
                continue;
            }
            if (!ok && !ctx.stopped_by_seq) {
                if (stream) {
                    if (send_sse_chunk(cfd, R"(data: {"error":{"message":"generation failed","type":"server_error"}})" "\n\n"))
                        send_sse_end(cfd);
                } else {
                    send_json(cfd, 500, "Internal Server Error",
                              R"({"error":{"message":"generation failed","type":"server_error"}})");
                }
                ::close(cfd);
                continue;
            }
            if (stream) {
                sse_flush_filters(ctx);
                const char* finish = (metrics.output_tokens >= gp.max_tokens &&
                                      gp.max_tokens > 0) ? "length" : "stop";
                if (ctx.saw_tool_calls) finish = "tool_calls";
                else if (ctx.stopped_by_seq) finish = "stop";
                if (!ctx.got_first && is_chat)
                    sse_emit_openai_chunk(ctx, "", false, nullptr, nullptr, nullptr);
                if (sse_emit_openai_chunk(ctx, "", false, nullptr, finish, &metrics)) {
                    if (send_sse_chunk(cfd, "data: [DONE]\n\n"))
                        send_sse_end(cfd);
                }
                log_req_done(id, finish, metrics, ctx.first_wire_ttft_ms);
            } else {
                std::string text = tokenizer.decode(out_ids);
                const char* finish = (metrics.output_tokens >= gp.max_tokens &&
                                      gp.max_tokens > 0) ? "length" : "stop";
                if (is_chat) {
                    send_json(cfd, 200, "OK",
                              build_openai_chat_json(id, created, model, text,
                                                     starts_in_think, has_tools, stop_seqs,
                                                     finish,
                                                     gp.chat_top_logprobs >= 0 ? &first_lp : nullptr,
                                                     tokenizer, metrics));
                } else {
                    std::string matched_stop;
                    bool did_stop = false;
                    if (!stop_seqs.empty()) {
                        text = serving::apply_stop_sequences(text, stop_seqs, matched_stop, &did_stop);
                        if (did_stop) finish = "stop";
                    }
                    std::string body;
                    body.reserve(text.size() * 2 + 512);
                    body += "{\"id\":\"";
                    body += json_escape(id);
                    body += "\",\"object\":\"text_completion\",\"created\":";
                    body += std::to_string(created);
                    body += ",\"model\":\"";
                    body += json_escape(model);
                    body += "\",\"choices\":[{\"index\":0,\"text\":\"";
                    body += json_escape(text);
                    body += "\",";
                    if (echo_logprobs) {
                        body += "\"logprobs\":{\"tokens\":[";
                        for (size_t i = 0; i < prompt_ids.size(); ++i) {
                            if (i) body.push_back(',');
                            body.push_back('"');
                            body += aldrise_dsv41::json_escape_utf8_safe(tokenizer.decode_token(prompt_ids[i]));
                            body.push_back('"');
                        }
                        body += "],\"token_logprobs\":[";
                        int nf_logged = 0;
                        for (size_t i = 0; i < prompt_ids.size(); ++i) {
                            if (i) body.push_back(',');
                            if (i == 0) {
                                body += "null";
                            } else {
                                char lb[48];
                                const double lp = i < prompt_logprobs.size()
                                    ? (double)prompt_logprobs[i] : 0.0;
                                if (!std::isfinite(lp)) {
                                    if (nf_logged < 5) {
                                        std::fprintf(stderr, "[dsv41-http] WARN non-finite prompt_logprob idx=%zu/%zu val=%g\n",
                                                     i, prompt_ids.size(), lp);
                                        ++nf_logged;
                                    }
                                    body += "null";
                                } else {
                                    std::snprintf(lb, sizeof(lb), "%.9f", lp);
                                    body += lb;
                                }
                            }
                        }
                        body += "],\"top_logprobs\":[";
                        for (size_t i = 0; i < prompt_ids.size(); ++i) {
                            if (i) body.push_back(',');
                            body += "{}";
                        }
                        body += "]},";
                    }
                    body += "\"finish_reason\":\"";
                    body += finish;
                    body += "\"}],\"usage\":{\"prompt_tokens\":";
                    body += std::to_string(metrics.prompt_tokens);
                    body += ",\"completion_tokens\":";
                    body += std::to_string(metrics.output_tokens);
                    body += ",\"total_tokens\":";
                    body += std::to_string(metrics.prompt_tokens + metrics.output_tokens);
                    body += ",\"prompt_tokens_details\":{\"cached_tokens\":";
                    body += std::to_string(metrics.prefix_cached_tokens);
                    body += "}},";
                    body += timings_json(metrics);
                    body += "}";
                    send_json(cfd, 200, "OK", body);
                }
            }
            ::close(cfd);
            continue;
        }

        send_json(cfd, 404, "Not Found",
                  "{\"error\":{\"message\":\"not found\",\"type\":\"invalid_request_error\"}}");
        ::close(cfd);
    }
}

// Wave 45: keep rank-0 HTTP/scheduler threads off the dedicated RDMA poller
// cores so poller wakeups are not delayed by CFS migration.
static void pin_away_from_pollers() {
    const int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 4) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c < ncpu; ++c) CPU_SET(c, &set);
    auto clear_env = [&](const char* e, int def) {
        const char* v = std::getenv(e);
        const int cpu = (v && *v) ? std::atoi(v) : def;
        if (cpu >= 0 && cpu < ncpu) CPU_CLR(cpu, &set);
    };
    clear_env("DSV41_V2_RDMA_CPU", 19);
    clear_env("DSV41_RDMA_POLLER_CPU", 5);
    cpu_set_t cur;
    if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0)
        CPU_AND(&set, &set, &cur);
    if (CPU_COUNT(&set) >= 2)
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

} // namespace

int run_http_server(AldriseDsv41Engine& engine, const BpeTokenizer& tokenizer,
                    const char* bind_host, int port) {
    g_http_stop.store(false);
    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = http_signal_handler;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        fprintf(stderr, "[dsv41-http] socket() failed: %s\n", std::strerror(errno));
        return -1;
    }
    int one = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (!bind_host || !*bind_host) bind_host = "0.0.0.0";
    if (std::strcmp(bind_host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, bind_host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[dsv41-http] invalid bind host %s\n", bind_host);
        ::close(listen_fd);
        return -1;
    }
    if (::bind(listen_fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
        fprintf(stderr, "[dsv41-http] bind(%s:%d) failed: %s\n", bind_host, port, std::strerror(errno));
        ::close(listen_fd);
        return -1;
    }
    if (::listen(listen_fd, 64) < 0) {
        fprintf(stderr, "[dsv41-http] listen() failed: %s\n", std::strerror(errno));
        ::close(listen_fd);
        return -1;
    }
    fprintf(stderr, "[dsv41-http] listening on %s:%d\n", bind_host, port);
    std::fflush(stderr);

    if (::fcntl(listen_fd, F_SETFL, O_NONBLOCK) < 0) {
        ::close(listen_fd);
        return -1;
    }
    std::timed_mutex slot;
    pin_away_from_pollers();
    auto serve = [&] { pin_away_from_pollers(); serve_connections(listen_fd, engine, tokenizer, slot); };
    if (engine.batch_service_enabled()) {
        // Wave 30: one rank-0 scheduler thread + B+margin HTTP workers so
        // C4/C8 streams are accepted and drained concurrently without a
        // single cross-request mutex.
        std::thread batch_thread([&] { pin_away_from_pollers(); engine.run_batch_service(&g_http_stop); });
        int n_workers = engine.batch_max_slots() + 4;
        if (const char* ew = std::getenv("DSV41_HTTP_WORKERS")) {
            const int v = std::atoi(ew);
            if (v >= 4 && v <= 64) n_workers = v;
        }
        std::vector<std::thread> workers;
        for (int i = 0; i < n_workers; ++i) workers.emplace_back(serve);
        serve();
        for (auto& w : workers) w.join();
        engine.shutdown_batch_service();
        batch_thread.join();
    } else {
        // Legacy single-stream path: only one stream at a time owns the model.
        std::thread workers[] = {std::thread(serve), std::thread(serve), std::thread(serve)};
        serve();
        for (auto& worker : workers) worker.join();
    }
    ::close(listen_fd);
    return 0;
}

} // namespace aldrise_dsv41
