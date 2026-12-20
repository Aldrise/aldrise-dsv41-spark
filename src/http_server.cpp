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
// Minimal recursive-descent JSON parser (no external dependencies)
// ============================================================================
namespace {

struct JVal {
    enum Type { NUL = 0, BOOL, NUM, STR, ARR, OBJ, INT_ARR } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<int32_t> ids;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* find(const char* k) const {
        if (type != OBJ) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == k) return &kv.second;
        }
        return nullptr;
    }
    bool has(const char* k) const { return find(k) != nullptr; }
    std::string str_or(const char* k, const std::string& def) const {
        const JVal* v = find(k);
        return (v && v->type == STR) ? v->str : def;
    }
    double num_or(const char* k, double def) const {
        const JVal* v = find(k);
        return (v && v->type == NUM) ? v->num : def;
    }
    bool bool_or(const char* k, bool def) const {
        const JVal* v = find(k);
        if (!v) return def;
        if (v->type == BOOL) return v->b;
        if (v->type == NUM) return v->num != 0.0;
        return def;
    }
};

static void json_append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FF) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

class JsonParser {
public:
    JsonParser(const char* data, size_t len, size_t max_ids)
        : p_(data), e_(data + len), max_ids_(max_ids) {}

    bool parse(JVal& out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return p_ == e_;
    }

private:
    const char* p_;
    const char* e_;
    const size_t max_ids_;

    // Only the root prompt_token_ids field uses this path. Never round IDs
    // through doubles or allocate one JSON object per input token.
    bool parse_ids(JVal& out) {
        skip_ws();
        if (p_ == e_ || *p_++ != '[') return false;
        out.type = JVal::INT_ARR;
        for (;;) {
            skip_ws();
            if (p_ == e_ || *p_ < '0' || *p_ > '9' || out.ids.size() >= max_ids_) return false;
            int32_t id;
            auto end = std::from_chars(p_, e_, id);
            if (end.ec != std::errc{} || id >= VOCAB_SIZE || (*p_ == '0' && end.ptr != p_ + 1))
                return false;
            out.ids.push_back(id);
            p_ = end.ptr;
            skip_ws();
            if (p_ == e_) return false;
            if (*p_ == ']') { ++p_; return true; }
            if (*p_++ != ',') return false;
        }
    }

    void skip_ws() {
        while (p_ < e_) {
            char c = *p_;
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++p_;
            else break;
        }
    }

    bool peek_int_array() const {
        if (p_ >= e_ || *p_ != '[') return false;
        const char* q = p_ + 1;
        while (q < e_ && (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) ++q;
        if (q < e_ && *q == ']') return true;
        return q < e_ && *q >= '0' && *q <= '9';
    }

    bool lit(const char* s, size_t n) {
        if ((size_t)(e_ - p_) < n) return false;
        if (std::memcmp(p_, s, n) != 0) return false;
        p_ += n;
        return true;
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool parse_hex4(uint32_t& out) {
        if (e_ - p_ < 4) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int h = hex_val(p_[i]);
            if (h < 0) return false;
            v = (v << 4) | (uint32_t)h;
        }
        p_ += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (p_ >= e_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < e_) {
            unsigned char c = (unsigned char)*p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= e_) return false;
                char esc = *p_++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (e_ - p_ >= 2 && p_[0] == '\\' && p_[1] == 'u') {
                                p_ += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo)) return false;
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                } else {
                                    json_append_utf8(out, cp);
                                    cp = lo;
                                }
                            }
                        }
                        json_append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                if (c < 0x20) return false;
                out.push_back((char)c);
            }
        }
        return false;
    }

    bool parse_number(JVal& out) {
        const char* start = p_;
        if (p_ < e_ && *p_ == '-') ++p_;
        while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ < e_ && *p_ == '.') {
            ++p_;
            while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < e_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < e_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ == start) return false;
        std::string tmp(start, (size_t)(p_ - start));
        char* endp = nullptr;
        out.type = JVal::NUM;
        out.num = std::strtod(tmp.c_str(), &endp);
        return endp && *endp == '\0';
    }

    bool parse_value(JVal& out, int depth) {
        if (depth > 64) return false;
        skip_ws();
        if (p_ >= e_) return false;
        char c = *p_;
        if (c == '{') {
            ++p_;
            out.type = JVal::OBJ;
            out.obj.clear();
            skip_ws();
            if (p_ < e_ && *p_ == '}') { ++p_; return true; }
            while (true) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (p_ >= e_ || *p_ != ':') return false;
                ++p_;
                JVal v;
                const bool root_ids = depth == 0 &&
                    (key == "prompt_token_ids" || (key == "prompt" && peek_int_array()));
                if (root_ids) {
                    if (out.has(key.c_str()) || !parse_ids(v)) return false;
                } else if (!parse_value(v, depth + 1)) return false;
                out.obj.emplace_back(std::move(key), std::move(v));
                skip_ws();
                if (p_ >= e_) return false;
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == '}') { ++p_; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++p_;
            out.type = JVal::ARR;
            out.arr.clear();
            skip_ws();
            if (p_ < e_ && *p_ == ']') { ++p_; return true; }
            while (true) {
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p_ >= e_) return false;
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == ']') { ++p_; return true; }
                return false;
            }
        }
        if (c == '"') {
            out.type = JVal::STR;
            return parse_string(out.str);
        }
        if (c == 't') { out.type = JVal::BOOL; out.b = true; return lit("true", 4); }
        if (c == 'f') { out.type = JVal::BOOL; out.b = false; return lit("false", 5); }
        if (c == 'n') { out.type = JVal::NUL; return lit("null", 4); }
        return parse_number(out);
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
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

static bool send_json(int fd, int status, const char* status_text, const std::string& body) {
    char hdr[256];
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

static bool send_sse_headers(int fd) {
    const char* hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n\r\n";
    return send_str(fd, hdr);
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
    size_t pos = (line_end == std::string::npos) ? head.size() : line_end + 2;
    while (pos < head.size()) {
        size_t next = head.find("\r\n", pos);
        std::string line = head.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string key = lower_ascii(line.substr(0, colon));
            std::string val = line.substr(colon + 1);
            while (!val.empty() && (val[0] == ' ' || val[0] == '\t')) val.erase(val.begin());
            if (key == "content-length") {
                content_length = (size_t)std::strtoull(val.c_str(), nullptr, 10);
            }
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }
    if (content_length > (16u << 20)) return false;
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

struct SseContext {
    int fd = -1;
    bool chat = false;
    bool ok = true;
    bool got_first = false;
    std::string id;
    std::string model;
    long long created = 0;
    const BpeTokenizer* tok = nullptr;
    std::string pending;
};

static bool client_gone(void* user) {
    auto& ctx = *static_cast<SseContext*>(user);
    if (!ctx.ok || g_http_stop.load()) return true;
    pollfd pfd{ctx.fd, POLLRDHUP, 0};
    int n = ::poll(&pfd, 1, 0);
    if ((n < 0 && errno != EINTR) || (pfd.revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)))
        ctx.ok = false;
    return !ctx.ok;
}

static bool sse_emit_chunk(SseContext& ctx, const std::string& text, const char* finish_reason,
                           const aldrise_dsv41::GenerationMetrics* metrics) {
    if (!ctx.ok) return false;
    std::string obj;
    obj.reserve(text.size() + 256);
    obj += "data: {\"id\":\"";
    obj += json_escape(ctx.id);
    obj += "\",\"object\":\"";
    obj += ctx.chat ? "chat.completion.chunk" : "text_completion";
    obj += "\",\"created\":";
    obj += std::to_string(ctx.created);
    obj += ",\"model\":\"";
    obj += json_escape(ctx.model);
    obj += "\",\"choices\":[{";
    if (ctx.chat && finish_reason) {
        obj += "\"index\":0,\"delta\":{},";
    } else if (ctx.chat) {
        obj += "\"index\":0,\"delta\":{";
        if (!ctx.got_first) {
            obj += "\"role\":\"assistant\",";
            ctx.got_first = true;
        }
        obj += "\"content\":\"";
        obj += json_escape(text);
        obj += "\"},";
    } else {
        obj += "\"index\":0,\"text\":\"";
        obj += json_escape(text);
        obj += "\",";
    }
    obj += "\"finish_reason\":";
    if (finish_reason) {
        obj += "\"";
        obj += finish_reason;
        obj += "\"";
    } else {
        obj += "null";
    }
    if (finish_reason && metrics) {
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
    ctx.ok = send_str(ctx.fd, obj);
    return ctx.ok;
}

static void sse_on_token(int32_t token_id, void* user) {
    SseContext* ctx = reinterpret_cast<SseContext*>(user);
    if (!ctx || !ctx->ok) return;
    ctx->pending += ctx->tok->decode_token(token_id);
    size_t good = valid_utf8_prefix(ctx->pending);
    if (good > 0) {
        std::string text = ctx->pending.substr(0, good);
        ctx->pending.erase(0, good);
        sse_emit_chunk(*ctx, text, nullptr, nullptr);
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
        tv.tv_sec = 1;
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
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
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

        if (req.method == "GET" && req.path == "/v1/models") {
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"";
            body += model_name;
            body += "\",\"object\":\"model\",\"owned_by\":\"aldrise\"}]}";
            send_json(cfd, 200, "OK", body);
            ::close(cfd);
            continue;
        }

        if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
            JVal root;
            JsonParser jp(req.body.data(), req.body.size(), engine.max_seq_len());
            if (!jp.parse(root) || root.type != JVal::OBJ) {
                send_json(cfd, 400, "Bad Request",
                          "{\"error\":{\"message\":\"invalid JSON body\",\"type\":\"invalid_request_error\"}}");
                ::close(cfd);
                continue;
            }
            std::string prompt = root.str_or("prompt", root.str_or("text", ""));
            bool add_special = root.bool_or("add_special_tokens", false);
            auto ids = tokenizer.encode(prompt, add_special);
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

        if (req.method == "POST" &&
            (req.path == "/v1/completions" || req.path == "/v1/chat/completions")) {
            bool is_chat = (req.path == "/v1/chat/completions");
            JVal root;
            JsonParser jp(req.body.data(), req.body.size(), engine.max_seq_len());
            if (!jp.parse(root) || root.type != JVal::OBJ) {
                send_json(cfd, 400, "Bad Request",
                          "{\"error\":{\"message\":\"invalid JSON body or prompt_token_ids\",\"type\":\"invalid_request_error\"}}");
                ::close(cfd);
                continue;
            }
            std::string model = root.str_or("model", model_name);
            auto gp = engine.request_defaults();
            gp.prefix_cache = root.bool_or("prefix_cache", true);
            if (const JVal* cs = root.find("cache_salt")) {
                if (cs->type == JVal::STR) gp.cache_salt = cs->str;
                else if (cs->type == JVal::NUM) {
                    char sb[64];
                    std::snprintf(sb, sizeof(sb), "%.17g", cs->num);
                    gp.cache_salt = sb;
                } else if (cs->type == JVal::BOOL) {
                    gp.cache_salt = cs->b ? "true" : "false";
                }
            }
            gp.cancelled = client_gone;
            bool logprobs_requested = false;
            if (const JVal* lpj = root.find("logprobs")) {
                if (lpj->type == JVal::NUM) logprobs_requested = lpj->num >= 1.0;
                else if (lpj->type == JVal::BOOL) logprobs_requested = lpj->b;
            }
            const bool echo_flag = root.bool_or("echo", false);
            const bool echo_logprobs = echo_flag && logprobs_requested && !is_chat;
            gp.echo_logprobs = echo_logprobs;
            const double raw_max_tok = root.num_or("max_tokens", root.num_or("max_completion_tokens", 256.0));
            const int max_out_cap = engine.max_seq_len() > 0 ? engine.max_seq_len() : 1048576;
            if (!std::isfinite(raw_max_tok) || raw_max_tok <= 0.0) gp.max_tokens = 0;
            else if (raw_max_tok >= static_cast<double>(max_out_cap)) gp.max_tokens = max_out_cap;
            else gp.max_tokens = static_cast<int>(raw_max_tok);
            gp.temperature = (float)root.num_or("temperature", 0.0);
            double seed=root.num_or("seed",0);
            double depth=root.num_or("fork_depth",gp.fork_depth);
            const auto bad_number=[&](const char* key){
                const auto* v=root.find(key);
                return v && v->type!=JVal::NUM;
            };
            if (bad_number("seed") || bad_number("temperature") || bad_number("fork_depth") ||
                !std::isfinite(gp.temperature) || gp.temperature<0 || !(seed>=0 && seed<=9007199254740991.0)
                 || seed!=std::floor(seed) || !(depth>=0 && depth<=3) || depth!=std::floor(depth)
                 || (gp.temperature>0 && (root.num_or("top_p",1)!=1 || root.num_or("top_k",0)!=0))) {
                send_json(cfd,400,"Bad Request",R"({"error":{"message":"Expected finite T>=0, integer seed 0..2^53-1, fork_depth 0..3 and unrestricted sampling"}})");
                ::close(cfd);continue;
            }
            gp.fork_depth=int(depth);
            gp.verify_cut=root.bool_or("verify_cut",gp.verify_cut);
            gp.draft_svd=root.bool_or("draft_svd",gp.draft_svd);
            gp.seed=uint64_t(seed);
            if (gp.temperature>0 && !root.has("seed") &&
                getrandom(&gp.seed,sizeof(gp.seed),0)!=sizeof(gp.seed)) {
                send_json(cfd,500,"Server Error",R"({"error":{"message":"No sampling entropy"}})");
                ::close(cfd);continue;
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
            std::vector<int32_t> prompt_ids;
            bool pre_tokenized = false;
            for (auto& field : root.obj) {
                if (field.second.type == JVal::INT_ARR) {
                    prompt_ids = std::move(field.second.ids);
                    pre_tokenized = true;
                    break;
                }
            }
            if (pre_tokenized) {
                // Raw token IDs: /v1/completions accepts "prompt": [int,...] or "prompt_token_ids".
            } else if (is_chat) {
                const JVal* msgs = root.find("messages");
                if (msgs && msgs->type == JVal::ARR) {
                    std::vector<std::pair<std::string, std::string>> messages;
                    for (const auto& mj : msgs->arr) {
                        if (mj.type != JVal::OBJ) continue;
                        std::string role = mj.str_or("role", "user");
                        std::string content;
                        const JVal* cj = mj.find("content");
                        if (cj) {
                            if (cj->type == JVal::STR) {
                                content = cj->str;
                            } else if (cj->type == JVal::ARR) {
                                for (size_t k = 0; k < cj->arr.size(); ++k) {
                                    const JVal& part = cj->arr[k];
                                    if (part.type == JVal::OBJ) {
                                        std::string t = part.str_or("text", "");
                                        if (!t.empty()) {
                                            if (!content.empty()) content += "\n\n";
                                            content += t;
                                        }
                                    } else if (part.type == JVal::STR) {
                                        if (!content.empty()) content += "\n\n";
                                        content += part.str;
                                    }
                                }
                            }
                        }
                        messages.emplace_back(role, content);
                    }
                    bool enable_thinking = false;
                    if (root.has("enable_thinking")) {
                        enable_thinking = root.bool_or("enable_thinking", false);
                    } else if (root.has("thinking")) {
                        const JVal* tj = root.find("thinking");
                        if (tj && tj->type == JVal::BOOL) enable_thinking = tj->b;
                    } else if (root.has("thinking_mode")) {
                        enable_thinking = (root.str_or("thinking_mode", "chat") == "thinking");
                    } else if (const JVal* ck = root.find("chat_template_kwargs")) {
                        if (ck && ck->type == JVal::OBJ) {
                            if (ck->has("thinking_mode"))
                                enable_thinking = (ck->str_or("thinking_mode", "chat") == "thinking");
                            else if (ck->has("enable_thinking"))
                                enable_thinking = ck->bool_or("enable_thinking", false);
                            else if (ck->has("thinking"))
                                enable_thinking = ck->bool_or("thinking", false);
                        }
                    }
                    prompt_ids = tokenizer.encode_chat(messages, enable_thinking);
                }
            } else {
                const JVal* pj = root.find("prompt");
                std::string prompt;
                if (pj) {
                    if (pj->type == JVal::STR) prompt = pj->str;
                    else if (pj->type == JVal::ARR && !pj->arr.empty() && pj->arr[0].type == JVal::STR)
                        prompt = pj->arr[0].str;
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

            std::vector<int32_t> out_ids;
            std::vector<float> prompt_logprobs;
            if (echo_logprobs) gp.out_logprobs = &prompt_logprobs;
            GenerationMetrics metrics;

            SseContext ctx;
            ctx.fd = cfd;
            ctx.chat = is_chat;
            ctx.id = id;
            ctx.model = model;
            ctx.created = created;
            ctx.tok = &tokenizer;
            if (stream) ctx.ok = send_sse_headers(cfd);

            // ---- Wave 30 + FIX A: continuous-batching path ----
            // Greedy requests are batched; T>0 / echo_logprobs / warm-hit
            // requests are queued as exclusive and run through the exact
            // single-stream generate() path in lockstep across Ranks 0..3.
            if (engine.batch_service_enabled()) {
                auto breq = std::make_shared<batch::Request>();
                static std::atomic<unsigned long long> bseq{0};
                breq->id = bseq.fetch_add(1, std::memory_order_relaxed);
                breq->exclusive = (gp.temperature > 0.0f || echo_logprobs);
                if (echo_logprobs) breq->prompt_ids = prompt_ids;
                else breq->prompt_ids = std::move(prompt_ids);
                breq->cfg.max_tokens = gp.max_tokens;
                breq->cfg.ignore_eos = gp.ignore_eos;
                breq->cfg.eos_token_id = gp.eos_token_id;
                breq->cfg.temperature = gp.temperature;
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
                {
                    const int room = engine.max_seq_len() - int(breq->prompt_ids.size());
                    if (breq->cfg.max_tokens > room) breq->cfg.max_tokens = std::max(0, room);
                }
                breq->metrics.tokenize_ms = tokenize_ms;
                breq->prompt_len = int(breq->prompt_ids.size());
                breq->enqueue_ms = steady_ms_now();
                if (!engine.batch_submit(breq)) {
                    if (stream)
                        send_str(cfd, R"(data: {"error":{"message":"batch submit failed","type":"server_error"}})" "\n\n");
                    else
                        send_json(cfd, 500, "Internal Server Error",
                                  R"({"error":{"message":"batch submit failed","type":"server_error"}})");
                    ::close(cfd);
                    continue;
                }
                if (stream) {
                    std::vector<int32_t> batch_toks;
                    batch_toks.reserve(32);
                    while (true) {
                        batch_toks.clear();
                        if (breq->wait_tokens(batch_toks, 50)) {
                            // Wave 50: coalesce an entire verified round into ONE UTF-8 decode + ONE send()!
                            if (ctx.ok) {
                                for (int32_t t : batch_toks) ctx.pending += tokenizer.decode_token(t);
                                size_t good = valid_utf8_prefix(ctx.pending);
                                if (good > 0) {
                                    std::string text = ctx.pending.substr(0, good);
                                    ctx.pending.erase(0, good);
                                    sse_emit_chunk(ctx, text, nullptr, nullptr);
                                }
                            }
                            if (!ctx.ok) { breq->cancel(); break; }
                            continue;
                        }
                        if (client_gone(&ctx)) { breq->cancel(); break; }
                        if (breq->is_finished()) break;
                    }
                    if (!client_gone(&ctx) && breq->is_finished()) {
                        if (breq->failed) {
                            send_str(cfd, R"(data: {"error":{"message":"generation failed","type":"server_error"}})" "\n\n");
                        } else {
                            GenerationMetrics gm;
                            batch_metrics_to_gen(breq->metrics, gm);
                            if (!ctx.pending.empty() && ctx.ok) {
                                sse_emit_chunk(ctx, ctx.pending, nullptr, nullptr);
                                ctx.pending.clear();
                            }
                            const char* finish = breq->finish_reason.empty() ? "stop"
                                                : breq->finish_reason.c_str();
                            if (!ctx.got_first && is_chat) sse_emit_chunk(ctx, "", nullptr, nullptr);
                            if (sse_emit_chunk(ctx, "", finish, &gm))
                                send_str(cfd, "data: [DONE]\n\n");
                        }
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
                            std::vector<int32_t> btok;
                            breq->drain_tokens(btok);
                            // drain_tokens only pops queued; use emitted_tokens for full history.
                            btok = breq->emitted_tokens;
                            std::string text = tokenizer.decode(btok);
                            const char* finish = breq->finish_reason.empty() ? "stop"
                                                : breq->finish_reason.c_str();
                            std::string body;
                            body.reserve(text.size() * 2 + 512);
                            body += "{\"id\":\"";
                            body += json_escape(id);
                            body += "\",\"object\":\"";
                            body += is_chat ? "chat.completion" : "text_completion";
                            body += "\",\"created\":";
                            body += std::to_string(created);
                            body += ",\"model\":\"";
                            body += json_escape(model);
                            body += "\",\"choices\":[{";
                            if (is_chat) {
                                body += "\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
                                body += json_escape(text);
                                body += "\"},\"finish_reason\":\"";
                            } else {
                                body += "\"index\":0,\"text\":\"";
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
                            }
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
                ::close(cfd);
                continue;
            }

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
            if (client_gone(&ctx)) {
                ::close(cfd);
                continue;
            }
            if (!ok) {
                if (stream)
                    send_str(cfd, R"(data: {"error":{"message":"generation failed","type":"server_error"}})" "\n\n");
                else
                    send_json(cfd, 500, "Internal Server Error",
                              R"({"error":{"message":"generation failed","type":"server_error"}})");
                ::close(cfd);
                continue;
            }
            if (stream) {
                if (!ctx.pending.empty() && ctx.ok) {
                    sse_emit_chunk(ctx, ctx.pending, nullptr, nullptr);
                    ctx.pending.clear();
                }
                const char* finish = (metrics.output_tokens >= gp.max_tokens &&
                                      gp.max_tokens > 0) ? "length" : "stop";
                if (!ctx.got_first && is_chat) sse_emit_chunk(ctx, "", nullptr, nullptr);
                if (sse_emit_chunk(ctx, "", finish, &metrics)) send_str(cfd, "data: [DONE]\n\n");
            } else {
                std::string text = tokenizer.decode(out_ids);
                const char* finish = (metrics.output_tokens >= gp.max_tokens &&
                                      gp.max_tokens > 0) ? "length" : "stop";
                std::string body;
                body.reserve(text.size() * 2 + 512);
                body += "{\"id\":\"";
                body += json_escape(id);
                body += "\",\"object\":\"";
                body += is_chat ? "chat.completion" : "text_completion";
                body += "\",\"created\":";
                body += std::to_string(created);
                body += ",\"model\":\"";
                body += json_escape(model);
                body += "\",\"choices\":[{";
                if (is_chat) {
                    body += "\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
                    body += json_escape(text);
                    body += "\"},\"finish_reason\":\"";
                } else {
                    body += "\"index\":0,\"text\":\"";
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
                }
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
