#pragma once
// ============================================================================
// v2_chat_template.h
// Pure C++17, zero-Python-dependency serving frontend for ALDRISE Engine
// DeepSeek-V4.1-Flash-1214 (V2).
//
// Provides:
//   1. Self-contained JSON value/parser/serializer (insertion-order preserving,
//      exact int/float fidelity, UTF-8 safe `ensure_ascii=False`, Python
//      `json.dumps` parity via `to_json_py` + compact `to_json_compact`).
//   2. Byte-for-byte DeepSeek-V4.1 chat template renderer matching
//      `DeepSeek-V4.1-Flash-1214/chat_template.jinja` (`render_deepseek_chat_template`),
//      plus opt-in `is_title_gen_request` detector.
//   3. Non-streaming & streaming `<think>...</think>` splitters
//      (`split_think_text`, `ThinkStreamSplitter`).
//   4. Non-streaming & streaming DeepSeek DSML tool-call parsers/filters
//      (`parse_dsml_tool_calls`, `DsmlToolStreamFilter`) + OpenAI JSON formatters.
//   5. Exact non-streaming-parity stop sequence filter (`StopSequenceFilter`,
//      `apply_stop_sequences`, `extract_stop_sequences`).
//   6. Native Anthropic Messages API (`/v1/messages` & `/v1/messages/count_tokens`)
//      converter, JSON response formatter, and SSE writer
//      (`convert_anthropic_to_deepseek_chat`, `format_anthropic_json_response`,
//      `AnthropicSseWriter`).
//   7. OpenAI first-token chat logprobs validator/formatter, `stream_options`
//      helper, and Prometheus `/metrics` formatter.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace aldrise_dsv41 {
namespace serving {

// ============================================================================
// 1. UTF-8 safe JSON escaping & Self-contained JSON DOM / Parser / Serializer
// ============================================================================

inline std::string json_escape_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", int(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
            ++i;
            continue;
        }
        // Validate multi-byte UTF-8 sequence (RFC 3629); emit valid UTF-8
        // bytes verbatim (ensure_ascii=False), replace invalid lone bytes
        // with \uFFFD.
        size_t len = 0;
        if (c >= 0xC2 && c <= 0xDF) {
            len = 2;
        } else if (c >= 0xE0 && c <= 0xEF) {
            len = 3;
        } else if (c >= 0xF0 && c <= 0xF4) {
            len = 4;
        }
        bool ok = (len != 0) && (i + len <= n);
        if (ok) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if (len == 2) {
                ok = (c1 >= 0x80 && c1 <= 0xBF);
            } else if (len == 3) {
                const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
                bool c1_ok = (c1 >= 0x80 && c1 <= 0xBF);
                if (c == 0xE0) c1_ok = (c1 >= 0xA0 && c1 <= 0xBF);
                else if (c == 0xED) c1_ok = (c1 >= 0x80 && c1 <= 0x9F);
                ok = c1_ok && (c2 >= 0x80 && c2 <= 0xBF);
            } else {
                const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
                const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
                bool c1_ok = (c1 >= 0x80 && c1 <= 0xBF);
                if (c == 0xF0) c1_ok = (c1 >= 0x90 && c1 <= 0xBF);
                else if (c == 0xF4) c1_ok = (c1 >= 0x80 && c1 <= 0x8F);
                ok = c1_ok && (c2 >= 0x80 && c2 <= 0xBF) &&
                     (c3 >= 0x80 && c3 <= 0xBF);
            }
        }
        if (ok) {
            out.append(s, i, len);
            i += len;
        } else {
            out += "\\uFFFD";
            ++i;
        }
    }
    return out;
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline std::string ascii_lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

inline std::string ascii_trim(const std::string& s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' ||
                     s[a] == '\r' || s[a] == '\f' || s[a] == '\v')) {
        ++a;
    }
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' ||
                     s[b - 1] == '\r' || s[b - 1] == '\f' || s[b - 1] == '\v')) {
        --b;
    }
    return s.substr(a, b - a);
}

inline bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           std::memcmp(s.data() + (s.size() - suffix.size()), suffix.data(), suffix.size()) == 0;
}

inline bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           std::memcmp(s.data(), prefix.data(), prefix.size()) == 0;
}

inline std::string next_unique_hex12() {
    static std::atomic<uint64_t> counter{1};
    uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    uint64_t ts = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    // SplitMix64 mixing for collision-free 48-bit hex suffix.
    uint64_t z = (ts ^ (seq * 0x9E3779B97F4A7C15ULL)) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%012llx",
                  static_cast<unsigned long long>(z & 0xFFFFFFFFFFFFULL));
    return std::string(buf);
}

// Format IEEE-754 double identically to Python `json.dumps(float_val)` (shortest
// round-trip decimal, fixed in [1e-4, 1e16) with trailing `.0` for integral
// floats, scientific outside).
inline std::string format_py_double(double d) {
    if (!std::isfinite(d)) {
        if (std::isnan(d)) return "NaN";
        return std::signbit(d) ? "-Infinity" : "Infinity";
    }
    if (d == 0.0) {
        return std::signbit(d) ? "-0.0" : "0.0";
    }
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::scientific);
    if (res.ec != std::errc{}) {
        std::snprintf(buf, sizeof(buf), "%.17g", d);
        std::string fallback(buf);
        if (fallback.find('.') == std::string::npos &&
            fallback.find('e') == std::string::npos &&
            fallback.find('E') == std::string::npos) {
            fallback += ".0";
        }
        return fallback;
    }
    std::string sci(buf, res.ptr);
    // sci has form: [-]d[.ddd]e[+|-]dd[d]
    bool neg = (!sci.empty() && sci[0] == '-');
    size_t pos = neg ? 1 : 0;
    size_t epos = sci.find('e', pos);
    if (epos == std::string::npos) epos = sci.find('E', pos);
    if (epos == std::string::npos) return sci;

    int exp = 0;
    const char* exp_start = sci.data() + epos + 1;
    if (exp_start < sci.data() + sci.size() && *exp_start == '+') ++exp_start;
    std::from_chars(exp_start, sci.data() + sci.size(), exp);
    if (exp >= 16 || exp < -4) {
        // Keep exact scientific notation (matches Python e.g. 1e+16, 1e-05).
        return sci;
    }

    // Extract shortest mantissa digits without decimal point.
    std::string digits;
    digits.reserve(epos - pos);
    for (size_t i = pos; i < epos; ++i) {
        if (sci[i] != '.') digits.push_back(sci[i]);
    }

    std::string out;
    out.reserve(digits.size() + 24);
    if (neg) out.push_back('-');
    // Value is digits[0].digits[1..] * 10^exp -> decimal point goes after
    // (exp + 1) digits.
    const int int_digits = exp + 1;
    if (int_digits <= 0) {
        out += "0.";
        out.append(static_cast<size_t>(-int_digits), '0');
        out += digits;
    } else if (static_cast<size_t>(int_digits) >= digits.size()) {
        out += digits;
        out.append(static_cast<size_t>(int_digits) - digits.size(), '0');
        out += ".0";
    } else {
        out.append(digits, 0, static_cast<size_t>(int_digits));
        out.push_back('.');
        out.append(digits, static_cast<size_t>(int_digits), std::string::npos);
    }
    return out;
}

struct JsonVal {
    enum class Type { Null = 0, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bv = false;
    bool is_int = false;
    int64_t iv = 0;
    double dv = 0.0;
    std::string num_raw;
    std::string sv;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    bool is_null()   const { return type == Type::Null; }
    bool is_bool()   const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_integer() const { return type == Type::Number && is_int; }
    bool is_string() const { return type == Type::String; }
    bool is_array()  const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    static JsonVal make_null() {
        JsonVal v;
        v.type = Type::Null;
        return v;
    }
    static JsonVal make_bool(bool b) {
        JsonVal v;
        v.type = Type::Bool;
        v.bv = b;
        return v;
    }
    static JsonVal make_int(int64_t x) {
        JsonVal v;
        v.type = Type::Number;
        v.is_int = true;
        v.iv = x;
        v.dv = static_cast<double>(x);
        v.num_raw = std::to_string(x);
        return v;
    }
    static JsonVal make_double(double x) {
        JsonVal v;
        v.type = Type::Number;
        v.is_int = false;
        v.iv = 0;
        v.dv = x;
        v.num_raw = format_py_double(x);
        return v;
    }
    static JsonVal make_string(std::string s) {
        JsonVal v;
        v.type = Type::String;
        v.sv = std::move(s);
        return v;
    }
    static JsonVal make_array(std::vector<JsonVal> a = {}) {
        JsonVal v;
        v.type = Type::Array;
        v.arr = std::move(a);
        return v;
    }
    static JsonVal make_object(std::vector<std::pair<std::string, JsonVal>> o = {}) {
        JsonVal v;
        v.type = Type::Object;
        v.obj = std::move(o);
        return v;
    }

    const JsonVal* find(const char* k) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == k) return &kv.second;
        }
        return nullptr;
    }
    const JsonVal* find(const std::string& k) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == k) return &kv.second;
        }
        return nullptr;
    }
    JsonVal* find_mut(const std::string& k) {
        if (type != Type::Object) return nullptr;
        for (auto& kv : obj) {
            if (kv.first == k) return &kv.second;
        }
        return nullptr;
    }
    bool has(const char* k) const { return find(k) != nullptr; }
    bool has(const std::string& k) const { return find(k) != nullptr; }

    // Python dict semantics: updates in-place preserving original key position
    // if key already exists, otherwise appends at the end.
    void set(const std::string& k, JsonVal v) {
        if (type != Type::Object) {
            type = Type::Object;
            obj.clear();
        }
        for (auto& kv : obj) {
            if (kv.first == k) {
                kv.second = std::move(v);
                return;
            }
        }
        obj.emplace_back(k, std::move(v));
    }

    std::string str_or(const char* k, const std::string& def) const {
        const JsonVal* v = find(k);
        return (v && v->type == Type::String) ? v->sv : def;
    }
    double num_or(const char* k, double def) const {
        const JsonVal* v = find(k);
        return (v && v->type == Type::Number) ? v->dv : def;
    }
    int64_t int_or(const char* k, int64_t def) const {
        const JsonVal* v = find(k);
        if (!v || v->type != Type::Number) return def;
        return v->is_int ? v->iv : static_cast<int64_t>(v->dv);
    }
    bool bool_or(const char* k, bool def) const {
        const JsonVal* v = find(k);
        if (!v) return def;
        if (v->type == Type::Bool) return v->bv;
        if (v->type == Type::Number) return v->is_int ? (v->iv != 0) : (v->dv != 0.0);
        return def;
    }
};

// Python truthiness semantics matching Jinja2.
inline bool is_truthy(const JsonVal* v) {
    if (!v) return false;
    switch (v->type) {
        case JsonVal::Type::Null:   return false;
        case JsonVal::Type::Bool:   return v->bv;
        case JsonVal::Type::Number: return v->is_int ? (v->iv != 0) : (v->dv != 0.0);
        case JsonVal::Type::String: return !v->sv.empty();
        case JsonVal::Type::Array:  return !v->arr.empty();
        case JsonVal::Type::Object: return !v->obj.empty();
    }
    return false;
}
inline bool is_truthy(const JsonVal& v) { return is_truthy(&v); }

namespace detail {

class JsonParserImpl {
public:
    JsonParserImpl(const char* data, size_t len,
                   std::vector<int32_t>* fast_root_ids = nullptr,
                   bool* out_pre_tokenized = nullptr,
                   size_t max_ids = 0,
                   int32_t max_vocab_id = 0)
        : p_(data),
          e_(data + len),
          fast_root_ids_(fast_root_ids),
          out_pre_tokenized_(out_pre_tokenized),
          max_ids_(max_ids),
          max_vocab_id_(max_vocab_id) {}

    bool parse(JsonVal& out) {
        if (out_pre_tokenized_) *out_pre_tokenized_ = false;
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return p_ == e_;
    }

private:
    const char* p_;
    const char* e_;
    std::vector<int32_t>* fast_root_ids_ = nullptr;
    bool* out_pre_tokenized_ = nullptr;
    size_t max_ids_ = 0;
    int32_t max_vocab_id_ = 0;

    bool peek_int_array() const {
        if (p_ >= e_ || *p_ != '[') return false;
        const char* q = p_ + 1;
        while (q < e_ && (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) ++q;
        if (q < e_ && *q == ']') return true;
        return q < e_ && *q >= '0' && *q <= '9';
    }

    // Zero-DOM fast path for root prompt_token_ids / prompt:[int,...].
    bool parse_root_ids(std::vector<int32_t>& ids) {
        skip_ws();
        if (p_ == e_ || *p_++ != '[') return false;
        ids.clear();
        skip_ws();
        if (p_ < e_ && *p_ == ']') { ++p_; return true; }
        for (;;) {
            skip_ws();
            if (p_ == e_ || *p_ < '0' || *p_ > '9') return false;
            if (max_ids_ > 0 && ids.size() >= max_ids_) return false;
            int32_t id = 0;
            auto end = std::from_chars(p_, e_, id);
            if (end.ec != std::errc{} || id < 0 ||
                (max_vocab_id_ > 0 && id >= max_vocab_id_) ||
                (*p_ == '0' && end.ptr != p_ + 1)) {
                return false;
            }
            ids.push_back(id);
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

    bool lit(const char* s, size_t n) {
        if (static_cast<size_t>(e_ - p_) < n) return false;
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
            v = (v << 4) | static_cast<uint32_t>(h);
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
            const char* run = p_;
            while (p_ < e_) {
                unsigned char c = static_cast<unsigned char>(*p_);
                if (c == '"' || c == '\\' || c < 0x20) break;
                ++p_;
            }
            if (p_ > run) out.append(run, static_cast<size_t>(p_ - run));
            if (p_ >= e_) return false;
            unsigned char c = static_cast<unsigned char>(*p_++);
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= e_) return false;
                char esc = *p_++;
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (e_ - p_ >= 2 && p_[0] == '\\' && p_[1] == 'u') {
                                p_ += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo)) return false;
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                                } else {
                                    append_utf8_cp(out, cp);
                                    cp = lo;
                                }
                            }
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                return false; // unescaped control char < 0x20
            }
        }
        return false;
    }

    bool parse_number(JsonVal& out) {
        const char* start = p_;
        if (p_ < e_ && *p_ == '-') ++p_;
        if (p_ >= e_) return false;
        if (*p_ == '0') {
            ++p_;
            if (p_ < e_ && *p_ >= '0' && *p_ <= '9') return false;
        } else if (*p_ >= '1' && *p_ <= '9') {
            while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        } else {
            return false;
        }
        bool is_float_syntax = false;
        if (p_ < e_ && *p_ == '.') {
            is_float_syntax = true;
            ++p_;
            if (p_ >= e_ || *p_ < '0' || *p_ > '9') return false;
            while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < e_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float_syntax = true;
            ++p_;
            if (p_ < e_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= e_ || *p_ < '0' || *p_ > '9') return false;
            while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        std::string raw(start, static_cast<size_t>(p_ - start));
        out.type = JsonVal::Type::Number;
        out.num_raw = raw;
        if (!is_float_syntax) {
            int64_t v = 0;
            auto r = std::from_chars(raw.data(), raw.data() + raw.size(), v);
            if (r.ec == std::errc{} && r.ptr == raw.data() + raw.size()) {
                out.is_int = true;
                out.iv = v;
                out.dv = static_cast<double>(v);
                if (v == 0) out.num_raw = "0"; // Python json.loads("-0") -> 0
                return true;
            }
            // Out-of-int64 integer: preserve raw digits and parse approximate double.
            char* endp = nullptr;
            out.is_int = false;
            out.iv = 0;
            out.dv = std::strtod(raw.c_str(), &endp);
            return endp && *endp == '\0';
        }
        char* endp = nullptr;
        out.is_int = false;
        out.iv = 0;
        out.dv = std::strtod(raw.c_str(), &endp);
        return endp && *endp == '\0';
    }

    bool parse_value(JsonVal& out, int depth) {
        if (depth > 128) return false;
        skip_ws();
        if (p_ >= e_) return false;
        char c = *p_;
        if (c == '{') {
            ++p_;
            out.type = JsonVal::Type::Object;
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
                skip_ws(); // most JSON writers put a space here; peek_int_array() needs '['
                JsonVal v;
                const bool root_ids = (depth == 0) && (fast_root_ids_ != nullptr) &&
                    (key == "prompt_token_ids" || (key == "prompt" && peek_int_array()));
                if (root_ids) {
                    if (out.has(key) || (out_pre_tokenized_ && *out_pre_tokenized_) ||
                        !parse_root_ids(*fast_root_ids_)) {
                        return false;
                    }
                    if (out_pre_tokenized_) *out_pre_tokenized_ = true;
                    v = JsonVal::make_null();
                } else if (!parse_value(v, depth + 1)) {
                    return false;
                }
                out.set(key, std::move(v));
                skip_ws();
                if (p_ >= e_) return false;
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == '}') { ++p_; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++p_;
            out.type = JsonVal::Type::Array;
            out.arr.clear();
            skip_ws();
            if (p_ < e_ && *p_ == ']') { ++p_; return true; }
            while (true) {
                JsonVal v;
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
            out.type = JsonVal::Type::String;
            return parse_string(out.sv);
        }
        if (c == 't') { out.type = JsonVal::Type::Bool; out.bv = true; return lit("true", 4); }
        if (c == 'f') { out.type = JsonVal::Type::Bool; out.bv = false; return lit("false", 5); }
        if (c == 'n') { out.type = JsonVal::Type::Null; return lit("null", 4); }
        return parse_number(out);
    }
};

inline bool is_pure_integer_digits(const std::string& s) {
    if (s.empty()) return false;
    size_t i = (s[0] == '-') ? 1 : 0;
    if (i >= s.size()) return false;
    for (; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
    }
    return true;
}

inline void serialize_json_impl(const JsonVal& v, bool py_spacing, std::string& out) {
    switch (v.type) {
        case JsonVal::Type::Null:
            out += "null";
            return;
        case JsonVal::Type::Bool:
            out += v.bv ? "true" : "false";
            return;
        case JsonVal::Type::Number:
            if (v.is_int) {
                out += std::to_string(v.iv);
            } else if (!v.num_raw.empty() && is_pure_integer_digits(v.num_raw)) {
                out += v.num_raw;
            } else {
                out += format_py_double(v.dv);
            }
            return;
        case JsonVal::Type::String:
            out.push_back('"');
            out += json_escape_utf8(v.sv);
            out.push_back('"');
            return;
        case JsonVal::Type::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += (py_spacing ? ", " : ",");
                serialize_json_impl(v.arr[i], py_spacing, out);
            }
            out.push_back(']');
            return;
        case JsonVal::Type::Object:
            out.push_back('{');
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += (py_spacing ? ", " : ",");
                out.push_back('"');
                out += json_escape_utf8(v.obj[i].first);
                out += (py_spacing ? "\": " : "\":");
                serialize_json_impl(v.obj[i].second, py_spacing, out);
            }
            out.push_back('}');
            return;
    }
}

} // namespace detail

inline bool parse_json(const char* data, size_t len, JsonVal& out) {
    out = JsonVal{};
    detail::JsonParserImpl p(data, len);
    return p.parse(out);
}

inline bool parse_json(const std::string& s, JsonVal& out) {
    return parse_json(s.data(), s.size(), out);
}

inline bool parse_json_with_fast_ids(const char* data, size_t len, JsonVal& out,
                                     std::vector<int32_t>* fast_root_ids,
                                     bool* out_pre_tokenized,
                                     size_t max_ids, int32_t max_vocab_id) {
    out = JsonVal{};
    detail::JsonParserImpl p(data, len, fast_root_ids, out_pre_tokenized,
                             max_ids, max_vocab_id);
    return p.parse(out);
}

// Python `json.dumps(x, ensure_ascii=False)` exact serializer (separators ", " / ": ").
inline std::string to_json_py(const JsonVal& v) {
    std::string out;
    out.reserve(64);
    detail::serialize_json_impl(v, true, out);
    return out;
}

// Compact JSON serializer (separators "," / ":"), `ensure_ascii=False`.
inline std::string to_json_compact(const JsonVal& v) {
    std::string out;
    out.reserve(64);
    detail::serialize_json_impl(v, false, out);
    return out;
}

// ============================================================================
// 2. Exact DeepSeek-V4.1-Flash-1214 Chat Template Renderer
//    Byte-for-byte port of `DeepSeek-V4.1-Flash-1214/chat_template.jinja`.
// ============================================================================

struct ChatRenderOptions {
    bool default_add_generation_prompt = true;
    bool normalize_tool_arguments = true; // Parse JSON string tool_calls[].function.arguments into objects
    bool normalize_developer_role = true; // Map role="developer" -> "system"
    bool stable_thinking_prefix = false;  // Wave 70-S: keep token-index-1 Reasoning Effort header invariant across thinking OFF<->ON toggles
};

struct ChatRenderResult {
    bool ok = false;
    std::string error;
    std::string rendered;
    bool starts_in_think = false;
    bool has_tools = false;
    bool thinking_enabled = false;
    int reasoning_budget = 75;
};

namespace detail {

inline const std::string& tok_bos()   { static const std::string s = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"; return s; }
inline const std::string& tok_eos()   { static const std::string s = "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"; return s; }
inline const std::string& tok_sys()   { static const std::string s = "<\xEF\xBD\x9C" "System\xEF\xBD\x9C>"; return s; }
inline const std::string& tok_usr()   { static const std::string s = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>"; return s; }
inline const std::string& tok_ast()   { static const std::string s = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>"; return s; }
inline const std::string& tok_rem()   { static const std::string s = "<\xEF\xBD\x9C" "latest_reminder\xEF\xBD\x9C>"; return s; }
inline const std::string& tok_img()   { static const std::string s = "<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>"; return s; }
inline const std::string& tok_dsml()  { static const std::string s = "\xEF\xBD\x9C" "DSML\xEF\xBD\x9C"; return s; }
inline const std::string& tok_dsml_open_prefix() { static const std::string s = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C"; return s; }

inline std::string join_strings(const std::vector<std::string>& parts, const std::string& sep) {
    if (parts.empty()) return {};
    size_t total = sep.size() * (parts.size() - 1);
    for (const auto& p : parts) total += p.size();
    std::string out;
    out.reserve(total);
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) out += sep;
        out += parts[i];
    }
    return out;
}

inline std::string py_str_repr(const JsonVal& v) {
    switch (v.type) {
        case JsonVal::Type::Null:   return "None";
        case JsonVal::Type::Bool:   return v.bv ? "True" : "False";
        case JsonVal::Type::Number: return v.is_int ? std::to_string(v.iv) : format_py_double(v.dv);
        case JsonVal::Type::String: return v.sv;
        case JsonVal::Type::Array:
        case JsonVal::Type::Object: return to_json_py(v);
    }
    return {};
}

inline bool joined_text_blocks(const JsonVal& blocks, std::string& out, std::string& err) {
    std::vector<std::string> parts;
    if (!blocks.is_array()) {
        out.clear();
        return true;
    }
    for (const auto& b : blocks.arr) {
        if (!b.is_object()) continue;
        std::string bt = b.str_or("type", "");
        if (bt == "text") {
            std::string txt = b.str_or("text", "");
            if (txt.find(tok_img()) != std::string::npos) {
                err = "Text block contains image placeholder " + tok_img() +
                      ". Images should be separate content blocks.";
                return false;
            }
            parts.push_back(std::move(txt));
        } else if (bt == "image" || bt == "image_url") {
            parts.push_back(tok_img());
        }
    }
    out = join_strings(parts, "\n\n");
    return true;
}

inline bool qualified_tool_name(std::string name, const JsonVal* ns_in,
                                std::string& out, std::string& err) {
    bool ns_has_val = false;
    std::string ns_str;
    if (ns_in && !ns_in->is_null()) {
        if (ns_in->is_object()) {
            const JsonVal* nn = ns_in->find("name");
            if (nn && !nn->is_null()) {
                ns_has_val = true;
                ns_str = nn->is_string() ? nn->sv : py_str_repr(*nn);
            }
        } else {
            ns_has_val = true;
            ns_str = ns_in->is_string() ? ns_in->sv : py_str_repr(*ns_in);
        }
    }
    size_t pos = name.find("::");
    if (pos != std::string::npos) {
        std::string p0 = name.substr(0, pos);
        std::string p1 = name.substr(pos + 2);
        if (ns_has_val && ns_str != p0) {
            err = "Conflicting tool namespaces: " + ns_str + " != " + p0;
            return false;
        }
        ns_has_val = true;
        ns_str = std::move(p0);
        name = std::move(p1);
    }
    if (name.find("::") != std::string::npos) {
        err = "Tool name must not contain '::': " + name;
        return false;
    }
    if (ns_has_val && ns_str.find("::") != std::string::npos) {
        err = "Tool namespace must not contain '::': " + ns_str;
        return false;
    }
    out = ns_has_val ? (ns_str + "::" + name) : name;
    return true;
}

inline bool render_tools_block(const JsonVal& tool_list, std::string& out, std::string& err) {
    std::vector<std::string> schemas;
    if (tool_list.is_array()) {
        for (const auto& tool : tool_list.arr) {
            if (!tool.is_object()) continue;
            const JsonVal* fn_ptr = tool.find("function");
            const JsonVal& fn = (fn_ptr && fn_ptr->is_object()) ? *fn_ptr : tool;
            const JsonVal* tool_ns = tool.find("namespace");
            const JsonVal* ns = (tool_ns && !tool_ns->is_null()) ? tool_ns : fn.find("namespace");

            JsonVal schema = JsonVal::make_object();
            for (const auto& kv : fn.obj) {
                if (kv.first != "namespace") {
                    schema.set(kv.first, kv.second);
                }
            }
            const JsonVal* fn_name_v = fn.find("name");
            std::string fn_name = (fn_name_v && fn_name_v->is_string())
                                      ? fn_name_v->sv
                                      : (fn_name_v ? py_str_repr(*fn_name_v) : std::string());
            std::string qname;
            if (!qualified_tool_name(fn_name, ns, qname, err)) return false;
            schema.set("name", JsonVal::make_string(qname));

            if (ns && ns->is_object()) {
                const JsonVal* ns_desc = ns->find("description");
                if (is_truthy(ns_desc)) {
                    std::string nd = ns_desc->is_string() ? ns_desc->sv : py_str_repr(*ns_desc);
                    const JsonVal* fn_desc = fn.find("description");
                    std::string fd = is_truthy(fn_desc)
                                         ? (fn_desc->is_string() ? fn_desc->sv : py_str_repr(*fn_desc))
                                         : std::string();
                    schema.set("description", JsonVal::make_string(nd + "\n" + fd));
                }
            }
            schemas.push_back(to_json_py(schema));
        }
    }

    out = "## Tools\n\n"
          "You have access to a set of tools to help answer the user's question. "
          "You can invoke tools by writing a \"<" + tok_dsml() + " calls>\" block like the following:\n\n"
          "<" + tok_dsml() + " calls>\n"
          "<" + tok_dsml() + " invoke name=\"$TOOL_NAME\">\n"
          "<" + tok_dsml() + " parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</" + tok_dsml() + " parameter>\n"
          "...\n"
          "</" + tok_dsml() + " invoke>\n"
          "<" + tok_dsml() + " invoke name=\"$TOOL_NAME2\">\n"
          "...\n"
          "</" + tok_dsml() + " invoke>\n"
          "</" + tok_dsml() + " calls>\n\n"
          "String parameters should be specified as is and set `string=\"true\"`. "
          "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
          "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
          "Otherwise, output directly after </think> with tool calls or final response.\n\n"
          "### Available Tool Schemas\n\n";
    out += join_strings(schemas, "\n");
    out += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    return true;
}

inline bool eval_thinking_alias(const JsonVal& v) {
    if (v.is_object()) {
        const JsonVal* t = v.find("type");
        if (t && t->is_string()) {
            std::string low = ascii_lower(t->sv);
            if (low == "disabled" || low == "off" || low == "none") return false;
            if (low == "enabled" || low == "adaptive" || low == "on") return true;
        }
    }
    return is_truthy(v);
}

inline bool task_token_for(const std::string& task, std::string& out_tok) {
    if (task == "action")    { out_tok = "<\xEF\xBD\x9C" "action\xEF\xBD\x9C>"; return true; }
    if (task == "query")     { out_tok = "<\xEF\xBD\x9C" "query\xEF\xBD\x9C>"; return true; }
    if (task == "authority") { out_tok = "<\xEF\xBD\x9C" "authority\xEF\xBD\x9C>"; return true; }
    if (task == "domain")    { out_tok = "<\xEF\xBD\x9C" "domain\xEF\xBD\x9C>"; return true; }
    if (task == "title")     { out_tok = "<\xEF\xBD\x9C" "title\xEF\xBD\x9C>"; return true; }
    if (task == "read_url")  { out_tok = "<\xEF\xBD\x9C" "read_url\xEF\xBD\x9C>"; return true; }
    return false;
}

} // namespace detail

inline ChatRenderResult render_deepseek_chat_template(const JsonVal& body,
                                                      const ChatRenderOptions& opts = {}) {
    ChatRenderResult res;
    if (!body.is_object()) {
        res.error = "request body must be a JSON object";
        return res;
    }

    const JsonVal* ctk = body.find("chat_template_kwargs");
    if (ctk && !ctk->is_object()) ctk = nullptr;

    // Resolve kwargs with chat_template_kwargs taking precedence over top-level.
    auto resolve_kw = [&](const char* key) -> const JsonVal* {
        if (ctk) {
            const JsonVal* v = ctk->find(key);
            if (v && !v->is_null()) return v;
        }
        const JsonVal* v = body.find(key);
        if (v && !v->is_null()) return v;
        return nullptr;
    };

    const JsonVal* kw_thinking_mode   = resolve_kw("thinking_mode");
    const JsonVal* kw_thinking        = resolve_kw("thinking");
    const JsonVal* kw_enable_thinking = resolve_kw("enable_thinking");
    const JsonVal* kw_drop_thinking   = resolve_kw("drop_thinking");
    const JsonVal* kw_reasoning_eff   = resolve_kw("reasoning_effort");
    const JsonVal* kw_add_gen_prompt  = resolve_kw("add_generation_prompt");
    const JsonVal* kw_stable_prefix   = resolve_kw("stable_thinking_prefix");
    const bool stable_thinking_prefix =
        kw_stable_prefix ? is_truthy(*kw_stable_prefix) : opts.stable_thinking_prefix;

    // 0a. Resolve thinking_mode.
    std::string thinking_mode;
    if (kw_thinking_mode) {
        if (kw_thinking_mode->is_string()) {
            thinking_mode = kw_thinking_mode->sv;
        } else {
            res.error = "Invalid thinking_mode `" + detail::py_str_repr(*kw_thinking_mode) +
                        "`, should be \"chat\" or \"thinking\"";
            return res;
        }
    } else if (kw_thinking) {
        thinking_mode = detail::eval_thinking_alias(*kw_thinking) ? "thinking" : "chat";
    } else if (kw_enable_thinking) {
        thinking_mode = is_truthy(*kw_enable_thinking) ? "thinking" : "chat";
    } else {
        bool eff_is_none = (kw_reasoning_eff && kw_reasoning_eff->is_string() &&
                            kw_reasoning_eff->sv == "none");
        thinking_mode = eff_is_none ? "chat" : "thinking";
    }
    if (thinking_mode != "chat" && thinking_mode != "thinking") {
        res.error = "Invalid thinking_mode `" + thinking_mode +
                    "`, should be \"chat\" or \"thinking\"";
        return res;
    }

    const bool drop_thinking = kw_drop_thinking ? is_truthy(*kw_drop_thinking) : true;
    const bool add_generation_prompt =
        kw_add_gen_prompt ? is_truthy(*kw_add_gen_prompt) : opts.default_add_generation_prompt;

    // 0b. Resolve reasoning_effort -> budget in [1, 100].
    int budget = 75;
    if (kw_reasoning_eff) {
        if (kw_reasoning_eff->is_string()) {
            const std::string& eff = kw_reasoning_eff->sv;
            if      (eff == "none")    budget = 75;
            else if (eff == "minimal") budget = 50;
            else if (eff == "low")     budget = 50;
            else if (eff == "medium")  budget = 75;
            else if (eff == "high")    budget = 75;
            else if (eff == "xhigh")   budget = 75;
            else if (eff == "max")     budget = 100;
            else {
                res.error = "Invalid reasoning effort: " + eff +
                            ", should be int within [1,100] or one of \"low\", \"high\", \"max\"";
                return res;
            }
        } else if (kw_reasoning_eff->is_integer() &&
                   kw_reasoning_eff->iv >= 1 && kw_reasoning_eff->iv <= 100) {
            budget = static_cast<int>(kw_reasoning_eff->iv);
        } else {
            res.error = "Invalid reasoning effort: " + detail::py_str_repr(*kw_reasoning_eff) +
                        ", should be int within [1,100] or one of \"low\", \"high\", \"max\"";
            return res;
        }
    }

    // Extract top-level tools (body.tools or ctk.tools).
    const JsonVal* top_tools = body.find("tools");
    if (!is_truthy(top_tools) && ctk) {
        const JsonVal* ctk_tools = ctk->find("tools");
        if (is_truthy(ctk_tools)) top_tools = ctk_tools;
    }

    // Extract messages array.
    const JsonVal* raw_msgs = body.find("messages");
    if (raw_msgs && !raw_msgs->is_null() && !raw_msgs->is_array()) {
        res.error = "messages must be a JSON array";
        return res;
    }

    // 1. Merge tool results (and consecutive user turns) into user messages
    //    made of content_blocks.
    std::vector<JsonVal> mns;
    if (raw_msgs && raw_msgs->is_array()) {
        for (const auto& orig_msg : raw_msgs->arr) {
            if (!orig_msg.is_object()) continue;
            JsonVal msg = orig_msg;
            std::string role = msg.str_or("role", "");
            if (opts.normalize_developer_role && role == "developer") {
                role = "system";
                msg.set("role", JsonVal::make_string("system"));
            }

            const JsonVal* content = msg.find("content");
            if (role == "user") {
                const JsonVal* cb = msg.find("content_blocks");
                if (cb && !cb->is_null()) content = cb;
            } else if (role == "tool") {
                const JsonVal* cb = msg.find("content_blocks");
                if (is_truthy(cb) && !(content && content->is_string())) content = cb;
            }
            const bool is_blocks = (content != nullptr && content->is_array());
            if (content && content->is_string() &&
                content->sv.find(detail::tok_img()) != std::string::npos) {
                res.error = "Message content contains image special token " + detail::tok_img() +
                            ". Images should be provided as image content blocks.";
                return res;
            }
            const JsonVal* rc = msg.find("reasoning_content");
            if (!rc || rc->is_null()) rc = msg.find("thinking");
            if (rc && rc->is_string() &&
                rc->sv.find(detail::tok_img()) != std::string::npos) {
                res.error = "reasoning_content contains image special token " + detail::tok_img();
                return res;
            }

            JsonVal* prev = mns.empty() ? nullptr : &mns.back();
            if (role == "tool") {
                JsonVal tblock = JsonVal::make_object();
                tblock.set("type", JsonVal::make_string("tool_result"));
                tblock.set("tool_use_id", JsonVal::make_string(msg.str_or("tool_call_id", "")));
                if (is_blocks) {
                    tblock.set("content", *content);
                } else if (is_truthy(content)) {
                    tblock.set("content", *content);
                } else {
                    tblock.set("content", JsonVal::make_string(""));
                }
                if (prev && prev->str_or("role", "") == "user") {
                    JsonVal* pcb = prev->find_mut("content_blocks");
                    if (pcb && pcb->is_array()) {
                        pcb->arr.push_back(std::move(tblock));
                    } else {
                        JsonVal arr = JsonVal::make_array();
                        arr.arr.push_back(std::move(tblock));
                        prev->set("content_blocks", std::move(arr));
                    }
                } else {
                    JsonVal u = JsonVal::make_object();
                    u.set("role", JsonVal::make_string("user"));
                    JsonVal arr = JsonVal::make_array();
                    arr.arr.push_back(std::move(tblock));
                    u.set("content_blocks", std::move(arr));
                    mns.push_back(std::move(u));
                }
            } else if (role == "user") {
                JsonVal blocks = JsonVal::make_array();
                if (is_blocks) {
                    blocks = *content;
                } else {
                    JsonVal tb = JsonVal::make_object();
                    tb.set("type", JsonVal::make_string("text"));
                    std::string txt;
                    if (content && content->is_string()) txt = content->sv;
                    else if (is_truthy(content)) txt = detail::py_str_repr(*content);
                    tb.set("text", JsonVal::make_string(std::move(txt)));
                    blocks.arr.push_back(std::move(tb));
                }
                const bool prev_has_task =
                    prev && prev->find("task") != nullptr && !prev->find("task")->is_null();
                if (prev && prev->str_or("role", "") == "user" && !prev_has_task) {
                    JsonVal* pcb = prev->find_mut("content_blocks");
                    if (pcb && pcb->is_array()) {
                        for (auto& b : blocks.arr) pcb->arr.push_back(std::move(b));
                    } else {
                        prev->set("content_blocks", std::move(blocks));
                    }
                } else {
                    msg.set("content_blocks", std::move(blocks));
                    mns.push_back(std::move(msg));
                }
            } else {
                // Normalize assistant tool_calls arguments if requested.
                if (role == "assistant" && opts.normalize_tool_arguments) {
                    JsonVal* tcs = msg.find_mut("tool_calls");
                    if (tcs && tcs->is_array()) {
                        for (auto& tc : tcs->arr) {
                            if (!tc.is_object()) continue;
                            JsonVal* fn = tc.find_mut("function");
                            if (!fn || !fn->is_object()) continue;
                            JsonVal* args = fn->find_mut("arguments");
                            if (!args || args->is_null()) {
                                fn->set("arguments", JsonVal::make_object());
                            } else if (args->is_string()) {
                                std::string trimmed = ascii_trim(args->sv);
                                if (trimmed.empty()) {
                                    *args = JsonVal::make_object();
                                } else {
                                    JsonVal parsed;
                                    if (parse_json(trimmed, parsed)) {
                                        if (parsed.is_object()) {
                                            *args = std::move(parsed);
                                        } else {
                                            JsonVal wrap = JsonVal::make_object();
                                            wrap.set("arguments", std::move(parsed));
                                            *args = std::move(wrap);
                                        }
                                    } else {
                                        JsonVal wrap = JsonVal::make_object();
                                        wrap.set("raw", JsonVal::make_string(args->sv));
                                        *args = std::move(wrap);
                                    }
                                }
                            }
                        }
                    }
                }
                mns.push_back(std::move(msg));
            }
        }
    }

    // Top-level tools attach to a leading system message, or to a new empty one.
    if (is_truthy(top_tools)) {
        if (!mns.empty() && mns[0].str_or("role", "") == "system") {
            if (!is_truthy(mns[0].find("tools"))) {
                mns[0].set("tools", *top_tools);
            }
        } else {
            JsonVal sys = JsonVal::make_object();
            sys.set("role", JsonVal::make_string("system"));
            sys.set("content", JsonVal::make_string(""));
            sys.set("tools", *top_tools);
            mns.insert(mns.begin(), std::move(sys));
        }
    }

    // 2. Reorder tool_result blocks to match the tool_calls order of the
    //    preceding assistant message (stable sort; unmatched -> order 0).
    std::vector<std::string> last_tc_ids;
    for (auto& m : mns) {
        std::string role = m.str_or("role", "");
        if (role == "assistant" && is_truthy(m.find("tool_calls"))) {
            last_tc_ids.clear();
            const JsonVal* tcs = m.find("tool_calls");
            if (tcs && tcs->is_array()) {
                for (const auto& tc : tcs->arr) {
                    std::string id;
                    if (tc.is_object()) {
                        const JsonVal* tid = tc.find("id");
                        if (is_truthy(tid) && tid->is_string()) {
                            id = tid->sv;
                        } else {
                            const JsonVal* fn = tc.find("function");
                            if (fn && fn->is_object()) {
                                const JsonVal* fid = fn->find("id");
                                if (is_truthy(fid) && fid->is_string()) id = fid->sv;
                            }
                        }
                    }
                    last_tc_ids.push_back(std::move(id));
                }
            }
        } else if (role == "user" && is_truthy(m.find("content_blocks"))) {
            JsonVal* cbs = m.find_mut("content_blocks");
            if (cbs && cbs->is_array()) {
                struct OrdBlock {
                    size_t order;
                    JsonVal block;
                };
                std::vector<OrdBlock> tblocks;
                for (const auto& b : cbs->arr) {
                    if (b.is_object() && b.str_or("type", "") == "tool_result") {
                        size_t ord = 0;
                        std::string tuid = b.str_or("tool_use_id", "");
                        for (size_t k = 0; k < last_tc_ids.size(); ++k) {
                            if (!last_tc_ids[k].empty() && last_tc_ids[k] == tuid) {
                                ord = k;
                            }
                        }
                        tblocks.push_back({ord, b});
                    }
                }
                if (tblocks.size() > 1) {
                    std::stable_sort(tblocks.begin(), tblocks.end(),
                                     [](const OrdBlock& a, const OrdBlock& b) {
                                         return a.order < b.order;
                                     });
                    size_t ti = 0;
                    for (auto& b : cbs->arr) {
                        if (b.is_object() && b.str_or("type", "") == "tool_result") {
                            b = std::move(tblocks[ti++].block);
                        }
                    }
                }
            }
        }
    }

    // Mid-conversation system messages count as user turns; user messages
    // holding only tool results do not. Tools anywhere disable drop_thinking.
    int last_user = -1;
    bool has_tools = false;
    for (size_t idx = 0; idx < mns.size(); ++idx) {
        const auto& m = mns[idx];
        std::string role = m.str_or("role", "");
        bool starts_turn = (role == "system" && idx > 0);
        if (role == "user") {
            const JsonVal* cbs = m.find("content_blocks");
            bool found = (!cbs || !cbs->is_array() || cbs->arr.empty());
            if (cbs && cbs->is_array()) {
                for (const auto& b : cbs->arr) {
                    if (!b.is_object()) continue;
                    std::string bt = b.str_or("type", "");
                    if (bt == "text" || bt == "image" || bt == "image_url") {
                        found = true;
                    }
                }
            }
            starts_turn = found;
        }
        if (starts_turn) last_user = static_cast<int>(idx);
        if (is_truthy(m.find("tools"))) has_tools = true;
    }

    const bool effective_drop = drop_thinking && !has_tools;
    const bool thinking = (thinking_mode == "thinking");

    // 3. Render each message.
    std::string out;
    out.reserve(1024);
    out += detail::tok_bos();

    for (size_t idx = 0; idx < mns.size(); ++idx) {
        const auto& m = mns[idx];
        const std::string role = m.str_or("role", "");
        const JsonVal* content_ptr = m.find("content");
        if (role != "user" && !(content_ptr && content_ptr->is_string()) &&
            is_truthy(m.find("content_blocks"))) {
            content_ptr = m.find("content_blocks");
        }
        std::string content_str;
        if (content_ptr && content_ptr->is_array()) {
            if (!detail::joined_text_blocks(*content_ptr, content_str, res.error)) {
                return res;
            }
        } else if (content_ptr && content_ptr->is_string()) {
            content_str = content_ptr->sv;
        } else if (is_truthy(content_ptr)) {
            content_str = detail::py_str_repr(*content_ptr);
        }

        if (idx == 0) {
            const bool emit_effort = thinking || stable_thinking_prefix;
            if (emit_effort || role == "system") {
                out += detail::tok_sys();
            }
            if (emit_effort) {
                out += "Reasoning Effort: " + std::to_string(budget) +
                       " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
            }
        }

        if (role == "system") {
            if (idx > 0) out += detail::tok_sys();
            out += content_str;
            const JsonVal* mt = m.find("tools");
            if (is_truthy(mt)) {
                std::string tblock;
                if (!detail::render_tools_block(*mt, tblock, res.error)) return res;
                out += "\n\n";
                out += tblock;
            }
            const JsonVal* rf = m.find("response_format");
            if (is_truthy(rf)) {
                out += "\n\n## Response Format:\n\n"
                       "You MUST strictly adhere to the following schema to reply:\n";
                out += to_json_py(*rf);
            }
        } else if (role == "user") {
            out += detail::tok_usr();
            std::vector<std::string> uparts;
            const JsonVal* cbs = m.find("content_blocks");
            if (cbs && cbs->is_array()) {
                for (const auto& b : cbs->arr) {
                    if (!b.is_object()) continue;
                    std::string bt = b.str_or("type", "");
                    if (bt == "text") {
                        std::string txt = b.str_or("text", "");
                        if (txt.find(detail::tok_img()) != std::string::npos) {
                            res.error = "Text block contains image placeholder " + detail::tok_img() +
                                        ". Images should be separate content blocks.";
                            return res;
                        }
                        uparts.push_back(std::move(txt));
                    } else if (bt == "image" || bt == "image_url") {
                        uparts.push_back(detail::tok_img());
                    } else if (bt == "tool_result") {
                        const JsonVal* tc = b.find("content");
                        std::string tc_str;
                        if (tc && tc->is_array()) {
                            std::vector<std::string> sub;
                            for (const auto& s : tc->arr) {
                                if (!s.is_object()) continue;
                                std::string st = s.str_or("type", "");
                                if (st == "text") {
                                    std::string stxt = s.str_or("text", "");
                                    if (stxt.find(detail::tok_img()) != std::string::npos) {
                                        res.error = "Text block contains image placeholder " +
                                                    detail::tok_img() +
                                                    ". Images should be separate content blocks.";
                                        return res;
                                    }
                                    sub.push_back(std::move(stxt));
                                } else if (st == "image" || st == "image_url") {
                                    sub.push_back(detail::tok_img());
                                } else {
                                    sub.push_back("[Unsupported " + st + "]");
                                }
                            }
                            tc_str = detail::join_strings(sub, "\n\n");
                        } else if (tc && tc->is_string()) {
                            tc_str = tc->sv;
                        } else if (tc && !tc->is_null()) {
                            tc_str = detail::py_str_repr(*tc);
                        }
                        uparts.push_back("<tool_result>" + tc_str + "</tool_result>");
                    } else {
                        uparts.push_back("[Unsupported " + bt + "]");
                    }
                }
            }
            out += detail::join_strings(uparts, "\n\n");
        } else if (role == "latest_reminder") {
            out += detail::tok_rem();
            out += content_str;
        } else if (role == "assistant") {
            const bool prev_has_task =
                (idx > 0 && mns[idx - 1].find("task") != nullptr &&
                 !mns[idx - 1].find("task")->is_null());
            if (thinking && !prev_has_task &&
                (!effective_drop || static_cast<int>(idx) > last_user)) {
                const JsonVal* rc = m.find("reasoning_content");
                if (!rc || rc->is_null()) rc = m.find("thinking");
                if (rc && rc->is_string()) out += rc->sv;
                else if (is_truthy(rc)) out += detail::py_str_repr(*rc);
                out += "</think>";
            }
            out += content_str;

            const JsonVal* tcs = m.find("tool_calls");
            if (is_truthy(tcs) && tcs->is_array()) {
                std::vector<std::string> tc_lines;
                for (const auto& tc : tcs->arr) {
                    if (!tc.is_object()) continue;
                    const JsonVal* fn = tc.find("function");
                    if (!fn || !fn->is_object()) {
                        res.error = "tool_call missing function object";
                        return res;
                    }
                    const JsonVal* raw_args = fn->find("arguments");
                    if (raw_args && raw_args->is_string()) {
                        res.error = "Tool call arguments must be a dict, not a JSON string";
                        return res;
                    }
                    JsonVal args_obj;
                    if (raw_args && raw_args->is_object()) {
                        args_obj = *raw_args;
                    } else {
                        args_obj = JsonVal::make_object();
                        args_obj.set("arguments", raw_args ? *raw_args : JsonVal::make_null());
                    }

                    std::vector<std::string> param_lines;
                    for (const auto& kv : args_obj.obj) {
                        const bool is_s = kv.second.is_string();
                        std::string vstr = is_s ? kv.second.sv : to_json_py(kv.second);
                        param_lines.push_back(
                            "<" + detail::tok_dsml() + " parameter name=\"" + kv.first +
                            "\" string=\"" + (is_s ? "true" : "false") + "\">" + vstr +
                            "</" + detail::tok_dsml() + " parameter>");
                    }
                    const JsonVal* tc_ns = tc.find("namespace");
                    const JsonVal* ns = is_truthy(tc_ns) ? tc_ns : fn->find("namespace");
                    std::string qname;
                    if (!detail::qualified_tool_name(fn->str_or("name", ""), ns, qname, res.error)) {
                        return res;
                    }
                    tc_lines.push_back(
                        "<" + detail::tok_dsml() + " invoke name=\"" + qname + "\">\n" +
                        detail::join_strings(param_lines, "\n") +
                        "\n</" + detail::tok_dsml() + " invoke>");
                }
                out += "\n\n<" + detail::tok_dsml() + " calls>\n" +
                       detail::join_strings(tc_lines, "\n") +
                       "\n</" + detail::tok_dsml() + " calls>";
            }
            if (!is_truthy(m.find("wo_eos"))) {
                out += detail::tok_eos();
            }
        } else {
            res.error = "Unknown role: " + role;
            return res;
        }

        // Transition tokens: only when the next message is assistant/latest_reminder
        // or this is the last message.
        const bool is_last = (idx + 1 == mns.size());
        std::string next_role = is_last ? std::string() : mns[idx + 1].str_or("role", "");
        if (is_last || next_role == "assistant" || next_role == "latest_reminder") {
            const JsonVal* task_ptr = m.find("task");
            if (task_ptr && !task_ptr->is_null()) {
                std::string task_str = task_ptr->is_string()
                                           ? task_ptr->sv
                                           : detail::py_str_repr(*task_ptr);
                std::string ttok;
                if (!task_ptr->is_string() || !detail::task_token_for(task_str, ttok)) {
                    res.error = "Invalid task: '" + task_str + "'";
                    return res;
                }
                if (task_str == "action") {
                    out += detail::tok_ast();
                    out += (thinking ? "<think>" : "</think>");
                }
                out += ttok;
            } else if ((role == "user" || (role == "system" && idx > 0)) &&
                       (add_generation_prompt || !is_last)) {
                out += detail::tok_ast();
                out += (thinking && (!effective_drop || static_cast<int>(idx) >= last_user))
                           ? "<think>"
                           : "</think>";
            }
        }
    }

    res.ok = true;
    res.starts_in_think = ends_with(out, "<think>");
    res.rendered = std::move(out);
    res.has_tools = has_tools;
    res.thinking_enabled = thinking;
    res.reasoning_budget = budget;
    return res;
}

inline ChatRenderResult render_deepseek_chat_template(const std::string& request_json,
                                                      const ChatRenderOptions& opts = {}) {
    JsonVal body;
    if (!parse_json(request_json, body)) {
        ChatRenderResult res;
        res.error = "invalid JSON body";
        return res;
    }
    return render_deepseek_chat_template(body, opts);
}

// Opt-in utility detector matching Qwen4 V8.2 `aldrise_q4_http.cpp:3193`.
inline bool is_title_gen_request(const JsonVal& messages, bool has_tools) {
    if (has_tools || !messages.is_array() ||
        messages.arr.empty() || messages.arr.size() > 3) {
        return false;
    }
    size_t total_chars = 0;
    std::string sys_txt;
    for (const auto& m : messages.arr) {
        if (!m.is_object()) continue;
        std::string role = m.str_or("role", "");
        std::string content;
        const JsonVal* cj = m.find("content");
        if (cj && cj->is_string()) {
            content = cj->sv;
        } else if (cj && cj->is_array()) {
            for (const auto& b : cj->arr) {
                if (b.is_object() && b.str_or("type", "") == "text") {
                    content += b.str_or("text", "");
                }
            }
        }
        total_chars += content.size();
        if (role == "system" || role == "developer") {
            if (!sys_txt.empty()) sys_txt.push_back(' ');
            sys_txt += content;
        }
    }
    if (total_chars > 4000) return false;
    sys_txt = ascii_lower(std::move(sys_txt));
    if (sys_txt.empty()) return false;
    if (sys_txt.find("title generator") != std::string::npos) return true;
    if (sys_txt.find("title") != std::string::npos) {
        static const char* const kws[] = {
            "50 characters", "concise title", "short title", "brief title", "session title",
            "conversation title", "generate a title", "generate a brief", "generate a short",
            "title for this", "title for the", "summarize", "no quotes", "one line"
        };
        for (const char* kw : kws) {
            if (sys_txt.find(kw) != std::string::npos) return true;
        }
    }
    return false;
}

// ============================================================================
// 3. Thinking & DSML Tool-Call Output Splitters (Non-Streaming & Streaming)
// ============================================================================

struct SplitThinkResult {
    bool has_reasoning = false;
    std::string reasoning;
    std::string content;
};

inline SplitThinkResult split_think_text(const std::string& text, bool starts_in_think) {
    SplitThinkResult r;
    if (!starts_in_think) {
        r.has_reasoning = false;
        r.content = text;
        return r;
    }
    r.has_reasoning = true;
    static constexpr const char* kTag = "</think>";
    static constexpr size_t kTagLen = 8;
    size_t pos = text.find(kTag);
    if (pos != std::string::npos) {
        r.reasoning = text.substr(0, pos);
        size_t cstart = pos + kTagLen;
        while (cstart < text.size() && text[cstart] == '\n') ++cstart;
        r.content = text.substr(cstart);
    } else {
        r.reasoning = text;
        r.content.clear();
    }
    return r;
}

class ThinkStreamSplitter {
public:
    explicit ThinkStreamSplitter(bool starts_in_think)
        : in_think_(starts_in_think) {}

    bool in_think() const { return in_think_; }

    // Emits pairs of (is_reasoning, text_chunk).
    std::vector<std::pair<bool, std::string>> feed(const std::string& piece) {
        std::vector<std::pair<bool, std::string>> out;
        if (piece.empty()) return out;

        if (!in_think_) {
            std::string s = piece;
            if (trim_lead_nl_) {
                size_t i = 0;
                while (i < s.size() && s[i] == '\n') ++i;
                s.erase(0, i);
                if (!s.empty()) trim_lead_nl_ = false;
            }
            if (!s.empty()) out.emplace_back(false, std::move(s));
            return out;
        }

        buf_ += piece;
        static constexpr const char* kTag = "</think>";
        static constexpr size_t kTagLen = 8;
        size_t idx = buf_.find(kTag);
        if (idx != std::string::npos) {
            if (idx > 0) {
                out.emplace_back(true, buf_.substr(0, idx));
            }
            std::string after = buf_.substr(idx + kTagLen);
            buf_.clear();
            in_think_ = false;
            trim_lead_nl_ = true;
            if (!after.empty()) {
                size_t i = 0;
                while (i < after.size() && after[i] == '\n') ++i;
                after.erase(0, i);
                if (!after.empty()) {
                    trim_lead_nl_ = false;
                    out.emplace_back(false, std::move(after));
                }
            }
            return out;
        }

        // Hold back 7 bytes in case `</think>` spans chunks; back up if cut
        // lands on a UTF-8 continuation byte so valid multi-byte characters
        // are never split mid-chunk.
        constexpr size_t kKeep = kTagLen - 1;
        if (buf_.size() > kKeep) {
            size_t emit_len = buf_.size() - kKeep;
            if (emit_len < buf_.size() &&
                (static_cast<unsigned char>(buf_[emit_len]) & 0xC0u) == 0x80u) {
                size_t adj = emit_len;
                while (adj > 0 &&
                       (static_cast<unsigned char>(buf_[adj]) & 0xC0u) == 0x80u) {
                    --adj;
                }
                emit_len = adj;
            }
            if (emit_len > 0) {
                out.emplace_back(true, buf_.substr(0, emit_len));
                buf_.erase(0, emit_len);
            }
        }
        return out;
    }

    std::vector<std::pair<bool, std::string>> flush() {
        std::vector<std::pair<bool, std::string>> out;
        if (buf_.empty()) return out;
        out.emplace_back(in_think_, std::move(buf_));
        buf_.clear();
        return out;
    }

private:
    bool in_think_ = false;
    bool trim_lead_nl_ = false;
    std::string buf_;
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // Python-compatible JSON string (ensure_ascii=False)
};

struct DsmlParseResult {
    std::string cleaned_content;
    std::vector<ParsedToolCall> tool_calls;
};

namespace detail {

inline bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

inline void skip_ascii_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
}

// Match `<｜DSML｜` (or `</｜DSML｜` when closing=true) + ws* + keyword.
// Advances `after_kw` to the byte right after `keyword`.
inline bool match_dsml_tag_head(const std::string& s, size_t pos, bool closing,
                                const char* keyword, size_t& after_kw) {
    const std::string prefix = closing ? ("</" + tok_dsml()) : ("<" + tok_dsml());
    if (pos + prefix.size() > s.size()) return false;
    if (std::memcmp(s.data() + pos, prefix.data(), prefix.size()) != 0) return false;
    size_t p = pos + prefix.size();
    skip_ascii_ws(s, p);
    const size_t kw_len = std::strlen(keyword);
    if (p + kw_len > s.size()) return false;
    if (std::memcmp(s.data() + p, keyword, kw_len) != 0) return false;
    after_kw = p + kw_len;
    return true;
}

// Find next `<｜DSML｜\s*<keyword>>` or `</｜DSML｜\s*<keyword>>` (no attributes).
inline bool find_dsml_simple_tag(const std::string& s, size_t from, bool closing,
                                 const char* keyword, size_t& tag_start, size_t& tag_end) {
    const std::string needle = closing ? ("</" + tok_dsml()) : ("<" + tok_dsml());
    size_t p = from;
    while (p < s.size()) {
        size_t hit = s.find(needle, p);
        if (hit == std::string::npos) return false;
        size_t after_kw = 0;
        if (match_dsml_tag_head(s, hit, closing, keyword, after_kw)) {
            skip_ascii_ws(s, after_kw);
            if (after_kw < s.size() && s[after_kw] == '>') {
                tag_start = hit;
                tag_end = after_kw + 1;
                return true;
            }
        }
        p = hit + 1;
    }
    return false;
}

inline bool parse_quoted_attr(const std::string& s, size_t& pos, const char* attr_name,
                              std::string& val_out) {
    const size_t alen = std::strlen(attr_name);
    if (pos + alen + 2 > s.size()) return false;
    if (std::memcmp(s.data() + pos, attr_name, alen) != 0) return false;
    if (s[pos + alen] != '=' || s[pos + alen + 1] != '"') return false;
    size_t vstart = pos + alen + 2;
    size_t vend = s.find('"', vstart);
    if (vend == std::string::npos) return false;
    val_out = s.substr(vstart, vend - vstart);
    pos = vend + 1;
    return true;
}

} // namespace detail

inline DsmlParseResult parse_dsml_tool_calls(const std::string& text) {
    DsmlParseResult res;
    size_t cursor = 0;
    std::string cleaned_acc;
    bool found_block = false;
    size_t call_idx = 0;

    while (cursor < text.size()) {
        size_t open_start = 0, open_end = 0;
        if (!detail::find_dsml_simple_tag(text, cursor, false, "calls", open_start, open_end)) {
            break;
        }
        size_t close_start = 0, close_end = 0;
        if (!detail::find_dsml_simple_tag(text, open_end, true, "calls", close_start, close_end)) {
            break;
        }
        found_block = true;
        cleaned_acc.append(text, cursor, open_start - cursor);
        const std::string inner = text.substr(open_end, close_start - open_end);
        cursor = close_end;

        // Parse `<｜DSML｜ invoke name="...">...</｜DSML｜ invoke>` entries.
        const std::string open_needle = "<" + detail::tok_dsml();
        size_t ip = 0;
        while (ip < inner.size()) {
            size_t ihit = inner.find(open_needle, ip);
            if (ihit == std::string::npos) break;
            size_t after_kw = 0;
            if (!detail::match_dsml_tag_head(inner, ihit, false, "invoke", after_kw)) {
                ip = ihit + 1;
                continue;
            }
            if (after_kw >= inner.size() || !detail::is_ascii_ws(inner[after_kw])) {
                ip = ihit + 1;
                continue;
            }
            detail::skip_ascii_ws(inner, after_kw);
            std::string fn_name;
            if (!detail::parse_quoted_attr(inner, after_kw, "name", fn_name)) {
                ip = ihit + 1;
                continue;
            }
            detail::skip_ascii_ws(inner, after_kw);
            if (after_kw >= inner.size() || inner[after_kw] != '>') {
                ip = ihit + 1;
                continue;
            }
            size_t body_start = after_kw + 1;
            size_t inv_close_start = 0, inv_close_end = 0;
            if (!detail::find_dsml_simple_tag(inner, body_start, true, "invoke",
                                              inv_close_start, inv_close_end)) {
                break;
            }
            const std::string body = inner.substr(body_start, inv_close_start - body_start);
            ip = inv_close_end;

            // Parse `<｜DSML｜ parameter name="..." [string="true|false"]>...</｜DSML｜ parameter>`.
            JsonVal args = JsonVal::make_object();
            size_t pp = 0;
            while (pp < body.size()) {
                size_t phit = body.find(open_needle, pp);
                if (phit == std::string::npos) break;
                size_t pafter = 0;
                if (!detail::match_dsml_tag_head(body, phit, false, "parameter", pafter)) {
                    pp = phit + 1;
                    continue;
                }
                if (pafter >= body.size() || !detail::is_ascii_ws(body[pafter])) {
                    pp = phit + 1;
                    continue;
                }
                detail::skip_ascii_ws(body, pafter);
                std::string pname;
                if (!detail::parse_quoted_attr(body, pafter, "name", pname)) {
                    pp = phit + 1;
                    continue;
                }
                std::string is_str_attr;
                size_t save_p = pafter;
                if (pafter < body.size() && detail::is_ascii_ws(body[pafter])) {
                    detail::skip_ascii_ws(body, pafter);
                    std::string sv;
                    if (detail::parse_quoted_attr(body, pafter, "string", sv) &&
                        (sv == "true" || sv == "false")) {
                        is_str_attr = std::move(sv);
                    } else {
                        pafter = save_p;
                    }
                }
                detail::skip_ascii_ws(body, pafter);
                if (pafter >= body.size() || body[pafter] != '>') {
                    pp = phit + 1;
                    continue;
                }
                size_t pval_start = pafter + 1;
                size_t pclose_start = 0, pclose_end = 0;
                if (!detail::find_dsml_simple_tag(body, pval_start, true, "parameter",
                                                  pclose_start, pclose_end)) {
                    break;
                }
                std::string raw_val = body.substr(pval_start, pclose_start - pval_start);
                pp = pclose_end;

                if (is_str_attr == "false") {
                    JsonVal parsed;
                    std::string trimmed = ascii_trim(raw_val);
                    if (!trimmed.empty() && parse_json(trimmed, parsed)) {
                        args.set(pname, std::move(parsed));
                    } else {
                        args.set(pname, JsonVal::make_string(std::move(raw_val)));
                    }
                } else {
                    args.set(pname, JsonVal::make_string(std::move(raw_val)));
                }
            }

            ParsedToolCall tc;
            tc.id = "call_" + next_unique_hex12() + "_" + std::to_string(call_idx++);
            tc.name = ascii_trim(fn_name);
            tc.arguments_json = to_json_py(args);
            res.tool_calls.push_back(std::move(tc));
        }
    }

    if (!found_block) {
        res.cleaned_content = text;
        return res;
    }
    cleaned_acc.append(text, cursor, text.size() - cursor);
    res.cleaned_content = ascii_trim(cleaned_acc);
    return res;
}

struct DsmlStreamFlushResult {
    std::string trailing_text;
    std::vector<ParsedToolCall> tool_calls;
};

struct DsmlStreamEvent {
    enum class Kind {
        Text = 0,
        ToolStart,
        ToolArgsDelta,
        ToolEnd,
    };
    Kind kind = Kind::Text;
    int index = 0;
    std::string id;
    std::string name;
    std::string text;
};

class DsmlToolStreamFilter {
public:
    bool is_buffering() const { return state_ != State::Normal; }
    bool saw_tool_calls() const { return next_call_idx_ > 0; }

    // True incremental streaming parser for DeepSeek-V4.1 `<｜DSML｜ calls>` blocks.
    // Emits visible text outside DSML blocks immediately, emits ToolStart as soon as
    // `<｜DSML｜ invoke name="...">` closes, and streams string parameter payloads live
    // as valid partial JSON deltas (only holding back <=13 bytes for `</｜DSML｜` boundary).
    std::vector<DsmlStreamEvent> feed_events(const std::string& piece) {
        std::vector<DsmlStreamEvent> evs;
        if (piece.empty()) return evs;
        buf_ += piece;
        drain(evs, /*eof=*/false);
        return evs;
    }

    std::vector<DsmlStreamEvent> flush_events() {
        std::vector<DsmlStreamEvent> evs;
        drain(evs, /*eof=*/true);
        return evs;
    }

    // Legacy wrappers kept for unit tests / callers expecting buffered behavior.
    std::string feed(const std::string& piece) {
        auto evs = feed_events(piece);
        std::string out;
        for (auto& e : evs) {
            if (e.kind == DsmlStreamEvent::Kind::Text) out += e.text;
            else collect_legacy(e);
        }
        return out;
    }

    DsmlStreamFlushResult flush() {
        auto evs = flush_events();
        DsmlStreamFlushResult r;
        for (auto& e : evs) {
            if (e.kind == DsmlStreamEvent::Kind::Text) r.trailing_text += e.text;
            else collect_legacy(e);
        }
        r.tool_calls = std::move(legacy_calls_);
        legacy_calls_.clear();
        return r;
    }

private:
    enum class State {
        Normal = 0,
        WaitCallsTag,
        InCalls,
        InInvoke,
        InParamString,
        InParamRaw,
    };

    static size_t trim_utf8_cut(const std::string& s, size_t cut) {
        if (cut == 0) return 0;
        if (cut > s.size()) cut = s.size();
        size_t i = cut;
        size_t back = 0;
        while (i > 0 && back < 4 &&
               (static_cast<unsigned char>(s[i - 1]) & 0xC0u) == 0x80u) {
            --i;
            ++back;
        }
        if (i == 0) return 0;
        const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
        size_t need = 1;
        if (lead < 0x80u) need = 1;
        else if ((lead & 0xE0u) == 0xC0u) need = 2;
        else if ((lead & 0xF0u) == 0xE0u) need = 3;
        else if ((lead & 0xF8u) == 0xF0u) need = 4;
        else need = 1;
        return ((i - 1) + need <= cut) ? cut : (i - 1);
    }

    static size_t prefix_holdback(const std::string& s, const std::string& marker) {
        const size_t max_k = std::min(s.size(), marker.size() - 1);
        for (size_t k = max_k; k > 0; --k) {
            if (std::memcmp(s.data() + (s.size() - k), marker.data(), k) == 0) return k;
        }
        return 0;
    }

    static void emit_text(std::vector<DsmlStreamEvent>& evs, std::string txt) {
        if (txt.empty()) return;
        if (!evs.empty() && evs.back().kind == DsmlStreamEvent::Kind::Text) {
            evs.back().text += txt;
            return;
        }
        DsmlStreamEvent e;
        e.kind = DsmlStreamEvent::Kind::Text;
        e.text = std::move(txt);
        evs.push_back(std::move(e));
    }

    static void emit_args(std::vector<DsmlStreamEvent>& evs, int idx, std::string delta) {
        if (delta.empty()) return;
        if (!evs.empty() && evs.back().kind == DsmlStreamEvent::Kind::ToolArgsDelta &&
            evs.back().index == idx) {
            evs.back().text += delta;
            return;
        }
        DsmlStreamEvent e;
        e.kind = DsmlStreamEvent::Kind::ToolArgsDelta;
        e.index = idx;
        e.text = std::move(delta);
        evs.push_back(std::move(e));
    }

    static bool only_ws_until_gt(const std::string& s, size_t p, size_t gt) {
        detail::skip_ascii_ws(s, p);
        return p == gt;
    }

    void drain(std::vector<DsmlStreamEvent>& evs, bool eof) {
        const std::string& open_marker = detail::tok_dsml_open_prefix(); // "<｜DSML｜"
        const std::string close_marker = "</" + detail::tok_dsml();      // "</｜DSML｜"

        while (true) {
            if (state_ == State::Normal) {
                if (buf_.empty()) break;
                size_t pos = buf_.find(open_marker);
                if (pos != std::string::npos) {
                    if (pos > 0) emit_text(evs, buf_.substr(0, pos));
                    buf_.erase(0, pos);
                    state_ = State::WaitCallsTag;
                    continue;
                }
                if (eof) {
                    emit_text(evs, std::move(buf_));
                    buf_.clear();
                    break;
                }
                const size_t keep = prefix_holdback(buf_, open_marker);
                size_t emit_len = trim_utf8_cut(buf_, buf_.size() - keep);
                if (emit_len > 0) {
                    emit_text(evs, buf_.substr(0, emit_len));
                    buf_.erase(0, emit_len);
                }
                break;
            }

            if (state_ == State::WaitCallsTag) {
                size_t gt = buf_.find('>');
                if (gt == std::string::npos) {
                    if (eof || buf_.size() > 64) {
                        emit_text(evs, std::move(buf_));
                        buf_.clear();
                        state_ = State::Normal;
                    }
                    break;
                }
                size_t after_kw = 0;
                if (detail::match_dsml_tag_head(buf_, 0, false, "calls", after_kw) &&
                    only_ws_until_gt(buf_, after_kw, gt)) {
                    buf_.erase(0, gt + 1);
                    state_ = State::InCalls;
                    continue;
                }
                // Not a `<｜DSML｜ calls>` tag; emit literally and return to Normal.
                emit_text(evs, buf_.substr(0, gt + 1));
                buf_.erase(0, gt + 1);
                state_ = State::Normal;
                continue;
            }

            if (state_ == State::InCalls) {
                size_t ws = 0;
                detail::skip_ascii_ws(buf_, ws);
                if (ws > 0) buf_.erase(0, ws);
                if (buf_.empty()) break;
                if (buf_[0] != '<') {
                    size_t lt = buf_.find('<');
                    if (lt == std::string::npos) {
                        if (eof) buf_.clear();
                        break;
                    }
                    buf_.erase(0, lt);
                }
                size_t gt = buf_.find('>');
                if (gt == std::string::npos) {
                    if (eof) buf_.clear();
                    break;
                }
                size_t after_kw = 0;
                if (detail::match_dsml_tag_head(buf_, 0, true, "calls", after_kw) &&
                    only_ws_until_gt(buf_, after_kw, gt)) {
                    buf_.erase(0, gt + 1);
                    state_ = State::Normal;
                    continue;
                }
                if (detail::match_dsml_tag_head(buf_, 0, false, "invoke", after_kw) &&
                    after_kw < gt && detail::is_ascii_ws(buf_[after_kw])) {
                    detail::skip_ascii_ws(buf_, after_kw);
                    std::string fn_name;
                    if (detail::parse_quoted_attr(buf_, after_kw, "name", fn_name) &&
                        only_ws_until_gt(buf_, after_kw, gt)) {
                        buf_.erase(0, gt + 1);
                        cur_idx_ = next_call_idx_++;
                        cur_id_ = "call_" + next_unique_hex12() + "_" + std::to_string(cur_idx_);
                        cur_name_ = ascii_trim(fn_name);
                        param_count_ = 0;
                        DsmlStreamEvent ts;
                        ts.kind = DsmlStreamEvent::Kind::ToolStart;
                        ts.index = cur_idx_;
                        ts.id = cur_id_;
                        ts.name = cur_name_;
                        evs.push_back(std::move(ts));
                        emit_args(evs, cur_idx_, "{");
                        state_ = State::InInvoke;
                        continue;
                    }
                }
                // Skip unrecognized tag inside calls block
                buf_.erase(0, gt + 1);
                continue;
            }

            if (state_ == State::InInvoke) {
                size_t ws = 0;
                detail::skip_ascii_ws(buf_, ws);
                if (ws > 0) buf_.erase(0, ws);
                if (buf_.empty()) {
                    if (eof) {
                        emit_args(evs, cur_idx_, "}");
                        DsmlStreamEvent te;
                        te.kind = DsmlStreamEvent::Kind::ToolEnd;
                        te.index = cur_idx_;
                        evs.push_back(std::move(te));
                        state_ = State::Normal;
                    }
                    break;
                }
                if (buf_[0] != '<') {
                    size_t lt = buf_.find('<');
                    if (lt == std::string::npos) {
                        if (eof) {
                            buf_.clear();
                            emit_args(evs, cur_idx_, "}");
                            DsmlStreamEvent te;
                            te.kind = DsmlStreamEvent::Kind::ToolEnd;
                            te.index = cur_idx_;
                            evs.push_back(std::move(te));
                            state_ = State::Normal;
                        }
                        break;
                    }
                    buf_.erase(0, lt);
                }
                size_t gt = buf_.find('>');
                if (gt == std::string::npos) {
                    if (eof) {
                        buf_.clear();
                        emit_args(evs, cur_idx_, "}");
                        DsmlStreamEvent te;
                        te.kind = DsmlStreamEvent::Kind::ToolEnd;
                        te.index = cur_idx_;
                        evs.push_back(std::move(te));
                        state_ = State::Normal;
                    }
                    break;
                }
                size_t after_kw = 0;
                if (detail::match_dsml_tag_head(buf_, 0, true, "invoke", after_kw) &&
                    only_ws_until_gt(buf_, after_kw, gt)) {
                    buf_.erase(0, gt + 1);
                    emit_args(evs, cur_idx_, "}");
                    DsmlStreamEvent te;
                    te.kind = DsmlStreamEvent::Kind::ToolEnd;
                    te.index = cur_idx_;
                    evs.push_back(std::move(te));
                    state_ = State::InCalls;
                    continue;
                }
                if (detail::match_dsml_tag_head(buf_, 0, false, "parameter", after_kw) &&
                    after_kw < gt && detail::is_ascii_ws(buf_[after_kw])) {
                    detail::skip_ascii_ws(buf_, after_kw);
                    std::string pname;
                    if (detail::parse_quoted_attr(buf_, after_kw, "name", pname)) {
                        std::string is_str_attr;
                        size_t save_p = after_kw;
                        if (after_kw < gt && detail::is_ascii_ws(buf_[after_kw])) {
                            detail::skip_ascii_ws(buf_, after_kw);
                            std::string sv;
                            if (detail::parse_quoted_attr(buf_, after_kw, "string", sv) &&
                                (sv == "true" || sv == "false")) {
                                is_str_attr = std::move(sv);
                            } else {
                                after_kw = save_p;
                            }
                        }
                        if (only_ws_until_gt(buf_, after_kw, gt)) {
                            buf_.erase(0, gt + 1);
                            std::string key_prefix = (param_count_ > 0 ? "," : "");
                            key_prefix.push_back('"');
                            key_prefix += json_escape_utf8(pname);
                            key_prefix += "\":";
                            ++param_count_;
                            if (is_str_attr == "false") {
                                cur_raw_key_prefix_ = std::move(key_prefix);
                                state_ = State::InParamRaw;
                            } else {
                                key_prefix.push_back('"');
                                emit_args(evs, cur_idx_, std::move(key_prefix));
                                state_ = State::InParamString;
                            }
                            continue;
                        }
                    }
                }
                // Skip unrecognized tag inside invoke block
                buf_.erase(0, gt + 1);
                continue;
            }

            if (state_ == State::InParamString) {
                size_t cpos = buf_.find(close_marker);
                if (cpos != std::string::npos) {
                    if (cpos > 0) {
                        emit_args(evs, cur_idx_, json_escape_utf8(buf_.substr(0, cpos)));
                        buf_.erase(0, cpos);
                    }
                    size_t gt = buf_.find('>');
                    if (gt == std::string::npos) {
                        if (eof) {
                            emit_args(evs, cur_idx_, json_escape_utf8(buf_) + "\"}");
                            buf_.clear();
                            DsmlStreamEvent te;
                            te.kind = DsmlStreamEvent::Kind::ToolEnd;
                            te.index = cur_idx_;
                            evs.push_back(std::move(te));
                            state_ = State::Normal;
                        }
                        break;
                    }
                    size_t after_kw = 0;
                    if (detail::match_dsml_tag_head(buf_, 0, true, "parameter", after_kw) &&
                        only_ws_until_gt(buf_, after_kw, gt)) {
                        buf_.erase(0, gt + 1);
                        emit_args(evs, cur_idx_, "\"");
                        state_ = State::InInvoke;
                        continue;
                    }
                    // Literal closing tag that wasn't `</｜DSML｜ parameter>`; emit as string content.
                    emit_args(evs, cur_idx_, json_escape_utf8(buf_.substr(0, gt + 1)));
                    buf_.erase(0, gt + 1);
                    continue;
                }
                if (eof) {
                    if (!buf_.empty()) {
                        emit_args(evs, cur_idx_, json_escape_utf8(buf_));
                        buf_.clear();
                    }
                    emit_args(evs, cur_idx_, "\"}");
                    DsmlStreamEvent te;
                    te.kind = DsmlStreamEvent::Kind::ToolEnd;
                    te.index = cur_idx_;
                    evs.push_back(std::move(te));
                    state_ = State::Normal;
                    break;
                }
                const size_t keep = prefix_holdback(buf_, close_marker);
                size_t emit_len = trim_utf8_cut(buf_, buf_.size() - keep);
                if (emit_len > 0) {
                    emit_args(evs, cur_idx_, json_escape_utf8(buf_.substr(0, emit_len)));
                    buf_.erase(0, emit_len);
                }
                break;
            }

            if (state_ == State::InParamRaw) {
                size_t pclose_start = 0, pclose_end = 0;
                if (detail::find_dsml_simple_tag(buf_, 0, true, "parameter", pclose_start, pclose_end)) {
                    std::string raw_val = buf_.substr(0, pclose_start);
                    buf_.erase(0, pclose_end);
                    JsonVal parsed;
                    std::string trimmed = ascii_trim(raw_val);
                    std::string val_json;
                    if (!trimmed.empty() && parse_json(trimmed, parsed)) {
                        val_json = to_json_compact(parsed);
                    } else {
                        val_json = "\"" + json_escape_utf8(raw_val) + "\"";
                    }
                    emit_args(evs, cur_idx_, cur_raw_key_prefix_ + val_json);
                    cur_raw_key_prefix_.clear();
                    state_ = State::InInvoke;
                    continue;
                }
                if (eof) {
                    JsonVal parsed;
                    std::string trimmed = ascii_trim(buf_);
                    std::string val_json;
                    if (!trimmed.empty() && parse_json(trimmed, parsed)) {
                        val_json = to_json_compact(parsed);
                    } else {
                        val_json = "\"" + json_escape_utf8(buf_) + "\"";
                    }
                    buf_.clear();
                    emit_args(evs, cur_idx_, cur_raw_key_prefix_ + val_json + "}");
                    cur_raw_key_prefix_.clear();
                    DsmlStreamEvent te;
                    te.kind = DsmlStreamEvent::Kind::ToolEnd;
                    te.index = cur_idx_;
                    evs.push_back(std::move(te));
                    state_ = State::Normal;
                }
                break;
            }
        }
    }

    void collect_legacy(const DsmlStreamEvent& e) {
        if (e.kind == DsmlStreamEvent::Kind::ToolStart) {
            ParsedToolCall tc;
            tc.id = e.id;
            tc.name = e.name;
            legacy_calls_.push_back(std::move(tc));
        } else if (e.kind == DsmlStreamEvent::Kind::ToolArgsDelta && !legacy_calls_.empty()) {
            legacy_calls_.back().arguments_json += e.text;
        }
    }

    State state_ = State::Normal;
    std::string buf_;
    int next_call_idx_ = 0;
    int cur_idx_ = 0;
    int param_count_ = 0;
    std::string cur_id_;
    std::string cur_name_;
    std::string cur_raw_key_prefix_;
    std::vector<ParsedToolCall> legacy_calls_;
};

// Format OpenAI streaming delta for ToolStart (id + type + function.name + empty arguments).
inline std::string format_openai_tool_call_start_delta_json(int index,
                                                            const std::string& id,
                                                            const std::string& name) {
    std::string out = "[{\"index\":";
    out += std::to_string(index);
    out += ",\"id\":\"";
    out += json_escape_utf8(id);
    out += "\",\"type\":\"function\",\"function\":{\"name\":\"";
    out += json_escape_utf8(name);
    out += "\",\"arguments\":\"\"}}]";
    return out;
}

// Format OpenAI streaming delta for incremental function.arguments JSON fragment.
inline std::string format_openai_tool_call_args_delta_json(int index,
                                                           const std::string& partial_json) {
    std::string out = "[{\"index\":";
    out += std::to_string(index);
    out += ",\"function\":{\"arguments\":\"";
    out += json_escape_utf8(partial_json);
    out += "\"}}]";
    return out;
}

// Format OpenAI `tool_calls` array JSON for non-streaming chat completions.
inline std::string format_openai_tool_calls_json(const std::vector<ParsedToolCall>& tool_calls) {
    std::string out = "[";
    for (size_t i = 0; i < tool_calls.size(); ++i) {
        if (i) out.push_back(',');
        out += "{\"id\":\"";
        out += json_escape_utf8(tool_calls[i].id);
        out += "\",\"type\":\"function\",\"function\":{\"name\":\"";
        out += json_escape_utf8(tool_calls[i].name);
        out += "\",\"arguments\":\"";
        out += json_escape_utf8(tool_calls[i].arguments_json);
        out += "\"}}";
    }
    out.push_back(']');
    return out;
}

// Format OpenAI streaming delta `tool_calls` array JSON (each item carries `index`).
inline std::string format_openai_tool_calls_delta_json(const std::vector<ParsedToolCall>& tool_calls) {
    std::string out = "[";
    for (size_t i = 0; i < tool_calls.size(); ++i) {
        if (i) out.push_back(',');
        out += "{\"index\":";
        out += std::to_string(i);
        out += ",\"id\":\"";
        out += json_escape_utf8(tool_calls[i].id);
        out += "\",\"type\":\"function\",\"function\":{\"name\":\"";
        out += json_escape_utf8(tool_calls[i].name);
        out += "\",\"arguments\":\"";
        out += json_escape_utf8(tool_calls[i].arguments_json);
        out += "\"}}";
    }
    out.push_back(']');
    return out;
}

// ============================================================================
// 4. Stop Sequence Filter (Exact Non-Streaming Parity + Overlapping Stops)
// ============================================================================

inline std::vector<std::string> extract_stop_sequences(const JsonVal& body,
                                                       const char* key = "stop",
                                                       size_t max_stops = 8) {
    std::vector<std::string> out;
    const JsonVal* v = body.find(key);
    if (!v || v->is_null()) return out;
    if (v->is_string()) {
        if (!v->sv.empty()) out.push_back(v->sv);
    } else if (v->is_array()) {
        for (const auto& item : v->arr) {
            if (item.is_string() && !item.sv.empty()) {
                out.push_back(item.sv);
                if (max_stops > 0 && out.size() >= max_stops) break;
            }
        }
    }
    return out;
}

inline std::string apply_stop_sequences(const std::string& text,
                                        const std::vector<std::string>& stops,
                                        std::string& matched_stop,
                                        bool* did_stop = nullptr) {
    matched_stop.clear();
    if (did_stop) *did_stop = false;
    if (stops.empty() || text.empty()) return text;

    size_t best_pos = std::string::npos;
    size_t best_idx = 0;
    for (size_t idx = 0; idx < stops.size(); ++idx) {
        const std::string& ss = stops[idx];
        if (ss.empty()) continue;
        size_t p = text.find(ss);
        if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
            best_pos = p;
            best_idx = idx;
        }
    }
    if (best_pos == std::string::npos) return text;
    matched_stop = stops[best_idx];
    if (did_stop) *did_stop = true;
    return text.substr(0, best_pos);
}

class StopSequenceFilter {
public:
    bool stopped = false;
    std::string matched_stop;

    explicit StopSequenceFilter(std::vector<std::string> stops = {}) {
        for (auto& s : stops) {
            if (!s.empty()) stops_.push_back(std::move(s));
        }
    }

    bool empty() const { return stops_.empty(); }
    const std::vector<std::string>& stops() const { return stops_; }

    std::string feed(const std::string& piece) {
        if (stopped) return {};
        if (stops_.empty()) return piece;
        if (piece.empty()) return {};

        buf_ += piece;
        size_t best_pos = std::string::npos;
        size_t best_idx = 0;
        for (size_t idx = 0; idx < stops_.size(); ++idx) {
            size_t p = buf_.find(stops_[idx]);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
                best_idx = idx;
            }
        }

        // Exact holdback cut: defer firing `best_pos` if any suffix of `buf_`
        // is a prefix of a stop sequence that would start strictly earlier
        // (or at the same position with a smaller stop index).
        const size_t buf_len = buf_.size();
        size_t cut = (best_pos == std::string::npos) ? buf_len : best_pos;
        bool deferred = false;
        for (size_t idx = 0; idx < stops_.size(); ++idx) {
            const std::string& ss = stops_[idx];
            if (ss.size() <= 1) continue;
            const size_t hi = std::min(ss.size() - 1, buf_len);
            for (size_t k = hi; k > 0; --k) {
                const size_t start_pos = buf_len - k;
                if (best_pos != std::string::npos &&
                    (start_pos > best_pos || (start_pos == best_pos && idx >= best_idx))) {
                    continue;
                }
                if (std::memcmp(buf_.data() + start_pos, ss.data(), k) == 0) {
                    deferred = true;
                    if (start_pos < cut) cut = start_pos;
                    break;
                }
            }
        }

        if (best_pos != std::string::npos && !deferred) {
            std::string out = buf_.substr(0, best_pos);
            buf_.clear();
            stopped = true;
            matched_stop = stops_[best_idx];
            return out;
        }

        if (cut == 0) return {};
        std::string out = buf_.substr(0, cut);
        buf_.erase(0, cut);
        return out;
    }

    std::string flush() {
        if (stopped) {
            buf_.clear();
            return {};
        }
        if (buf_.empty()) return {};
        if (stops_.empty()) {
            std::string out = std::move(buf_);
            buf_.clear();
            return out;
        }
        size_t best_pos = std::string::npos;
        size_t best_idx = 0;
        for (size_t idx = 0; idx < stops_.size(); ++idx) {
            size_t p = buf_.find(stops_[idx]);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
                best_idx = idx;
            }
        }
        if (best_pos != std::string::npos) {
            std::string out = buf_.substr(0, best_pos);
            buf_.clear();
            stopped = true;
            matched_stop = stops_[best_idx];
            return out;
        }
        std::string out = std::move(buf_);
        buf_.clear();
        return out;
    }

private:
    std::vector<std::string> stops_;
    std::string buf_;
};

// ============================================================================
// 5. Native Anthropic Messages API (`/v1/messages` & `/v1/messages/count_tokens`)
// ============================================================================

struct AnthropicConvertResult {
    bool ok = false;
    std::string error;
    JsonVal chat_body;
    ChatRenderResult rendered;
    std::string model;
    int max_tokens = 16384;
    int max_think_tokens = 0;
    double temperature = 0.0;
    bool has_temperature = false;
    double top_p = 1.0;
    int top_k = 0;
    bool stream = false;
    bool want_thinking = false;
    bool has_tools = false;
    bool is_title_gen = false;
    std::vector<std::string> stop_sequences;
    std::string cache_salt;
};

inline AnthropicConvertResult convert_anthropic_to_deepseek_chat(
    const JsonVal& anth_body, const ChatRenderOptions& render_opts = {}) {
    AnthropicConvertResult res;
    if (!anth_body.is_object()) {
        res.error = "request body must be a JSON object";
        return res;
    }
    const JsonVal* raw_msgs = anth_body.find("messages");
    if (!raw_msgs || !raw_msgs->is_array()) {
        res.error = "messages array required";
        return res;
    }

    JsonVal oai_msgs = JsonVal::make_array();

    // 1. System prompt (string or array of {"type":"text","text":...}).
    const JsonVal* sys_raw = anth_body.find("system");
    if (sys_raw && sys_raw->is_string() && !sys_raw->sv.empty()) {
        JsonVal sm = JsonVal::make_object();
        sm.set("role", JsonVal::make_string("system"));
        sm.set("content", JsonVal::make_string(sys_raw->sv));
        oai_msgs.arr.push_back(std::move(sm));
    } else if (sys_raw && sys_raw->is_array()) {
        std::vector<std::string> sparts;
        for (const auto& b : sys_raw->arr) {
            if (b.is_object() && b.str_or("type", "") == "text") {
                std::string t = b.str_or("text", "");
                if (!t.empty()) sparts.push_back(std::move(t));
            }
        }
        std::string joined = detail::join_strings(sparts, "\n\n");
        if (!joined.empty()) {
            JsonVal sm = JsonVal::make_object();
            sm.set("role", JsonVal::make_string("system"));
            sm.set("content", JsonVal::make_string(std::move(joined)));
            oai_msgs.arr.push_back(std::move(sm));
        }
    }

    // 2. Messages.
    for (const auto& m : raw_msgs->arr) {
        if (!m.is_object()) continue;
        std::string role = m.str_or("role", "user");
        const JsonVal* content = m.find("content");
        if (!content || content->is_null()) {
            JsonVal om = JsonVal::make_object();
            om.set("role", JsonVal::make_string(role));
            om.set("content", JsonVal::make_string(""));
            oai_msgs.arr.push_back(std::move(om));
            continue;
        }
        if (content->is_string()) {
            JsonVal om = JsonVal::make_object();
            om.set("role", JsonVal::make_string(role));
            om.set("content", JsonVal::make_string(content->sv));
            oai_msgs.arr.push_back(std::move(om));
            continue;
        }
        if (!content->is_array()) {
            JsonVal om = JsonVal::make_object();
            om.set("role", JsonVal::make_string(role));
            om.set("content", JsonVal::make_string(to_json_py(*content)));
            oai_msgs.arr.push_back(std::move(om));
            continue;
        }

        if (role == "assistant") {
            std::string txt_parts;
            std::string think_parts;
            JsonVal tcs = JsonVal::make_array();
            for (const auto& blk : content->arr) {
                if (!blk.is_object()) continue;
                std::string bt = blk.str_or("type", "");
                if (bt == "text") {
                    txt_parts += blk.str_or("text", "");
                } else if (bt == "thinking") {
                    think_parts += blk.str_or("thinking", "");
                } else if (bt == "tool_use") {
                    const JsonVal* inp = blk.find("input");
                    JsonVal inp_obj = JsonVal::make_object();
                    if (inp && inp->is_object()) {
                        inp_obj = *inp;
                    } else if (inp && inp->is_string()) {
                        std::string trimmed = ascii_trim(inp->sv);
                        if (!trimmed.empty()) {
                            JsonVal parsed;
                            if (parse_json(trimmed, parsed)) {
                                if (parsed.is_object()) {
                                    inp_obj = std::move(parsed);
                                } else {
                                    inp_obj.set("value", std::move(parsed));
                                }
                            }
                        }
                    } else if (inp && !inp->is_null()) {
                        inp_obj.set("value", *inp);
                    }
                    std::string tc_id = blk.str_or("id", "");
                    if (tc_id.empty()) tc_id = "toolu_" + next_unique_hex12();
                    JsonVal fn = JsonVal::make_object();
                    fn.set("name", JsonVal::make_string(blk.str_or("name", "")));
                    fn.set("arguments", std::move(inp_obj));
                    JsonVal tc = JsonVal::make_object();
                    tc.set("id", JsonVal::make_string(std::move(tc_id)));
                    tc.set("type", JsonVal::make_string("function"));
                    tc.set("function", std::move(fn));
                    tcs.arr.push_back(std::move(tc));
                }
            }
            JsonVal am = JsonVal::make_object();
            am.set("role", JsonVal::make_string("assistant"));
            am.set("content", JsonVal::make_string(std::move(txt_parts)));
            if (!think_parts.empty()) {
                am.set("reasoning_content", JsonVal::make_string(std::move(think_parts)));
            }
            if (!tcs.arr.empty()) {
                am.set("tool_calls", std::move(tcs));
            }
            oai_msgs.arr.push_back(std::move(am));
        } else {
            JsonVal user_parts = JsonVal::make_array();
            std::vector<std::string> user_texts;
            bool has_user_img = false;
            bool emitted_tool = false;
            for (const auto& blk : content->arr) {
                if (!blk.is_object()) continue;
                std::string bt = blk.str_or("type", "");
                if (bt == "tool_result") {
                    const JsonVal* trc = blk.find("content");
                    std::string tr_txt;
                    JsonVal tr_imgs = JsonVal::make_array();
                    if (!trc || trc->is_null()) {
                        tr_txt.clear();
                    } else if (trc->is_string()) {
                        tr_txt = trc->sv;
                    } else if (trc->is_array()) {
                        std::vector<std::string> lines;
                        for (const auto& sb : trc->arr) {
                            if (!sb.is_object()) continue;
                            std::string sbt = sb.str_or("type", "");
                            if (sbt == "text") {
                                lines.push_back(sb.str_or("text", ""));
                            } else if (sbt == "image" || sbt == "image_url") {
                                tr_imgs.arr.push_back(sb);
                            }
                        }
                        tr_txt = detail::join_strings(lines, "\n");
                    } else {
                        tr_txt = to_json_py(*trc);
                    }
                    if (blk.bool_or("is_error", false) && !tr_txt.empty() &&
                        !starts_with(tr_txt, "Error:")) {
                        tr_txt = "Error: " + tr_txt;
                    }
                    JsonVal tm = JsonVal::make_object();
                    tm.set("role", JsonVal::make_string("tool"));
                    tm.set("tool_call_id", JsonVal::make_string(blk.str_or("tool_use_id", "")));
                    tm.set("content", JsonVal::make_string(std::move(tr_txt)));
                    oai_msgs.arr.push_back(std::move(tm));
                    if (!tr_imgs.arr.empty()) {
                        JsonVal im = JsonVal::make_object();
                        im.set("role", JsonVal::make_string("user"));
                        im.set("content", std::move(tr_imgs));
                        oai_msgs.arr.push_back(std::move(im));
                    }
                    emitted_tool = true;
                } else if (bt == "text") {
                    std::string t = blk.str_or("text", "");
                    user_texts.push_back(t);
                    JsonVal tb = JsonVal::make_object();
                    tb.set("type", JsonVal::make_string("text"));
                    tb.set("text", JsonVal::make_string(std::move(t)));
                    user_parts.arr.push_back(std::move(tb));
                } else if (bt == "image" || bt == "image_url") {
                    has_user_img = true;
                    user_parts.arr.push_back(blk);
                }
            }
            if (!user_parts.arr.empty() || !emitted_tool) {
                JsonVal um = JsonVal::make_object();
                um.set("role", JsonVal::make_string("user"));
                if (has_user_img) {
                    um.set("content", std::move(user_parts));
                } else {
                    um.set("content", JsonVal::make_string(detail::join_strings(user_texts, "\n")));
                }
                oai_msgs.arr.push_back(std::move(um));
            }
        }
    }

    // 3. Tools (`name`, `description`, `input_schema` -> OpenAI function schema).
    JsonVal oai_tools = JsonVal::make_array();
    const JsonVal* raw_tools = anth_body.find("tools");
    if (raw_tools && raw_tools->is_array()) {
        for (const auto& t : raw_tools->arr) {
            if (!t.is_object()) continue;
            std::string tname = ascii_trim(t.str_or("name", ""));
            if (tname.empty()) continue;
            const JsonVal* schema_in = t.find("input_schema");
            JsonVal schema;
            if (schema_in && schema_in->is_object()) {
                schema = *schema_in;
            } else {
                schema = JsonVal::make_object();
                schema.set("type", JsonVal::make_string("object"));
                schema.set("properties", JsonVal::make_object());
            }
            JsonVal fn = JsonVal::make_object();
            fn.set("name", JsonVal::make_string(std::move(tname)));
            fn.set("description", JsonVal::make_string(t.str_or("description", "")));
            fn.set("parameters", std::move(schema));
            JsonVal ot = JsonVal::make_object();
            ot.set("type", JsonVal::make_string("function"));
            ot.set("function", std::move(fn));
            oai_tools.arr.push_back(std::move(ot));
        }
    }

    // 4. Thinking / budget_tokens / reasoning_effort.
    const JsonVal* think_cfg = anth_body.find("thinking");
    bool want_thinking = false;
    int budget_toks = 0;
    if (think_cfg && think_cfg->is_object()) {
        std::string ttype = ascii_lower(think_cfg->str_or("type", "disabled"));
        want_thinking = (ttype == "enabled" || ttype == "adaptive");
        budget_toks = static_cast<int>(think_cfg->int_or("budget_tokens", 0));
    } else if (think_cfg && think_cfg->is_bool()) {
        want_thinking = think_cfg->bv;
    } else if (const JsonVal* et = anth_body.find("enable_thinking"); et && !et->is_null()) {
        want_thinking = is_truthy(*et);
    }

    const bool has_tools = !oai_tools.arr.empty();
    const bool title_gen = is_title_gen_request(oai_msgs, has_tools);
    if (title_gen && !(think_cfg && think_cfg->is_object())) {
        want_thinking = false;
    }

    // Build equivalent DeepSeek chat body and render through official template.
    JsonVal chat_body = JsonVal::make_object();
    chat_body.set("messages", std::move(oai_msgs));
    if (has_tools) {
        chat_body.set("tools", std::move(oai_tools));
    }
    chat_body.set("enable_thinking", JsonVal::make_bool(want_thinking));

    const JsonVal* explicit_re = anth_body.find("reasoning_effort");
    if (explicit_re && !explicit_re->is_null()) {
        chat_body.set("reasoning_effort", *explicit_re);
    } else if (want_thinking) {
        if (budget_toks > 0 && budget_toks <= 2048) {
            chat_body.set("reasoning_effort", JsonVal::make_string("low"));
        } else if (budget_toks >= 16384) {
            chat_body.set("reasoning_effort", JsonVal::make_string("max"));
        } else {
            chat_body.set("reasoning_effort", JsonVal::make_string("high"));
        }
    }

    res.rendered = render_deepseek_chat_template(chat_body, render_opts);
    if (!res.rendered.ok) {
        res.error = res.rendered.error;
        return res;
    }

    res.ok = true;
    res.chat_body = std::move(chat_body);
    res.model = anth_body.str_or("model", "deepseek-v4.1-flash-1214");
    res.max_tokens = static_cast<int>(anth_body.int_or("max_tokens", 16384));
    res.max_think_tokens = budget_toks;
    if (const JsonVal* tj = anth_body.find("temperature")) {
        if (tj->is_number()) {
            res.temperature = anth_body.num_or("temperature", 0.0);
            res.has_temperature = true;
        }
    }
    res.top_p = anth_body.num_or("top_p", 1.0);
    res.top_k = static_cast<int>(anth_body.int_or("top_k", 0));
    res.stream = anth_body.bool_or("stream", false);
    res.want_thinking = want_thinking;
    res.has_tools = has_tools;
    res.is_title_gen = title_gen;
    res.stop_sequences = extract_stop_sequences(anth_body, "stop_sequences", 0);
    if (const JsonVal* cs = anth_body.find("cache_salt")) {
        if (cs->is_string()) res.cache_salt = cs->sv;
        else if (cs->is_number()) res.cache_salt = cs->is_int ? std::to_string(cs->iv) : format_py_double(cs->dv);
        else if (cs->is_bool()) res.cache_salt = cs->bv ? "true" : "false";
    }
    return res;
}

inline AnthropicConvertResult convert_anthropic_to_deepseek_chat(
    const std::string& anth_body_json, const ChatRenderOptions& render_opts = {}) {
    JsonVal body;
    if (!parse_json(anth_body_json, body)) {
        AnthropicConvertResult res;
        res.error = "invalid JSON body";
        return res;
    }
    return convert_anthropic_to_deepseek_chat(body, render_opts);
}

struct AnthropicUsage {
    int input_tokens = 0;
    int cache_creation_input_tokens = 0;
    int cache_read_input_tokens = 0;
    int output_tokens = 0;
};

struct AnthropicResponseParams {
    std::string id;
    std::string model;
    bool want_thinking = false;
    std::string reasoning;
    std::string thinking_signature = "aldrise-dsv41-local";
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
    std::string stop_reason = "end_turn"; // "end_turn"|"max_tokens"|"tool_use"|"stop_sequence"
    bool has_stop_sequence = false;
    std::string stop_sequence;
    AnthropicUsage usage;
};

inline std::string format_anthropic_count_tokens_json(int input_tokens) {
    return "{\"input_tokens\":" + std::to_string(input_tokens) + "}";
}

inline std::string format_anthropic_error_json(const std::string& error_type,
                                               const std::string& message) {
    return "{\"type\":\"error\",\"error\":{\"type\":\"" + json_escape_utf8(error_type) +
           "\",\"message\":\"" + json_escape_utf8(message) + "\"}}";
}

inline std::string format_anthropic_json_response(const AnthropicResponseParams& p) {
    const std::string msg_id = p.id.empty() ? ("msg_" + next_unique_hex12() + next_unique_hex12()) : p.id;
    std::string out;
    out.reserve(p.reasoning.size() + p.content.size() + 512);
    out += "{\"id\":\"";
    out += json_escape_utf8(msg_id);
    out += "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"";
    out += json_escape_utf8(p.model);
    out += "\",\"content\":[";

    bool any_block = false;
    if (p.want_thinking && !p.reasoning.empty()) {
        out += "{\"type\":\"thinking\",\"thinking\":\"";
        out += json_escape_utf8(p.reasoning);
        out += "\",\"signature\":\"";
        out += json_escape_utf8(p.thinking_signature);
        out += "\"}";
        any_block = true;
    }
    if (!p.content.empty() || (!any_block && p.tool_calls.empty())) {
        if (any_block) out.push_back(',');
        out += "{\"type\":\"text\",\"text\":\"";
        out += json_escape_utf8(p.content);
        out += "\"}";
        any_block = true;
    }
    for (size_t i = 0; i < p.tool_calls.size(); ++i) {
        if (any_block) out.push_back(',');
        any_block = true;
        const auto& tc = p.tool_calls[i];
        std::string tid = tc.id.empty()
                              ? ("toolu_" + next_unique_hex12() + "_" + std::to_string(i))
                              : tc.id;
        JsonVal inp_obj = JsonVal::make_object();
        if (!tc.arguments_json.empty()) {
            JsonVal parsed;
            if (parse_json(tc.arguments_json, parsed)) {
                if (parsed.is_object()) inp_obj = std::move(parsed);
                else inp_obj.set("value", std::move(parsed));
            }
        }
        out += "{\"type\":\"tool_use\",\"id\":\"";
        out += json_escape_utf8(tid);
        out += "\",\"name\":\"";
        out += json_escape_utf8(tc.name);
        out += "\",\"input\":";
        out += to_json_compact(inp_obj);
        out.push_back('}');
    }

    out += "],\"stop_reason\":\"";
    out += json_escape_utf8(p.stop_reason);
    out += "\",\"stop_sequence\":";
    if (p.has_stop_sequence) {
        out.push_back('"');
        out += json_escape_utf8(p.stop_sequence);
        out.push_back('"');
    } else {
        out += "null";
    }
    out += ",\"usage\":{\"input_tokens\":";
    out += std::to_string(p.usage.input_tokens);
    out += ",\"cache_creation_input_tokens\":";
    out += std::to_string(p.usage.cache_creation_input_tokens);
    out += ",\"cache_read_input_tokens\":";
    out += std::to_string(p.usage.cache_read_input_tokens);
    out += ",\"output_tokens\":";
    out += std::to_string(p.usage.output_tokens);
    out += "}}";
    return out;
}

class AnthropicSseWriter {
public:
    AnthropicSseWriter(std::string msg_id, std::string model, int input_tokens,
                       bool want_thinking,
                       std::string thinking_signature = "aldrise-dsv41-local")
        : msg_id_(msg_id.empty() ? ("msg_" + next_unique_hex12() + next_unique_hex12()) : std::move(msg_id)),
          model_(std::move(model)),
          input_tokens_(input_tokens),
          want_thinking_(want_thinking),
          signature_(std::move(thinking_signature)) {}

    bool saw_tool_use() const { return saw_tool_use_; }
    const std::string& msg_id() const { return msg_id_; }

    std::string emit_message_start(int cache_creation_input_tokens = 0,
                                   int cache_read_input_tokens = 0) {
        std::string data =
            "{\"type\":\"message_start\",\"message\":{\"id\":\"" + json_escape_utf8(msg_id_) +
            "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + json_escape_utf8(model_) +
            "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{"
            "\"input_tokens\":" + std::to_string(input_tokens_) +
            ",\"cache_creation_input_tokens\":" + std::to_string(cache_creation_input_tokens) +
            ",\"cache_read_input_tokens\":" + std::to_string(cache_read_input_tokens) +
            ",\"output_tokens\":0}}}";
        return make_event("message_start", data);
    }

    std::string emit_thinking_delta(const std::string& piece) {
        if (piece.empty() || !want_thinking_) return {};
        std::string out;
        if (open_kind_ != BlockKind::Thinking) {
            out += close_open_block();
            open_idx_ = next_idx_++;
            open_kind_ = BlockKind::Thinking;
            out += make_event(
                "content_block_start",
                "{\"type\":\"content_block_start\",\"index\":" + std::to_string(open_idx_) +
                    ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}");
        }
        out += make_event(
            "content_block_delta",
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(open_idx_) +
                ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" +
                json_escape_utf8(piece) + "\"}}");
        return out;
    }

    std::string emit_text_delta(const std::string& piece) {
        if (piece.empty()) return {};
        std::string out;
        if (open_kind_ != BlockKind::Text) {
            out += close_open_block();
            open_idx_ = next_idx_++;
            open_kind_ = BlockKind::Text;
            out += make_event(
                "content_block_start",
                "{\"type\":\"content_block_start\",\"index\":" + std::to_string(open_idx_) +
                    ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
        }
        out += make_event(
            "content_block_delta",
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(open_idx_) +
                ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" +
                json_escape_utf8(piece) + "\"}}");
        return out;
    }

    std::string emit_tool_use_start(const std::string& id, const std::string& name) {
        std::string out = close_open_block();
        open_idx_ = next_idx_++;
        open_kind_ = BlockKind::ToolUse;
        saw_tool_use_ = true;
        std::string tid = id.empty()
                              ? ("toolu_" + next_unique_hex12() + "_" + std::to_string(open_idx_))
                              : id;
        out += make_event(
            "content_block_start",
            "{\"type\":\"content_block_start\",\"index\":" + std::to_string(open_idx_) +
                ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" + json_escape_utf8(tid) +
                "\",\"name\":\"" + json_escape_utf8(name) + "\",\"input\":{}}}");
        return out;
    }

    std::string emit_tool_use_input_delta(const std::string& partial_json) {
        if (partial_json.empty() || open_kind_ != BlockKind::ToolUse) return {};
        return make_event(
            "content_block_delta",
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(open_idx_) +
                ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" +
                json_escape_utf8(partial_json) + "\"}}");
    }

    std::string emit_tool_use_complete(const ParsedToolCall& tc) {
        std::string out = emit_tool_use_start(tc.id, tc.name);
        if (!tc.arguments_json.empty()) {
            out += emit_tool_use_input_delta(tc.arguments_json);
        }
        out += close_open_block();
        return out;
    }

    std::string close_open_block() {
        if (open_kind_ == BlockKind::None) return {};
        std::string out;
        if (open_kind_ == BlockKind::Thinking) {
            out += make_event(
                "content_block_delta",
                "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(open_idx_) +
                    ",\"delta\":{\"type\":\"signature_delta\",\"signature\":\"" +
                    json_escape_utf8(signature_) + "\"}}");
        }
        out += make_event(
            "content_block_stop",
            "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(open_idx_) + "}");
        open_kind_ = BlockKind::None;
        return out;
    }

    std::string emit_finish(const std::string& stop_reason,
                            bool has_stop_sequence,
                            const std::string& stop_sequence,
                            int output_tokens,
                            int cache_read_input_tokens = 0) {
        std::string out;
        if (next_idx_ == 0) {
            out += make_event(
                "content_block_start",
                "{\"type\":\"content_block_start\",\"index\":0,"
                "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
            out += make_event(
                "content_block_stop",
                "{\"type\":\"content_block_stop\",\"index\":0}");
            next_idx_ = 1;
        } else {
            out += close_open_block();
        }
        std::string stop_seq_json =
            has_stop_sequence ? ("\"" + json_escape_utf8(stop_sequence) + "\"") : "null";
        out += make_event(
            "message_delta",
            "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
                json_escape_utf8(stop_reason) + "\",\"stop_sequence\":" + stop_seq_json +
                "},\"usage\":{\"output_tokens\":" + std::to_string(output_tokens) +
                ",\"cache_read_input_tokens\":" + std::to_string(cache_read_input_tokens) + "}}");
        out += make_event("message_stop", "{\"type\":\"message_stop\"}");
        return out;
    }

private:
    enum class BlockKind { None = 0, Thinking, Text, ToolUse };

    static std::string make_event(const char* name, const std::string& data_json) {
        std::string s;
        s.reserve(data_json.size() + 32);
        s += "event: ";
        s += name;
        s += "\ndata: ";
        s += data_json;
        s += "\n\n";
        return s;
    }

    std::string msg_id_;
    std::string model_;
    int input_tokens_ = 0;
    bool want_thinking_ = false;
    std::string signature_;
    BlockKind open_kind_ = BlockKind::None;
    int open_idx_ = -1;
    int next_idx_ = 0;
    bool saw_tool_use_ = false;
};

// ============================================================================
// 6. OpenAI Chat First-Token Logprobs, stream_options & Prometheus /metrics
// ============================================================================

inline bool validate_chat_logprobs_params(const JsonVal& body,
                                          int& out_top_logprobs,
                                          std::string& out_error) {
    out_top_logprobs = -1;
    out_error.clear();
    const JsonVal* lp_j = body.find("logprobs");
    const JsonVal* top_j = body.find("top_logprobs");
    if (lp_j && !lp_j->is_null() && !lp_j->is_bool()) {
        out_error = "logprobs must be a boolean";
        return false;
    }
    int64_t top_v = 0;
    const bool has_top = (top_j && !top_j->is_null());
    if (has_top) {
        if (!top_j->is_integer() || top_j->iv < 0 || top_j->iv > 20) {
            out_error = "top_logprobs must be an integer from 0 to 20";
            return false;
        }
        top_v = top_j->iv;
    }
    const bool lp_on = (lp_j && lp_j->is_bool() && lp_j->bv);
    if (!lp_on) {
        if (has_top && top_v > 0) {
            out_error = "top_logprobs requires logprobs=true";
            return false;
        }
        return true;
    }
    out_top_logprobs = has_top ? static_cast<int>(top_v) : 0;
    return true;
}

inline std::string format_chat_first_token_logprobs_json(
    const std::string& chosen_token_str,
    float chosen_logprob,
    const std::vector<std::pair<std::string, float>>& top_list) {
    auto fmt_item = [](const std::string& tok, float lp,
                       bool with_top, const std::string& top_arr) {
        char fbuf[64];
        if (!std::isfinite(static_cast<double>(lp))) {
            std::snprintf(fbuf, sizeof(fbuf), "null");
        } else {
            std::snprintf(fbuf, sizeof(fbuf), "%.8g", static_cast<double>(lp));
        }
        std::string js;
        js.reserve(tok.size() * 4 + top_arr.size() + 64);
        js += "{\"token\":\"";
        js += json_escape_utf8(tok);
        js += "\",\"logprob\":";
        js += fbuf;
        js += ",\"bytes\":[";
        for (size_t i = 0; i < tok.size(); ++i) {
            if (i) js.push_back(',');
            js += std::to_string(static_cast<unsigned int>(static_cast<unsigned char>(tok[i])));
        }
        js.push_back(']');
        if (with_top) {
            js += ",\"top_logprobs\":[";
            js += top_arr;
            js.push_back(']');
        }
        js.push_back('}');
        return js;
    };

    std::string top_arr;
    for (size_t i = 0; i < top_list.size(); ++i) {
        if (i) top_arr.push_back(',');
        top_arr += fmt_item(top_list[i].first, top_list[i].second, false, "");
    }
    return "{\"content\":[" + fmt_item(chosen_token_str, chosen_logprob, true, top_arr) + "]}";
}

struct StreamOptions {
    bool has_stream_options = false;
    bool include_usage = false;
};

inline StreamOptions parse_stream_options(const JsonVal& body) {
    StreamOptions so;
    const JsonVal* obj = body.find("stream_options");
    if (obj && obj->is_object()) {
        so.has_stream_options = true;
        so.include_usage = obj->bool_or("include_usage", false);
    }
    return so;
}

struct PrometheusMetricsSnapshot {
    std::string model_name = "deepseek-v4.1-flash-1214";
    uint64_t prompt_tokens = 0;
    uint64_t generation_tokens = 0;
    uint64_t prefix_queries = 0;
    uint64_t prefix_hits = 0;
    uint64_t draft_steps = 0;
    uint64_t draft_tokens = 0;
    uint64_t accepted_tokens = 0;
    uint64_t sam_hits = 0;
    int max_batch = 1;
    int active_requests = 0;
    int waiting_requests = 0;
    int peak_concurrency = 0;
    uint64_t completed_requests = 0;
    uint64_t batched_requests = 0;
};

inline std::string format_prometheus_metrics(const PrometheusMetricsSnapshot& s) {
    const std::string m = json_escape_utf8(s.model_name);
    std::string out;
    out.reserve(2048);
    auto line = [&](const std::string& l) { out += l; out.push_back('\n'); };
    line("# HELP vllm:prompt_tokens_total Number of prefill tokens processed.");
    line("# TYPE vllm:prompt_tokens_total counter");
    line("vllm:prompt_tokens_total{model_name=\"" + m + "\"} " + std::to_string(s.prompt_tokens) + ".0");
    line("# HELP vllm:generation_tokens_total Number of generation tokens processed.");
    line("# TYPE vllm:generation_tokens_total counter");
    line("vllm:generation_tokens_total{model_name=\"" + m + "\"} " + std::to_string(s.generation_tokens) + ".0");
    line("# HELP vllm:prefix_cache_queries_total Number of prefix cache token queries.");
    line("# TYPE vllm:prefix_cache_queries_total counter");
    line("vllm:prefix_cache_queries_total{model_name=\"" + m + "\"} " + std::to_string(s.prefix_queries) + ".0");
    line("# HELP vllm:prefix_cache_hits_total Number of prefix cache token hits.");
    line("# TYPE vllm:prefix_cache_hits_total counter");
    line("vllm:prefix_cache_hits_total{model_name=\"" + m + "\"} " + std::to_string(s.prefix_hits) + ".0");
    line("# HELP vllm:spec_decode_num_drafts_total Number of speculative decoding draft steps.");
    line("# TYPE vllm:spec_decode_num_drafts_total counter");
    line("vllm:spec_decode_num_drafts_total{model_name=\"" + m + "\"} " + std::to_string(s.draft_steps) + ".0");
    line("# HELP vllm:spec_decode_num_draft_tokens_total Number of speculative draft tokens proposed.");
    line("# TYPE vllm:spec_decode_num_draft_tokens_total counter");
    line("vllm:spec_decode_num_draft_tokens_total{model_name=\"" + m + "\"} " + std::to_string(s.draft_tokens) + ".0");
    line("# HELP vllm:spec_decode_num_accepted_tokens_total Number of speculative draft tokens accepted.");
    line("# TYPE vllm:spec_decode_num_accepted_tokens_total counter");
    line("vllm:spec_decode_num_accepted_tokens_total{model_name=\"" + m + "\"} " + std::to_string(s.accepted_tokens) + ".0");
    line("# HELP dsv41_engine:sam_hits_total Dual-SAM suffix match hits.");
    line("# TYPE dsv41_engine:sam_hits_total counter");
    line("dsv41_engine:sam_hits_total{model_name=\"" + m + "\"} " + std::to_string(s.sam_hits) + ".0");
    line("# HELP dsv41_batch:max_batch Configured maximum continuous batch size.");
    line("# TYPE dsv41_batch:max_batch gauge");
    line("dsv41_batch:max_batch{model_name=\"" + m + "\"} " + std::to_string(s.max_batch) + ".0");
    line("# HELP dsv41_batch:active_requests Currently active concurrent requests.");
    line("# TYPE dsv41_batch:active_requests gauge");
    line("dsv41_batch:active_requests{model_name=\"" + m + "\"} " + std::to_string(s.active_requests) + ".0");
    line("# HELP dsv41_batch:waiting_requests Queued HTTP requests waiting for a free batch slot.");
    line("# TYPE dsv41_batch:waiting_requests gauge");
    line("dsv41_batch:waiting_requests{model_name=\"" + m + "\"} " + std::to_string(s.waiting_requests) + ".0");
    line("# HELP dsv41_batch:peak_concurrency Peak observed concurrent requests.");
    line("# TYPE dsv41_batch:peak_concurrency gauge");
    line("dsv41_batch:peak_concurrency{model_name=\"" + m + "\"} " + std::to_string(s.peak_concurrency) + ".0");
    line("# HELP dsv41_batch:completed_requests_total Completed HTTP requests.");
    line("# TYPE dsv41_batch:completed_requests_total counter");
    line("dsv41_batch:completed_requests_total{model_name=\"" + m + "\"} " + std::to_string(s.completed_requests) + ".0");
    line("# HELP dsv41_batch:batched_requests_total Requests executed concurrently (B >= 2).");
    line("# TYPE dsv41_batch:batched_requests_total counter");
    line("dsv41_batch:batched_requests_total{model_name=\"" + m + "\"} " + std::to_string(s.batched_requests) + ".0");
    return out;
}

} // namespace serving
} // namespace aldrise_dsv41
