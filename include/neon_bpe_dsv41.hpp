#pragma once
// ============================================================================
// neon_bpe_dsv41.hpp
// ARMv9 NEON accelerated drop-in BpeTokenizer for DeepSeek-V4.1-Flash-1214
// (tokenizer.json). Ports ALDRISE Qwen4 V8.2's 9-core parallel BPE + 64-byte
// single-cache-line lock-free word memo table + zero-AST fast parser to the
// DeepSeek V4.1 pre-tokenizer (digit/CJK/isolate regex) and merge table.
// Public API is byte-for-byte compatible with aldrise_dsv41::BpeTokenizer.
//
// If your translation unit has already included dsv41_aldrise.cuh (which
// provides the BpeTokenizer class declaration), define
// ALDRISE_DSV41_BPE_CLASS_PROVIDED before including this header to skip the
// duplicate class declaration.
// ============================================================================
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aldrise_dsv41 {

#if !defined(ALDRISE_DSV41_BPE_CLASS_PROVIDED)
class BpeTokenizer {
public:
    BpeTokenizer();
    ~BpeTokenizer();
    bool load(const char* tokenizer_json_path);
    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;
    std::vector<int32_t> encode_chat(const std::vector<std::pair<std::string, std::string>>& messages,
                                     bool enable_thinking = false) const;
    std::string decode_token(int32_t token_id) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    int vocab_size() const;
private:
    struct Impl;
    Impl* impl_ = nullptr;
};
#endif

namespace neon_bpe_detail {

struct JVal {
    enum Type { NUL = 0, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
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
    JsonParser(const char* data, size_t len) : p_(data), e_(data + len) {}

    bool parse(JVal& out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return p_ == e_;
    }

private:
    const char* p_;
    const char* e_;

    void skip_ws() {
        while (p_ < e_) {
            char c = *p_;
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++p_;
            else break;
        }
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
                if (!parse_value(v, depth + 1)) return false;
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

static bool read_entire_file(const char* path, std::string& out) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
    long sz = std::ftell(f);
    if (sz < 0) { std::fclose(f); return false; }
    std::fseek(f, 0, SEEK_SET);
    out.resize((size_t)sz);
    size_t rd = sz > 0 ? std::fread(&out[0], 1, (size_t)sz, f) : 0;
    std::fclose(f);
    return rd == (size_t)sz;
}

// ============================================================================
// Unicode classification helpers for the DeepSeek V4.1 pre-tokenizer
// ============================================================================
static inline size_t utf8_decode(const std::string& s, size_t i, uint32_t& cp) {
    unsigned char b0 = (unsigned char)s[i];
    if (b0 < 0x80) { cp = b0; return 1; }
    size_t n = s.size();
    if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
        unsigned char b1 = (unsigned char)s[i + 1];
        if ((b1 & 0xC0) == 0x80) { cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(b1 & 0x3F); return 2; }
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
        unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2];
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) | (uint32_t)(b2 & 0x3F);
            return 3;
        }
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
        unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2], b3 = (unsigned char)s[i + 3];
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(b1 & 0x3F) << 12) |
                 ((uint32_t)(b2 & 0x3F) << 6) | (uint32_t)(b3 & 0x3F);
            return 4;
        }
    }
    cp = b0;
    return 1;
}

static inline void utf8_encode(uint32_t cp, std::string& out) { json_append_utf8(out, cp); }

static inline bool is_ascii_alpha(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}
static inline bool is_ascii_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }

static inline bool is_unicode_letter(uint32_t c) {
    if (is_ascii_alpha(c)) return true;
    if (c < 0x80) return false;
    if (c >= 0xC0 && c <= 0x2AF) return c != 0xD7 && c != 0xF7;
    if (c >= 0x370 && c <= 0x3FF) return true;
    if (c >= 0x400 && c <= 0x52F) return true;
    if (c >= 0x531 && c <= 0x58F) return true;
    if (c >= 0x5D0 && c <= 0x5EA) return true;
    if (c >= 0x620 && c <= 0x64A) return true;
    if (c >= 0x900 && c <= 0x97F) return true;
    if (c >= 0x1E00 && c <= 0x1FFF) return true;
    if (c >= 0x3040 && c <= 0x30FF) return true;
    if (c >= 0x3400 && c <= 0x4DBF) return true;
    if (c >= 0x4E00 && c <= 0x9FFF) return true;
    if (c >= 0xAC00 && c <= 0xD7A3) return true;
    if (c >= 0xF900 && c <= 0xFAFF) return true;
    return false;
}

static inline bool is_unicode_mark(uint32_t c) {
    if (c < 0x300) return false;
    if (c >= 0x300 && c <= 0x36F) return true;
    if (c >= 0x483 && c <= 0x489) return true;
    if (c >= 0x591 && c <= 0x5BD) return true;
    if (c >= 0x610 && c <= 0x61A) return true;
    if (c >= 0x64B && c <= 0x65F) return true;
    if (c >= 0x900 && c <= 0x903) return true;
    if (c >= 0x93A && c <= 0x94F) return true;
    if (c >= 0x1AB0 && c <= 0x1AFF) return true;
    if (c >= 0x1DC0 && c <= 0x1DFF) return true;
    if (c >= 0x20D0 && c <= 0x20FF) return true;
    if (c >= 0xFE20 && c <= 0xFE2F) return true;
    return false;
}

static inline bool is_unicode_digit(uint32_t c) {
    if (is_ascii_digit(c)) return true;
    if (c >= 0x660 && c <= 0x669) return true;
    if (c >= 0x6F0 && c <= 0x6F9) return true;
    if (c >= 0x966 && c <= 0x96F) return true;
    if (c >= 0xFF10 && c <= 0xFF19) return true;
    return false;
}

static inline bool is_unicode_punct(uint32_t c) {
    if (c < 0x80) {
        switch (c) {
            case '!': case '"': case '#': case '$': case '%': case '&': case '\'':
            case '(': case ')': case '*': case '+': case ',': case '-': case '.':
            case '/': case ':': case ';': case '<': case '=': case '>': case '?':
            case '@': case '[': case '\\': case ']': case '^': case '_': case '`':
            case '{': case '|': case '}': case '~':
                return true;
            default: return false;
        }
    }
    if (c >= 0x2010 && c <= 0x2027) return true;
    if (c >= 0x2030 && c <= 0x205E) return true;
    if (c >= 0x3001 && c <= 0x303F) return true;
    if (c >= 0xFF01 && c <= 0xFF0F) return true;
    if (c >= 0xFF1A && c <= 0xFF20) return true;
    if (c >= 0xFF3B && c <= 0xFF40) return true;
    if (c >= 0xFF5B && c <= 0xFF65) return true;
    return false;
}

static inline bool is_unicode_symbol(uint32_t c) {
    if (c < 0x80) {
        switch (c) {
            case '$': case '+': case '<': case '=': case '>': case '^': case '`': case '|': case '~':
                return true;
            default: return false;
        }
    }
    if (c >= 0x20A0 && c <= 0x20CF) return true;
    if (c >= 0x2100 && c <= 0x214F) return true;
    if (c >= 0x2190 && c <= 0x23FF) return true;
    if (c >= 0x25A0 && c <= 0x27BF) return true;
    if (c >= 0x1F000 && c <= 0x1FAFF) return true;
    return false;
}

static inline bool is_unicode_space(uint32_t c) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') return true;
    if (c == 0xA0 || c == 0x1680) return true;
    if (c >= 0x2000 && c <= 0x200A) return true;
    if (c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000) return true;
    return false;
}

static inline bool is_cjk_split(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FA5) ||
           (c >= 0x3040 && c <= 0x309F) ||
           (c >= 0x30A0 && c <= 0x30FF);
}
// ============================================================================
// Pointer-based UTF-8 decode + Unicode classifier fast paths
// ============================================================================
static inline size_t utf8_decode_ptr(const char* s, size_t n, size_t i, uint32_t& cp) {
    if (i >= n) { cp = 0; return 0; }
    unsigned char b0 = (unsigned char)s[i];
    if (b0 < 0x80) { cp = b0; return 1; }
    if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
        unsigned char b1 = (unsigned char)s[i + 1];
        if ((b1 & 0xC0) == 0x80) {
            cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(b1 & 0x3F);
            return 2;
        }
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
        unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2];
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) |
                 (uint32_t)(b2 & 0x3F);
            return 3;
        }
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
        unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2],
                      b3 = (unsigned char)s[i + 3];
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(b1 & 0x3F) << 12) |
                 ((uint32_t)(b2 & 0x3F) << 6) | (uint32_t)(b3 & 0x3F);
            return 4;
        }
    }
    cp = b0;
    return 1;
}

static inline bool ascii_alpha_f(unsigned char b) {
    return (unsigned)((b | 0x20) - 'a') <= 25u;
}
static inline bool ascii_digit_f(unsigned char b) {
    return (unsigned)(b - '0') <= 9u;
}
static inline bool ascii_punct_f(unsigned char b) {
    return b > 0x20 && b < 0x7F && !ascii_alpha_f(b) && !ascii_digit_f(b);
}
static inline bool ascii_space_f(unsigned char b) {
    return b == ' ' || (b >= 9 && b <= 13);
}

static inline bool cp_is_L(uint32_t c) {
    if (c < 0x80) return ascii_alpha_f((unsigned char)c);
    return is_unicode_letter(c);
}
static inline bool cp_is_M(uint32_t c) {
    if (c < 0x300) return false;
    return is_unicode_mark(c);
}
static inline bool cp_is_P(uint32_t c) {
    if (c < 0x80) return ascii_punct_f((unsigned char)c);
    return is_unicode_punct(c);
}
static inline bool cp_is_S(uint32_t c) {
    if (c < 0x80) {
        return c == '$' || c == '+' || c == '<' || c == '=' || c == '>' ||
               c == '^' || c == '`' || c == '|' || c == '~';
    }
    return is_unicode_symbol(c);
}
static inline bool cp_is_PS(uint32_t c) {
    if (c < 0x80) return ascii_punct_f((unsigned char)c);
    return is_unicode_punct(c) || is_unicode_symbol(c);
}
static inline bool cp_is_WS(uint32_t c) {
    if (c < 0x80) return ascii_space_f((unsigned char)c);
    return is_unicode_space(c);
}

static inline size_t consume_lm_ptr(const char* s, size_t n, size_t j) {
    while (j < n) {
        unsigned char b = (unsigned char)s[j];
        if (b < 0x80) {
            if (!ascii_alpha_f(b)) break;
            ++j;
            continue;
        }
        uint32_t c = 0;
        size_t l = utf8_decode_ptr(s, n, j, c);
        if (!(cp_is_L(c) || cp_is_M(c))) break;
        j += l;
    }
    return j;
}

// Exact port of BpeTokenizer::Impl::match3 (DeepSeek V4.1 split-3 regex),
// pointer-based with ASCII fast paths.
static inline size_t match3_ptr(const char* s, size_t n, size_t i) {
    unsigned char b0 = (unsigned char)s[i];
    uint32_t cp = 0;
    size_t len = 1;
    if (b0 < 0x80) cp = b0;
    else len = utf8_decode_ptr(s, n, i, cp);

    // Alt 1: ASCII punct + [A-Za-z]+
    if (cp < 0x80 && cp_is_P(cp)) {
        size_t j = i + len;
        while (j < n && ascii_alpha_f((unsigned char)s[j])) ++j;
        if (j > i + len) return j - i;
    }

    // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if (cp_is_L(cp) || cp_is_M(cp)) {
        return consume_lm_ptr(s, n, i + len) - i;
    }
    if (!(cp == '\r' || cp == '\n') && !cp_is_P(cp) && !cp_is_S(cp)) {
        size_t i2 = i + len;
        if (i2 < n) {
            unsigned char b2 = (unsigned char)s[i2];
            uint32_t c2 = 0;
            size_t l2 = 1;
            if (b2 < 0x80) c2 = b2;
            else l2 = utf8_decode_ptr(s, n, i2, c2);
            if (cp_is_L(c2) || cp_is_M(c2)) {
                return consume_lm_ptr(s, n, i2 + l2) - i;
            }
        }
    }

    // Alt 3:  ?[\p{P}\p{S}]+[\r\n]*
    {
        size_t p = i;
        if (cp == ' ' && i + 1 < n) {
            unsigned char b1 = (unsigned char)s[i + 1];
            uint32_t c2 = 0;
            if (b1 < 0x80) c2 = b1;
            else (void)utf8_decode_ptr(s, n, i + 1, c2);
            if (cp_is_PS(c2)) p = i + 1;
        }
        unsigned char bp = (unsigned char)s[p];
        uint32_t pc = 0;
        if (bp < 0x80) pc = bp;
        else (void)utf8_decode_ptr(s, n, p, pc);
        if (cp_is_PS(pc)) {
            size_t j = p;
            while (j < n) {
                unsigned char bj = (unsigned char)s[j];
                uint32_t c2 = 0;
                size_t l2 = 1;
                if (bj < 0x80) c2 = bj;
                else l2 = utf8_decode_ptr(s, n, j, c2);
                if (!cp_is_PS(c2)) break;
                j += l2;
            }
            while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
            return j - i;
        }
    }

    // Alt 4..6: whitespace handling
    if (cp_is_WS(cp)) {
        size_t j = i;
        size_t last_nl_pos = (size_t)-1, last_nl_len = 0;
        while (j < n) {
            unsigned char bj = (unsigned char)s[j];
            uint32_t c2 = 0;
            size_t l2 = 1;
            if (bj < 0x80) c2 = bj;
            else l2 = utf8_decode_ptr(s, n, j, c2);
            if (!cp_is_WS(c2)) break;
            if (c2 == '\r' || c2 == '\n') { last_nl_pos = j; last_nl_len = l2; }
            j += l2;
        }
        // Alt 4: \s*[\r\n]+
        if (last_nl_pos != (size_t)-1) {
            size_t k = last_nl_pos + last_nl_len;
            while (k < n && (s[k] == '\r' || s[k] == '\n')) ++k;
            return k - i;
        }
        // Alt 5: \s+(?!\S)
        if (j >= n) return j - i;
        size_t k = j;
        while (k > i) {
            --k;
            if (((unsigned char)s[k] & 0xC0) != 0x80) break;
        }
        size_t l_last = j - k;
        if (j - i > l_last) return (j - l_last) - i;
        // Alt 6: \s+
        return j - i;
    }
    return 0;
}

// ============================================================================
// Hash + persistent lock-free chunk worker pool (ported from Qwen4 V8.2)
// ============================================================================
static inline uint64_t fast_hash64(const char* p, size_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (len * 0xBF58476D1CE4E5B9ULL);
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        h ^= v;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
        p += 8;
        len -= 8;
    }
    if (len >= 4) {
        uint32_t v;
        std::memcpy(&v, p, 4);
        h ^= (uint64_t)v;
        h *= 0xBF58476D1CE4E5B9ULL;
        p += 4;
        len -= 4;
    }
    while (len > 0) {
        h ^= (uint64_t)(unsigned char)(*p++);
        h *= 0x100000001B3ULL;
        --len;
    }
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h;
}

class TokWorkerPool {
public:
    using TaskFn = void (*)(const void* ctx, size_t idx);

    explicit TokWorkerPool(size_t n_workers) : n_workers_(n_workers) {
        workers_.reserve(n_workers_);
        for (size_t w = 0; w < n_workers_; ++w) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }
    ~TokWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    size_t concurrency() const { return n_workers_ + 1; }

    void run(size_t n_tasks, TaskFn fn, const void* ctx) {
        if (n_tasks == 0) return;
        if (n_tasks == 1 || n_workers_ == 0) {
            for (size_t i = 0; i < n_tasks; ++i) fn(ctx, i);
            return;
        }
        std::unique_lock<std::mutex> dlk(dispatch_mtx_, std::try_to_lock);
        if (!dlk.owns_lock()) {
            for (size_t i = 0; i < n_tasks; ++i) fn(ctx, i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            fn_ = fn;
            ctx_ = ctx;
            n_tasks_ = n_tasks;
            next_idx_.store(0, std::memory_order_relaxed);
            active_workers_ = n_workers_;
            ++epoch_;
        }
        cv_work_.notify_all();
        while (true) {
            size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_tasks) break;
            fn(ctx, idx);
        }
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [this]() { return active_workers_ == 0; });
        }
    }

private:
    void worker_loop() {
        uint64_t seen_epoch = 0;
        while (true) {
            TaskFn fn = nullptr;
            const void* ctx = nullptr;
            size_t n_tasks = 0;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                fn = fn_;
                ctx = ctx_;
                n_tasks = n_tasks_;
            }
            while (true) {
                size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_tasks) break;
                fn(ctx, idx);
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--active_workers_ == 0) cv_done_.notify_one();
            }
        }
    }

    size_t n_workers_ = 0;
    std::vector<std::thread> workers_;
    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    size_t active_workers_ = 0;
    bool stop_ = false;
    TaskFn fn_ = nullptr;
    const void* ctx_ = nullptr;
    size_t n_tasks_ = 0;
    std::atomic<size_t> next_idx_{0};
};

inline TokWorkerPool& global_tok_pool() {
    static TokWorkerPool pool([]() -> size_t {
        unsigned hc = std::thread::hardware_concurrency();
        if (hc <= 2) return 0;
        // Default 8 background workers (+ caller = 9 threads across 9 Grace cores).
        return std::min<size_t>(8, (size_t)(hc - 1));
    }());
    return pool;
}

// ============================================================================
// Accelerated tokenizer implementation core
// ============================================================================
struct TokenizerImplCore {

    struct TrieChild { unsigned char c; int next; };
    struct TrieNode {
        std::vector<TrieChild> children;
        int32_t token_id = -1;
    };

    // 64-byte single-cacheline lock-free seqlock word memoization record.
    static constexpr size_t kMemoSlots = 131072; // 8.0 MiB shared across threads & turns
    struct WordMemoPayload {
        uint32_t hash_hi;
        uint8_t  len;
        uint8_t  n_ids;
        char     bytes[26];
        int32_t  ids[6];
    };
    static_assert(sizeof(WordMemoPayload) == 56, "WordMemoPayload must be 56 bytes");

    struct alignas(64) WordMemoSlot {
        std::atomic<uint64_t> seq{0};
        std::atomic<uint64_t> words[7];
        WordMemoSlot() : seq(0) {
            for (int i = 0; i < 7; ++i) words[i].store(0, std::memory_order_relaxed);
        }
    };
    static_assert(sizeof(WordMemoSlot) == 64, "WordMemoSlot must be 64 bytes");

    struct WordMemoTable {
        std::vector<WordMemoSlot> slots;
        WordMemoTable() : slots(kMemoSlots) {}
        void clear() {
            for (auto& s : slots) {
                s.seq.store(0, std::memory_order_relaxed);
                for (int i = 0; i < 7; ++i) s.words[i].store(0, std::memory_order_relaxed);
            }
        }
    };

    struct RawVocabSlot {
        uint64_t hash = 0;
        uint32_t offset = 0;
        uint32_t len = 0;
        int32_t  id = -1;
        int32_t  pad = 0;
    };

    struct PairMergeSlot {
        uint64_t key = ~0ULL;
        int32_t  id = -1;
        int32_t  rank = -1;
    };

    struct WorkChunk {
        const char* ptr = nullptr;
        size_t len = 0;
        bool allow_special = false;
    };

    std::vector<std::string> id_to_token_;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
    int16_t cp_to_byte_tbl_[324];
    uint32_t byte_to_cp_[256];
    int32_t byte_to_id_[256];
    std::vector<TrieNode> trie_;
    int32_t max_vocab_id_ = -1;

    // Fast BPE & special-token acceleration tables
    bool all_bytes_mapped_ = false;
    bool special_first_byte_[256]{};
    bool only_lt_special_ = false;
    bool no_special_has_newline_ = true;
    uint8_t sp_b0_ = 0, sp_b1_ = 0;
    int sp_n_ = 0;
    std::vector<char> raw_arena_;
    std::vector<RawVocabSlot> raw_vocab_;
    size_t raw_vocab_mask_ = 0;
    std::vector<PairMergeSlot> pair_table_;
    size_t pair_table_mask_ = 0;
    bool rank_is_id_affine_ = false;
    std::shared_ptr<WordMemoTable> memo_;

    TokenizerImplCore() {
        for (int i = 0; i < 324; ++i) cp_to_byte_tbl_[i] = -1;
        for (int b = 0; b < 256; ++b) {
            byte_to_cp_[b] = 0;
            byte_to_id_[b] = -1;
        }
    }

    static uint64_t pair_key(int32_t a, int32_t b) {
        return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    }

    void build_byte_tables() {
        std::vector<int> bs;
        for (int b = 33; b <= 126; ++b) bs.push_back(b);
        for (int b = 161; b <= 172; ++b) bs.push_back(b);
        for (int b = 174; b <= 255; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        std::vector<bool> in_bs(256, false);
        for (int b : bs) in_bs[b] = true;
        for (int b = 0; b < 256; ++b) {
            if (!in_bs[b]) { bs.push_back(b); cs.push_back(256 + n); ++n; }
        }
        cp_to_byte_.clear();
        for (int i = 0; i < 324; ++i) cp_to_byte_tbl_[i] = -1;
        for (size_t i = 0; i < bs.size(); ++i) {
            uint32_t cp = (uint32_t)cs[i];
            uint8_t b = (uint8_t)bs[i];
            cp_to_byte_[cp] = b;
            if (cp < 324) cp_to_byte_tbl_[cp] = (int16_t)b;
            byte_to_cp_[b] = cp;
        }
        for (int b = 0; b < 256; ++b) byte_to_id_[b] = -1;
    }

    void add_trie_token(const std::string& s, int32_t id) {
        int node = 0;
        for (unsigned char c : s) {
            int nxt = -1;
            for (const auto& ch : trie_[node].children) {
                if (ch.c == c) { nxt = ch.next; break; }
            }
            if (nxt < 0) {
                nxt = (int)trie_.size();
                trie_.push_back(TrieNode{});
                trie_[node].children.push_back(TrieChild{c, nxt});
            }
            node = nxt;
        }
        trie_[node].token_id = id;
    }

    int32_t match_special_ptr(const char* text, size_t n, size_t pos, size_t& matched_len) const {
        int node = 0;
        int32_t best = -1;
        size_t best_len = 0;
        size_t j = pos;
        while (j < n) {
            unsigned char c = (unsigned char)text[j];
            int nxt = -1;
            for (const auto& ch : trie_[node].children) {
                if (ch.c == c) { nxt = ch.next; break; }
            }
            if (nxt < 0) break;
            node = nxt;
            ++j;
            if (trie_[node].token_id >= 0) {
                best = trie_[node].token_id;
                best_len = j - pos;
            }
        }
        if (best >= 0) matched_len = best_len;
        return best;
    }

    int32_t find_raw_vocab(const char* p, size_t len, uint64_t h) const {
        if (raw_vocab_.empty() || len == 0) return -1;
        size_t idx = (size_t)h & raw_vocab_mask_;
        while (true) {
            const RawVocabSlot& sl = raw_vocab_[idx];
            if (sl.id < 0) return -1;
            if (sl.hash == h && sl.len == len &&
                std::memcmp(raw_arena_.data() + sl.offset, p, len) == 0) {
                return sl.id;
            }
            idx = (idx + 1) & raw_vocab_mask_;
        }
    }

    const PairMergeSlot* find_pair_slot(int32_t a, int32_t b) const {
        if (pair_table_.empty()) return nullptr;
        uint64_t key = pair_key(a, b);
        uint64_t h = key * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 31;
        size_t idx = (size_t)h & pair_table_mask_;
        while (true) {
            const PairMergeSlot& sl = pair_table_[idx];
            if (sl.key == key) return &sl;
            if (sl.key == ~0ULL) return nullptr;
            idx = (idx + 1) & pair_table_mask_;
        }
    }

    static inline int32_t find_pair_merge_id_fast(const std::vector<PairMergeSlot>& tbl,
                                                  size_t mask, int32_t a, int32_t b) {
        if (tbl.empty()) return -1;
        uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
        uint64_t h = key * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 31;
        size_t idx = (size_t)h & mask;
        while (true) {
            const PairMergeSlot& sl = tbl[idx];
            if (sl.key == key) return sl.id;
            if (sl.key == ~0ULL) return -1;
            idx = (idx + 1) & mask;
        }
    }

    // Exact greedy BPE over raw bytes (used for load-time validation only).
    bool greedy_single_check(const char* p, size_t len, int32_t expect_id) const {
        if (len == 0) return false;
        if (len == 1) return byte_to_id_[(unsigned char)p[0]] == expect_id;
        std::vector<int32_t> ids(len), ranks(len - 1);
        for (size_t k = 0; k < len; ++k) ids[k] = byte_to_id_[(unsigned char)p[k]];
        size_t m = len;
        for (size_t i = 0; i + 1 < m; ++i) {
            const PairMergeSlot* sl = find_pair_slot(ids[i], ids[i + 1]);
            ranks[i] = sl ? (rank_is_id_affine_ ? sl->id : sl->rank) : -1;
        }
        while (m >= 2) {
            int32_t best = 0x7fffffff;
            size_t best_i = 0;
            int32_t best_id = -1;
            for (size_t i = 0; i + 1 < m; ++i) {
                int32_t r = ranks[i];
                if (r >= 0 && r < best) {
                    const PairMergeSlot* sl = find_pair_slot(ids[i], ids[i + 1]);
                    if (!sl) continue;
                    best = r;
                    best_i = i;
                    best_id = sl->id;
                }
            }
            if (best_id < 0) break;
            ids[best_i] = best_id;
            for (size_t i = best_i + 1; i + 1 < m; ++i) ids[i] = ids[i + 1];
            for (size_t i = best_i + 1; i + 2 < m; ++i) ranks[i] = ranks[i + 1];
            --m;
            if (best_i > 0) {
                const PairMergeSlot* sl = find_pair_slot(ids[best_i - 1], ids[best_i]);
                ranks[best_i - 1] = sl ? (rank_is_id_affine_ ? sl->id : sl->rank) : -1;
            }
            if (best_i + 1 < m) {
                const PairMergeSlot* sl = find_pair_slot(ids[best_i], ids[best_i + 1]);
                ranks[best_i] = sl ? (rank_is_id_affine_ ? sl->id : sl->rank) : -1;
            }
        }
        return m == 1 && ids[0] == expect_id;
    }

    void build_fast_tables(const std::unordered_map<std::string, int32_t>& model_vocab,
                           const std::unordered_map<uint64_t, std::pair<int32_t, int32_t>>& merges_rank,
                           bool no_special_newline) {
        std::memset(special_first_byte_, 0, sizeof(special_first_byte_));
        sp_n_ = 0;
        if (!trie_.empty()) {
            for (const auto& ch : trie_[0].children) {
                special_first_byte_[ch.c] = true;
                if (sp_n_ == 0) sp_b0_ = ch.c;
                else if (sp_n_ == 1) sp_b1_ = ch.c;
                ++sp_n_;
            }
            only_lt_special_ = (trie_[0].children.size() == 1 && trie_[0].children[0].c == '<');
        } else {
            only_lt_special_ = false;
        }
        if (sp_n_ > 2) sp_n_ = 2; // NEON fast scan only handles 1 or 2 distinct bytes
        no_special_has_newline_ = no_special_newline;

        all_bytes_mapped_ = true;
        for (int b = 0; b < 256; ++b) {
            if (byte_to_id_[b] < 0) { all_bytes_mapped_ = false; break; }
        }

        raw_arena_.clear();
        raw_vocab_.clear();
        raw_vocab_mask_ = 0;
        pair_table_.clear();
        pair_table_mask_ = 0;
        memo_ = std::make_shared<WordMemoTable>();
        if (!all_bytes_mapped_) return;

        // Determine whether merged token ids preserve merge-rank ordering.
        int32_t offset = -1;
        bool affine = !merges_rank.empty();
        for (const auto& kv : merges_rank) {
            int32_t rank = kv.second.first;
            int32_t id = kv.second.second;
            int32_t d = id - rank;
            if (offset == -1) offset = d;
            else if (offset != d) { affine = false; break; }
        }
        rank_is_id_affine_ = affine && offset != -1;

        // Build flat pair merge table from exact merges list.
        if (!merges_rank.empty()) {
            size_t cap = 1024;
            while (cap < merges_rank.size() * 2 + 64) cap <<= 1;
            pair_table_.assign(cap, PairMergeSlot{});
            pair_table_mask_ = cap - 1;
            for (const auto& kv : merges_rank) {
                PairMergeSlot pm;
                pm.key = kv.first;
                pm.rank = kv.second.first;
                pm.id = kv.second.second;
                uint64_t h = pm.key * 0x9E3779B97F4A7C15ULL;
                h ^= h >> 31;
                size_t idx = (size_t)h & pair_table_mask_;
                while (pair_table_[idx].key != ~0ULL && pair_table_[idx].key != pm.key) {
                    idx = (idx + 1) & pair_table_mask_;
                }
                pair_table_[idx] = pm;
            }
        }

        // Build raw byte arena + hash table from model vocab, only inserting entries
        // verified to be the exact greedy-BPE result for their raw bytes.
        struct DecodedEntry {
            uint32_t offset;
            uint32_t len;
            int32_t  id;
            uint64_t hash;
        };
        std::vector<DecodedEntry> entries;
        entries.reserve(model_vocab.size());
        raw_arena_.reserve(model_vocab.size() * 6);

        std::string raw_tmp;
        std::string check_surf;
        for (const auto& kv : model_vocab) {
            const std::string& surf = kv.first;
            int32_t id = kv.second;
            if (surf.empty() || id < 0) continue;
            raw_tmp.clear();
            bool ok = true;
            size_t i = 0;
            while (i < surf.size()) {
                uint32_t cp = 0;
                size_t l = utf8_decode(surf, i, cp);
                if (cp >= 324 || cp_to_byte_tbl_[cp] < 0) { ok = false; break; }
                raw_tmp.push_back((char)cp_to_byte_tbl_[cp]);
                i += l;
            }
            if (!ok || raw_tmp.empty()) continue;
            check_surf.clear();
            for (unsigned char b : raw_tmp) {
                uint32_t cp = byte_to_cp_[b];
                utf8_encode(cp, check_surf);
            }
            if (check_surf != surf) continue;
            if (!greedy_single_check(raw_tmp.data(), raw_tmp.size(), id)) continue;
            uint32_t off = (uint32_t)raw_arena_.size();
            uint32_t rlen = (uint32_t)raw_tmp.size();
            raw_arena_.insert(raw_arena_.end(), raw_tmp.data(), raw_tmp.data() + rlen);
            uint64_t h = fast_hash64(raw_tmp.data(), rlen);
            entries.push_back(DecodedEntry{off, rlen, id, h});
        }

        if (!entries.empty()) {
            size_t rv_cap = 1024;
            while (rv_cap < entries.size() * 2 + 64) rv_cap <<= 1;
            raw_vocab_.assign(rv_cap, RawVocabSlot{});
            raw_vocab_mask_ = rv_cap - 1;
            for (const auto& e : entries) {
                size_t idx = (size_t)e.hash & raw_vocab_mask_;
                while (raw_vocab_[idx].id >= 0) idx = (idx + 1) & raw_vocab_mask_;
                raw_vocab_[idx] = RawVocabSlot{e.hash, e.offset, e.len, e.id, 0};
            }
        }
    }

    bool load_from_json(const JVal& root) {
        build_byte_tables();
        id_to_token_.clear();
        trie_.clear();
        trie_.push_back(TrieNode{});
        max_vocab_id_ = -1;

        std::unordered_map<std::string, int32_t> vocab;       // model vocab
        std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges_rank;

        auto ensure_id = [&](int32_t id) {
            if (id > max_vocab_id_) max_vocab_id_ = id;
            if ((int32_t)id_to_token_.size() <= id) id_to_token_.resize((size_t)id + 1);
        };

        const JVal* model = root.find("model");
        const JVal* vocab_j = model ? model->find("vocab") : nullptr;
        if (vocab_j && vocab_j->type == JVal::OBJ) {
            vocab.reserve(vocab_j->obj.size() * 2);
            for (const auto& kv : vocab_j->obj) {
                if (kv.second.type != JVal::NUM) continue;
                int32_t id = (int32_t)kv.second.num;
                vocab[kv.first] = id;
                ensure_id(id);
                id_to_token_[(size_t)id] = kv.first;
            }
        }

        const JVal* merges_j = model ? model->find("merges") : nullptr;
        if (merges_j && merges_j->type == JVal::ARR) {
            int rank = 0;
            for (const auto& mv : merges_j->arr) {
                std::string line;
                if (mv.type == JVal::STR) {
                    line = mv.str;
                } else if (mv.type == JVal::ARR && mv.arr.size() == 2) {
                    line = mv.arr[0].str_or("", "") + " " + mv.arr[1].str_or("", "");
                } else {
                    ++rank;
                    continue;
                }
                size_t sp = line.find(' ');
                if (sp == std::string::npos) { ++rank; continue; }
                std::string a = line.substr(0, sp);
                std::string b = line.substr(sp + 1);
                auto ia = vocab.find(a), ib = vocab.find(b), ic = vocab.find(a + b);
                if (ia != vocab.end() && ib != vocab.end() && ic != vocab.end()) {
                    uint64_t key = pair_key(ia->second, ib->second);
                    auto it = merges_rank.find(key);
                    if (it == merges_rank.end() || rank < it->second.first) {
                        merges_rank[key] = {rank, ic->second};
                    }
                }
                ++rank;
            }
        }

        bool no_special_newline = true;
        const JVal* added_j = root.find("added_tokens");
        if (added_j && added_j->type == JVal::ARR) {
            for (const auto& tv : added_j->arr) {
                if (tv.type != JVal::OBJ) continue;
                const JVal* id_j = tv.find("id");
                const JVal* content_j = tv.find("content");
                if (!id_j || id_j->type != JVal::NUM || !content_j || content_j->type != JVal::STR)
                    continue;
                int32_t id = (int32_t)id_j->num;
                const std::string& content = content_j->str;
                vocab[content] = id;
                ensure_id(id);
                id_to_token_[(size_t)id] = content;
                if (content.find('\n') != std::string::npos ||
                    content.find('\r') != std::string::npos) {
                    no_special_newline = false;
                }
                if (!content.empty()) add_trie_token(content, id);
            }
        }

        for (int b = 0; b < 256; ++b) {
            uint32_t cp = byte_to_cp_[b];
            std::string s;
            utf8_encode(cp, s);
            auto it = vocab.find(s);
            byte_to_id_[b] = (it != vocab.end()) ? it->second : -1;
        }

        build_fast_tables(vocab, merges_rank, no_special_newline);
        return !id_to_token_.empty();
    }

    // ------------------------------------------------------------------
    // Memoization
    // ------------------------------------------------------------------
    bool memo_lookup(uint64_t h, const char* p, size_t len, std::vector<int32_t>& out) const {
        if (!memo_ || len < 2 || len > 26) return false;
        const WordMemoSlot& slot = memo_->slots[(size_t)h & (kMemoSlots - 1)];
        uint64_t s1 = slot.seq.load(std::memory_order_acquire);
        if (s1 == 0 || (s1 & 1ULL)) return false;

        uint64_t raw_w[7];
        raw_w[0] = slot.words[0].load(std::memory_order_relaxed);
        WordMemoPayload pay;
        std::memcpy(&pay, raw_w, 8);
        if (pay.hash_hi != (uint32_t)(h >> 32) || pay.len != (uint8_t)len ||
            pay.n_ids == 0 || pay.n_ids > 6) {
            return false;
        }
        for (int k = 1; k < 7; ++k) raw_w[k] = slot.words[k].load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        uint64_t s2 = slot.seq.load(std::memory_order_relaxed);
        if (s1 != s2) return false;

        std::memcpy(&pay, raw_w, sizeof(pay));
        if (std::memcmp(pay.bytes, p, len) != 0) return false;
        for (uint8_t k = 0; k < pay.n_ids; ++k) out.push_back(pay.ids[k]);
        return true;
    }

    void memo_insert(uint64_t h, const char* p, size_t len,
                     const int32_t* ids, size_t n_ids) const {
        if (!memo_ || len < 2 || len > 26 || n_ids == 0 || n_ids > 6) return;
        WordMemoSlot& slot = memo_->slots[(size_t)h & (kMemoSlots - 1)];
        uint64_t s1 = slot.seq.load(std::memory_order_relaxed);
        if (s1 & 1ULL) return;
        if (!slot.seq.compare_exchange_weak(s1, s1 + 1ULL,
                                            std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
            return;
        }
        WordMemoPayload pay{};
        pay.hash_hi = (uint32_t)(h >> 32);
        pay.len = (uint8_t)len;
        pay.n_ids = (uint8_t)n_ids;
        std::memcpy(pay.bytes, p, len);
        for (size_t k = 0; k < n_ids; ++k) pay.ids[k] = ids[k];

        uint64_t raw_w[7];
        std::memcpy(raw_w, &pay, sizeof(pay));
        for (int k = 0; k < 7; ++k) slot.words[k].store(raw_w[k], std::memory_order_relaxed);
        slot.seq.store(s1 + 2ULL, std::memory_order_release);
    }

    // ------------------------------------------------------------------
    // Piece encoding
    // ------------------------------------------------------------------
    void encode_piece_fallback(const char* p, size_t len, std::vector<int32_t>& out) const {
        // Byte-to-id (skipping unmapped bytes), exact rank-ordered greedy BPE.
        int32_t ids_stack[128];
        std::vector<int32_t> ids_heap;
        int32_t* ids = ids_stack;
        if (len > 128) {
            ids_heap.resize(len);
            ids = ids_heap.data();
        }
        size_t m = 0;
        for (size_t k = 0; k < len; ++k) {
            int32_t id = byte_to_id_[(unsigned char)p[k]];
            if (id >= 0) ids[m++] = id;
        }
        while (m >= 2) {
            int32_t best = 0x7fffffff;
            size_t best_i = 0;
            int32_t best_id = -1;
            for (size_t i = 0; i + 1 < m; ++i) {
                const PairMergeSlot* sl = find_pair_slot(ids[i], ids[i + 1]);
                if (sl && sl->rank < best) {
                    best = sl->rank;
                    best_i = i;
                    best_id = sl->id;
                }
            }
            if (best_id < 0) break;
            ids[best_i] = best_id;
            for (size_t i = best_i + 1; i + 1 < m; ++i) ids[i] = ids[i + 1];
            --m;
        }
        for (size_t k = 0; k < m; ++k) out.push_back(ids[k]);
    }

    void encode_piece_fast(const char* p, size_t len, std::vector<int32_t>& out) const {
        if (len == 0) return;
        if (!all_bytes_mapped_) {
            encode_piece_fallback(p, len, out);
            return;
        }
        if (len == 1) {
            out.push_back(byte_to_id_[(unsigned char)p[0]]);
            return;
        }
        uint64_t h = fast_hash64(p, len);
        if (len <= 26 && memo_lookup(h, p, len, out)) return;

        int32_t whole = find_raw_vocab(p, len, h);
        if (whole >= 0) {
            out.push_back(whole);
            if (len <= 26) memo_insert(h, p, len, &whole, 1);
            return;
        }

        if (!rank_is_id_affine_) {
            encode_piece_fallback(p, len, out);
            return;
        }

        int32_t stack_ids[128], stack_ranks[128];
        std::vector<int32_t> heap_ids, heap_ranks;
        int32_t* ids = stack_ids;
        int32_t* ranks = stack_ranks;
        if (len > 128) {
            heap_ids.resize(len);
            heap_ranks.resize(len);
            ids = heap_ids.data();
            ranks = heap_ranks.data();
        }
        for (size_t k = 0; k < len; ++k) ids[k] = byte_to_id_[(unsigned char)p[k]];
        size_t m = len;
        const std::vector<PairMergeSlot>& ptbl = pair_table_;
        const size_t pmask = pair_table_mask_;
        for (size_t i = 0; i + 1 < m; ++i) {
            ranks[i] = find_pair_merge_id_fast(ptbl, pmask, ids[i], ids[i + 1]);
        }
        while (m >= 2) {
            int32_t best = -1;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < m; ++i) {
                int32_t r = ranks[i];
                if (r >= 0 && (best < 0 || r < best)) {
                    best = r;
                    best_i = i;
                }
            }
            if (best < 0) break;
            ids[best_i] = best;
            for (size_t i = best_i + 1; i + 1 < m; ++i) ids[i] = ids[i + 1];
            for (size_t i = best_i + 1; i + 2 < m; ++i) ranks[i] = ranks[i + 1];
            --m;
            if (best_i > 0) {
                ranks[best_i - 1] =
                    find_pair_merge_id_fast(ptbl, pmask, ids[best_i - 1], ids[best_i]);
            }
            if (best_i + 1 < m) {
                ranks[best_i] =
                    find_pair_merge_id_fast(ptbl, pmask, ids[best_i], ids[best_i + 1]);
            }
        }
        for (size_t k = 0; k < m; ++k) out.push_back(ids[k]);
        if (len <= 26 && m <= 6) memo_insert(h, p, len, ids, m);
    }

    // ------------------------------------------------------------------
    // Normal-span tokenization (digits -> CJK -> split-3 regex -> BPE)
    // ------------------------------------------------------------------
    static inline size_t find_gap_end(const char* s, size_t n, size_t i) {
        size_t k = i;
#if defined(__aarch64__)
        const uint8x16_t v_hi = vdupq_n_u8(0x80);
        const uint8x16_t v_0 = vdupq_n_u8('0');
        const uint8x16_t v_9 = vdupq_n_u8('9');
        while (k + 16 <= n) {
            uint8x16_t v = vld1q_u8((const uint8_t*)(s + k));
            uint8x16_t mhi = vtstq_u8(v, v_hi);
            uint8x16_t mdig = vandq_u8(vcgeq_u8(v, v_0), vcleq_u8(v, v_9));
            if (vmaxvq_u8(vorrq_u8(mhi, mdig)) != 0) break;
            k += 16;
        }
#endif
        while (k < n) {
            unsigned char b = (unsigned char)s[k];
            if (b >= 0x80 || ascii_digit_f(b)) break;
            ++k;
        }
        // Slow path: scan non-ASCII codepoints looking for a digit or CJK boundary.
        while (k < n) {
            unsigned char b = (unsigned char)s[k];
            uint32_t cp = 0;
            size_t l = 1;
            if (b < 0x80) cp = b;
            else l = utf8_decode_ptr(s, n, k, cp);
            if (b < 0x80 ? ascii_digit_f(b) : (is_unicode_digit(cp) || is_cjk_split(cp))) {
                return k;
            }
            k += l;
        }
        return n;
    }

    // Exact port of split3() over the bounded piece [start, end).
    void encode_stage3_piece(const char* s, size_t start, size_t end,
                             std::vector<int32_t>& out) const {
        if (start >= end) return;
        size_t p = start, gap_start = start;
        bool in_gap = false;
        while (p < end) {
            size_t ml = match3_ptr(s, end, p);
            if (ml > 0) {
                if (in_gap) {
                    if (p > gap_start) encode_piece_fast(s + gap_start, p - gap_start, out);
                    in_gap = false;
                }
                encode_piece_fast(s + p, ml, out);
                p += ml;
            } else {
                if (!in_gap) { gap_start = p; in_gap = true; }
                uint32_t cp = 0;
                p += utf8_decode_ptr(s, end, p, cp);
            }
        }
        if (in_gap && gap_start < end) encode_piece_fast(s + gap_start, end - gap_start, out);
    }

    void encode_normal_span_serial(const char* s, size_t n, std::vector<int32_t>& out) const {
        if (n == 0) return;
        size_t i = 0;
        while (i < n) {
            unsigned char b0 = (unsigned char)s[i];
            uint32_t cp = 0;
            size_t len = 1;
            if (b0 < 0x80) cp = b0;
            else len = utf8_decode_ptr(s, n, i, cp);

            bool is_digit = (b0 < 0x80) ? ascii_digit_f(b0) : is_unicode_digit(cp);
            if (is_digit) {
                // Stage 1 digit piece: up to 3 \p{N} codepoints.
                size_t j = i;
                int cnt = 0;
                while (j < n && cnt < 3) {
                    unsigned char bj = (unsigned char)s[j];
                    uint32_t c2 = 0;
                    size_t l2 = 1;
                    if (bj < 0x80) c2 = bj;
                    else l2 = utf8_decode_ptr(s, n, j, c2);
                    if (!is_unicode_digit(c2)) break;
                    j += l2;
                    ++cnt;
                }
                encode_stage3_piece(s, i, j, out);
                i = j;
                continue;
            }
            if (b0 >= 0x80 && is_cjk_split(cp)) {
                // Stage 2 CJK run piece (stage 3 matches this whole run as one piece).
                size_t j = i;
                while (j < n) {
                    unsigned char bj = (unsigned char)s[j];
                    if (bj < 0x80) break;
                    uint32_t c2 = 0;
                    size_t l2 = utf8_decode_ptr(s, n, j, c2);
                    if (!is_cjk_split(c2)) break;
                    j += l2;
                }
                encode_piece_fast(s + i, j - i, out);
                i = j;
                continue;
            }
            // Stage 2 non-digit non-CJK gap piece: bounded by next digit/CJK run.
            size_t j = find_gap_end(s, n, i + len);
            encode_stage3_piece(s, i, j, out);
            i = j;
        }
    }

    void tokenize_span_serial(const char* s, size_t n, bool allow_special,
                              std::vector<int32_t>& out) const {
        if (n == 0) return;
        if (!allow_special || trie_.empty() || trie_[0].children.empty()) {
            encode_normal_span_serial(s, n, out);
            return;
        }
        size_t run_start = 0;
        size_t i = 0;
        while (i < n) {
#if defined(__aarch64__)
            if (only_lt_special_) {
                const uint8x16_t v0 = vdupq_n_u8((uint8_t)'<');
                while (i + 16 <= n) {
                    uint8x16_t v = vld1q_u8((const uint8_t*)(s + i));
                    if (vmaxvq_u8(vceqq_u8(v, v0)) != 0) break;
                    i += 16;
                }
            } else if (sp_n_ == 2) {
                const uint8x16_t v0 = vdupq_n_u8(sp_b0_);
                const uint8x16_t v1 = vdupq_n_u8(sp_b1_);
                while (i + 16 <= n) {
                    uint8x16_t v = vld1q_u8((const uint8_t*)(s + i));
                    uint8x16_t m = vorrq_u8(vceqq_u8(v, v0), vceqq_u8(v, v1));
                    if (vmaxvq_u8(m) != 0) break;
                    i += 16;
                }
            }
#endif
            if (only_lt_special_) {
                while (i < n && s[i] != '<') ++i;
            } else {
                while (i < n && !special_first_byte_[(unsigned char)s[i]]) ++i;
            }
            if (i >= n) break;
            size_t mlen = 0;
            int32_t tid = match_special_ptr(s, n, i, mlen);
            if (tid >= 0) {
                if (i > run_start) encode_normal_span_serial(s + run_start, i - run_start, out);
                out.push_back(tid);
                i += mlen;
                run_start = i;
            } else {
                ++i;
            }
        }
        if (run_start < n) encode_normal_span_serial(s + run_start, n - run_start, out);
    }

    void append_work_chunks(const char* s, size_t n, bool allow_special,
                            size_t target_bytes, std::vector<WorkChunk>& chunks) const {
        if (n == 0) return;
        if (n <= target_bytes || (allow_special && !no_special_has_newline_)) {
            chunks.push_back(WorkChunk{s, n, allow_special});
            return;
        }
        size_t pos = 0;
        while (pos < n) {
            if (n - pos <= target_bytes + (target_bytes >> 2)) {
                chunks.push_back(WorkChunk{s + pos, n - pos, allow_special});
                break;
            }
            size_t k = pos + target_bytes;
            size_t found = 0;
            while (k < n) {
                const void* nl = std::memchr(s + k - 1, '\n', n - (k - 1));
                if (!nl) break;
                size_t nl_idx = (size_t)((const char*)nl - s);
                size_t cut = nl_idx + 1;
                if (cut >= n) break;
                unsigned char nxt = (unsigned char)s[cut];
                // Exact invariant cut: immediately after '\n' when next byte is printable ASCII non-space.
                if (nxt > 0x20 && nxt < 0x7F) {
                    found = cut;
                    break;
                }
                k = cut + 1;
            }
            if (found == 0) {
                chunks.push_back(WorkChunk{s + pos, n - pos, allow_special});
                break;
            }
            chunks.push_back(WorkChunk{s + pos, found - pos, allow_special});
            pos = found;
        }
    }

    void encode_chunks_parallel(const std::vector<WorkChunk>& chunks,
                                std::vector<int32_t>& out) const {
        if (chunks.empty()) return;
        if (chunks.size() == 1) {
            out.reserve(out.size() + chunks[0].len + 16);
            tokenize_span_serial(chunks[0].ptr, chunks[0].len, chunks[0].allow_special, out);
            return;
        }
        // Each output vector header is padded to its own 64-byte cacheline.
        // Without this, adjacent headers share a line and every worker's
        // push_back bounces _M_finish across cores (measured 1.75x slowdown).
        struct alignas(64) PaddedOut {
            std::vector<int32_t> v;
        };
        struct ParCtx {
            const TokenizerImplCore* tok;
            const WorkChunk* chunks;
            PaddedOut* outs;
        };
        // Scratch outputs are reused per calling thread to avoid per-call
        // cross-thread allocation/free of the parallel chunk buffers.
        static thread_local std::vector<PaddedOut> part_outs;
        if (part_outs.size() < chunks.size()) part_outs.resize(chunks.size());
        for (size_t i = 0; i < chunks.size(); ++i) part_outs[i].v.clear();
        ParCtx ctx{this, chunks.data(), part_outs.data()};
        global_tok_pool().run(chunks.size(), [](const void* raw_ctx, size_t idx) {
            const ParCtx* c = static_cast<const ParCtx*>(raw_ctx);
            const WorkChunk& wc = c->chunks[idx];
            std::vector<int32_t>& dst = c->outs[idx].v;
            if (dst.capacity() < wc.len / 3 + 64) dst.reserve(wc.len / 3 + 64);
            c->tok->tokenize_span_serial(wc.ptr, wc.len, wc.allow_special, dst);
        }, &ctx);

        size_t add_total = 0;
        for (size_t i = 0; i < chunks.size(); ++i) add_total += part_outs[i].v.size();
        out.reserve(out.size() + add_total);
        for (size_t i = 0; i < chunks.size(); ++i) {
            out.insert(out.end(), part_outs[i].v.begin(), part_outs[i].v.end());
        }
    }

    void tokenize_segment(const std::string& text, bool allow_special,
                          std::vector<int32_t>& out) const {
        if (text.empty()) return;
        static constexpr size_t kParallelMinBytes = 32768;
        if (text.size() < kParallelMinBytes) {
            out.reserve(out.size() + text.size() + 16);
            tokenize_span_serial(text.data(), text.size(), allow_special, out);
            return;
        }
        size_t nth = global_tok_pool().concurrency();
        size_t target = std::max<size_t>(16384, text.size() / (nth * 3));
        std::vector<WorkChunk> chunks;
        chunks.reserve(nth * 4);
        append_work_chunks(text.data(), text.size(), allow_special, target, chunks);
        encode_chunks_parallel(chunks, out);
    }

    std::string decode_surface_to_bytes(const std::string& tok) const {
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t cp = 0;
            size_t len = utf8_decode(tok, i, cp);
            if (cp < 324 && cp_to_byte_tbl_[cp] >= 0) {
                out.push_back((char)cp_to_byte_tbl_[cp]);
            } else {
                out.append(tok, i, len);
            }
            i += len;
        }
        return out;
    }
};

} // namespace neon_bpe_detail

struct BpeTokenizer::Impl : neon_bpe_detail::TokenizerImplCore {};

// ============================================================================
// BpeTokenizer out-of-line API (drop-in for aldrise_dsv41::BpeTokenizer)
// ============================================================================
// Export the same out-of-line symbols as the HTTP server's original API.
// Standalone tools can still include this header in multiple translation units.
#ifdef ALDRISE_DSV41_BPE_CLASS_PROVIDED
#define DSV41_BPE_API
#else
#define DSV41_BPE_API inline
#endif
DSV41_BPE_API BpeTokenizer::BpeTokenizer() : impl_(new Impl()) {}
DSV41_BPE_API BpeTokenizer::~BpeTokenizer() {
    delete impl_;
    impl_ = nullptr;
}

DSV41_BPE_API bool BpeTokenizer::load(const char* tokenizer_json_path) {
    if (!impl_ || !tokenizer_json_path) return false;
    std::string content;
    if (!neon_bpe_detail::read_entire_file(tokenizer_json_path, content)) {
        std::fprintf(stderr, "[dsv41-neon-tokenizer] failed to read %s\n", tokenizer_json_path);
        return false;
    }
    neon_bpe_detail::JVal root;
    neon_bpe_detail::JsonParser parser(content.data(), content.size());
    if (!parser.parse(root)) {
        std::fprintf(stderr, "[dsv41-neon-tokenizer] JSON parse failed for %s\n", tokenizer_json_path);
        return false;
    }
    if (!impl_->load_from_json(root)) {
        std::fprintf(stderr, "[dsv41-neon-tokenizer] empty vocabulary\n");
        return false;
    }
    return true;
}

DSV41_BPE_API std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> out;
    if (!impl_ || text.empty()) {
        if (add_bos) out.push_back(0);
        return out;
    }
    impl_->tokenize_segment(text, true, out);
    if (add_bos) {
        std::vector<int32_t> with_bos;
        with_bos.reserve(out.size() + 1);
        with_bos.push_back(0);
        with_bos.insert(with_bos.end(), out.begin(), out.end());
        return with_bos;
    }
    return out;
}

DSV41_BPE_API std::vector<int32_t> BpeTokenizer::encode_chat(
    const std::vector<std::pair<std::string, std::string>>& messages,
    bool enable_thinking) const {
    const bool thinking = enable_thinking;
    const bool drop_thinking = true;
    const int budget = 75;
    int last_user = -1;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].first == "user" || (messages[i].first == "system" && i > 0)) {
            last_user = (int)i;
        }
    }

    std::string p;
    p += "<｜begin▁of▁sentence｜>";
    for (size_t idx = 0; idx < messages.size(); ++idx) {
        const std::string& role = messages[idx].first;
        const std::string& content = messages[idx].second;

        if (idx == 0) {
            if (thinking || role == "system") p += "<｜System｜>";
            if (thinking) {
                p += "Reasoning Effort: " + std::to_string(budget) +
                     " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
            }
        }

        if (role == "system") {
            if (idx > 0) p += "<｜System｜>";
            p += content;
        } else if (role == "user") {
            p += "<｜User｜>";
            p += content;
        } else if (role == "assistant") {
            bool prev_has_task = idx > 0 && messages[idx - 1].first == "task";
            if (thinking && !prev_has_task && (!drop_thinking || (int)idx > last_user)) {
                p += "</think>";
            }
            p += content;
            p += "<｜end▁of▁sentence｜>";
        } else if (role == "latest_reminder") {
            p += "<｜latest_reminder｜>";
            p += content;
        } else {
            p += content;
        }

        bool is_last = (idx + 1 == messages.size());
        bool next_is_assistant =
            !is_last && (messages[idx + 1].first == "assistant" ||
                         messages[idx + 1].first == "latest_reminder");
        if (is_last || next_is_assistant) {
            bool role_candidate =
                (role == "user") || (role == "system" && idx > 0);
            if (role_candidate) {
                p += "<｜Assistant｜>";
                bool want_think = thinking && (int)idx >= last_user;
                p += want_think ? "<think>" : "</think>";
            }
        }
    }
    return encode(p, false);
}

DSV41_BPE_API std::string BpeTokenizer::decode_token(int32_t token_id) const {
    if (!impl_) return std::string();
    const Impl& im = *impl_;
    if (token_id < 0 || (size_t)token_id >= im.id_to_token_.size()) return std::string();
    return im.decode_surface_to_bytes(im.id_to_token_[(size_t)token_id]);
}

DSV41_BPE_API std::string BpeTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    if (!impl_) return out;
    const Impl& im = *impl_;
    for (int32_t id : ids) {
        if (id < 0 || (size_t)id >= im.id_to_token_.size()) continue;
        out += im.decode_surface_to_bytes(im.id_to_token_[(size_t)id]);
    }
    return out;
}

DSV41_BPE_API int BpeTokenizer::vocab_size() const {
    return impl_ ? (impl_->max_vocab_id_ + 1) : 0;
}

#undef DSV41_BPE_API
} // namespace aldrise_dsv41
