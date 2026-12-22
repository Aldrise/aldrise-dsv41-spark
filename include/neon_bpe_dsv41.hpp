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

struct UniRange { uint32_t lo, hi; };
static inline bool in_uni_ranges(uint32_t c, const UniRange* rs, size_t n) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (c < rs[mid].lo) hi = mid;
        else if (c > rs[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

static constexpr UniRange kUnicodeL[] = {
    {0xAAu,0xAAu}, {0xB5u,0xB5u}, {0xBAu,0xBAu}, {0xC0u,0xD6u}, {0xD8u,0xF6u}, {0xF8u,0x2C1u},
    {0x2C6u,0x2D1u}, {0x2E0u,0x2E4u}, {0x2ECu,0x2ECu}, {0x2EEu,0x2EEu}, {0x370u,0x374u}, {0x376u,0x377u},
    {0x37Au,0x37Du}, {0x37Fu,0x37Fu}, {0x386u,0x386u}, {0x388u,0x38Au}, {0x38Cu,0x38Cu}, {0x38Eu,0x3A1u},
    {0x3A3u,0x3F5u}, {0x3F7u,0x481u}, {0x48Au,0x52Fu}, {0x531u,0x556u}, {0x559u,0x559u}, {0x560u,0x588u},
    {0x5D0u,0x5EAu}, {0x5EFu,0x5F2u}, {0x620u,0x64Au}, {0x66Eu,0x66Fu}, {0x671u,0x6D3u}, {0x6D5u,0x6D5u},
    {0x6E5u,0x6E6u}, {0x6EEu,0x6EFu}, {0x6FAu,0x6FCu}, {0x6FFu,0x6FFu}, {0x710u,0x710u}, {0x712u,0x72Fu},
    {0x74Du,0x7A5u}, {0x7B1u,0x7B1u}, {0x7CAu,0x7EAu}, {0x7F4u,0x7F5u}, {0x7FAu,0x7FAu}, {0x800u,0x815u},
    {0x81Au,0x81Au}, {0x824u,0x824u}, {0x828u,0x828u}, {0x840u,0x858u}, {0x860u,0x86Au}, {0x870u,0x887u},
    {0x889u,0x88Eu}, {0x8A0u,0x8C9u}, {0x904u,0x939u}, {0x93Du,0x93Du}, {0x950u,0x950u}, {0x958u,0x961u},
    {0x971u,0x980u}, {0x985u,0x98Cu}, {0x98Fu,0x990u}, {0x993u,0x9A8u}, {0x9AAu,0x9B0u}, {0x9B2u,0x9B2u},
    {0x9B6u,0x9B9u}, {0x9BDu,0x9BDu}, {0x9CEu,0x9CEu}, {0x9DCu,0x9DDu}, {0x9DFu,0x9E1u}, {0x9F0u,0x9F1u},
    {0x9FCu,0x9FCu}, {0xA05u,0xA0Au}, {0xA0Fu,0xA10u}, {0xA13u,0xA28u}, {0xA2Au,0xA30u}, {0xA32u,0xA33u},
    {0xA35u,0xA36u}, {0xA38u,0xA39u}, {0xA59u,0xA5Cu}, {0xA5Eu,0xA5Eu}, {0xA72u,0xA74u}, {0xA85u,0xA8Du},
    {0xA8Fu,0xA91u}, {0xA93u,0xAA8u}, {0xAAAu,0xAB0u}, {0xAB2u,0xAB3u}, {0xAB5u,0xAB9u}, {0xABDu,0xABDu},
    {0xAD0u,0xAD0u}, {0xAE0u,0xAE1u}, {0xAF9u,0xAF9u}, {0xB05u,0xB0Cu}, {0xB0Fu,0xB10u}, {0xB13u,0xB28u},
    {0xB2Au,0xB30u}, {0xB32u,0xB33u}, {0xB35u,0xB39u}, {0xB3Du,0xB3Du}, {0xB5Cu,0xB5Du}, {0xB5Fu,0xB61u},
    {0xB71u,0xB71u}, {0xB83u,0xB83u}, {0xB85u,0xB8Au}, {0xB8Eu,0xB90u}, {0xB92u,0xB95u}, {0xB99u,0xB9Au},
    {0xB9Cu,0xB9Cu}, {0xB9Eu,0xB9Fu}, {0xBA3u,0xBA4u}, {0xBA8u,0xBAAu}, {0xBAEu,0xBB9u}, {0xBD0u,0xBD0u},
    {0xC05u,0xC0Cu}, {0xC0Eu,0xC10u}, {0xC12u,0xC28u}, {0xC2Au,0xC39u}, {0xC3Du,0xC3Du}, {0xC58u,0xC5Au},
    {0xC5Du,0xC5Du}, {0xC60u,0xC61u}, {0xC80u,0xC80u}, {0xC85u,0xC8Cu}, {0xC8Eu,0xC90u}, {0xC92u,0xCA8u},
    {0xCAAu,0xCB3u}, {0xCB5u,0xCB9u}, {0xCBDu,0xCBDu}, {0xCDDu,0xCDEu}, {0xCE0u,0xCE1u}, {0xCF1u,0xCF2u},
    {0xD04u,0xD0Cu}, {0xD0Eu,0xD10u}, {0xD12u,0xD3Au}, {0xD3Du,0xD3Du}, {0xD4Eu,0xD4Eu}, {0xD54u,0xD56u},
    {0xD5Fu,0xD61u}, {0xD7Au,0xD7Fu}, {0xD85u,0xD96u}, {0xD9Au,0xDB1u}, {0xDB3u,0xDBBu}, {0xDBDu,0xDBDu},
    {0xDC0u,0xDC6u}, {0xE01u,0xE30u}, {0xE32u,0xE33u}, {0xE40u,0xE46u}, {0xE81u,0xE82u}, {0xE84u,0xE84u},
    {0xE86u,0xE8Au}, {0xE8Cu,0xEA3u}, {0xEA5u,0xEA5u}, {0xEA7u,0xEB0u}, {0xEB2u,0xEB3u}, {0xEBDu,0xEBDu},
    {0xEC0u,0xEC4u}, {0xEC6u,0xEC6u}, {0xEDCu,0xEDFu}, {0xF00u,0xF00u}, {0xF40u,0xF47u}, {0xF49u,0xF6Cu},
    {0xF88u,0xF8Cu}, {0x1000u,0x102Au}, {0x103Fu,0x103Fu}, {0x1050u,0x1055u}, {0x105Au,0x105Du}, {0x1061u,0x1061u},
    {0x1065u,0x1066u}, {0x106Eu,0x1070u}, {0x1075u,0x1081u}, {0x108Eu,0x108Eu}, {0x10A0u,0x10C5u}, {0x10C7u,0x10C7u},
    {0x10CDu,0x10CDu}, {0x10D0u,0x10FAu}, {0x10FCu,0x1248u}, {0x124Au,0x124Du}, {0x1250u,0x1256u}, {0x1258u,0x1258u},
    {0x125Au,0x125Du}, {0x1260u,0x1288u}, {0x128Au,0x128Du}, {0x1290u,0x12B0u}, {0x12B2u,0x12B5u}, {0x12B8u,0x12BEu},
    {0x12C0u,0x12C0u}, {0x12C2u,0x12C5u}, {0x12C8u,0x12D6u}, {0x12D8u,0x1310u}, {0x1312u,0x1315u}, {0x1318u,0x135Au},
    {0x1380u,0x138Fu}, {0x13A0u,0x13F5u}, {0x13F8u,0x13FDu}, {0x1401u,0x166Cu}, {0x166Fu,0x167Fu}, {0x1681u,0x169Au},
    {0x16A0u,0x16EAu}, {0x16F1u,0x16F8u}, {0x1700u,0x1711u}, {0x171Fu,0x1731u}, {0x1740u,0x1751u}, {0x1760u,0x176Cu},
    {0x176Eu,0x1770u}, {0x1780u,0x17B3u}, {0x17D7u,0x17D7u}, {0x17DCu,0x17DCu}, {0x1820u,0x1878u}, {0x1880u,0x1884u},
    {0x1887u,0x18A8u}, {0x18AAu,0x18AAu}, {0x18B0u,0x18F5u}, {0x1900u,0x191Eu}, {0x1950u,0x196Du}, {0x1970u,0x1974u},
    {0x1980u,0x19ABu}, {0x19B0u,0x19C9u}, {0x1A00u,0x1A16u}, {0x1A20u,0x1A54u}, {0x1AA7u,0x1AA7u}, {0x1B05u,0x1B33u},
    {0x1B45u,0x1B4Cu}, {0x1B83u,0x1BA0u}, {0x1BAEu,0x1BAFu}, {0x1BBAu,0x1BE5u}, {0x1C00u,0x1C23u}, {0x1C4Du,0x1C4Fu},
    {0x1C5Au,0x1C7Du}, {0x1C80u,0x1C88u}, {0x1C90u,0x1CBAu}, {0x1CBDu,0x1CBFu}, {0x1CE9u,0x1CECu}, {0x1CEEu,0x1CF3u},
    {0x1CF5u,0x1CF6u}, {0x1CFAu,0x1CFAu}, {0x1D00u,0x1DBFu}, {0x1E00u,0x1F15u}, {0x1F18u,0x1F1Du}, {0x1F20u,0x1F45u},
    {0x1F48u,0x1F4Du}, {0x1F50u,0x1F57u}, {0x1F59u,0x1F59u}, {0x1F5Bu,0x1F5Bu}, {0x1F5Du,0x1F5Du}, {0x1F5Fu,0x1F7Du},
    {0x1F80u,0x1FB4u}, {0x1FB6u,0x1FBCu}, {0x1FBEu,0x1FBEu}, {0x1FC2u,0x1FC4u}, {0x1FC6u,0x1FCCu}, {0x1FD0u,0x1FD3u},
    {0x1FD6u,0x1FDBu}, {0x1FE0u,0x1FECu}, {0x1FF2u,0x1FF4u}, {0x1FF6u,0x1FFCu}, {0x2071u,0x2071u}, {0x207Fu,0x207Fu},
    {0x2090u,0x209Cu}, {0x2102u,0x2102u}, {0x2107u,0x2107u}, {0x210Au,0x2113u}, {0x2115u,0x2115u}, {0x2119u,0x211Du},
    {0x2124u,0x2124u}, {0x2126u,0x2126u}, {0x2128u,0x2128u}, {0x212Au,0x212Du}, {0x212Fu,0x2139u}, {0x213Cu,0x213Fu},
    {0x2145u,0x2149u}, {0x214Eu,0x214Eu}, {0x2183u,0x2184u}, {0x2C00u,0x2CE4u}, {0x2CEBu,0x2CEEu}, {0x2CF2u,0x2CF3u},
    {0x2D00u,0x2D25u}, {0x2D27u,0x2D27u}, {0x2D2Du,0x2D2Du}, {0x2D30u,0x2D67u}, {0x2D6Fu,0x2D6Fu}, {0x2D80u,0x2D96u},
    {0x2DA0u,0x2DA6u}, {0x2DA8u,0x2DAEu}, {0x2DB0u,0x2DB6u}, {0x2DB8u,0x2DBEu}, {0x2DC0u,0x2DC6u}, {0x2DC8u,0x2DCEu},
    {0x2DD0u,0x2DD6u}, {0x2DD8u,0x2DDEu}, {0x2E2Fu,0x2E2Fu}, {0x3005u,0x3006u}, {0x3031u,0x3035u}, {0x303Bu,0x303Cu},
    {0x3041u,0x3096u}, {0x309Du,0x309Fu}, {0x30A1u,0x30FAu}, {0x30FCu,0x30FFu}, {0x3105u,0x312Fu}, {0x3131u,0x318Eu},
    {0x31A0u,0x31BFu}, {0x31F0u,0x31FFu}, {0x3400u,0x4DBFu}, {0x4E00u,0xA48Cu}, {0xA4D0u,0xA4FDu}, {0xA500u,0xA60Cu},
    {0xA610u,0xA61Fu}, {0xA62Au,0xA62Bu}, {0xA640u,0xA66Eu}, {0xA67Fu,0xA69Du}, {0xA6A0u,0xA6E5u}, {0xA717u,0xA71Fu},
    {0xA722u,0xA788u}, {0xA78Bu,0xA7CAu}, {0xA7D0u,0xA7D1u}, {0xA7D3u,0xA7D3u}, {0xA7D5u,0xA7D9u}, {0xA7F2u,0xA801u},
    {0xA803u,0xA805u}, {0xA807u,0xA80Au}, {0xA80Cu,0xA822u}, {0xA840u,0xA873u}, {0xA882u,0xA8B3u}, {0xA8F2u,0xA8F7u},
    {0xA8FBu,0xA8FBu}, {0xA8FDu,0xA8FEu}, {0xA90Au,0xA925u}, {0xA930u,0xA946u}, {0xA960u,0xA97Cu}, {0xA984u,0xA9B2u},
    {0xA9CFu,0xA9CFu}, {0xA9E0u,0xA9E4u}, {0xA9E6u,0xA9EFu}, {0xA9FAu,0xA9FEu}, {0xAA00u,0xAA28u}, {0xAA40u,0xAA42u},
    {0xAA44u,0xAA4Bu}, {0xAA60u,0xAA76u}, {0xAA7Au,0xAA7Au}, {0xAA7Eu,0xAAAFu}, {0xAAB1u,0xAAB1u}, {0xAAB5u,0xAAB6u},
    {0xAAB9u,0xAABDu}, {0xAAC0u,0xAAC0u}, {0xAAC2u,0xAAC2u}, {0xAADBu,0xAADDu}, {0xAAE0u,0xAAEAu}, {0xAAF2u,0xAAF4u},
    {0xAB01u,0xAB06u}, {0xAB09u,0xAB0Eu}, {0xAB11u,0xAB16u}, {0xAB20u,0xAB26u}, {0xAB28u,0xAB2Eu}, {0xAB30u,0xAB5Au},
    {0xAB5Cu,0xAB69u}, {0xAB70u,0xABE2u}, {0xAC00u,0xD7A3u}, {0xD7B0u,0xD7C6u}, {0xD7CBu,0xD7FBu}, {0xF900u,0xFA6Du},
    {0xFA70u,0xFAD9u}, {0xFB00u,0xFB06u}, {0xFB13u,0xFB17u}, {0xFB1Du,0xFB1Du}, {0xFB1Fu,0xFB28u}, {0xFB2Au,0xFB36u},
    {0xFB38u,0xFB3Cu}, {0xFB3Eu,0xFB3Eu}, {0xFB40u,0xFB41u}, {0xFB43u,0xFB44u}, {0xFB46u,0xFBB1u}, {0xFBD3u,0xFD3Du},
    {0xFD50u,0xFD8Fu}, {0xFD92u,0xFDC7u}, {0xFDF0u,0xFDFBu}, {0xFE70u,0xFE74u}, {0xFE76u,0xFEFCu}, {0xFF21u,0xFF3Au},
    {0xFF41u,0xFF5Au}, {0xFF66u,0xFFBEu}, {0xFFC2u,0xFFC7u}, {0xFFCAu,0xFFCFu}, {0xFFD2u,0xFFD7u}, {0xFFDAu,0xFFDCu},
    {0x10000u,0x1000Bu}, {0x1000Du,0x10026u}, {0x10028u,0x1003Au}, {0x1003Cu,0x1003Du}, {0x1003Fu,0x1004Du}, {0x10050u,0x1005Du},
    {0x10080u,0x100FAu}, {0x10280u,0x1029Cu}, {0x102A0u,0x102D0u}, {0x10300u,0x1031Fu}, {0x1032Du,0x10340u}, {0x10342u,0x10349u},
    {0x10350u,0x10375u}, {0x10380u,0x1039Du}, {0x103A0u,0x103C3u}, {0x103C8u,0x103CFu}, {0x10400u,0x1049Du}, {0x104B0u,0x104D3u},
    {0x104D8u,0x104FBu}, {0x10500u,0x10527u}, {0x10530u,0x10563u}, {0x10570u,0x1057Au}, {0x1057Cu,0x1058Au}, {0x1058Cu,0x10592u},
    {0x10594u,0x10595u}, {0x10597u,0x105A1u}, {0x105A3u,0x105B1u}, {0x105B3u,0x105B9u}, {0x105BBu,0x105BCu}, {0x10600u,0x10736u},
    {0x10740u,0x10755u}, {0x10760u,0x10767u}, {0x10780u,0x10785u}, {0x10787u,0x107B0u}, {0x107B2u,0x107BAu}, {0x10800u,0x10805u},
    {0x10808u,0x10808u}, {0x1080Au,0x10835u}, {0x10837u,0x10838u}, {0x1083Cu,0x1083Cu}, {0x1083Fu,0x10855u}, {0x10860u,0x10876u},
    {0x10880u,0x1089Eu}, {0x108E0u,0x108F2u}, {0x108F4u,0x108F5u}, {0x10900u,0x10915u}, {0x10920u,0x10939u}, {0x10980u,0x109B7u},
    {0x109BEu,0x109BFu}, {0x10A00u,0x10A00u}, {0x10A10u,0x10A13u}, {0x10A15u,0x10A17u}, {0x10A19u,0x10A35u}, {0x10A60u,0x10A7Cu},
    {0x10A80u,0x10A9Cu}, {0x10AC0u,0x10AC7u}, {0x10AC9u,0x10AE4u}, {0x10B00u,0x10B35u}, {0x10B40u,0x10B55u}, {0x10B60u,0x10B72u},
    {0x10B80u,0x10B91u}, {0x10C00u,0x10C48u}, {0x10C80u,0x10CB2u}, {0x10CC0u,0x10CF2u}, {0x10D00u,0x10D23u}, {0x10E80u,0x10EA9u},
    {0x10EB0u,0x10EB1u}, {0x10F00u,0x10F1Cu}, {0x10F27u,0x10F27u}, {0x10F30u,0x10F45u}, {0x10F70u,0x10F81u}, {0x10FB0u,0x10FC4u},
    {0x10FE0u,0x10FF6u}, {0x11003u,0x11037u}, {0x11071u,0x11072u}, {0x11075u,0x11075u}, {0x11083u,0x110AFu}, {0x110D0u,0x110E8u},
    {0x11103u,0x11126u}, {0x11144u,0x11144u}, {0x11147u,0x11147u}, {0x11150u,0x11172u}, {0x11176u,0x11176u}, {0x11183u,0x111B2u},
    {0x111C1u,0x111C4u}, {0x111DAu,0x111DAu}, {0x111DCu,0x111DCu}, {0x11200u,0x11211u}, {0x11213u,0x1122Bu}, {0x1123Fu,0x11240u},
    {0x11280u,0x11286u}, {0x11288u,0x11288u}, {0x1128Au,0x1128Du}, {0x1128Fu,0x1129Du}, {0x1129Fu,0x112A8u}, {0x112B0u,0x112DEu},
    {0x11305u,0x1130Cu}, {0x1130Fu,0x11310u}, {0x11313u,0x11328u}, {0x1132Au,0x11330u}, {0x11332u,0x11333u}, {0x11335u,0x11339u},
    {0x1133Du,0x1133Du}, {0x11350u,0x11350u}, {0x1135Du,0x11361u}, {0x11400u,0x11434u}, {0x11447u,0x1144Au}, {0x1145Fu,0x11461u},
    {0x11480u,0x114AFu}, {0x114C4u,0x114C5u}, {0x114C7u,0x114C7u}, {0x11580u,0x115AEu}, {0x115D8u,0x115DBu}, {0x11600u,0x1162Fu},
    {0x11644u,0x11644u}, {0x11680u,0x116AAu}, {0x116B8u,0x116B8u}, {0x11700u,0x1171Au}, {0x11740u,0x11746u}, {0x11800u,0x1182Bu},
    {0x118A0u,0x118DFu}, {0x118FFu,0x11906u}, {0x11909u,0x11909u}, {0x1190Cu,0x11913u}, {0x11915u,0x11916u}, {0x11918u,0x1192Fu},
    {0x1193Fu,0x1193Fu}, {0x11941u,0x11941u}, {0x119A0u,0x119A7u}, {0x119AAu,0x119D0u}, {0x119E1u,0x119E1u}, {0x119E3u,0x119E3u},
    {0x11A00u,0x11A00u}, {0x11A0Bu,0x11A32u}, {0x11A3Au,0x11A3Au}, {0x11A50u,0x11A50u}, {0x11A5Cu,0x11A89u}, {0x11A9Du,0x11A9Du},
    {0x11AB0u,0x11AF8u}, {0x11C00u,0x11C08u}, {0x11C0Au,0x11C2Eu}, {0x11C40u,0x11C40u}, {0x11C72u,0x11C8Fu}, {0x11D00u,0x11D06u},
    {0x11D08u,0x11D09u}, {0x11D0Bu,0x11D30u}, {0x11D46u,0x11D46u}, {0x11D60u,0x11D65u}, {0x11D67u,0x11D68u}, {0x11D6Au,0x11D89u},
    {0x11D98u,0x11D98u}, {0x11EE0u,0x11EF2u}, {0x11F02u,0x11F02u}, {0x11F04u,0x11F10u}, {0x11F12u,0x11F33u}, {0x11FB0u,0x11FB0u},
    {0x12000u,0x12399u}, {0x12480u,0x12543u}, {0x12F90u,0x12FF0u}, {0x13000u,0x1342Fu}, {0x13441u,0x13446u}, {0x14400u,0x14646u},
    {0x16800u,0x16A38u}, {0x16A40u,0x16A5Eu}, {0x16A70u,0x16ABEu}, {0x16AD0u,0x16AEDu}, {0x16B00u,0x16B2Fu}, {0x16B40u,0x16B43u},
    {0x16B63u,0x16B77u}, {0x16B7Du,0x16B8Fu}, {0x16E40u,0x16E7Fu}, {0x16F00u,0x16F4Au}, {0x16F50u,0x16F50u}, {0x16F93u,0x16F9Fu},
    {0x16FE0u,0x16FE1u}, {0x16FE3u,0x16FE3u}, {0x17000u,0x187F7u}, {0x18800u,0x18CD5u}, {0x18D00u,0x18D08u}, {0x1AFF0u,0x1AFF3u},
    {0x1AFF5u,0x1AFFBu}, {0x1AFFDu,0x1AFFEu}, {0x1B000u,0x1B122u}, {0x1B132u,0x1B132u}, {0x1B150u,0x1B152u}, {0x1B155u,0x1B155u},
    {0x1B164u,0x1B167u}, {0x1B170u,0x1B2FBu}, {0x1BC00u,0x1BC6Au}, {0x1BC70u,0x1BC7Cu}, {0x1BC80u,0x1BC88u}, {0x1BC90u,0x1BC99u},
    {0x1D400u,0x1D454u}, {0x1D456u,0x1D49Cu}, {0x1D49Eu,0x1D49Fu}, {0x1D4A2u,0x1D4A2u}, {0x1D4A5u,0x1D4A6u}, {0x1D4A9u,0x1D4ACu},
    {0x1D4AEu,0x1D4B9u}, {0x1D4BBu,0x1D4BBu}, {0x1D4BDu,0x1D4C3u}, {0x1D4C5u,0x1D505u}, {0x1D507u,0x1D50Au}, {0x1D50Du,0x1D514u},
    {0x1D516u,0x1D51Cu}, {0x1D51Eu,0x1D539u}, {0x1D53Bu,0x1D53Eu}, {0x1D540u,0x1D544u}, {0x1D546u,0x1D546u}, {0x1D54Au,0x1D550u},
    {0x1D552u,0x1D6A5u}, {0x1D6A8u,0x1D6C0u}, {0x1D6C2u,0x1D6DAu}, {0x1D6DCu,0x1D6FAu}, {0x1D6FCu,0x1D714u}, {0x1D716u,0x1D734u},
    {0x1D736u,0x1D74Eu}, {0x1D750u,0x1D76Eu}, {0x1D770u,0x1D788u}, {0x1D78Au,0x1D7A8u}, {0x1D7AAu,0x1D7C2u}, {0x1D7C4u,0x1D7CBu},
    {0x1DF00u,0x1DF1Eu}, {0x1DF25u,0x1DF2Au}, {0x1E030u,0x1E06Du}, {0x1E100u,0x1E12Cu}, {0x1E137u,0x1E13Du}, {0x1E14Eu,0x1E14Eu},
    {0x1E290u,0x1E2ADu}, {0x1E2C0u,0x1E2EBu}, {0x1E4D0u,0x1E4EBu}, {0x1E7E0u,0x1E7E6u}, {0x1E7E8u,0x1E7EBu}, {0x1E7EDu,0x1E7EEu},
    {0x1E7F0u,0x1E7FEu}, {0x1E800u,0x1E8C4u}, {0x1E900u,0x1E943u}, {0x1E94Bu,0x1E94Bu}, {0x1EE00u,0x1EE03u}, {0x1EE05u,0x1EE1Fu},
    {0x1EE21u,0x1EE22u}, {0x1EE24u,0x1EE24u}, {0x1EE27u,0x1EE27u}, {0x1EE29u,0x1EE32u}, {0x1EE34u,0x1EE37u}, {0x1EE39u,0x1EE39u},
    {0x1EE3Bu,0x1EE3Bu}, {0x1EE42u,0x1EE42u}, {0x1EE47u,0x1EE47u}, {0x1EE49u,0x1EE49u}, {0x1EE4Bu,0x1EE4Bu}, {0x1EE4Du,0x1EE4Fu},
    {0x1EE51u,0x1EE52u}, {0x1EE54u,0x1EE54u}, {0x1EE57u,0x1EE57u}, {0x1EE59u,0x1EE59u}, {0x1EE5Bu,0x1EE5Bu}, {0x1EE5Du,0x1EE5Du},
    {0x1EE5Fu,0x1EE5Fu}, {0x1EE61u,0x1EE62u}, {0x1EE64u,0x1EE64u}, {0x1EE67u,0x1EE6Au}, {0x1EE6Cu,0x1EE72u}, {0x1EE74u,0x1EE77u},
    {0x1EE79u,0x1EE7Cu}, {0x1EE7Eu,0x1EE7Eu}, {0x1EE80u,0x1EE89u}, {0x1EE8Bu,0x1EE9Bu}, {0x1EEA1u,0x1EEA3u}, {0x1EEA5u,0x1EEA9u},
    {0x1EEABu,0x1EEBBu}, {0x20000u,0x2A6DFu}, {0x2A700u,0x2B739u}, {0x2B740u,0x2B81Du}, {0x2B820u,0x2CEA1u}, {0x2CEB0u,0x2EBE0u},
    {0x2F800u,0x2FA1Du}, {0x30000u,0x3134Au}, {0x31350u,0x323AFu},
};
static constexpr UniRange kUnicodeM[] = {
    {0x300u,0x36Fu}, {0x483u,0x489u}, {0x591u,0x5BDu}, {0x5BFu,0x5BFu}, {0x5C1u,0x5C2u}, {0x5C4u,0x5C5u},
    {0x5C7u,0x5C7u}, {0x610u,0x61Au}, {0x64Bu,0x65Fu}, {0x670u,0x670u}, {0x6D6u,0x6DCu}, {0x6DFu,0x6E4u},
    {0x6E7u,0x6E8u}, {0x6EAu,0x6EDu}, {0x711u,0x711u}, {0x730u,0x74Au}, {0x7A6u,0x7B0u}, {0x7EBu,0x7F3u},
    {0x7FDu,0x7FDu}, {0x816u,0x819u}, {0x81Bu,0x823u}, {0x825u,0x827u}, {0x829u,0x82Du}, {0x859u,0x85Bu},
    {0x898u,0x89Fu}, {0x8CAu,0x8E1u}, {0x8E3u,0x903u}, {0x93Au,0x93Cu}, {0x93Eu,0x94Fu}, {0x951u,0x957u},
    {0x962u,0x963u}, {0x981u,0x983u}, {0x9BCu,0x9BCu}, {0x9BEu,0x9C4u}, {0x9C7u,0x9C8u}, {0x9CBu,0x9CDu},
    {0x9D7u,0x9D7u}, {0x9E2u,0x9E3u}, {0x9FEu,0x9FEu}, {0xA01u,0xA03u}, {0xA3Cu,0xA3Cu}, {0xA3Eu,0xA42u},
    {0xA47u,0xA48u}, {0xA4Bu,0xA4Du}, {0xA51u,0xA51u}, {0xA70u,0xA71u}, {0xA75u,0xA75u}, {0xA81u,0xA83u},
    {0xABCu,0xABCu}, {0xABEu,0xAC5u}, {0xAC7u,0xAC9u}, {0xACBu,0xACDu}, {0xAE2u,0xAE3u}, {0xAFAu,0xAFFu},
    {0xB01u,0xB03u}, {0xB3Cu,0xB3Cu}, {0xB3Eu,0xB44u}, {0xB47u,0xB48u}, {0xB4Bu,0xB4Du}, {0xB55u,0xB57u},
    {0xB62u,0xB63u}, {0xB82u,0xB82u}, {0xBBEu,0xBC2u}, {0xBC6u,0xBC8u}, {0xBCAu,0xBCDu}, {0xBD7u,0xBD7u},
    {0xC00u,0xC04u}, {0xC3Cu,0xC3Cu}, {0xC3Eu,0xC44u}, {0xC46u,0xC48u}, {0xC4Au,0xC4Du}, {0xC55u,0xC56u},
    {0xC62u,0xC63u}, {0xC81u,0xC83u}, {0xCBCu,0xCBCu}, {0xCBEu,0xCC4u}, {0xCC6u,0xCC8u}, {0xCCAu,0xCCDu},
    {0xCD5u,0xCD6u}, {0xCE2u,0xCE3u}, {0xCF3u,0xCF3u}, {0xD00u,0xD03u}, {0xD3Bu,0xD3Cu}, {0xD3Eu,0xD44u},
    {0xD46u,0xD48u}, {0xD4Au,0xD4Du}, {0xD57u,0xD57u}, {0xD62u,0xD63u}, {0xD81u,0xD83u}, {0xDCAu,0xDCAu},
    {0xDCFu,0xDD4u}, {0xDD6u,0xDD6u}, {0xDD8u,0xDDFu}, {0xDF2u,0xDF3u}, {0xE31u,0xE31u}, {0xE34u,0xE3Au},
    {0xE47u,0xE4Eu}, {0xEB1u,0xEB1u}, {0xEB4u,0xEBCu}, {0xEC8u,0xECEu}, {0xF18u,0xF19u}, {0xF35u,0xF35u},
    {0xF37u,0xF37u}, {0xF39u,0xF39u}, {0xF3Eu,0xF3Fu}, {0xF71u,0xF84u}, {0xF86u,0xF87u}, {0xF8Du,0xF97u},
    {0xF99u,0xFBCu}, {0xFC6u,0xFC6u}, {0x102Bu,0x103Eu}, {0x1056u,0x1059u}, {0x105Eu,0x1060u}, {0x1062u,0x1064u},
    {0x1067u,0x106Du}, {0x1071u,0x1074u}, {0x1082u,0x108Du}, {0x108Fu,0x108Fu}, {0x109Au,0x109Du}, {0x135Du,0x135Fu},
    {0x1712u,0x1715u}, {0x1732u,0x1734u}, {0x1752u,0x1753u}, {0x1772u,0x1773u}, {0x17B4u,0x17D3u}, {0x17DDu,0x17DDu},
    {0x180Bu,0x180Du}, {0x180Fu,0x180Fu}, {0x1885u,0x1886u}, {0x18A9u,0x18A9u}, {0x1920u,0x192Bu}, {0x1930u,0x193Bu},
    {0x1A17u,0x1A1Bu}, {0x1A55u,0x1A5Eu}, {0x1A60u,0x1A7Cu}, {0x1A7Fu,0x1A7Fu}, {0x1AB0u,0x1ACEu}, {0x1B00u,0x1B04u},
    {0x1B34u,0x1B44u}, {0x1B6Bu,0x1B73u}, {0x1B80u,0x1B82u}, {0x1BA1u,0x1BADu}, {0x1BE6u,0x1BF3u}, {0x1C24u,0x1C37u},
    {0x1CD0u,0x1CD2u}, {0x1CD4u,0x1CE8u}, {0x1CEDu,0x1CEDu}, {0x1CF4u,0x1CF4u}, {0x1CF7u,0x1CF9u}, {0x1DC0u,0x1DFFu},
    {0x20D0u,0x20F0u}, {0x2CEFu,0x2CF1u}, {0x2D7Fu,0x2D7Fu}, {0x2DE0u,0x2DFFu}, {0x302Au,0x302Fu}, {0x3099u,0x309Au},
    {0xA66Fu,0xA672u}, {0xA674u,0xA67Du}, {0xA69Eu,0xA69Fu}, {0xA6F0u,0xA6F1u}, {0xA802u,0xA802u}, {0xA806u,0xA806u},
    {0xA80Bu,0xA80Bu}, {0xA823u,0xA827u}, {0xA82Cu,0xA82Cu}, {0xA880u,0xA881u}, {0xA8B4u,0xA8C5u}, {0xA8E0u,0xA8F1u},
    {0xA8FFu,0xA8FFu}, {0xA926u,0xA92Du}, {0xA947u,0xA953u}, {0xA980u,0xA983u}, {0xA9B3u,0xA9C0u}, {0xA9E5u,0xA9E5u},
    {0xAA29u,0xAA36u}, {0xAA43u,0xAA43u}, {0xAA4Cu,0xAA4Du}, {0xAA7Bu,0xAA7Du}, {0xAAB0u,0xAAB0u}, {0xAAB2u,0xAAB4u},
    {0xAAB7u,0xAAB8u}, {0xAABEu,0xAABFu}, {0xAAC1u,0xAAC1u}, {0xAAEBu,0xAAEFu}, {0xAAF5u,0xAAF6u}, {0xABE3u,0xABEAu},
    {0xABECu,0xABEDu}, {0xFB1Eu,0xFB1Eu}, {0xFE00u,0xFE0Fu}, {0xFE20u,0xFE2Fu}, {0x101FDu,0x101FDu}, {0x102E0u,0x102E0u},
    {0x10376u,0x1037Au}, {0x10A01u,0x10A03u}, {0x10A05u,0x10A06u}, {0x10A0Cu,0x10A0Fu}, {0x10A38u,0x10A3Au}, {0x10A3Fu,0x10A3Fu},
    {0x10AE5u,0x10AE6u}, {0x10D24u,0x10D27u}, {0x10EABu,0x10EACu}, {0x10EFDu,0x10EFFu}, {0x10F46u,0x10F50u}, {0x10F82u,0x10F85u},
    {0x11000u,0x11002u}, {0x11038u,0x11046u}, {0x11070u,0x11070u}, {0x11073u,0x11074u}, {0x1107Fu,0x11082u}, {0x110B0u,0x110BAu},
    {0x110C2u,0x110C2u}, {0x11100u,0x11102u}, {0x11127u,0x11134u}, {0x11145u,0x11146u}, {0x11173u,0x11173u}, {0x11180u,0x11182u},
    {0x111B3u,0x111C0u}, {0x111C9u,0x111CCu}, {0x111CEu,0x111CFu}, {0x1122Cu,0x11237u}, {0x1123Eu,0x1123Eu}, {0x11241u,0x11241u},
    {0x112DFu,0x112EAu}, {0x11300u,0x11303u}, {0x1133Bu,0x1133Cu}, {0x1133Eu,0x11344u}, {0x11347u,0x11348u}, {0x1134Bu,0x1134Du},
    {0x11357u,0x11357u}, {0x11362u,0x11363u}, {0x11366u,0x1136Cu}, {0x11370u,0x11374u}, {0x11435u,0x11446u}, {0x1145Eu,0x1145Eu},
    {0x114B0u,0x114C3u}, {0x115AFu,0x115B5u}, {0x115B8u,0x115C0u}, {0x115DCu,0x115DDu}, {0x11630u,0x11640u}, {0x116ABu,0x116B7u},
    {0x1171Du,0x1172Bu}, {0x1182Cu,0x1183Au}, {0x11930u,0x11935u}, {0x11937u,0x11938u}, {0x1193Bu,0x1193Eu}, {0x11940u,0x11940u},
    {0x11942u,0x11943u}, {0x119D1u,0x119D7u}, {0x119DAu,0x119E0u}, {0x119E4u,0x119E4u}, {0x11A01u,0x11A0Au}, {0x11A33u,0x11A39u},
    {0x11A3Bu,0x11A3Eu}, {0x11A47u,0x11A47u}, {0x11A51u,0x11A5Bu}, {0x11A8Au,0x11A99u}, {0x11C2Fu,0x11C36u}, {0x11C38u,0x11C3Fu},
    {0x11C92u,0x11CA7u}, {0x11CA9u,0x11CB6u}, {0x11D31u,0x11D36u}, {0x11D3Au,0x11D3Au}, {0x11D3Cu,0x11D3Du}, {0x11D3Fu,0x11D45u},
    {0x11D47u,0x11D47u}, {0x11D8Au,0x11D8Eu}, {0x11D90u,0x11D91u}, {0x11D93u,0x11D97u}, {0x11EF3u,0x11EF6u}, {0x11F00u,0x11F01u},
    {0x11F03u,0x11F03u}, {0x11F34u,0x11F3Au}, {0x11F3Eu,0x11F42u}, {0x13440u,0x13440u}, {0x13447u,0x13455u}, {0x16AF0u,0x16AF4u},
    {0x16B30u,0x16B36u}, {0x16F4Fu,0x16F4Fu}, {0x16F51u,0x16F87u}, {0x16F8Fu,0x16F92u}, {0x16FE4u,0x16FE4u}, {0x16FF0u,0x16FF1u},
    {0x1BC9Du,0x1BC9Eu}, {0x1CF00u,0x1CF2Du}, {0x1CF30u,0x1CF46u}, {0x1D165u,0x1D169u}, {0x1D16Du,0x1D172u}, {0x1D17Bu,0x1D182u},
    {0x1D185u,0x1D18Bu}, {0x1D1AAu,0x1D1ADu}, {0x1D242u,0x1D244u}, {0x1DA00u,0x1DA36u}, {0x1DA3Bu,0x1DA6Cu}, {0x1DA75u,0x1DA75u},
    {0x1DA84u,0x1DA84u}, {0x1DA9Bu,0x1DA9Fu}, {0x1DAA1u,0x1DAAFu}, {0x1E000u,0x1E006u}, {0x1E008u,0x1E018u}, {0x1E01Bu,0x1E021u},
    {0x1E023u,0x1E024u}, {0x1E026u,0x1E02Au}, {0x1E08Fu,0x1E08Fu}, {0x1E130u,0x1E136u}, {0x1E2AEu,0x1E2AEu}, {0x1E2ECu,0x1E2EFu},
    {0x1E4ECu,0x1E4EFu}, {0x1E8D0u,0x1E8D6u}, {0x1E944u,0x1E94Au}, {0xE0100u,0xE01EFu},
};
static constexpr UniRange kUnicodeN[] = {
    {0xB2u,0xB3u}, {0xB9u,0xB9u}, {0xBCu,0xBEu}, {0x660u,0x669u}, {0x6F0u,0x6F9u}, {0x7C0u,0x7C9u},
    {0x966u,0x96Fu}, {0x9E6u,0x9EFu}, {0x9F4u,0x9F9u}, {0xA66u,0xA6Fu}, {0xAE6u,0xAEFu}, {0xB66u,0xB6Fu},
    {0xB72u,0xB77u}, {0xBE6u,0xBF2u}, {0xC66u,0xC6Fu}, {0xC78u,0xC7Eu}, {0xCE6u,0xCEFu}, {0xD58u,0xD5Eu},
    {0xD66u,0xD78u}, {0xDE6u,0xDEFu}, {0xE50u,0xE59u}, {0xED0u,0xED9u}, {0xF20u,0xF33u}, {0x1040u,0x1049u},
    {0x1090u,0x1099u}, {0x1369u,0x137Cu}, {0x16EEu,0x16F0u}, {0x17E0u,0x17E9u}, {0x17F0u,0x17F9u}, {0x1810u,0x1819u},
    {0x1946u,0x194Fu}, {0x19D0u,0x19DAu}, {0x1A80u,0x1A89u}, {0x1A90u,0x1A99u}, {0x1B50u,0x1B59u}, {0x1BB0u,0x1BB9u},
    {0x1C40u,0x1C49u}, {0x1C50u,0x1C59u}, {0x2070u,0x2070u}, {0x2074u,0x2079u}, {0x2080u,0x2089u}, {0x2150u,0x2182u},
    {0x2185u,0x2189u}, {0x2460u,0x249Bu}, {0x24EAu,0x24FFu}, {0x2776u,0x2793u}, {0x2CFDu,0x2CFDu}, {0x3007u,0x3007u},
    {0x3021u,0x3029u}, {0x3038u,0x303Au}, {0x3192u,0x3195u}, {0x3220u,0x3229u}, {0x3248u,0x324Fu}, {0x3251u,0x325Fu},
    {0x3280u,0x3289u}, {0x32B1u,0x32BFu}, {0xA620u,0xA629u}, {0xA6E6u,0xA6EFu}, {0xA830u,0xA835u}, {0xA8D0u,0xA8D9u},
    {0xA900u,0xA909u}, {0xA9D0u,0xA9D9u}, {0xA9F0u,0xA9F9u}, {0xAA50u,0xAA59u}, {0xABF0u,0xABF9u}, {0xFF10u,0xFF19u},
    {0x10107u,0x10133u}, {0x10140u,0x10178u}, {0x1018Au,0x1018Bu}, {0x102E1u,0x102FBu}, {0x10320u,0x10323u}, {0x10341u,0x10341u},
    {0x1034Au,0x1034Au}, {0x103D1u,0x103D5u}, {0x104A0u,0x104A9u}, {0x10858u,0x1085Fu}, {0x10879u,0x1087Fu}, {0x108A7u,0x108AFu},
    {0x108FBu,0x108FFu}, {0x10916u,0x1091Bu}, {0x109BCu,0x109BDu}, {0x109C0u,0x109CFu}, {0x109D2u,0x109FFu}, {0x10A40u,0x10A48u},
    {0x10A7Du,0x10A7Eu}, {0x10A9Du,0x10A9Fu}, {0x10AEBu,0x10AEFu}, {0x10B58u,0x10B5Fu}, {0x10B78u,0x10B7Fu}, {0x10BA9u,0x10BAFu},
    {0x10CFAu,0x10CFFu}, {0x10D30u,0x10D39u}, {0x10E60u,0x10E7Eu}, {0x10F1Du,0x10F26u}, {0x10F51u,0x10F54u}, {0x10FC5u,0x10FCBu},
    {0x11052u,0x1106Fu}, {0x110F0u,0x110F9u}, {0x11136u,0x1113Fu}, {0x111D0u,0x111D9u}, {0x111E1u,0x111F4u}, {0x112F0u,0x112F9u},
    {0x11450u,0x11459u}, {0x114D0u,0x114D9u}, {0x11650u,0x11659u}, {0x116C0u,0x116C9u}, {0x11730u,0x1173Bu}, {0x118E0u,0x118F2u},
    {0x11950u,0x11959u}, {0x11C50u,0x11C6Cu}, {0x11D50u,0x11D59u}, {0x11DA0u,0x11DA9u}, {0x11F50u,0x11F59u}, {0x11FC0u,0x11FD4u},
    {0x12400u,0x1246Eu}, {0x16A60u,0x16A69u}, {0x16AC0u,0x16AC9u}, {0x16B50u,0x16B59u}, {0x16B5Bu,0x16B61u}, {0x16E80u,0x16E96u},
    {0x1D2C0u,0x1D2D3u}, {0x1D2E0u,0x1D2F3u}, {0x1D360u,0x1D378u}, {0x1D7CEu,0x1D7FFu}, {0x1E140u,0x1E149u}, {0x1E2F0u,0x1E2F9u},
    {0x1E4F0u,0x1E4F9u}, {0x1E8C7u,0x1E8CFu}, {0x1E950u,0x1E959u}, {0x1EC71u,0x1ECABu}, {0x1ECADu,0x1ECAFu}, {0x1ECB1u,0x1ECB4u},
    {0x1ED01u,0x1ED2Du}, {0x1ED2Fu,0x1ED3Du}, {0x1F100u,0x1F10Cu}, {0x1FBF0u,0x1FBF9u},
};
static constexpr UniRange kUnicodeP[] = {
    {0xA1u,0xA1u}, {0xA7u,0xA7u}, {0xABu,0xABu}, {0xB6u,0xB7u}, {0xBBu,0xBBu}, {0xBFu,0xBFu},
    {0x37Eu,0x37Eu}, {0x387u,0x387u}, {0x55Au,0x55Fu}, {0x589u,0x58Au}, {0x5BEu,0x5BEu}, {0x5C0u,0x5C0u},
    {0x5C3u,0x5C3u}, {0x5C6u,0x5C6u}, {0x5F3u,0x5F4u}, {0x609u,0x60Au}, {0x60Cu,0x60Du}, {0x61Bu,0x61Bu},
    {0x61Du,0x61Fu}, {0x66Au,0x66Du}, {0x6D4u,0x6D4u}, {0x700u,0x70Du}, {0x7F7u,0x7F9u}, {0x830u,0x83Eu},
    {0x85Eu,0x85Eu}, {0x964u,0x965u}, {0x970u,0x970u}, {0x9FDu,0x9FDu}, {0xA76u,0xA76u}, {0xAF0u,0xAF0u},
    {0xC77u,0xC77u}, {0xC84u,0xC84u}, {0xDF4u,0xDF4u}, {0xE4Fu,0xE4Fu}, {0xE5Au,0xE5Bu}, {0xF04u,0xF12u},
    {0xF14u,0xF14u}, {0xF3Au,0xF3Du}, {0xF85u,0xF85u}, {0xFD0u,0xFD4u}, {0xFD9u,0xFDAu}, {0x104Au,0x104Fu},
    {0x10FBu,0x10FBu}, {0x1360u,0x1368u}, {0x1400u,0x1400u}, {0x166Eu,0x166Eu}, {0x169Bu,0x169Cu}, {0x16EBu,0x16EDu},
    {0x1735u,0x1736u}, {0x17D4u,0x17D6u}, {0x17D8u,0x17DAu}, {0x1800u,0x180Au}, {0x1944u,0x1945u}, {0x1A1Eu,0x1A1Fu},
    {0x1AA0u,0x1AA6u}, {0x1AA8u,0x1AADu}, {0x1B5Au,0x1B60u}, {0x1B7Du,0x1B7Eu}, {0x1BFCu,0x1BFFu}, {0x1C3Bu,0x1C3Fu},
    {0x1C7Eu,0x1C7Fu}, {0x1CC0u,0x1CC7u}, {0x1CD3u,0x1CD3u}, {0x2010u,0x2027u}, {0x2030u,0x2043u}, {0x2045u,0x2051u},
    {0x2053u,0x205Eu}, {0x207Du,0x207Eu}, {0x208Du,0x208Eu}, {0x2308u,0x230Bu}, {0x2329u,0x232Au}, {0x2768u,0x2775u},
    {0x27C5u,0x27C6u}, {0x27E6u,0x27EFu}, {0x2983u,0x2998u}, {0x29D8u,0x29DBu}, {0x29FCu,0x29FDu}, {0x2CF9u,0x2CFCu},
    {0x2CFEu,0x2CFFu}, {0x2D70u,0x2D70u}, {0x2E00u,0x2E2Eu}, {0x2E30u,0x2E4Fu}, {0x2E52u,0x2E5Du}, {0x3001u,0x3003u},
    {0x3008u,0x3011u}, {0x3014u,0x301Fu}, {0x3030u,0x3030u}, {0x303Du,0x303Du}, {0x30A0u,0x30A0u}, {0x30FBu,0x30FBu},
    {0xA4FEu,0xA4FFu}, {0xA60Du,0xA60Fu}, {0xA673u,0xA673u}, {0xA67Eu,0xA67Eu}, {0xA6F2u,0xA6F7u}, {0xA874u,0xA877u},
    {0xA8CEu,0xA8CFu}, {0xA8F8u,0xA8FAu}, {0xA8FCu,0xA8FCu}, {0xA92Eu,0xA92Fu}, {0xA95Fu,0xA95Fu}, {0xA9C1u,0xA9CDu},
    {0xA9DEu,0xA9DFu}, {0xAA5Cu,0xAA5Fu}, {0xAADEu,0xAADFu}, {0xAAF0u,0xAAF1u}, {0xABEBu,0xABEBu}, {0xFD3Eu,0xFD3Fu},
    {0xFE10u,0xFE19u}, {0xFE30u,0xFE52u}, {0xFE54u,0xFE61u}, {0xFE63u,0xFE63u}, {0xFE68u,0xFE68u}, {0xFE6Au,0xFE6Bu},
    {0xFF01u,0xFF03u}, {0xFF05u,0xFF0Au}, {0xFF0Cu,0xFF0Fu}, {0xFF1Au,0xFF1Bu}, {0xFF1Fu,0xFF20u}, {0xFF3Bu,0xFF3Du},
    {0xFF3Fu,0xFF3Fu}, {0xFF5Bu,0xFF5Bu}, {0xFF5Du,0xFF5Du}, {0xFF5Fu,0xFF65u}, {0x10100u,0x10102u}, {0x1039Fu,0x1039Fu},
    {0x103D0u,0x103D0u}, {0x1056Fu,0x1056Fu}, {0x10857u,0x10857u}, {0x1091Fu,0x1091Fu}, {0x1093Fu,0x1093Fu}, {0x10A50u,0x10A58u},
    {0x10A7Fu,0x10A7Fu}, {0x10AF0u,0x10AF6u}, {0x10B39u,0x10B3Fu}, {0x10B99u,0x10B9Cu}, {0x10EADu,0x10EADu}, {0x10F55u,0x10F59u},
    {0x10F86u,0x10F89u}, {0x11047u,0x1104Du}, {0x110BBu,0x110BCu}, {0x110BEu,0x110C1u}, {0x11140u,0x11143u}, {0x11174u,0x11175u},
    {0x111C5u,0x111C8u}, {0x111CDu,0x111CDu}, {0x111DBu,0x111DBu}, {0x111DDu,0x111DFu}, {0x11238u,0x1123Du}, {0x112A9u,0x112A9u},
    {0x1144Bu,0x1144Fu}, {0x1145Au,0x1145Bu}, {0x1145Du,0x1145Du}, {0x114C6u,0x114C6u}, {0x115C1u,0x115D7u}, {0x11641u,0x11643u},
    {0x11660u,0x1166Cu}, {0x116B9u,0x116B9u}, {0x1173Cu,0x1173Eu}, {0x1183Bu,0x1183Bu}, {0x11944u,0x11946u}, {0x119E2u,0x119E2u},
    {0x11A3Fu,0x11A46u}, {0x11A9Au,0x11A9Cu}, {0x11A9Eu,0x11AA2u}, {0x11B00u,0x11B09u}, {0x11C41u,0x11C45u}, {0x11C70u,0x11C71u},
    {0x11EF7u,0x11EF8u}, {0x11F43u,0x11F4Fu}, {0x11FFFu,0x11FFFu}, {0x12470u,0x12474u}, {0x12FF1u,0x12FF2u}, {0x16A6Eu,0x16A6Fu},
    {0x16AF5u,0x16AF5u}, {0x16B37u,0x16B3Bu}, {0x16B44u,0x16B44u}, {0x16E97u,0x16E9Au}, {0x16FE2u,0x16FE2u}, {0x1BC9Fu,0x1BC9Fu},
    {0x1DA87u,0x1DA8Bu}, {0x1E95Eu,0x1E95Fu},
};
static constexpr UniRange kUnicodeS[] = {
    {0xA2u,0xA6u}, {0xA8u,0xA9u}, {0xACu,0xACu}, {0xAEu,0xB1u}, {0xB4u,0xB4u}, {0xB8u,0xB8u},
    {0xD7u,0xD7u}, {0xF7u,0xF7u}, {0x2C2u,0x2C5u}, {0x2D2u,0x2DFu}, {0x2E5u,0x2EBu}, {0x2EDu,0x2EDu},
    {0x2EFu,0x2FFu}, {0x375u,0x375u}, {0x384u,0x385u}, {0x3F6u,0x3F6u}, {0x482u,0x482u}, {0x58Du,0x58Fu},
    {0x606u,0x608u}, {0x60Bu,0x60Bu}, {0x60Eu,0x60Fu}, {0x6DEu,0x6DEu}, {0x6E9u,0x6E9u}, {0x6FDu,0x6FEu},
    {0x7F6u,0x7F6u}, {0x7FEu,0x7FFu}, {0x888u,0x888u}, {0x9F2u,0x9F3u}, {0x9FAu,0x9FBu}, {0xAF1u,0xAF1u},
    {0xB70u,0xB70u}, {0xBF3u,0xBFAu}, {0xC7Fu,0xC7Fu}, {0xD4Fu,0xD4Fu}, {0xD79u,0xD79u}, {0xE3Fu,0xE3Fu},
    {0xF01u,0xF03u}, {0xF13u,0xF13u}, {0xF15u,0xF17u}, {0xF1Au,0xF1Fu}, {0xF34u,0xF34u}, {0xF36u,0xF36u},
    {0xF38u,0xF38u}, {0xFBEu,0xFC5u}, {0xFC7u,0xFCCu}, {0xFCEu,0xFCFu}, {0xFD5u,0xFD8u}, {0x109Eu,0x109Fu},
    {0x1390u,0x1399u}, {0x166Du,0x166Du}, {0x17DBu,0x17DBu}, {0x1940u,0x1940u}, {0x19DEu,0x19FFu}, {0x1B61u,0x1B6Au},
    {0x1B74u,0x1B7Cu}, {0x1FBDu,0x1FBDu}, {0x1FBFu,0x1FC1u}, {0x1FCDu,0x1FCFu}, {0x1FDDu,0x1FDFu}, {0x1FEDu,0x1FEFu},
    {0x1FFDu,0x1FFEu}, {0x2044u,0x2044u}, {0x2052u,0x2052u}, {0x207Au,0x207Cu}, {0x208Au,0x208Cu}, {0x20A0u,0x20C0u},
    {0x2100u,0x2101u}, {0x2103u,0x2106u}, {0x2108u,0x2109u}, {0x2114u,0x2114u}, {0x2116u,0x2118u}, {0x211Eu,0x2123u},
    {0x2125u,0x2125u}, {0x2127u,0x2127u}, {0x2129u,0x2129u}, {0x212Eu,0x212Eu}, {0x213Au,0x213Bu}, {0x2140u,0x2144u},
    {0x214Au,0x214Du}, {0x214Fu,0x214Fu}, {0x218Au,0x218Bu}, {0x2190u,0x2307u}, {0x230Cu,0x2328u}, {0x232Bu,0x2426u},
    {0x2440u,0x244Au}, {0x249Cu,0x24E9u}, {0x2500u,0x2767u}, {0x2794u,0x27C4u}, {0x27C7u,0x27E5u}, {0x27F0u,0x2982u},
    {0x2999u,0x29D7u}, {0x29DCu,0x29FBu}, {0x29FEu,0x2B73u}, {0x2B76u,0x2B95u}, {0x2B97u,0x2BFFu}, {0x2CE5u,0x2CEAu},
    {0x2E50u,0x2E51u}, {0x2E80u,0x2E99u}, {0x2E9Bu,0x2EF3u}, {0x2F00u,0x2FD5u}, {0x2FF0u,0x2FFBu}, {0x3004u,0x3004u},
    {0x3012u,0x3013u}, {0x3020u,0x3020u}, {0x3036u,0x3037u}, {0x303Eu,0x303Fu}, {0x309Bu,0x309Cu}, {0x3190u,0x3191u},
    {0x3196u,0x319Fu}, {0x31C0u,0x31E3u}, {0x3200u,0x321Eu}, {0x322Au,0x3247u}, {0x3250u,0x3250u}, {0x3260u,0x327Fu},
    {0x328Au,0x32B0u}, {0x32C0u,0x33FFu}, {0x4DC0u,0x4DFFu}, {0xA490u,0xA4C6u}, {0xA700u,0xA716u}, {0xA720u,0xA721u},
    {0xA789u,0xA78Au}, {0xA828u,0xA82Bu}, {0xA836u,0xA839u}, {0xAA77u,0xAA79u}, {0xAB5Bu,0xAB5Bu}, {0xAB6Au,0xAB6Bu},
    {0xFB29u,0xFB29u}, {0xFBB2u,0xFBC2u}, {0xFD40u,0xFD4Fu}, {0xFDCFu,0xFDCFu}, {0xFDFCu,0xFDFFu}, {0xFE62u,0xFE62u},
    {0xFE64u,0xFE66u}, {0xFE69u,0xFE69u}, {0xFF04u,0xFF04u}, {0xFF0Bu,0xFF0Bu}, {0xFF1Cu,0xFF1Eu}, {0xFF3Eu,0xFF3Eu},
    {0xFF40u,0xFF40u}, {0xFF5Cu,0xFF5Cu}, {0xFF5Eu,0xFF5Eu}, {0xFFE0u,0xFFE6u}, {0xFFE8u,0xFFEEu}, {0xFFFCu,0xFFFDu},
    {0x10137u,0x1013Fu}, {0x10179u,0x10189u}, {0x1018Cu,0x1018Eu}, {0x10190u,0x1019Cu}, {0x101A0u,0x101A0u}, {0x101D0u,0x101FCu},
    {0x10877u,0x10878u}, {0x10AC8u,0x10AC8u}, {0x1173Fu,0x1173Fu}, {0x11FD5u,0x11FF1u}, {0x16B3Cu,0x16B3Fu}, {0x16B45u,0x16B45u},
    {0x1BC9Cu,0x1BC9Cu}, {0x1CF50u,0x1CFC3u}, {0x1D000u,0x1D0F5u}, {0x1D100u,0x1D126u}, {0x1D129u,0x1D164u}, {0x1D16Au,0x1D16Cu},
    {0x1D183u,0x1D184u}, {0x1D18Cu,0x1D1A9u}, {0x1D1AEu,0x1D1EAu}, {0x1D200u,0x1D241u}, {0x1D245u,0x1D245u}, {0x1D300u,0x1D356u},
    {0x1D6C1u,0x1D6C1u}, {0x1D6DBu,0x1D6DBu}, {0x1D6FBu,0x1D6FBu}, {0x1D715u,0x1D715u}, {0x1D735u,0x1D735u}, {0x1D74Fu,0x1D74Fu},
    {0x1D76Fu,0x1D76Fu}, {0x1D789u,0x1D789u}, {0x1D7A9u,0x1D7A9u}, {0x1D7C3u,0x1D7C3u}, {0x1D800u,0x1D9FFu}, {0x1DA37u,0x1DA3Au},
    {0x1DA6Du,0x1DA74u}, {0x1DA76u,0x1DA83u}, {0x1DA85u,0x1DA86u}, {0x1E14Fu,0x1E14Fu}, {0x1E2FFu,0x1E2FFu}, {0x1ECACu,0x1ECACu},
    {0x1ECB0u,0x1ECB0u}, {0x1ED2Eu,0x1ED2Eu}, {0x1EEF0u,0x1EEF1u}, {0x1F000u,0x1F02Bu}, {0x1F030u,0x1F093u}, {0x1F0A0u,0x1F0AEu},
    {0x1F0B1u,0x1F0BFu}, {0x1F0C1u,0x1F0CFu}, {0x1F0D1u,0x1F0F5u}, {0x1F10Du,0x1F1ADu}, {0x1F1E6u,0x1F202u}, {0x1F210u,0x1F23Bu},
    {0x1F240u,0x1F248u}, {0x1F250u,0x1F251u}, {0x1F260u,0x1F265u}, {0x1F300u,0x1F6D7u}, {0x1F6DCu,0x1F6ECu}, {0x1F6F0u,0x1F6FCu},
    {0x1F700u,0x1F776u}, {0x1F77Bu,0x1F7D9u}, {0x1F7E0u,0x1F7EBu}, {0x1F7F0u,0x1F7F0u}, {0x1F800u,0x1F80Bu}, {0x1F810u,0x1F847u},
    {0x1F850u,0x1F859u}, {0x1F860u,0x1F887u}, {0x1F890u,0x1F8ADu}, {0x1F8B0u,0x1F8B1u}, {0x1F900u,0x1FA53u}, {0x1FA60u,0x1FA6Du},
    {0x1FA70u,0x1FA7Cu}, {0x1FA80u,0x1FA88u}, {0x1FA90u,0x1FABDu}, {0x1FABFu,0x1FAC5u}, {0x1FACEu,0x1FADBu}, {0x1FAE0u,0x1FAE8u},
    {0x1FAF0u,0x1FAF8u}, {0x1FB00u,0x1FB92u}, {0x1FB94u,0x1FBCAu},
};

static inline bool is_unicode_letter(uint32_t c) {
    if (is_ascii_alpha(c)) return true;
    if (c < 0x80) return false;
    return in_uni_ranges(c, kUnicodeL, sizeof(kUnicodeL) / sizeof(kUnicodeL[0]));
}

static inline bool is_unicode_mark(uint32_t c) {
    if (c < 0x300) return false;
    return in_uni_ranges(c, kUnicodeM, sizeof(kUnicodeM) / sizeof(kUnicodeM[0]));
}

static inline bool is_unicode_digit(uint32_t c) {
    if (is_ascii_digit(c)) return true;
    if (c < 0x80) return false;
    return in_uni_ranges(c, kUnicodeN, sizeof(kUnicodeN) / sizeof(kUnicodeN[0]));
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
    return in_uni_ranges(c, kUnicodeP, sizeof(kUnicodeP) / sizeof(kUnicodeP[0]));
}

static inline bool is_unicode_symbol(uint32_t c) {
    if (c < 0x80) {
        switch (c) {
            case '$': case '+': case '<': case '=': case '>': case '^': case '`': case '|': case '~':
                return true;
            default: return false;
        }
    }
    return in_uni_ranges(c, kUnicodeS, sizeof(kUnicodeS) / sizeof(kUnicodeS[0]));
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

    // ------------------------------------------------------------------
    // SieveTok (arXiv:2612.28884) compact inline BPE-verified single-token
    // sieve tables + stateless per-chunk thread-local miss dedup cache.
    // ------------------------------------------------------------------
    struct alignas(16) SieveSlot8 {
        uint64_t packed = 0;
        int32_t  id = -1;
        uint8_t  len = 0;
        uint8_t  pad[3] = {0, 0, 0};
    };
    static_assert(sizeof(SieveSlot8) == 16, "SieveSlot8 must be 16 bytes");

    struct alignas(32) SieveSlot16 {
        uint64_t lo = 0;
        uint64_t hi = 0;
        uint64_t hash = 0;
        int32_t  id = -1;
        uint8_t  len = 0;
        uint8_t  pad[3] = {0, 0, 0};
    };
    static_assert(sizeof(SieveSlot16) == 32, "SieveSlot16 must be 32 bytes");

    // Stateless per-chunk / per-call L2-resident miss deduplication cache.
    // Zero atomics, zero cross-core cacheline bouncing; generation-tagged so
    // each chunk/call starts logically empty in O(1) without memset.
    static constexpr size_t kLocalMissSlots = 2048; // 256 KiB per worker (private L2)
    static constexpr size_t kLocalMissMaxBytes = 48;
    static constexpr size_t kLocalMissMaxIds = 16;
    struct alignas(64) LocalMissSlot {
        uint64_t hash = 0;
        uint32_t gen = 0;
        uint8_t  len = 0;
        uint8_t  n_ids = 0;
        uint16_t pad = 0;
        char     bytes[kLocalMissMaxBytes];
        int32_t  ids[kLocalMissMaxIds];
    };
    static_assert(sizeof(LocalMissSlot) == 128, "LocalMissSlot must be 128 bytes");

    struct LocalMissCache {
        std::vector<LocalMissSlot> slots;
        uint32_t gen = 0;
        LocalMissCache() : slots(kLocalMissSlots) {}
        void begin_call(uint32_t call_gen) {
            if (call_gen == 0) {
                for (auto& s : slots) s.gen = 0;
                gen = 1;
            } else {
                gen = call_gen;
            }
        }
        bool lookup(uint64_t h, const char* p, size_t len, std::vector<int32_t>& out) const {
            if (len < 3 || len > kLocalMissMaxBytes) return false;
            const LocalMissSlot& sl = slots[(size_t)h & (kLocalMissSlots - 1)];
            if (sl.gen != gen || sl.hash != h || sl.len != (uint8_t)len) return false;
            if (std::memcmp(sl.bytes, p, len) != 0) return false;
            const size_t n = sl.n_ids;
            const size_t prev = out.size();
            out.resize(prev + n);
            std::memcpy(out.data() + prev, sl.ids, n * sizeof(int32_t));
            return true;
        }
        void insert(uint64_t h, const char* p, size_t len, const int32_t* ids, size_t n_ids) {
            if (len < 3 || len > kLocalMissMaxBytes || n_ids == 0 || n_ids > kLocalMissMaxIds) return;
            LocalMissSlot& sl = slots[(size_t)h & (kLocalMissSlots - 1)];
            sl.hash = h;
            sl.gen = gen;
            sl.len = (uint8_t)len;
            sl.n_ids = (uint8_t)n_ids;
            std::memcpy(sl.bytes, p, len);
            std::memcpy(sl.ids, ids, n_ids * sizeof(int32_t));
        }
    };

    static uint32_t next_call_gen() {
        static std::atomic<uint32_t> g_call_gen{1};
        uint32_t v = g_call_gen.fetch_add(1, std::memory_order_relaxed);
        if (v == 0) v = g_call_gen.fetch_add(1, std::memory_order_relaxed);
        return v;
    }

    static LocalMissCache& tls_miss_cache() {
        static thread_local LocalMissCache cache;
        return cache;
    }

    static inline uint64_t pack_le8(const char* p, size_t len) {
        uint64_t v = 0;
        switch (len) {
            case 8: std::memcpy(&v, p, 8); break;
            case 7: std::memcpy(&v, p, 4); v |= (uint64_t)(uint16_t)((unsigned char)p[4] | ((unsigned char)p[5] << 8)) << 32; v |= (uint64_t)(unsigned char)p[6] << 48; break;
            case 6: std::memcpy(&v, p, 4); v |= (uint64_t)(uint16_t)((unsigned char)p[4] | ((unsigned char)p[5] << 8)) << 32; break;
            case 5: std::memcpy(&v, p, 4); v |= (uint64_t)(unsigned char)p[4] << 32; break;
            case 4: { uint32_t lo4; std::memcpy(&lo4, p, 4); v = lo4; break; }
            case 3: v = (uint64_t)(unsigned char)p[0] | ((uint64_t)(unsigned char)p[1] << 8) | ((uint64_t)(unsigned char)p[2] << 16); break;
            default: std::memcpy(&v, p, len <= 8 ? len : 8); break;
        }
        return v;
    }

    static inline uint64_t hash_u64_len(uint64_t packed, size_t len) {
        uint64_t h = (packed ^ ((uint64_t)len * 0xBF58476D1CE4E5B9ULL)) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 30;
        h *= 0x94D049BB133111EBULL;
        return h ^ (h >> 31);
    }

    static inline uint64_t hash_u128_len(uint64_t lo, uint64_t hi, size_t len) {
        uint64_t h = (lo ^ ((uint64_t)len * 0xBF58476D1CE4E5B9ULL)) * 0x9E3779B97F4A7C15ULL;
        h ^= hi * 0x94D049BB133111EBULL;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        return h ^ (h >> 31);
    }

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

    // Fast BPE, SieveTok exact-token sieves & special-token acceleration tables
    bool all_bytes_mapped_ = false;
    bool special_first_byte_[256]{};
    bool special_second_byte_[256]{};
    bool special_has_len1_ = false;
    bool only_lt_special_ = false;
    bool no_special_has_newline_ = true;
    uint8_t sp_b0_ = 0, sp_b1_ = 0;
    int sp_n_ = 0;
    std::vector<int32_t> pair2_sieve_;      // 65,536-entry O(1) LUT for all 2-byte pieces
    std::vector<SieveSlot8> sieve8_;        // inline 16B sieve for verified 3..8-byte single tokens
    size_t sieve8_mask_ = 0;
    std::vector<SieveSlot16> sieve16_;      // inline 32B sieve for verified 9..16-byte single tokens
    size_t sieve16_mask_ = 0;
    std::vector<char> raw_arena_;
    std::vector<RawVocabSlot> raw_vocab_;   // verified >=17-byte single tokens
    size_t raw_vocab_mask_ = 0;
    std::vector<PairMergeSlot> pair_table_;
    size_t pair_table_mask_ = 0;
    bool rank_is_id_affine_ = false;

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

    inline int32_t find_sieve8(uint64_t packed, size_t len, uint64_t h) const {
        if (sieve8_.empty()) return -1;
        const SieveSlot8* tbl = sieve8_.data();
        const size_t mask = sieve8_mask_;
        size_t idx = (size_t)h & mask;
        const uint8_t ulen = (uint8_t)len;
        while (true) {
            const SieveSlot8& sl = tbl[idx];
            if (sl.id < 0) return -1;
            if (sl.packed == packed && sl.len == ulen) return sl.id;
            idx = (idx + 1) & mask;
        }
    }

    inline int32_t find_sieve16(uint64_t lo, uint64_t hi, size_t len, uint64_t h) const {
        if (sieve16_.empty()) return -1;
        const SieveSlot16* tbl = sieve16_.data();
        const size_t mask = sieve16_mask_;
        size_t idx = (size_t)h & mask;
        const uint8_t ulen = (uint8_t)len;
        while (true) {
            const SieveSlot16& sl = tbl[idx];
            if (sl.id < 0) return -1;
            if (sl.hash == h && sl.len == ulen && sl.lo == lo && sl.hi == hi) return sl.id;
            idx = (idx + 1) & mask;
        }
    }

    int32_t find_raw_vocab(const char* p, size_t len, uint64_t h) const {
        if (raw_vocab_.empty() || len == 0) return -1;
        const RawVocabSlot* tbl = raw_vocab_.data();
        const char* arena = raw_arena_.data();
        const size_t mask = raw_vocab_mask_;
        size_t idx = (size_t)h & mask;
        while (true) {
            const RawVocabSlot& sl = tbl[idx];
            if (sl.id < 0) return -1;
            if (sl.hash == h && sl.len == len &&
                std::memcmp(arena + sl.offset, p, len) == 0) {
                return sl.id;
            }
            idx = (idx + 1) & mask;
        }
    }

    const PairMergeSlot* find_pair_slot(int32_t a, int32_t b) const {
        if (pair_table_.empty()) return nullptr;
        uint64_t key = pair_key(a, b);
        uint64_t h = key * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 31;
        const PairMergeSlot* tbl = pair_table_.data();
        const size_t mask = pair_table_mask_;
        size_t idx = (size_t)h & mask;
        while (true) {
            const PairMergeSlot& sl = tbl[idx];
            if (sl.key == key) return &sl;
            if (sl.key == ~0ULL) return nullptr;
            idx = (idx + 1) & mask;
        }
    }

    static inline int32_t find_pair_merge_id_fast(const PairMergeSlot* tbl,
                                                  size_t mask, int32_t a, int32_t b) {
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
        std::memset(special_second_byte_, 0, sizeof(special_second_byte_));
        special_has_len1_ = false;
        sp_n_ = 0;
        if (!trie_.empty()) {
            for (const auto& ch : trie_[0].children) {
                special_first_byte_[ch.c] = true;
                if (trie_[ch.next].token_id >= 0) special_has_len1_ = true;
                for (const auto& ch2 : trie_[ch.next].children) {
                    special_second_byte_[ch2.c] = true;
                }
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

        pair2_sieve_.clear();
        sieve8_.clear();
        sieve8_mask_ = 0;
        sieve16_.clear();
        sieve16_mask_ = 0;
        raw_arena_.clear();
        raw_vocab_.clear();
        raw_vocab_mask_ = 0;
        pair_table_.clear();
        pair_table_mask_ = 0;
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

        // 1) Exact O(1) 2-byte LUT (handles 100% of len==2 pieces, both hits & misses).
        pair2_sieve_.assign(65536, -1);
        for (int b0 = 0; b0 < 256; ++b0) {
            int32_t id0 = byte_to_id_[b0];
            for (int b1 = 0; b1 < 256; ++b1) {
                const PairMergeSlot* sl = find_pair_slot(id0, byte_to_id_[b1]);
                if (sl) pair2_sieve_[(size_t)((b1 << 8) | b0)] = sl->id;
            }
        }

        // 2) Boot-time BPE-verified exact single-token sieves:
        //    - len 3..8  -> inline 16B SieveSlot8 table (no arena indirection, no memcmp)
        //    - len 9..16 -> inline 32B SieveSlot16 table (no arena indirection, no memcmp)
        //    - len >= 17 -> compact raw_vocab_ + raw_arena_
        struct Entry8 { uint64_t packed; uint64_t hash; int32_t id; uint8_t len; };
        struct Entry16 { uint64_t lo; uint64_t hi; uint64_t hash; int32_t id; uint8_t len; };
        struct DecodedEntry { uint32_t offset; uint32_t len; int32_t id; uint64_t hash; };
        std::vector<Entry8> entries8;
        std::vector<Entry16> entries16;
        std::vector<DecodedEntry> entries_long;
        entries8.reserve(model_vocab.size());
        entries16.reserve(model_vocab.size() / 3);
        entries_long.reserve(2048);
        raw_arena_.reserve(32768);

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
            if (!ok || raw_tmp.size() < 3) continue; // len 1 & 2 handled by byte_to_id_/pair2_sieve_
            check_surf.clear();
            for (unsigned char b : raw_tmp) {
                uint32_t cp = byte_to_cp_[b];
                utf8_encode(cp, check_surf);
            }
            if (check_surf != surf) continue;
            if (!greedy_single_check(raw_tmp.data(), raw_tmp.size(), id)) continue;
            const size_t rlen = raw_tmp.size();
            if (rlen <= 8) {
                uint64_t pk = pack_le8(raw_tmp.data(), rlen);
                uint64_t h = hash_u64_len(pk, rlen);
                entries8.push_back(Entry8{pk, h, id, (uint8_t)rlen});
            } else if (rlen <= 16) {
                uint64_t lo = 0, hi = 0;
                std::memcpy(&lo, raw_tmp.data(), 8);
                hi = pack_le8(raw_tmp.data() + 8, rlen - 8);
                uint64_t h = hash_u128_len(lo, hi, rlen);
                entries16.push_back(Entry16{lo, hi, h, id, (uint8_t)rlen});
            } else {
                uint32_t off = (uint32_t)raw_arena_.size();
                raw_arena_.insert(raw_arena_.end(), raw_tmp.data(), raw_tmp.data() + rlen);
                uint64_t h = fast_hash64(raw_tmp.data(), rlen);
                entries_long.push_back(DecodedEntry{off, (uint32_t)rlen, id, h});
            }
        }

        if (!entries8.empty()) {
            size_t cap = 1024;
            while (cap < entries8.size() * 2 + 64) cap <<= 1;
            sieve8_.assign(cap, SieveSlot8{});
            sieve8_mask_ = cap - 1;
            for (const auto& e : entries8) {
                size_t idx = (size_t)e.hash & sieve8_mask_;
                while (sieve8_[idx].id >= 0) idx = (idx + 1) & sieve8_mask_;
                sieve8_[idx] = SieveSlot8{e.packed, e.id, e.len, {0, 0, 0}};
            }
        }
        if (!entries16.empty()) {
            size_t cap = 1024;
            while (cap < entries16.size() * 2 + 64) cap <<= 1;
            sieve16_.assign(cap, SieveSlot16{});
            sieve16_mask_ = cap - 1;
            for (const auto& e : entries16) {
                size_t idx = (size_t)e.hash & sieve16_mask_;
                while (sieve16_[idx].id >= 0) idx = (idx + 1) & sieve16_mask_;
                sieve16_[idx] = SieveSlot16{e.lo, e.hi, e.hash, e.id, e.len, {0, 0, 0}};
            }
        }
        if (!entries_long.empty()) {
            size_t rv_cap = 256;
            while (rv_cap < entries_long.size() * 2 + 32) rv_cap <<= 1;
            raw_vocab_.assign(rv_cap, RawVocabSlot{});
            raw_vocab_mask_ = rv_cap - 1;
            for (const auto& e : entries_long) {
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
    // Piece encoding (SieveTok: O(1) verified sieve -> stateless miss cache -> BPE)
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

    // O(m log m) doubly-linked-list + min-heap BPE for long multi-token pieces (len > 64)
    void encode_piece_bpe_heap(const char* p, size_t len, std::vector<int32_t>& out) const {
        struct Node { int32_t id; int32_t prev; int32_t next; bool alive; };
        struct Cand { int32_t merged_id; int32_t left; int32_t right; };
        struct CandGreater {
            bool operator()(const Cand& a, const Cand& b) const {
                return (a.merged_id != b.merged_id) ? (a.merged_id > b.merged_id) : (a.left > b.left);
            }
        };
        std::vector<Node> nodes(len);
        for (size_t i = 0; i < len; ++i) {
            nodes[i] = Node{byte_to_id_[(unsigned char)p[i]], (int32_t)i - 1,
                            (i + 1 < len) ? (int32_t)(i + 1) : -1, true};
        }
        const PairMergeSlot* ptbl = pair_table_.data();
        const size_t pmask = pair_table_mask_;
        std::vector<Cand> heap;
        heap.reserve(len * 2);
        CandGreater cmp;
        for (size_t i = 0; i + 1 < len; ++i) {
            int32_t mid = find_pair_merge_id_fast(ptbl, pmask, nodes[i].id, nodes[i + 1].id);
            if (mid >= 0) {
                heap.push_back(Cand{mid, (int32_t)i, (int32_t)(i + 1)});
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), cmp);
            Cand top = heap.back();
            heap.pop_back();
            Node& ln = nodes[(size_t)top.left];
            Node& rn = nodes[(size_t)top.right];
            if (!ln.alive || !rn.alive || ln.next != top.right) continue;
            // Verify pair still maps to top.merged_id (in case left/right mutated earlier)
            if (find_pair_merge_id_fast(ptbl, pmask, ln.id, rn.id) != top.merged_id) continue;
            ln.id = top.merged_id;
            rn.alive = false;
            ln.next = rn.next;
            if (ln.next >= 0) nodes[(size_t)ln.next].prev = top.left;
            if (ln.prev >= 0) {
                int32_t mid = find_pair_merge_id_fast(ptbl, pmask, nodes[(size_t)ln.prev].id, ln.id);
                if (mid >= 0) {
                    heap.push_back(Cand{mid, ln.prev, top.left});
                    std::push_heap(heap.begin(), heap.end(), cmp);
                }
            }
            if (ln.next >= 0) {
                int32_t mid = find_pair_merge_id_fast(ptbl, pmask, ln.id, nodes[(size_t)ln.next].id);
                if (mid >= 0) {
                    heap.push_back(Cand{mid, top.left, ln.next});
                    std::push_heap(heap.begin(), heap.end(), cmp);
                }
            }
        }
        for (int32_t cur = 0; cur >= 0; cur = nodes[(size_t)cur].next) {
            out.push_back(nodes[(size_t)cur].id);
        }
    }

    inline void encode_piece_fast(const char* p, size_t len, LocalMissCache& miss_cache,
                                  std::vector<int32_t>& out) const {
        if (len == 0) return;
        if (!all_bytes_mapped_) {
            encode_piece_fallback(p, len, out);
            return;
        }
        if (len == 1) {
            out.push_back(byte_to_id_[(unsigned char)p[0]]);
            return;
        }
        if (len == 2) {
            uint16_t u16;
            std::memcpy(&u16, p, 2);
            int32_t m2 = pair2_sieve_[u16];
            if (m2 >= 0) {
                out.push_back(m2);
            } else {
                out.push_back(byte_to_id_[(unsigned char)p[0]]);
                out.push_back(byte_to_id_[(unsigned char)p[1]]);
            }
            return;
        }

        // Stage 1: O(1) boot-time BPE-verified exact single-token sieve (zero atomics!)
        uint64_t h = 0;
        if (len <= 8) {
            uint64_t pk = pack_le8(p, len);
            h = hash_u64_len(pk, len);
            int32_t whole = find_sieve8(pk, len, h);
            if (whole >= 0) { out.push_back(whole); return; }
        } else if (len <= 16) {
            uint64_t lo = 0;
            std::memcpy(&lo, p, 8);
            uint64_t hi = pack_le8(p + 8, len - 8);
            h = hash_u128_len(lo, hi, len);
            int32_t whole = find_sieve16(lo, hi, len, h);
            if (whole >= 0) { out.push_back(whole); return; }
        } else {
            h = fast_hash64(p, len);
            int32_t whole = find_raw_vocab(p, len, h);
            if (whole >= 0) { out.push_back(whole); return; }
        }

        // Stage 2: Stateless per-chunk L2-resident miss deduplication cache
        if (len <= kLocalMissMaxBytes && miss_cache.lookup(h, p, len, out)) return;

        if (!rank_is_id_affine_ || pair_table_.empty()) {
            const size_t before = out.size();
            encode_piece_fallback(p, len, out);
            const size_t produced = out.size() - before;
            if (len <= kLocalMissMaxBytes && produced <= kLocalMissMaxIds) {
                miss_cache.insert(h, p, len, out.data() + before, produced);
            }
            return;
        }

        // Stage 3: Exact BPE merge (linear for len <= 64, O(m log m) heap for len > 64)
        if (len > 64) {
            encode_piece_bpe_heap(p, len, out);
            return;
        }

        int32_t ids[64], ranks[64];
        for (size_t k = 0; k < len; ++k) ids[k] = byte_to_id_[(unsigned char)p[k]];
        size_t m = len;
        const PairMergeSlot* ptbl = pair_table_.data();
        const size_t pmask = pair_table_mask_;
        for (size_t i = 0; i + 1 < m; ++i) {
            ranks[i] = find_pair_merge_id_fast(ptbl, pmask, ids[i], ids[i + 1]);
        }
        while (m >= 2) {
            int32_t best = 0x7fffffff;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < m; ++i) {
                int32_t r = ranks[i];
                if ((uint32_t)r < (uint32_t)best) {
                    best = r;
                    best_i = i;
                }
            }
            if (best == 0x7fffffff) break;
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
        const size_t prev = out.size();
        out.resize(prev + m);
        std::memcpy(out.data() + prev, ids, m * sizeof(int32_t));
        if (len <= kLocalMissMaxBytes && m <= kLocalMissMaxIds) {
            miss_cache.insert(h, p, len, ids, m);
        }
    }

    // ------------------------------------------------------------------
    // Normal-span tokenization (Bit-parallel ARM NEON vqtbl1q_u8 ASCII
    // pre-tokenizer + exact Unicode 15.0 fallback -> SieveTok BPE)
    // ------------------------------------------------------------------
#if defined(__aarch64__)
    static inline uint64_t neon_movemask_4x16(uint8x16_t m0, uint8x16_t m1,
                                              uint8x16_t m2, uint8x16_t m3) {
        static constexpr uint8_t kBitWeights[16] = {
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
        };
        const uint8x16_t bw = vld1q_u8(kBitWeights);
        uint8x16_t t0 = vandq_u8(m0, bw);
        uint8x16_t t1 = vandq_u8(m1, bw);
        uint8x16_t t2 = vandq_u8(m2, bw);
        uint8x16_t t3 = vandq_u8(m3, bw);
        uint8x16_t s0 = vpaddq_u8(t0, t1);
        uint8x16_t s1 = vpaddq_u8(t2, t3);
        uint8x16_t p0 = vpaddq_u8(s0, s1);
        uint8x16_t p1 = vpaddq_u8(p0, p0);
        return vgetq_lane_u64(vreinterpretq_u64_u8(p1), 0);
    }

    // Classify 64 bytes in parallel via ARM NEON vqtbl1q_u8 nibble LUTs + range masks.
    // Returns number of bytes consumed starting at `i` (0 if byte `i` needs exact Unicode path).
    size_t encode_ascii_window_neon(const char* s, size_t n, size_t i,
                                    LocalMissCache& miss_cache,
                                    std::vector<int32_t>& out) const {
        // vqtbl1q_u8 whitespace/newline nibble LUTs (exact across all 256 bytes):
        //   0x01 = ' ' (0x20)
        //   0x02 = '\t','\v','\f' (0x09,0x0B,0x0C)
        //   0x04 = '\n','\r' (0x0A,0x0D)
        static constexpr uint8_t kWsLoLut[16] = {
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x02, 0x04, 0x02, 0x02, 0x04, 0x00, 0x00
        };
        static constexpr uint8_t kWsHiLut[16] = {
            0x06, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
        };
        uint8x16_t v0 = vld1q_u8((const uint8_t*)(s + i));
        uint8x16_t v1 = vld1q_u8((const uint8_t*)(s + i + 16));
        uint8x16_t v2 = vld1q_u8((const uint8_t*)(s + i + 32));
        uint8x16_t v3 = vld1q_u8((const uint8_t*)(s + i + 48));

        const uint8x16_t v_hi80 = vdupq_n_u8(0x80);
        uint64_t m_nonascii = neon_movemask_4x16(
            vcgeq_u8(v0, v_hi80), vcgeq_u8(v1, v_hi80),
            vcgeq_u8(v2, v_hi80), vcgeq_u8(v3, v_hi80));
        if (m_nonascii & 1ULL) return 0;
        const size_t ascii_len = m_nonascii ? (size_t)__builtin_ctzll(m_nonascii) : 64u;
        if (ascii_len < 8) return 0;
        const bool hard_wall = (i + ascii_len == n);

        const uint8x16_t lut_lo = vld1q_u8(kWsLoLut);
        const uint8x16_t lut_hi = vld1q_u8(kWsHiLut);
        const uint8x16_t v_0f = vdupq_n_u8(0x0F);
        const uint8x16_t v_20 = vdupq_n_u8(0x20);
        const uint8x16_t v_a  = vdupq_n_u8('a');
        const uint8x16_t v_25 = vdupq_n_u8(25);
        const uint8x16_t v_0  = vdupq_n_u8('0');
        const uint8x16_t v_9  = vdupq_n_u8(9);
        const uint8x16_t v_21 = vdupq_n_u8(0x21);
        const uint8x16_t v_5d = vdupq_n_u8(0x7E - 0x21);

        auto ws_cls = [&](uint8x16_t v) -> uint8x16_t {
            return vandq_u8(vqtbl1q_u8(lut_lo, vandq_u8(v, v_0f)),
                            vqtbl1q_u8(lut_hi, vshrq_n_u8(v, 4)));
        };
        uint8x16_t w0 = ws_cls(v0), w1 = ws_cls(v1), w2 = ws_cls(v2), w3 = ws_cls(v3);

        uint8x16_t a0 = vcleq_u8(vsubq_u8(vorrq_u8(v0, v_20), v_a), v_25);
        uint8x16_t a1 = vcleq_u8(vsubq_u8(vorrq_u8(v1, v_20), v_a), v_25);
        uint8x16_t a2 = vcleq_u8(vsubq_u8(vorrq_u8(v2, v_20), v_a), v_25);
        uint8x16_t a3 = vcleq_u8(vsubq_u8(vorrq_u8(v3, v_20), v_a), v_25);

        uint8x16_t d0 = vcleq_u8(vsubq_u8(v0, v_0), v_9);
        uint8x16_t d1 = vcleq_u8(vsubq_u8(v1, v_0), v_9);
        uint8x16_t d2 = vcleq_u8(vsubq_u8(v2, v_0), v_9);
        uint8x16_t d3 = vcleq_u8(vsubq_u8(v3, v_0), v_9);

        uint8x16_t p0 = vbicq_u8(vcleq_u8(vsubq_u8(v0, v_21), v_5d), vorrq_u8(a0, d0));
        uint8x16_t p1 = vbicq_u8(vcleq_u8(vsubq_u8(v1, v_21), v_5d), vorrq_u8(a1, d1));
        uint8x16_t p2 = vbicq_u8(vcleq_u8(vsubq_u8(v2, v_21), v_5d), vorrq_u8(a2, d2));
        uint8x16_t p3 = vbicq_u8(vcleq_u8(vsubq_u8(v3, v_21), v_5d), vorrq_u8(a3, d3));

        const uint8x16_t v_01 = vdupq_n_u8(0x01);
        const uint8x16_t v_04 = vdupq_n_u8(0x04);
        const uint8x16_t v_07 = vdupq_n_u8(0x07);

        uint64_t m_alpha = neon_movemask_4x16(a0, a1, a2, a3);
        uint64_t m_digit = neon_movemask_4x16(d0, d1, d2, d3);
        uint64_t m_punct = neon_movemask_4x16(p0, p1, p2, p3);
        uint64_t m_space = neon_movemask_4x16(
            vtstq_u8(w0, v_01), vtstq_u8(w1, v_01), vtstq_u8(w2, v_01), vtstq_u8(w3, v_01));
        uint64_t m_nl = neon_movemask_4x16(
            vtstq_u8(w0, v_04), vtstq_u8(w1, v_04), vtstq_u8(w2, v_04), vtstq_u8(w3, v_04));
        uint64_t m_ws = neon_movemask_4x16(
            vtstq_u8(w0, v_07), vtstq_u8(w1, v_07), vtstq_u8(w2, v_07), vtstq_u8(w3, v_07));

        const uint64_t valid_mask = (ascii_len == 64u) ? ~0ULL : ((1ULL << ascii_len) - 1ULL);
        m_alpha &= valid_mask;
        m_digit &= valid_mask;
        m_punct &= valid_mask;
        m_space &= valid_mask;
        m_nl    &= valid_mask;
        m_ws    &= valid_mask;

        auto run_end = [&](uint64_t mask, size_t start) -> size_t {
            uint64_t inv = (~mask) >> start;
            size_t adv = inv ? (size_t)__builtin_ctzll(inv) : (64u - start);
            size_t e = start + adv;
            return e > ascii_len ? ascii_len : e;
        };

        size_t rel = 0;
        const char* base = s + i;
        while (rel < ascii_len) {
            const uint64_t bit = 1ULL << rel;

            // Stage 1: ASCII digits \p{N}{1,3}
            if (m_digit & bit) {
                size_t d_end = run_end(m_digit, rel);
                if (d_end - rel >= 3) {
                    encode_piece_fast(base + rel, 3, miss_cache, out);
                    rel += 3;
                    continue;
                }
                if (d_end == ascii_len && !hard_wall) break;
                encode_piece_fast(base + rel, d_end - rel, miss_cache, out);
                rel = d_end;
                continue;
            }

            // Stage 3 Alt 1: ASCII punct + [A-Za-z]+, else Alt 3: punct+ [\r\n]*
            if (m_punct & bit) {
                if (rel + 1 == ascii_len && !hard_wall) break;
                if (rel + 1 < ascii_len && ((m_alpha >> (rel + 1)) & 1ULL)) {
                    size_t e = run_end(m_alpha, rel + 1);
                    if (e == ascii_len && !hard_wall) break;
                    encode_piece_fast(base + rel, e - rel, miss_cache, out);
                    rel = e;
                    continue;
                }
                size_t pe = run_end(m_punct, rel);
                if (pe == ascii_len && !hard_wall) break;
                size_t ne = run_end(m_nl, pe);
                if (ne == ascii_len && !hard_wall) break;
                encode_piece_fast(base + rel, ne - rel, miss_cache, out);
                rel = ne;
                continue;
            }

            // Stage 3 Alt 2a: [A-Za-z]+
            if (m_alpha & bit) {
                size_t e = run_end(m_alpha, rel);
                if (e == ascii_len && !hard_wall) break;
                encode_piece_fast(base + rel, e - rel, miss_cache, out);
                rel = e;
                continue;
            }

            // Remaining ASCII bytes: space, \t\v\f, \r\n, or CTRL
            if (!(m_nl & bit)) {
                if (rel + 1 == ascii_len && !hard_wall) break;
                // Stage 3 Alt 2b: [^\r\n\p{L}\p{P}\p{S}] + [A-Za-z]+  (e.g. " word", "\tdef")
                if (rel + 1 < ascii_len && ((m_alpha >> (rel + 1)) & 1ULL)) {
                    size_t e = run_end(m_alpha, rel + 1);
                    if (e == ascii_len && !hard_wall) break;
                    encode_piece_fast(base + rel, e - rel, miss_cache, out);
                    rel = e;
                    continue;
                }
                // Stage 3 Alt 3 with leading ' ': " " + punct+ + [\r\n]*
                if ((m_space & bit) && rel + 1 < ascii_len && ((m_punct >> (rel + 1)) & 1ULL)) {
                    size_t pe = run_end(m_punct, rel + 1);
                    if (pe == ascii_len && !hard_wall) break;
                    size_t ne = run_end(m_nl, pe);
                    if (ne == ascii_len && !hard_wall) break;
                    encode_piece_fast(base + rel, ne - rel, miss_cache, out);
                    rel = ne;
                    continue;
                }
            }

            // Stage 3 Alt 4..6: whitespace runs
            if (m_ws & bit) {
                size_t we = run_end(m_ws, rel);
                if (we == ascii_len && !hard_wall) break;
                uint64_t hi_m = (we == 64u) ? ~0ULL : ((1ULL << we) - 1ULL);
                uint64_t lo_m = ~((1ULL << rel) - 1ULL);
                uint64_t nl_in = m_nl & hi_m & lo_m;
                if (nl_in) {
                    // Alt 4: \s*[\r\n]+
                    size_t e = 64u - (size_t)__builtin_clzll(nl_in);
                    encode_piece_fast(base + rel, e - rel, miss_cache, out);
                    rel = e;
                    continue;
                }
                // Alt 5: \s+(?!\S) — ends at EOF or next digit (Stage-1 hard wall!)
                const bool at_stage3_end = (we == ascii_len && hard_wall) ||
                                           (we < ascii_len && ((m_digit >> we) & 1ULL));
                size_t e = at_stage3_end ? we : ((we - rel > 1) ? (we - 1) : we);
                encode_piece_fast(base + rel, e - rel, miss_cache, out);
                rel = e;
                continue;
            }

            // Rare ASCII control byte not followed by alpha -> exact scalar gap fallback
            break;
        }
        return rel;
    }
#endif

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
                             LocalMissCache& miss_cache,
                             std::vector<int32_t>& out) const {
        if (start >= end) return;
        size_t p = start, gap_start = start;
        bool in_gap = false;
        while (p < end) {
            size_t ml = match3_ptr(s, end, p);
            if (ml > 0) {
                if (in_gap) {
                    if (p > gap_start) encode_piece_fast(s + gap_start, p - gap_start, miss_cache, out);
                    in_gap = false;
                }
                encode_piece_fast(s + p, ml, miss_cache, out);
                p += ml;
            } else {
                if (!in_gap) { gap_start = p; in_gap = true; }
                uint32_t cp = 0;
                p += utf8_decode_ptr(s, end, p, cp);
            }
        }
        if (in_gap && gap_start < end) encode_piece_fast(s + gap_start, end - gap_start, miss_cache, out);
    }

    void encode_normal_span_serial(const char* s, size_t n, LocalMissCache& miss_cache,
                                   std::vector<int32_t>& out) const {
        if (n == 0) return;
        size_t i = 0;
        while (i < n) {
#if defined(__aarch64__)
            if (i + 64 <= n) {
                size_t adv = encode_ascii_window_neon(s, n, i, miss_cache, out);
                if (adv > 0) {
                    i += adv;
                    continue;
                }
            }
#endif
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
                encode_stage3_piece(s, i, j, miss_cache, out);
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
                encode_piece_fast(s + i, j - i, miss_cache, out);
                i = j;
                continue;
            }
            // Stage 2 non-digit non-CJK gap piece: bounded by next digit/CJK run.
            size_t j = find_gap_end(s, n, i + len);
            // If we fell through from a NEON window (e.g. non-ASCII codepoint or >64B token),
            // emit ONE stage-3 match (or gap run) and loop back to NEON immediately!
            size_t ml = match3_ptr(s, j, i);
            if (ml > 0) {
                encode_piece_fast(s + i, ml, miss_cache, out);
                i += ml;
            } else {
                encode_stage3_piece(s, i, j, miss_cache, out);
                i = j;
            }
        }
    }

    void tokenize_span_serial(const char* s, size_t n, bool allow_special,
                              uint32_t call_gen, std::vector<int32_t>& out) const {
        if (n == 0) return;
        LocalMissCache& miss_cache = tls_miss_cache();
        miss_cache.begin_call(call_gen);
        if (!allow_special || trie_.empty() || trie_[0].children.empty()) {
            encode_normal_span_serial(s, n, miss_cache, out);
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
            if (!special_has_len1_ && (i + 1 >= n || !special_second_byte_[(unsigned char)s[i + 1]])) {
                ++i;
                continue;
            }
            size_t mlen = 0;
            int32_t tid = match_special_ptr(s, n, i, mlen);
            if (tid >= 0) {
                if (i > run_start) encode_normal_span_serial(s + run_start, i - run_start, miss_cache, out);
                out.push_back(tid);
                i += mlen;
                run_start = i;
            } else {
                ++i;
            }
        }
        if (run_start < n) encode_normal_span_serial(s + run_start, n - run_start, miss_cache, out);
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
        const uint32_t call_gen = next_call_gen();
        if (chunks.size() == 1) {
            out.reserve(out.size() + chunks[0].len + 16);
            tokenize_span_serial(chunks[0].ptr, chunks[0].len, chunks[0].allow_special, call_gen, out);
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
            uint32_t call_gen;
        };
        // Scratch outputs are reused per calling thread to avoid per-call
        // cross-thread allocation/free of the parallel chunk buffers.
        static thread_local std::vector<PaddedOut> part_outs;
        if (part_outs.size() < chunks.size()) part_outs.resize(chunks.size());
        for (size_t i = 0; i < chunks.size(); ++i) part_outs[i].v.clear();
        ParCtx ctx{this, chunks.data(), part_outs.data(), call_gen};
        global_tok_pool().run(chunks.size(), [](const void* raw_ctx, size_t idx) {
            const ParCtx* c = static_cast<const ParCtx*>(raw_ctx);
            const WorkChunk& wc = c->chunks[idx];
            std::vector<int32_t>& dst = c->outs[idx].v;
            if (dst.capacity() < wc.len / 3 + 64) dst.reserve(wc.len / 3 + 64);
            c->tok->tokenize_span_serial(wc.ptr, wc.len, wc.allow_special, c->call_gen, dst);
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
            tokenize_span_serial(text.data(), text.size(), allow_special, next_call_gen(), out);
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
