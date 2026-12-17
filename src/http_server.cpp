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

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace aldrise_dsv41 {

// ============================================================================
// Minimal recursive-descent JSON parser (no external dependencies)
// ============================================================================
namespace {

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

} // namespace

// ============================================================================
// BpeTokenizer (byte-level BPE loaded from HF tokenizer.json)
// ============================================================================
struct BpeTokenizer::Impl {
    struct TrieChild {
        unsigned char c;
        int next;
    };
    struct TrieNode {
        std::vector<TrieChild> children;
        int32_t token_id = -1;
    };

    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;
    std::vector<std::string> id_to_token;
    int32_t byte_to_id[256];
    std::unordered_map<uint64_t, std::pair<int, int32_t>> merges; // key(a,b) -> (rank, merged_id)
    std::vector<TrieNode> trie;
    int32_t max_vocab_id = -1;

    static uint64_t pair_key(int32_t a, int32_t b) {
        return (uint64_t)(uint32_t)a << 32 | (uint32_t)b;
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
            if (!in_bs[b]) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        cp_to_byte.clear();
        for (size_t i = 0; i < bs.size(); ++i) {
            cp_to_byte[(uint32_t)cs[i]] = (uint8_t)bs[i];
        }
        for (int b = 0; b < 256; ++b) byte_to_id[b] = -1;
    }

    void add_trie_token(const std::string& s, int32_t id) {
        int node = 0;
        for (unsigned char c : s) {
            int nxt = -1;
            for (const auto& ch : trie[node].children) {
                if (ch.c == c) { nxt = ch.next; break; }
            }
            if (nxt < 0) {
                nxt = (int)trie.size();
                trie.push_back(TrieNode{});
                trie[node].children.push_back(TrieChild{c, nxt});
            }
            node = nxt;
        }
        trie[node].token_id = id;
    }

    void load_from_json(const JVal& root) {
        build_byte_tables();
        vocab.clear();
        id_to_token.clear();
        merges.clear();
        trie.clear();
        trie.push_back(TrieNode{});
        max_vocab_id = -1;

        auto ensure_id = [&](int32_t id) {
            if (id > max_vocab_id) max_vocab_id = id;
        };

        const JVal* model = root.find("model");
        if (!model) return;
        const JVal* vocab_j = model->find("vocab");
        if (vocab_j && vocab_j->type == JVal::OBJ) {
            for (const auto& kv : vocab_j->obj) {
                if (kv.second.type != JVal::NUM) continue;
                int32_t id = (int32_t)kv.second.num;
                vocab[kv.first] = id;
                ensure_id(id);
                if ((int32_t)id_to_token.size() <= id) id_to_token.resize((size_t)id + 1);
                id_to_token[(size_t)id] = kv.first;
            }
        }
        const JVal* merges_j = model->find("merges");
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
                    auto it = merges.find(key);
                    if (it == merges.end() || rank < it->second.first) {
                        merges[key] = {rank, ic->second};
                    }
                }
                ++rank;
            }
        }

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
                if ((int32_t)id_to_token.size() <= id) id_to_token.resize((size_t)id + 1);
                id_to_token[(size_t)id] = content;
                if (!content.empty()) add_trie_token(content, id);
            }
        }

        for (int b = 0; b < 256; ++b) {
            uint32_t cp = 0;
            for (const auto& kv : cp_to_byte) {
                if (kv.second == (uint8_t)b) { cp = kv.first; break; }
            }
            std::string s;
            utf8_encode(cp, s);
            auto it = vocab.find(s);
            byte_to_id[b] = (it != vocab.end()) ? it->second : -1;
        }
    }

    // Split a piece on a predicate (isolated matches)
    template <typename Pred>
    static std::vector<std::string> split_isolated(const std::string& s, Pred pred) {
        std::vector<std::string> out;
        size_t i = 0, gap_start = 0;
        bool in_gap = false;
        while (i < s.size()) {
            uint32_t cp = 0;
            size_t len = utf8_decode(s, i, cp);
            if (pred(cp)) {
                if (in_gap) {
                    if (i > gap_start) out.push_back(s.substr(gap_start, i - gap_start));
                    in_gap = false;
                }
                size_t j = i;
                while (j < s.size()) {
                    uint32_t cp2 = 0;
                    size_t l2 = utf8_decode(s, j, cp2);
                    if (!pred(cp2)) break;
                    j += l2;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
            } else {
                if (!in_gap) { gap_start = i; in_gap = true; }
                i += len;
            }
        }
        if (in_gap && gap_start < s.size()) out.push_back(s.substr(gap_start));
        return out;
    }

    // Split 1: \p{N}{1,3}
    static std::vector<std::string> split_digits(const std::string& s) {
        std::vector<std::string> out;
        size_t i = 0, gap_start = 0;
        bool in_gap = false;
        while (i < s.size()) {
            uint32_t cp = 0;
            size_t len = utf8_decode(s, i, cp);
            if (is_unicode_digit(cp)) {
                if (in_gap) {
                    if (i > gap_start) out.push_back(s.substr(gap_start, i - gap_start));
                    in_gap = false;
                }
                size_t j = i;
                int cnt = 0;
                while (j < s.size() && cnt < 3) {
                    uint32_t cp2 = 0;
                    size_t l2 = utf8_decode(s, j, cp2);
                    if (!is_unicode_digit(cp2)) break;
                    j += l2;
                    ++cnt;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
            } else {
                if (!in_gap) { gap_start = i; in_gap = true; }
                i += len;
            }
        }
        if (in_gap && gap_start < s.size()) out.push_back(s.substr(gap_start));
        return out;
    }

    static bool is_crlf(uint32_t cp) { return cp == '\r' || cp == '\n'; }

    // Split 3 regex:
    // [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
    // | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    // | ?[\p{P}\p{S}]+[\r\n]*
    // | \s*[\r\n]+
    // | \s+(?!\S)
    // | \s+
    static size_t match3(const std::string& s, size_t i) {
        size_t n = s.size();
        uint32_t cp = 0;
        size_t len = utf8_decode(s, i, cp);

        // Alt 1: ASCII punctuation + [A-Za-z]+
        if (cp < 0x80 && is_unicode_punct(cp)) {
            size_t j = i + len;
            size_t cnt = 0;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = utf8_decode(s, j, c2);
                if (!is_ascii_alpha(c2)) break;
                j += l2;
                ++cnt;
            }
            if (cnt > 0) return j - i;
        }

        // Alt 2: optional non-(CR/LF/L/P/S) then [L/M]+
        auto consume_letters = [&](size_t start, size_t& end) -> bool {
            size_t j = start;
            size_t cnt = 0;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = utf8_decode(s, j, c2);
                if (!(is_unicode_letter(c2) || is_unicode_mark(c2))) break;
                j += l2;
                ++cnt;
            }
            end = j;
            return cnt > 0;
        };
        if (is_unicode_letter(cp) || is_unicode_mark(cp)) {
            size_t end = 0;
            if (consume_letters(i, end)) return end - i;
        } else if (!is_crlf(cp) && !is_unicode_letter(cp) && !is_unicode_punct(cp) &&
                   !is_unicode_symbol(cp)) {
            size_t i2 = i + len;
            if (i2 < n) {
                uint32_t c2 = 0;
                (void)utf8_decode(s, i2, c2);
                if (is_unicode_letter(c2) || is_unicode_mark(c2)) {
                    size_t end = 0;
                    if (consume_letters(i2, end)) return end - i;
                }
            }
        }

        // Alt 3: optional space + [P/S]+ + [CR/LF]*
        {
            size_t p = i;
            if (cp == ' ' && i + 1 < n) {
                uint32_t c2 = 0;
                (void)utf8_decode(s, i + 1, c2);
                if (is_unicode_punct(c2) || is_unicode_symbol(c2)) {
                    p = i + 1;
                }
            }
            uint32_t pc = 0;
            (void)utf8_decode(s, p, pc);
            if (is_unicode_punct(pc) || is_unicode_symbol(pc)) {
                size_t j = p;
                size_t cnt = 0;
                while (j < n) {
                    uint32_t c2 = 0;
                    size_t l2 = utf8_decode(s, j, c2);
                    if (!(is_unicode_punct(c2) || is_unicode_symbol(c2))) break;
                    j += l2;
                    ++cnt;
                }
                if (cnt > 0) {
                    while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
                    return j - i;
                }
            }
        }

        // Alt 4: \s*[\r\n]+  (ASCII/unicode ws prefix + trailing newline run)
        if (is_unicode_space(cp)) {
            size_t j = i;
            size_t last_nl_pos = (size_t)-1;
            size_t last_nl_len = 0;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = utf8_decode(s, j, c2);
                if (!is_unicode_space(c2)) break;
                if (c2 == '\r' || c2 == '\n') { last_nl_pos = j; last_nl_len = l2; }
                j += l2;
            }
            if (last_nl_pos != (size_t)-1) {
                size_t k = last_nl_pos + last_nl_len;
                while (k < n && (s[k] == '\r' || s[k] == '\n')) ++k;
                return k - i;
            }
        }

        // Alt 5: \s+(?!\S)
        if (is_unicode_space(cp)) {
            size_t j = i;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = utf8_decode(s, j, c2);
                if (!is_unicode_space(c2)) break;
                j += l2;
            }
            if (j >= n) return j - i; // whitespace up to end
            // backtrack to leave at least one whitespace char before the next char
            size_t back = j - i;
            uint32_t c_last = 0;
            size_t l_last = 0;
            // step back one codepoint from j
            size_t k = j;
            while (k > i) {
                --k;
                if (((unsigned char)s[k] & 0xC0) != 0x80) break;
            }
            l_last = j - k;
            c_last = 0;
            utf8_decode(s, k, c_last);
            (void)c_last;
            if (back > l_last) {
                return (j - l_last) - i;
            }
            // single whitespace char followed by non-space: no match for alt5
        }

        // Alt 6: \s+
        if (is_unicode_space(cp)) {
            size_t j = i;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = utf8_decode(s, j, c2);
                if (!is_unicode_space(c2)) break;
                j += l2;
            }
            if (j > i) return j - i;
        }
        return 0;
    }

    static std::vector<std::string> split3(const std::string& s) {
        std::vector<std::string> out;
        size_t i = 0, gap_start = 0;
        bool in_gap = false;
        while (i < s.size()) {
            size_t ml = match3(s, i);
            if (ml > 0) {
                if (in_gap) {
                    if (i > gap_start) out.push_back(s.substr(gap_start, i - gap_start));
                    in_gap = false;
                }
                out.push_back(s.substr(i, ml));
                i += ml;
            } else {
                if (!in_gap) { gap_start = i; in_gap = true; }
                uint32_t cp = 0;
                i += utf8_decode(s, i, cp);
            }
        }
        if (in_gap && gap_start < s.size()) out.push_back(s.substr(gap_start));
        return out;
    }

    std::vector<int32_t> bpe_piece(const std::string& piece) const {
        std::vector<int32_t> ids;
        ids.reserve(piece.size());
        for (unsigned char b : piece) {
            int32_t id = byte_to_id[b];
            if (id < 0) continue;
            ids.push_back(id);
        }
        while (ids.size() >= 2) {
            int best_rank = 0x7fffffff;
            size_t best_i = 0;
            int32_t best_new = -1;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                auto it = merges.find(pair_key(ids[i], ids[i + 1]));
                if (it != merges.end() && it->second.first < best_rank) {
                    best_rank = it->second.first;
                    best_i = i;
                    best_new = it->second.second;
                }
            }
            if (best_new < 0) break;
            ids[best_i] = best_new;
            ids.erase(ids.begin() + (ptrdiff_t)best_i + 1);
        }
        return ids;
    }

    void encode_normal(const std::string& text, std::vector<int32_t>& out) const {
        if (text.empty()) return;
        // Split 1: digits
        std::vector<std::string> p1;
        {
            std::vector<std::string> cur = split_digits(text);
            for (auto& pc : cur) {
                if (pc.empty()) continue;
                // Split 2: CJK ranges
                auto p2 = split_isolated(pc, [](uint32_t c) { return is_cjk_split(c); });
                for (auto& q : p2) {
                    if (q.empty()) continue;
                    // Split 3: main regex
                    auto p3 = split3(q);
                    for (auto& r : p3) {
                        if (!r.empty()) p1.push_back(std::move(r));
                    }
                }
            }
        }
        for (const auto& piece : p1) {
            auto ids = bpe_piece(piece);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }

    int trie_match(const std::string& text, size_t pos, size_t& matched_len) const {
        int node = 0;
        int matched_id = -1;
        size_t best_len = 0;
        size_t j = pos;
        while (j < text.size()) {
            unsigned char c = (unsigned char)text[j];
            int nxt = -1;
            for (const auto& ch : trie[node].children) {
                if (ch.c == c) { nxt = ch.next; break; }
            }
            if (nxt < 0) break;
            node = nxt;
            ++j;
            if (trie[node].token_id >= 0) {
                matched_id = trie[node].token_id;
                best_len = j - pos;
            }
        }
        if (matched_id >= 0) matched_len = best_len;
        return matched_id;
    }

    static std::string decode_bytes(const std::string& tok,
                                    const std::unordered_map<uint32_t, uint8_t>& cp2b) {
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t cp = 0;
            size_t len = utf8_decode(tok, i, cp);
            auto it = cp2b.find(cp);
            if (it != cp2b.end()) {
                out.push_back((char)it->second);
            } else {
                out.append(tok, i, len);
            }
            i += len;
        }
        return out;
    }
};

BpeTokenizer::BpeTokenizer() : impl_(new Impl()) {}
BpeTokenizer::~BpeTokenizer() {
    delete impl_;
    impl_ = nullptr;
}

bool BpeTokenizer::load(const char* tokenizer_json_path) {
    if (!impl_ || !tokenizer_json_path) return false;
    std::string content;
    if (!read_entire_file(tokenizer_json_path, content)) {
        fprintf(stderr, "[dsv41-tokenizer] failed to read %s\n", tokenizer_json_path);
        return false;
    }
    JVal root;
    JsonParser parser(content.data(), content.size());
    if (!parser.parse(root)) {
        fprintf(stderr, "[dsv41-tokenizer] JSON parse failed for %s\n", tokenizer_json_path);
        return false;
    }
    impl_->load_from_json(root);
    if (impl_->id_to_token.empty()) {
        fprintf(stderr, "[dsv41-tokenizer] empty vocabulary\n");
        return false;
    }
    return true;
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> out;
    if (!impl_) return out;
    Impl& im = const_cast<Impl&>(*impl_);
    std::string buf;
    size_t i = 0;
    while (i < text.size()) {
        size_t mlen = 0;
        int tid = im.trie_match(text, i, mlen);
        if (tid >= 0) {
            if (!buf.empty()) {
                im.encode_normal(buf, out);
                buf.clear();
            }
            out.push_back(tid);
            i += mlen;
        } else {
            buf.push_back(text[i]);
            ++i;
        }
    }
    if (!buf.empty()) im.encode_normal(buf, out);
    if (add_bos) {
        std::vector<int32_t> with_bos;
        with_bos.reserve(out.size() + 1);
        with_bos.push_back(BOS_TOKEN_ID);
        with_bos.insert(with_bos.end(), out.begin(), out.end());
        return with_bos;
    }
    return out;
}

std::vector<int32_t> BpeTokenizer::encode_chat(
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
            // Unknown role: pass through raw content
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

std::string BpeTokenizer::decode_token(int32_t token_id) const {
    if (!impl_) return std::string();
    const Impl& im = *impl_;
    if (token_id < 0 || (size_t)token_id >= im.id_to_token.size()) return std::string();
    return Impl::decode_bytes(im.id_to_token[(size_t)token_id], im.cp_to_byte);
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    if (!impl_) return out;
    const Impl& im = *impl_;
    for (int32_t id : ids) {
        if (id < 0 || (size_t)id >= im.id_to_token.size()) continue;
        out += Impl::decode_bytes(im.id_to_token[(size_t)id], im.cp_to_byte);
    }
    return out;
}

int BpeTokenizer::vocab_size() const {
    return impl_ ? (impl_->max_vocab_id + 1) : 0;
}

// ============================================================================
// HTTP / OpenAI-compatible server
// ============================================================================
namespace {

static std::atomic<bool> g_http_stop{false};

static void http_signal_handler(int) { g_http_stop.store(true); }

static long long unix_time_now() {
    return (long long)std::time(nullptr);
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (int)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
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
        if (n == 0) break;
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
    double prefill_tok_s = m.prefill_ms > 1e-6 ? (m.prompt_tokens * 1000.0 / m.prefill_ms) : 0.0;
    double decode_tok_s = m.decode_ms > 1e-6 ? (m.output_tokens * 1000.0 / m.decode_ms) : 0.0;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "\"timings\":{\"prefill_ms\":%.3f,\"decode_ms\":%.3f,"
                  "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,"
                  "\"draft_steps\":%d,\"accepted_tokens\":%d,\"sam_hits\":%d,"
                  "\"drafted_tokens\":%d,\"verify_ms\":%.3f,\"draft_ms\":%.3f}",
                  m.prefill_ms, m.decode_ms, prefill_tok_s, decode_tok_s,
                  m.decode_rounds, m.accepted_tokens, m.sam_hits,
                  m.drafted_tokens, m.verify_ms, m.draft_ms);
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
    if (ctx.chat) {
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
        obj += "},";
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
    if (ctx->pending.empty()) {
        // Flush header-only event with role for chat before first content? Keep chunked with content.
    }
    ctx->pending += ctx->tok->decode_token(token_id);
    size_t good = valid_utf8_prefix(ctx->pending);
    if (good > 0) {
        std::string text = ctx->pending.substr(0, good);
        ctx->pending.erase(0, good);
        sse_emit_chunk(*ctx, text, nullptr, nullptr);
    }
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
        tv.tv_sec = 60;
        tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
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

        if (req.method == "POST" &&
            (req.path == "/v1/completions" || req.path == "/v1/chat/completions")) {
            bool is_chat = (req.path == "/v1/chat/completions");
            JVal root;
            JsonParser jp(req.body.data(), req.body.size());
            if (!jp.parse(root) || root.type != JVal::OBJ) {
                send_json(cfd, 400, "Bad Request",
                          "{\"error\":{\"message\":\"invalid JSON body\",\"type\":\"invalid_request_error\"}}");
                ::close(cfd);
                continue;
            }
            std::string model = root.str_or("model", model_name);
            GenerationParams gp;
            gp.max_tokens = (int)root.num_or("max_tokens", root.num_or("max_completion_tokens", 256.0));
            if (gp.max_tokens < 0) gp.max_tokens = 0;
            if (gp.max_tokens > 32768) gp.max_tokens = 32768;
            gp.temperature = (float)root.num_or("temperature", 0.0);
            bool stream = root.bool_or("stream", false);
            bool spec_default = root.bool_or("speculative", true);
            gp.use_dspark = root.bool_or("use_dspark", spec_default);
            gp.use_dual_sam = root.bool_or("use_dual_sam", spec_default);
            gp.confidence_threshold = (float)root.num_or("confidence_threshold", 0.35);
            gp.min_draft = (int)root.num_or("min_draft", 1);
            gp.max_draft = (int)root.num_or("max_draft", 12);
            if (gp.max_draft < 0) gp.max_draft = 0;
            if (gp.max_draft > 15) gp.max_draft = 15;
            if (gp.min_draft < 0) gp.min_draft = 0;
            gp.ignore_eos = root.bool_or("ignore_eos", false);
            gp.eos_token_id = (int)root.num_or("eos_token_id", (double)EOS_TOKEN_ID);

            std::vector<int32_t> prompt_ids;
            bool prompt_ok = false;
            if (is_chat) {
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
                    prompt_ok = !prompt_ids.empty();
                }
            } else {
                const JVal* pj = root.find("prompt");
                std::string prompt;
                if (pj) {
                    if (pj->type == JVal::STR) prompt = pj->str;
                    else if (pj->type == JVal::ARR && !pj->arr.empty() && pj->arr[0].type == JVal::STR)
                        prompt = pj->arr[0].str;
                }
                bool add_bos = root.bool_or("add_bos", false);
                prompt_ids = tokenizer.encode(prompt, add_bos);
                prompt_ok = !prompt_ids.empty();
            }
            if (!prompt_ok) {
                send_json(cfd, 400, "Bad Request",
                          "{\"error\":{\"message\":\"empty or invalid prompt/messages\",\"type\":\"invalid_request_error\"}}");
                ::close(cfd);
                continue;
            }
            if (engine.max_seq_len() > 0 && (int)prompt_ids.size() >= engine.max_seq_len()) {
                // Without this check generate() refuses the prompt and the client gets an empty 200.
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "{\"error\":{\"message\":\"prompt is %zu tokens; this server's limit is %d tokens "
                              "including the reply (start the server with a larger --max-seq-len)\","
                              "\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
                              prompt_ids.size(), engine.max_seq_len());
                send_json(cfd, 400, "Bad Request", msg);
                ::close(cfd);
                continue;
            }

            long long created = unix_time_now();
            std::string id;
            {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%s-%lld-%d", is_chat ? "chatcmpl" : "cmpl",
                              created, (int)(::getpid() & 0xffff));
                id = buf;
            }

            std::vector<int32_t> out_ids;
            GenerationMetrics metrics;

            if (stream) {
                send_sse_headers(cfd);
                SseContext ctx;
                ctx.fd = cfd;
                ctx.chat = is_chat;
                ctx.id = id;
                ctx.model = model;
                ctx.created = created;
                ctx.tok = &tokenizer;
                engine.generate(prompt_ids, gp, &out_ids, &metrics, sse_on_token, &ctx);
                if (!ctx.pending.empty() && ctx.ok) {
                    sse_emit_chunk(ctx, ctx.pending, nullptr, nullptr);
                    ctx.pending.clear();
                }
                // Ensure at least one chunk exists so role delta is emitted for chat
                if (!ctx.ok) {
                    // client disconnected
                } else {
                    const char* finish = (metrics.output_tokens >= gp.max_tokens &&
                                          gp.max_tokens > 0) ? "length" : "stop";
                    if (!ctx.got_first && is_chat) {
                        sse_emit_chunk(ctx, "", nullptr, nullptr);
                    }
                    // Final chunk (emit finish_reason and usage/timings)
                    {
                        // Reuse final chunk builder with empty text
                        std::string obj;
                        obj += "data: {\"id\":\"";
                        obj += json_escape(ctx.id);
                        obj += "\",\"object\":\"";
                        obj += ctx.chat ? "chat.completion.chunk" : "text_completion";
                        obj += "\",\"created\":";
                        obj += std::to_string(ctx.created);
                        obj += ",\"model\":\"";
                        obj += json_escape(ctx.model);
                        obj += "\",\"choices\":[{";
                        if (ctx.chat) {
                            obj += "\"index\":0,\"delta\":{},\"finish_reason\":\"";
                        } else {
                            obj += "\"index\":0,\"text\":\"\",\"finish_reason\":\"";
                        }
                        obj += finish;
                        obj += "\"}],\"usage\":{\"prompt_tokens\":";
                        obj += std::to_string(metrics.prompt_tokens);
                        obj += ",\"completion_tokens\":";
                        obj += std::to_string(metrics.output_tokens);
                        obj += ",\"total_tokens\":";
                        obj += std::to_string(metrics.prompt_tokens + metrics.output_tokens);
                        obj += "},";
                        obj += timings_json(metrics);
                        obj += "}\n\n";
                        ctx.ok = send_str(cfd, obj);
                    }
                    send_str(cfd, "data: [DONE]\n\n");
                }
            } else {
                engine.generate(prompt_ids, gp, &out_ids, &metrics, nullptr, nullptr);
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
                    body += "\",\"finish_reason\":\"";
                }
                body += finish;
                body += "\"}],\"usage\":{\"prompt_tokens\":";
                body += std::to_string(metrics.prompt_tokens);
                body += ",\"completion_tokens\":";
                body += std::to_string(metrics.output_tokens);
                body += ",\"total_tokens\":";
                body += std::to_string(metrics.prompt_tokens + metrics.output_tokens);
                body += "},";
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

    ::close(listen_fd);
    return 0;
}

} // namespace aldrise_dsv41
