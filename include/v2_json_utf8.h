#pragma once
// ============================================================================
// Wave 35: UTF-8 safe JSON string escaping.
// Some tokenizers emit raw bytes (e.g. a single byte of a multi-byte UTF-8
// sequence) via decode_token(). json_escape() passes bytes >= 0x80 through
// unchanged, so incomplete sequences produce invalid UTF-8 JSON. This helper
// validates UTF-8 sequences and replaces every invalid/lone byte >= 0x80
// with the JSON escape \uFFFD, guaranteeing valid UTF-8 output.
// ============================================================================
#include <cstdio>
#include <string>

namespace aldrise_dsv41 {

inline std::string json_escape_utf8_safe(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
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
                        std::snprintf(buf, sizeof(buf), "\\u%04x", int(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
            ++i;
            continue;
        }
        // Validate multi-byte UTF-8 sequences (RFC 3629).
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

} // namespace aldrise_dsv41
