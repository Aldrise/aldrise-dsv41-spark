#pragma once
// Wave 29: MTP safetensors overlay helpers (key matching + BF16->FP8 block-32).
// Pure host C++17, shared by weight_loader_tp3.cpp and the B15 unit test.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace aldrise_dsv41::mtp_overlay {

inline bool is_mtp_key(const std::string& key) {
    return key.size() > 4 && key.compare(0, 4, "mtp.") == 0;
}

// Exact UE8M0 pow2-ceil encoding of amax/448 used by the stock 1214 exporter.
inline uint8_t scale_ue8m0_for_amax(float amax) {
    float s = std::fmax(amax, 1.0e-4f) / 448.0f;
    s = std::fmin(std::fmax(s, std::ldexp(1.0f, -126)), std::ldexp(1.0f, 127));
    uint32_t bits = 0;
    std::memcpy(&bits, &s, 4);
    int exp = int((bits >> 23) & 0xffu);
    if ((bits & 0x7fffffu) != 0u) ++exp;
    if (exp < 0) exp = 0;
    if (exp > 254) exp = 254;
    return static_cast<uint8_t>(exp);
}

inline float ue8m0_to_float(uint8_t e) {
    uint32_t bits = (uint32_t(e)) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Round-to-nearest-even float -> E4M3FN byte, saturating at +-448.
inline uint8_t float_to_e4m3fn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 24) & 0x80u;
    uint32_t ab = u & 0x7fffffffu;
    if (ab >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);
    uint32_t exp = (ab >> 23) & 0xffu;
    if (exp == 0u) return static_cast<uint8_t>(sign);
    int unb = int(exp) - 127;
    if (unb >= -6) {
        int ef = unb + 7;
        uint32_t m = (ab >> 20) & 7u;
        uint32_t rem = ab & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {
            ++m;
            if (m == 8u) { m = 0u; ++ef; }
        }
        if (ef > 15 || (ef == 15 && m == 7u)) return static_cast<uint8_t>(sign | 0x7eu);
        uint32_t code = (uint32_t(ef) << 3) | m;
        if (code > 0x7eu) code = 0x7eu;
        return static_cast<uint8_t>(sign | code);
    }
    if (unb < -10) return static_cast<uint8_t>(sign);
    float ax = 0.0f;
    std::memcpy(&ax, &ab, 4);
    float scaled = ax * 512.0f;
    float fl = std::floor(scaled);
    float frac = scaled - fl;
    int m = int(fl);
    if (frac > 0.5f || (frac == 0.5f && (m & 1))) ++m;
    if (m <= 0) return static_cast<uint8_t>(sign);
    if (m > 7) m = 8;
    return static_cast<uint8_t>(sign | uint32_t(m));
}

inline float bf16_to_float(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Quantize row-major BF16 [rows, cols] into stock Fp8Block32Mat format:
// weight [rows, cols] E4M3FN, scale [rows/32, cols/32] UE8M0 (32x32 blocks).
// rows/cols must be multiples of 32 (all MTP projections are).
inline bool bf16_to_fp8_block32(const uint16_t* src, int rows, int cols,
                                uint8_t* dst_w, uint8_t* dst_s) {
    if (!src || !dst_w || !dst_s || rows <= 0 || cols <= 0 ||
        (rows & 31) || (cols & 31)) return false;
    const int rb = rows / 32;
    const int cb = cols / 32;
    for (int br = 0; br < rb; ++br) {
        for (int bc = 0; bc < cb; ++bc) {
            float amax = 0.0f;
            for (int r = 0; r < 32; ++r) {
                const uint16_t* row = src + size_t(br * 32 + r) * size_t(cols) + bc * 32;
                for (int c = 0; c < 32; ++c)
                    amax = std::fmax(amax, std::fabs(bf16_to_float(row[c])));
            }
            const uint8_t su = scale_ue8m0_for_amax(amax);
            const float sf = ue8m0_to_float(su);
            const float inv = 1.0f / sf;
            dst_s[size_t(br) * size_t(cb) + bc] = su;
            for (int r = 0; r < 32; ++r) {
                const uint16_t* srow = src + size_t(br * 32 + r) * size_t(cols) + bc * 32;
                uint8_t* drow = dst_w + size_t(br * 32 + r) * size_t(cols) + bc * 32;
                for (int c = 0; c < 32; ++c) {
                    float q = bf16_to_float(srow[c]) * inv;
                    q = std::fmin(std::fmax(q, -448.0f), 448.0f);
                    drow[c] = float_to_e4m3fn(q);
                }
            }
        }
    }
    return true;
}

inline float e4m3fn_to_float(uint8_t code, uint8_t scale_ue8m0) {
    const uint32_t sign = (uint32_t(code) & 0x80u) ? 0x80000000u : 0u;
    const uint32_t exp = (code >> 3) & 0xfu;
    const uint32_t man = code & 0x7u;
    float v = 0.0f;
    if (exp == 0u) {
        v = std::ldexp(float(man), -9);
    } else if (exp == 15u && man == 7u) {
        v = 448.0f;
    } else {
        v = std::ldexp(1.0f + float(man) / 8.0f, int(exp) - 7);
    }
    if (sign) v = -v;
    return v * ue8m0_to_float(scale_ue8m0);
}

} // namespace aldrise_dsv41::mtp_overlay
