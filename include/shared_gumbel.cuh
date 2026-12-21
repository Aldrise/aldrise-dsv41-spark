#pragma once
#include <cmath>
#include <cuda_runtime.h>
#include <stdint.h>
namespace aldrise_dsv41 {
namespace coupled {
// Philox4x32-10. Each generated position has a fresh noise vector, shared
// by all candidates at that depth, independent of batch width and TP layout.
__device__ __forceinline__ uint4 philox(uint64_t key,unsigned pos,unsigned id) {
    uint4 c=make_uint4(id,pos,0,0);
    unsigned x=unsigned(key),y=unsigned(key>>32);
    #pragma unroll
    for(int i=0;i<10;i++) {
        constexpr unsigned a=0xD2511F53u,b=0xCD9E8D57u;
        c=make_uint4(__umulhi(b,c.z)^c.y^x,b*c.z,__umulhi(a,c.x)^c.w^y,a*c.x);
        x+=0x9E3779B9u;y+=0xBB67AE85u;
    }
    return c;
}
__device__ __forceinline__ double noise(uint64_t key,unsigned pos,unsigned id) {
    uint4 r=philox(key,pos,id);
    auto word=(uint64_t(r.x)<<21)|(r.y>>11);
    const double u=double(word ? word : 1ull)*0x1p-53;
    return -log(-log(u));
}
// Host mirror of Philox4x32-10 + FP64 Gumbel noise (0-ULP identical to noise()).
inline double noise_host(uint64_t key, unsigned pos, unsigned id) {
    uint32_t c0 = id, c1 = pos, c2 = 0u, c3 = 0u;
    uint32_t x = uint32_t(key), y = uint32_t(key >> 32);
    for (int i = 0; i < 10; ++i) {
        constexpr uint32_t a = 0xD2511F53u, b = 0xCD9E8D57u;
        const uint32_t hi_b = uint32_t((uint64_t(b) * uint64_t(c2)) >> 32);
        const uint32_t hi_a = uint32_t((uint64_t(a) * uint64_t(c0)) >> 32);
        const uint32_t n0 = hi_b ^ c1 ^ x;
        const uint32_t n1 = b * c2;
        const uint32_t n2 = hi_a ^ c3 ^ y;
        const uint32_t n3 = a * c0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        x += 0x9E3779B9u; y += 0xBB67AE85u;
    }
    const uint64_t word = (uint64_t(c0) << 21) | (uint64_t(c1) >> 11);
    const double u = double(word ? word : 1ull) * 0x1p-53;
    return -std::log(-std::log(u));
}
// Wave 62.5: fast FP32 Gumbel noise for the drafter only (zero FP64 ops on
// 99.994% of inputs; target verifier still uses exact FP64 noise() above).
__device__ __forceinline__ float noise_f32(uint64_t key,unsigned pos,unsigned id) {
    uint4 r=philox(key,pos,id);
    uint64_t word=(uint64_t(r.x)<<21)|(r.y>>11);
    if (!word) word = 1ull;
    if (word < (1ull << 33) || word > ((1ull << 53) - (1ull << 39))) {
        const double u = double(word) * 0x1p-53;
        return float(-log(-log(u)));
    }
    const float uf = __uint2float_rn(unsigned(word >> 29)) * 0x1p-24f;
    return -__logf(-__logf(uf));
}
// Wave 62.5: mathematically certified upper bound >= noise(key, pos, id) for
// 0-ULP exact HeadScreen pruning at T > 0. For u in [2^-20, 1 - 2^-14],
// |g(u_f32) - g(u_f64)| < 0.001, so +0.01f is a >10x outward certificate.
__device__ __forceinline__ float noise_f32_hi(uint64_t key,unsigned pos,unsigned id) {
    uint4 r=philox(key,pos,id);
    uint64_t word=(uint64_t(r.x)<<21)|(r.y>>11);
    if (!word) word = 1ull;
    if (word < (1ull << 33) || word > ((1ull << 53) - (1ull << 39))) {
        const double g = -log(-log(double(word) * 0x1p-53));
        return __double2float_ru(g);
    }
    const float uf = __uint2float_rn(unsigned(word >> 29)) * 0x1p-24f;
    return __fadd_ru(-__logf(-__logf(uf)), 0.01f);
}
}
}
