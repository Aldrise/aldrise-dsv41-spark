#pragma once
// ALDRISE DSV41 V2: Load-time FP8 -> MXFP4 dense decode weights (DSV41_DEC_FP4=1).
// Converts only middle layers L = skip .. NUM_LAYERS - 2 (default skip=2),
// strictly protecting L0, L1 and the last layer L39 as pure FP8.
//
// Formats:
//   weight [rows, cols/2] E2M1 packed nibbles (low nibble = even K)
//   layout 0: scale [rows, cols/32] UE8M0 block-32 (standard MXFP4), row-major
//   layout 1 (decode default): tiled [row/16][k/64][16][64 B] with the same
//     E2M1 nibbles and FP16 block-32 scales (1.833x vs FP8; needed to clear
//     the >=0.994 cosine gate on every tested shape/M; see REPORT.md).
// Decode GEMV (M <= 16) uses Blackwell native cvt.rn.f16x2.e2m1x2 weight
// dequant + FP16 SMEM-staged (production-FP8-grid-snapped) activations and
// fma.rn.f16x2 block dot products accumulated in FP32.
#include "dsv41_aldrise.cuh"
#include <cuda_fp16.h>
#include <type_traits>
#include "v2_packed_cache.h"

namespace v2_dec_fp4 {
using byte = uint8_t;
using BF = __nv_bfloat16;

#define V2_DEC_D __device__ __forceinline__

// Wave 22-B: single-use decode weights stream through L2 with evict_first so
// KV/ring/compressed/index state and activations stay L2-resident (24 MiB GB10).
V2_DEC_D uint4 v22_ld_stream_v4(const void* p) {
    return __ldcs(reinterpret_cast<const uint4*>(p));
}
V2_DEC_D uint16_t v22_ld_stream_u16(const void* p) {
    return __ldcs(reinterpret_cast<const uint16_t*>(p));
}

// ---------------- layer policy (L0, L1, L39 strictly protected) ----------------
inline int dec_fp4_skip() {
    const char* v = std::getenv("DSV41_DEC_FP4_SKIP");
    if (!v || !v[0]) v = std::getenv("DSV41_W50_DEC_FP4_SKIP");
    int s = (v && v[0]) ? std::atoi(v) : 2;
    if (s < 2) s = 2;
    return s;
}
inline bool dec_fp4_env_native() {
    const char* a = std::getenv("DSV41_DEC_FP4");
    if (a && a[0] == '1' && !a[1]) return true;
    const char* b = std::getenv("DSV41_FP4_MODE");
    return b && b[0] == '1' && !b[1];
}
inline bool dec_fp4_enabled() {
    if (dec_fp4_env_native()) return true;
    const char* c = std::getenv("DSV41_W50_DEC_FP4");
    return c && c[0] == '1' && !c[1];
}
// Convert layer iff skip <= layer <= num_layers-2. Default skip=2 protects
// L0/L1; num_layers-2=38 excludes L39 on the 40-layer target.
inline bool dec_fp4_layer_allowed(int layer, int num_layers = aldrise_dsv41::NUM_LAYERS) {
    if (layer < 0 || layer >= num_layers) return false;
    const int skip = dec_fp4_skip();
    return layer >= skip && layer <= num_layers - 2;
}
inline bool dec_fp4_layer_active(int layer, int num_layers = aldrise_dsv41::NUM_LAYERS) {
    return dec_fp4_enabled() && dec_fp4_layer_allowed(layer, num_layers);
}

// ---------------- MXFP4 matrix view ----------------
struct Mxfp4DecMat {
    byte* weight = nullptr; // [rows, cols/2] E2M1, low nibble = even K
    byte* scale  = nullptr; // [rows, cols/32] UE8M0 per-row block-32
    int rows = 0, cols = 0;
    int ld = 0;        // weight row pitch bytes (0 => cols/2)
    int ld_scale = 0;  // scale row pitch bytes (0 => cols/32)
    int layout = 0;    // 0: row-major [rows,cols/2]/[rows,cols/32]; 1: tensor-tiled [row/16][k/64][16][32B]
};
inline void free_mxfp4_dec_mat(Mxfp4DecMat& m) {
    if (m.weight) cudaFree(m.weight);
    if (m.scale) cudaFree(m.scale);
    m = Mxfp4DecMat{};
}

// ---------------- FP8 -> MXFP4 helpers ----------------
V2_DEC_D uint8_t ue8m0_ceil(float amax, float inv_max) {
    float s = fmaxf(amax, 1e-30f) * inv_max;
    uint32_t bits = __float_as_uint(s);
    int e = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return uint8_t(e);
}
V2_DEC_D float ue8m0_to_f(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(e) << 23);
}
V2_DEC_D uint8_t e2m1_code(float v) {
    float av = fabsf(v);
    int m = av < 0.25f ? 0 : av < 0.75f ? 1 : av < 1.25f ? 2 : av < 1.75f ? 3
          : av < 2.5f ? 4 : av < 3.5f ? 5 : av < 5.0f ? 6 : 7;
    int sign = (__float_as_uint(v) >> 31) ? 8 : 0;
    return uint8_t(sign | m);
}
V2_DEC_D float e2m1_to_float(uint8_t c) {
    const float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float v = lut[c & 7];
    return (c & 8) ? -v : v;
}

// Load-time converter: FP8 E4M3 [rows, cols] (row pitch ld) + UE8M0 block-32x32
// scales [ceil(rows/32), ceil(cols/32)] (pitch ld_scale) -> E2M1 packed
// [rows, cols/2] + per-row UE8M0 [rows, cols/32]. Picks the lower-MSE of
// exp(ceil(log2(amax/6))) and exp-1 per 32-element block.
static __global__ void k_fp8_to_mxfp4_dec(const byte* __restrict__ fp8, const byte* __restrict__ sc,
                                   byte* __restrict__ packed, byte* __restrict__ mxs,
                                   int rows, int cols, int ld, int ld_scale, int layout) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kb = blockIdx.x;
    const int row = blockIdx.y * 4 + warp;
    if (row >= rows || kb >= (cols >> 5)) return;
    const int nb = cols >> 5;
    const uint8_t orig_e = sc[(size_t)(row >> 5) * ld_scale + kb];
    const float orig_s = ue8m0_to_f(orig_e);
    const size_t woff = (size_t)row * ld + (size_t)kb * 32 + lane;
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(fp8[woff], __NV_E4M3);
    const float val = __half2float(*reinterpret_cast<const __half*>(&hr)) * orig_s;
    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    uint8_t code;
    if (layout == 1) {
        // Tiled tensor-core layout: optimal continuous block scale stored as FP16.
        const float base = fmaxf(amax, 1e-30f);
        float best_s = base * (1.f / 6.f), best_err = 1.e30f;
#pragma unroll 1
        for (int t = 0; t < 32; ++t) {
            const float s = base * (0.04f + 0.34f * (float(t) / 31.f));
            const uint8_t c = e2m1_code(__fdiv_rn(val, s));
            const float q = e2m1_to_float(c) * s;
            float err = (val - q) * (val - q);
#pragma unroll
            for (int off = 16; off; off >>= 1) err += __shfl_xor_sync(0xffffffffu, err, off);
            if (err < best_err) { best_err = err; best_s = s; }
        }
        const __half hs = __float2half_rn(fminf(best_s, 65504.f));
        const float sh = __half2float(hs);
        code = e2m1_code(__fdiv_rn(val, sh));
        const uint8_t other = uint8_t(__shfl_down_sync(0xffffffffu, code, 1));
        const byte packed_byte = uint8_t(code | (other << 4));
        const int c = kb >> 1, ci = kb & 1;
        const int nchunks = cols >> 6;
        const size_t chunk = ((size_t)(row >> 4) * nchunks + c);
        if ((lane & 1) == 0) {
            const int j = lane >> 1;
            packed[chunk * 512 + (size_t)(row & 15) * 32 + ci * 16 + j] = packed_byte;
        }
        if (lane == 0) {
            const size_t soff = chunk * 64 + (size_t)(row & 15) * 4 + ci * 2;
            *reinterpret_cast<__half*>(mxs + soff) = hs;
        }
        return;
    }
    const uint8_t e_hi = ue8m0_ceil(amax, 1.f / 6.f);
    uint8_t best_e = e_hi;
    float best_err = 1.e30f;
#pragma unroll
    for (int de = -4; de <= 1; ++de) {
        int ei = int(e_hi) + de;
        if (ei < 0) ei = 0;
        if (ei > 254) ei = 254;
        const float s = ue8m0_to_f(uint8_t(ei));
        const uint8_t c = e2m1_code(__fdiv_rn(val, s));
        float err = val - e2m1_to_float(c) * s;
        err *= err;
#pragma unroll
        for (int off = 16; off; off >>= 1) err += __shfl_xor_sync(0xffffffffu, err, off);
        if (err < best_err) { best_err = err; best_e = uint8_t(ei); }
    }
    const float best_s = ue8m0_to_f(best_e);
    code = e2m1_code(__fdiv_rn(val, best_s));
    const uint8_t other = uint8_t(__shfl_down_sync(0xffffffffu, code, 1));
    const byte packed_byte = uint8_t(code | (other << 4));
    if ((lane & 1) == 0) {
        const int j = lane >> 1;
        packed[(size_t)row * (cols >> 1) + (size_t)kb * 16 + j] = packed_byte;
    }
    if (lane == 0) mxs[(size_t)row * nb + kb] = best_e;
}
inline cudaError_t convert_fp8_to_mxfp4_dec(const aldrise_dsv41::Fp8Block32Mat& src,
                                            Mxfp4DecMat& dst, cudaStream_t s = 0, int layout = 0,
                                            const char* pc_name = nullptr) {
    if (!src.weight || !src.scale || src.rows <= 0 || src.cols <= 0 || (src.cols & 31) || (src.rows & 31))
        return cudaErrorInvalidValue;
    if (layout != 0 && layout != 1) return cudaErrorInvalidValue;
    if (layout == 1 && ((src.rows & 15) || (src.cols & 63))) return cudaErrorInvalidValue;
    dst = Mxfp4DecMat{};
    const int ld = src.ld ? src.ld : src.cols;
    const int lds = src.ld_scale ? src.ld_scale : ((src.cols + 31) / 32);
    const size_t wb = (size_t)src.rows * (src.cols / 2);
    const size_t sb = (size_t)src.rows * (src.cols / 32) * (layout == 1 ? 2u : 1u);
    if (cudaMalloc(&dst.weight, wb) != cudaSuccess) return cudaErrorMemoryAllocation;
    if (cudaMalloc(&dst.scale, sb) != cudaSuccess) {
        cudaFree(dst.weight); dst = Mxfp4DecMat{};
        return cudaErrorMemoryAllocation;
    }
    dst.rows = src.rows;
    dst.cols = src.cols;
    dst.ld = src.cols / 2;
    dst.ld_scale = src.cols / 32;
    dst.layout = layout;
    if (pc_name && aldrise_dsv41::v2pc::load_mode()) {
        char nw[128], ns[128];
        std::snprintf(nw, sizeof(nw), "%s.w", pc_name);
        std::snprintf(ns, sizeof(ns), "%s.s", pc_name);
        size_t bw_c = 0, bs_c = 0;
        if (aldrise_dsv41::v2pc::cached_region_size(nw, &bw_c) && bw_c == wb &&
            aldrise_dsv41::v2pc::cached_region_size(ns, &bs_c) && bs_c == sb &&
            aldrise_dsv41::v2pc::restore_device_region(nw, dst.weight, wb) &&
            aldrise_dsv41::v2pc::restore_device_region(ns, dst.scale, sb)) {
            return cudaSuccess;
        }
        // Fallback: recompute derived FP4 view on GPU without poisoning v2pc::err_.
    }
    dim3 grid(src.cols / 32, (src.rows + 3) / 4);
    k_fp8_to_mxfp4_dec<<<grid, 128, 0, s>>>(src.weight, src.scale, dst.weight, dst.scale,
                                            src.rows, src.cols, ld, lds, layout);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { free_mxfp4_dec_mat(dst); return e; }
    if (pc_name && aldrise_dsv41::v2pc::record_mode()) {
        char nw[128], ns[128];
        std::snprintf(nw, sizeof(nw), "%s.w", pc_name);
        std::snprintf(ns, sizeof(ns), "%s.s", pc_name);
        aldrise_dsv41::v2pc::record_device_region(nw, dst.weight, wb);
        aldrise_dsv41::v2pc::record_device_region(ns, dst.scale, sb);
    }
    return cudaSuccess;
}

// ---------------- activation quantization (matches production quantize_act) ----------------
constexpr float kXPreScale = 1.0f;
constexpr float kXPostScale = 1.0f;
static __global__ void k_dec_quant_act_half(const BF* __restrict__ x, __half* __restrict__ xh,
                                     int M, int K, float pre_scale) {
    const int ng = K >> 5;
    const long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= (long long)M * ng) return;
    const int lane = threadIdx.x & 31;
    const int row = int(wg / ng), kb = int(wg % ng);
    const float val = __bfloat162float(x[(size_t)row * K + kb * 32 + lane]);
    float amax = fabsf(val);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t ue = ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const float inv = 1.0f / ue8m0_to_f(ue);
    const float qv = fminf(fmaxf(val * inv, -448.f), 448.f);
    const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    const __half h = __half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
    const float deq = __half2float(h) * ue8m0_to_f(ue);
    xh[(size_t)row * K + kb * 32 + lane] = __float2half_rn(deq * pre_scale);
}
inline cudaError_t quantize_act_to_half(const BF* x, __half* xh, int M, int K, cudaStream_t s = 0) {
    if (!x || !xh || M <= 0 || K <= 0 || (K & 31)) return cudaErrorInvalidValue;
    const long long total_warps = (long long)M * (K >> 5);
    const int blocks = int((total_warps + 7) / 8);
    k_dec_quant_act_half<<<blocks, 256, 0, s>>>(x, xh, M, K, kXPreScale);
    return cudaGetLastError();
}

// Production-identical FP8 activation quantization (E4M3 + UE8M0 block-32).
static __global__ void k_dec_quant_act_fp8(const BF* __restrict__ x, byte* __restrict__ xf,
                                    byte* __restrict__ xs, int M, int K) {
    const int ng = K >> 5;
    const long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= (long long)M * ng) return;
    const int lane = threadIdx.x & 31;
    const int row = int(wg / ng), kb = int(wg % ng);
    const float val = __bfloat162float(x[(size_t)row * K + kb * 32 + lane]);
    float amax = fabsf(val);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t ue = ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const float inv = 1.0f / ue8m0_to_f(ue);
    const float qv = fminf(fmaxf(val * inv, -448.f), 448.f);
    xf[(size_t)row * K + kb * 32 + lane] =
        (byte)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) xs[(size_t)row * ng + kb] = ue;
}
inline cudaError_t quantize_act_to_fp8(const BF* x, byte* xf, byte* xs, int M, int K,
                                       cudaStream_t s = 0) {
    if (!x || !xf || !xs || M <= 0 || K <= 0 || (K & 31)) return cudaErrorInvalidValue;
    const long long total_warps = (long long)M * (K >> 5);
    const int blocks = int((total_warps + 7) / 8);
    k_dec_quant_act_fp8<<<blocks, 256, 0, s>>>(x, xf, xs, M, K);
    return cudaGetLastError();
}

// ---------------- native FP4 -> f16x2 dequant ----------------
V2_DEC_D uint32_t cvt_fp8x2(uint16_t two) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(two));
    return h;
}
// Wave 12-B fused BF16 activation path: pack two bf16 values -> half2 bits.
// Clamp finite BF16 inputs to FP16 max (+/-65504) so outlier activations never overflow to INF/NaN.
V2_DEC_D uint32_t bf16x2_to_half2_bits(uint32_t two) {
    const float lo = fminf(fmaxf(__uint_as_float((two & 0xffffu) << 16), -65504.f), 65504.f);
    const float hi = fminf(fmaxf(__uint_as_float(two & 0xffff0000u), -65504.f), 65504.f);
    const __half2 h = __floats2half2_rn(lo, hi);
    uint32_t b; memcpy(&b, &h, 4); return b;
}
V2_DEC_D void deq_w32(uint32_t w, uint32_t out[4]) {
    asm volatile(
        "{ .reg .b8 a, b, c, d;\n"
        "  mov.b32 {a, b, c, d}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, a;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, c;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, d; }\n"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]) : "r"(w));
}

// ---------------- decode GEMV (M <= 8 per MC chunk) ----------------
// xh: [M, ldx] half (FP8-grid-snapped activations * kXPreScale)
// w : [rows, wld] E2M1, rows = groups*N, cols = K
// ws: [rows, sld] UE8M0 per-row block-32
// y : [M, ldy] OutT; column offset g*N for group g
template <typename OutT, int WARPS, int RPW, int MC>
__global__ __launch_bounds__(WARPS * 32) void dec_fp4_gemv_kernel(
    const __half* __restrict__ xh, const byte* __restrict__ w, const byte* __restrict__ ws,
    OutT* __restrict__ y, int M, int N, int K, int groups, int ldx, int ldy, int wld, int sld) {
    extern __shared__ __align__(16) __half sx[];
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int g = blockIdx.y;
    const int nb = K >> 5;
    const int m_base = (M <= 8) ? 0 : int(blockIdx.z) * 8;
    const int m_valid = min(MC, M - m_base);
    const int nbase = g * N;
    const int row0 = (int(blockIdx.x) * WARPS + warp) * RPW;
    // Stage x tile [MC, nb] with 34-half (68 B) block pitch, conflict-free 4B LDS.
    const int chunks = MC * nb * 4;
    for (int i = t; i < chunks; i += WARPS * 32) {
        const int ml = i / (nb * 4);
        const int rem = i - ml * (nb * 4);
        const int kb = rem >> 2, q = rem & 3;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (ml < m_valid) {
            const __half* src = xh + (size_t)(m_base + ml) * ldx + (size_t)g * K + kb * 32 + q * 8;
            v = *reinterpret_cast<const uint4*>(src);
        }
        uint32_t* dst = reinterpret_cast<uint32_t*>(sx + ((size_t)ml * nb + kb) * 34 + q * 8);
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncthreads();
    float acc[RPW][MC];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[r][m] = 0.f;
    const int niter = (nb + 31) >> 5;
    for (int it = 0; it < niter; ++it) {
        const int b = lane + it * 32;
        if (b >= nb) continue;
        uint32_t wf[RPW][16];
        float scf[RPW];
        bool rvalid[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int nrow = row0 + r;
            rvalid[r] = (nrow < N);
            if (rvalid[r]) {
                const size_t wrow = (size_t)(nbase + nrow) * wld + (size_t)b * 16;
                const uint4 wv = v22_ld_stream_v4(w + wrow);
                deq_w32(wv.x, &wf[r][0]);
                deq_w32(wv.y, &wf[r][4]);
                deq_w32(wv.z, &wf[r][8]);
                deq_w32(wv.w, &wf[r][12]);
                const uint8_t se = __ldg(ws + (size_t)(nbase + nrow) * sld + b);
                scf[r] = ue8m0_to_f(se) * kXPostScale;
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const __half2* xv = reinterpret_cast<const __half2*>(sx + ((size_t)m * nb + b) * 34);
            uint32_t xr[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) xr[j] = *reinterpret_cast<const uint32_t*>(xv + j);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (rvalid[r]) {
                    __half2 hacc = __float2half2_rn(0.f);
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        __half2 wv = *reinterpret_cast<const __half2*>(&wf[r][j]);
                        __half2 xv2 = *reinterpret_cast<const __half2*>(&xr[j]);
                        hacc = __hfma2(wv, xv2, hacc);
                    }
                    uint32_t bits;
                    memcpy(&bits, &hacc, 4);
                    __half2 hv = *reinterpret_cast<const __half2*>(&bits);
                    float2 f = __half22float2(hv);
                    acc[r][m] = fmaf(f.x + f.y, scf[r], acc[r][m]);
                }
            }
        }
    }
    // warp reduction and store
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int nrow = row0 + r;
        if (nrow >= N) continue;
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0 && m < m_valid) {
                OutT* dst = y + (size_t)(m_base + m) * ldy + nbase + nrow;
                if constexpr (sizeof(OutT) == 4) *reinterpret_cast<float*>(dst) = v;
                else *reinterpret_cast<__nv_bfloat16*>(dst) = __float2bfloat16_rn(v);
            }
        }
    }
}


// ---------------- tensor-core decode GEMV (m16n8k16 f16, FP32 accumulate) ----------------
// Each CTA owns 16 output rows and up to 8 tokens; WARPS warps split K.
// Weights are dequantized with native cvt.rn.f16x2.e2m1x2 into swizzled-free
// padded shared tiles; x is SMEM-staged as f16. Warps reduce FP32 partials
// through shared memory and write the final OutT rows.
V2_DEC_D __half2 as_h2(uint32_t u) { __half2 h; memcpy(&h, &u, 4); return h; }
V2_DEC_D uint32_t hmul2_bits(uint32_t a, __half2 s) {
    __half2 r = __hmul2(as_h2(a), s);
    uint32_t b; memcpy(&b, &r, 4); return b;
}
V2_DEC_D void deq_scale_w32(uint32_t w, __half2 s, uint4& out) {
    uint32_t t[4];
    deq_w32(w, t);
    out.x = hmul2_bits(t[0], s);
    out.y = hmul2_bits(t[1], s);
    out.z = hmul2_bits(t[2], s);
    out.w = hmul2_bits(t[3], s);
}
constexpr int TC_KT = 64;       // elements per staged chunk (4 k16 blocks)
constexpr int TC_STRIDE = 64;   // halfs per shared row (128 B, XOR-swizzled 16B chunks)
constexpr int TC_ABUF = 16 * TC_STRIDE * 2;   // 2048 B
constexpr int TC_XBUF = 8 * TC_STRIDE * 2;    // 1024 B
constexpr int TC_WARP_BUF = TC_ABUF + TC_XBUF;

template <typename OutT, int WARPS, int RT>
__global__ __launch_bounds__(WARPS * 32, (WARPS >= 16 && RT >= 4) ? 1 : 2) void dec_fp4_gemv_tc_kernel(
    const byte* __restrict__ xf, const byte* __restrict__ xs,
    const byte* __restrict__ w, const byte* __restrict__ ws,
    OutT* __restrict__ y, int M, int N, int K, int groups, int ldx, int ldy) {
    extern __shared__ __align__(128) byte smem[];
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int g_lane = lane >> 2, q_lane = lane & 3;
    const int g = blockIdx.y;
    const int nbase = g * N;
    const int row_base = int(blockIdx.x) * 16 * RT;
    const int m_base = int(blockIdx.z) * 8;
    const int m_valid = min(8, M - m_base);
    byte* a_s = smem + warp * TC_WARP_BUF;
    byte* x_s = a_s + TC_ABUF;
    // Zero only the unused token rows once (tokens >= m_valid).
    if (m_valid < 8) {
        constexpr int XROW_U4 = TC_STRIDE * 2 / 16; // 8
        for (int idx = lane; idx < (8 - m_valid) * XROW_U4; idx += 32) {
            const int tok = m_valid + idx / XROW_U4;
            const int ci = idx % XROW_U4;
            *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + ci * 16) = make_uint4(0, 0, 0, 0);
        }
    }
    const int nb16 = K >> 4;
    const int nchunks = (nb16 + 3) >> 2;
    const int nchunks_all = K >> 6;
    float acc[RT][4];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        acc[rt][0] = 0.f; acc[rt][1] = 0.f; acc[rt][2] = 0.f; acc[rt][3] = 0.f;
    }
    const int ldxs = ldx >> 5;
    for (int c = warp; c < nchunks; c += WARPS) {
        const int kb_start = c * 4;
        const int kblocks = min(4, nb16 - kb_start);
        const int kchunk = kblocks * 16;             // 16..64 elements
        // Wave 32: L2 prefetch next K64 chunk of the weight tiles (math unchanged).
        {
            const int c_next = c + WARPS;
            if (c_next < nchunks && (lane & 7) == 0) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    const int nrow0 = row_base + rt * 16;
                    if (nrow0 < N) {
                        const int g16 = (nbase + nrow0) >> 4;
                        const size_t chunk = ((size_t)g16 * nchunks_all + c_next);
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(w + chunk * 512 + (size_t)lane * 16));
                        if (lane == 0)
                            asm volatile("prefetch.global.L2 [%0];" :: "l"(ws + chunk * 64));
                    }
                }
            }
        }
        // Stage FP8 x (16 bytes/lane, one pass for all 8 tokens x K64).
        {
            const int tok = lane >> 2, ci4 = lane & 3;
            if (tok < m_valid && ci4 * 16 < kchunk) {
                const byte* src = xf + (size_t)(m_base + tok) * ldx + (size_t)g * K +
                                  kb_start * 16 + ci4 * 16;
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(src));
                const uint8_t xe = __ldg(xs + (size_t)(m_base + tok) * ldxs + (size_t)g * (K >> 5) +
                                         c * 2 + (ci4 >> 1));
                const __half2 sh2 = __float2half2_rn(ue8m0_to_f(xe));
                uint32_t h[8];
                h[0] = hmul2_bits(cvt_fp8x2(uint16_t(v.x & 0xffff)), sh2);
                h[1] = hmul2_bits(cvt_fp8x2(uint16_t(v.x >> 16)), sh2);
                h[2] = hmul2_bits(cvt_fp8x2(uint16_t(v.y & 0xffff)), sh2);
                h[3] = hmul2_bits(cvt_fp8x2(uint16_t(v.y >> 16)), sh2);
                h[4] = hmul2_bits(cvt_fp8x2(uint16_t(v.z & 0xffff)), sh2);
                h[5] = hmul2_bits(cvt_fp8x2(uint16_t(v.z >> 16)), sh2);
                h[6] = hmul2_bits(cvt_fp8x2(uint16_t(v.w & 0xffff)), sh2);
                h[7] = hmul2_bits(cvt_fp8x2(uint16_t(v.w >> 16)), sh2);
                const uint4 o0 = {h[0], h[1], h[2], h[3]};
                const uint4 o1 = {h[4], h[5], h[6], h[7]};
                const int tb = tok & 7;
                *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2) ^ tb) * 16)) = o0;
                *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2 + 1) ^ tb) * 16)) = o1;
            }
        }
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            const int nrow0 = row_base + rt * 16;
            // Stage 16 weight rows (dequantized + scaled f16) -> A tile.
            {
                const int row = lane >> 1, ci = lane & 1;
                const int nrow = nrow0 + row;
                uint4 v = make_uint4(0, 0, 0, 0);
                __half sh = __float2half_rn(0.f);
                if (nrow < N) {
                    const int g16 = (nbase + nrow0) >> 4;
                    const size_t chunk = ((size_t)g16 * nchunks_all + c);
                    v = v22_ld_stream_v4(w + chunk * 512 + (size_t)lane * 16);
                    uint16_t shb = v22_ld_stream_u16(ws + chunk * 64 + (size_t)lane * 2);
                    memcpy(&sh, &shb, 2);
                }
                const __half2 sh2 = __half2half2(sh);
                uint4 o0, o1, o2, o3;
                deq_scale_w32(v.x, sh2, o0);
                deq_scale_w32(v.y, sh2, o1);
                deq_scale_w32(v.z, sh2, o2);
                deq_scale_w32(v.w, sh2, o3);
                const int rb = row & 7;
                const uint4 oo[4] = {o0, o1, o2, o3};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int lc = ci * 4 + q;
                    *reinterpret_cast<uint4*>(a_s + row * TC_STRIDE * 2 + ((lc ^ rb) * 16)) = oo[q];
                }
            }
            __syncwarp();
            for (int kb = 0; kb < kblocks; ++kb) {
                const int h0 = kb * 2;
                const int arow = lane & 15;
                const int ah = h0 + (lane >> 4);
                const unsigned aaddr = (unsigned)__cvta_generic_to_shared(
                    a_s + arow * TC_STRIDE * 2 + ((ah ^ (arow & 7)) * 16));
                uint4 af;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(af.x), "=r"(af.y), "=r"(af.z), "=r"(af.w) : "r"(aaddr));
                const int brow = lane & 7;
                const int bh = h0 + ((lane >> 3) & 1);
                const unsigned baddr = (unsigned)__cvta_generic_to_shared(
                    x_s + brow * TC_STRIDE * 2 + ((bh ^ (brow & 7)) * 16));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(baddr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[rt][0]), "+f"(acc[rt][1]), "+f"(acc[rt][2]), "+f"(acc[rt][3])
                    : "r"(af.x), "r"(af.y), "r"(af.z), "r"(af.w), "r"(b0), "r"(b1));
            }
            __syncwarp();
        }
    }
    // Reduce FP32 partials across the WARPS K-split warps (reuse A tiles).
    __syncthreads();
    {
        float* rw = reinterpret_cast<float*>(smem + warp * TC_WARP_BUF);
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            float* rwt = rw + rt * 128;
            rwt[g_lane * 8 + 2 * q_lane] = acc[rt][0];
            rwt[g_lane * 8 + 2 * q_lane + 1] = acc[rt][1];
            rwt[(g_lane + 8) * 8 + 2 * q_lane] = acc[rt][2];
            rwt[(g_lane + 8) * 8 + 2 * q_lane + 1] = acc[rt][3];
        }
    }
    __syncthreads();
    const int threads = WARPS * 32;
    for (int idx = t; idx < RT * 128; idx += threads) {
        const int rt = idx >> 7, rem = idx & 127;
        const int row = rem >> 3, tok = rem & 7;
        const int nrow = row_base + rt * 16 + row;
        if (tok >= m_valid || nrow >= N) continue;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w)
            s += reinterpret_cast<const float*>(smem + w * TC_WARP_BUF)[idx];
        OutT* dst = y + (size_t)(m_base + tok) * ldy + nbase + nrow;
        if constexpr (sizeof(OutT) == 4) *reinterpret_cast<float*>(dst) = s;
        else *reinterpret_cast<__nv_bfloat16*>(dst) = __float2bfloat16_rn(s);
    }
}
template <typename OutT, int WARPS, int RT>
inline cudaError_t ensure_tc_attr() {
    static bool done = false;
    if (done) return cudaSuccess;
    const int max_smem = WARPS * TC_WARP_BUF;
    cudaError_t e = cudaFuncSetAttribute(dec_fp4_gemv_tc_kernel<OutT, WARPS, RT>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem);
    if (e == cudaSuccess) done = true;
    return e;
}
// ---------------- Wave 50: single-pass wide M<=48 tensor-core decode GEMV ----------------
// Loads each packed E2M1 weight tile + FP16 scale ONCE per CTA, dequantizes
// into a_s ONCE, then loops over NSLICES 8-row token slices reusing a_s in
// SMEM and keeping per-slice FP32 accumulators acc[sl][rt][4] in registers.
// Same per-(sl, c, kb, w) arithmetic and reduction order as launching the
// original M<=16 kernel in 8/16-row chunks => bit-exact (0 diff), while cutting
// DRAM weight reads by ceil(M/16)x (3x at T=40, 2x at T=28)!
template <typename OutT, int WARPS, int RT, int NSLICES>
__global__ __launch_bounds__(WARPS * 32, (WARPS >= 16 && (RT >= 2 || NSLICES >= 5)) ? 1 : 2)
void dec_fp4_gemv_tc_wide_kernel(
    const byte* __restrict__ xf, const byte* __restrict__ xs,
    const byte* __restrict__ w, const byte* __restrict__ ws,
    OutT* __restrict__ y, int M, int N, int K, int groups, int ldx, int ldy) {
    extern __shared__ __align__(128) byte smem[];
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int g_lane = lane >> 2, q_lane = lane & 3;
    const int g = blockIdx.y;
    const int nbase = g * N;
    const int row_base = int(blockIdx.x) * 16 * RT;
    byte* a_s = smem + warp * TC_WARP_BUF;
    byte* x_s = a_s + TC_ABUF;
    const int nb16 = K >> 4;
    const int nchunks = (nb16 + 3) >> 2;
    const int nchunks_all = K >> 6;
    const int ldxs = ldx >> 5;
    float acc[NSLICES][RT][4];
#pragma unroll
    for (int sl = 0; sl < NSLICES; ++sl) {
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            acc[sl][rt][0] = 0.f; acc[sl][rt][1] = 0.f;
            acc[sl][rt][2] = 0.f; acc[sl][rt][3] = 0.f;
        }
    }
    for (int c = warp; c < nchunks; c += WARPS) {
        const int kb_start = c * 4;
        const int kblocks = min(4, nb16 - kb_start);
        const int kchunk = kblocks * 16;
        {
            const int c_next = c + WARPS;
            if (c_next < nchunks && (lane & 7) == 0) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    const int nrow0 = row_base + rt * 16;
                    if (nrow0 < N) {
                        const int g16 = (nbase + nrow0) >> 4;
                        const size_t chunk = ((size_t)g16 * nchunks_all + c_next);
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(w + chunk * 512 + (size_t)lane * 16));
                        if (lane == 0)
                            asm volatile("prefetch.global.L2 [%0];" :: "l"(ws + chunk * 64));
                    }
                }
            }
        }
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            const int nrow0 = row_base + rt * 16;
            // Stage 16 weight rows ONCE per CTA chunk.
            {
                const int row = lane >> 1, ci = lane & 1;
                const int nrow = nrow0 + row;
                uint4 v = make_uint4(0, 0, 0, 0);
                __half sh = __float2half_rn(0.f);
                if (nrow < N) {
                    const int g16 = (nbase + nrow0) >> 4;
                    const size_t chunk = ((size_t)g16 * nchunks_all + c);
                    v = v22_ld_stream_v4(w + chunk * 512 + (size_t)lane * 16);
                    uint16_t shb = v22_ld_stream_u16(ws + chunk * 64 + (size_t)lane * 2);
                    memcpy(&sh, &shb, 2);
                }
                const __half2 sh2 = __half2half2(sh);
                uint4 o0, o1, o2, o3;
                deq_scale_w32(v.x, sh2, o0);
                deq_scale_w32(v.y, sh2, o1);
                deq_scale_w32(v.z, sh2, o2);
                deq_scale_w32(v.w, sh2, o3);
                const int rb = row & 7;
                const uint4 oo[4] = {o0, o1, o2, o3};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int lc = ci * 4 + q;
                    *reinterpret_cast<uint4*>(a_s + row * TC_STRIDE * 2 + ((lc ^ rb) * 16)) = oo[q];
                }
            }
            __syncwarp();
            // Reuse staged weight tile a_s across all NSLICES 8-row token slices!
#pragma unroll
            for (int sl = 0; sl < NSLICES; ++sl) {
                const int m_base = sl * 8;
                const int m_valid = min(8, M - m_base);
                if (m_valid <= 0) break;
                {
                    const int tok = lane >> 2, ci4 = lane & 3;
                    if (tok < m_valid && ci4 * 16 < kchunk) {
                        const byte* src = xf + (size_t)(m_base + tok) * ldx + (size_t)g * K +
                                          kb_start * 16 + ci4 * 16;
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(src));
                        const uint8_t xe = __ldg(xs + (size_t)(m_base + tok) * ldxs + (size_t)g * (K >> 5) +
                                                 c * 2 + (ci4 >> 1));
                        const __half2 sh2 = __float2half2_rn(ue8m0_to_f(xe));
                        uint32_t h[8];
                        h[0] = hmul2_bits(cvt_fp8x2(uint16_t(v.x & 0xffff)), sh2);
                        h[1] = hmul2_bits(cvt_fp8x2(uint16_t(v.x >> 16)), sh2);
                        h[2] = hmul2_bits(cvt_fp8x2(uint16_t(v.y & 0xffff)), sh2);
                        h[3] = hmul2_bits(cvt_fp8x2(uint16_t(v.y >> 16)), sh2);
                        h[4] = hmul2_bits(cvt_fp8x2(uint16_t(v.z & 0xffff)), sh2);
                        h[5] = hmul2_bits(cvt_fp8x2(uint16_t(v.z >> 16)), sh2);
                        h[6] = hmul2_bits(cvt_fp8x2(uint16_t(v.w & 0xffff)), sh2);
                        h[7] = hmul2_bits(cvt_fp8x2(uint16_t(v.w >> 16)), sh2);
                        const uint4 o0 = {h[0], h[1], h[2], h[3]};
                        const uint4 o1 = {h[4], h[5], h[6], h[7]};
                        const int tb = tok & 7;
                        *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2) ^ tb) * 16)) = o0;
                        *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2 + 1) ^ tb) * 16)) = o1;
                    } else if (tok >= m_valid) {
                        const int tb = tok & 7;
                        const uint4 z = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2) ^ tb) * 16)) = z;
                        *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2 + 1) ^ tb) * 16)) = z;
                    }
                }
                __syncwarp();
                for (int kb = 0; kb < kblocks; ++kb) {
                    const int h0 = kb * 2;
                    const int arow = lane & 15;
                    const int ah = h0 + (lane >> 4);
                    const unsigned aaddr = (unsigned)__cvta_generic_to_shared(
                        a_s + arow * TC_STRIDE * 2 + ((ah ^ (arow & 7)) * 16));
                    uint4 af;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(af.x), "=r"(af.y), "=r"(af.z), "=r"(af.w) : "r"(aaddr));
                    const int brow = lane & 7;
                    const int bh = h0 + ((lane >> 3) & 1);
                    const unsigned baddr = (unsigned)__cvta_generic_to_shared(
                        x_s + brow * TC_STRIDE * 2 + ((bh ^ (brow & 7)) * 16));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b0), "=r"(b1) : "r"(baddr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[sl][rt][0]), "+f"(acc[sl][rt][1]),
                          "+f"(acc[sl][rt][2]), "+f"(acc[sl][rt][3])
                        : "r"(af.x), "r"(af.y), "r"(af.z), "r"(af.w), "r"(b0), "r"(b1));
                }
                __syncwarp();
            }
        }
    }
    const int threads = WARPS * 32;
#pragma unroll
    for (int sl = 0; sl < NSLICES; ++sl) {
        const int m_base = sl * 8;
        const int m_valid = min(8, M - m_base);
        if (m_valid <= 0) break;
        __syncthreads();
        {
            float* rw = reinterpret_cast<float*>(smem + warp * TC_WARP_BUF);
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                float* rwt = rw + rt * 128;
                rwt[g_lane * 8 + 2 * q_lane] = acc[sl][rt][0];
                rwt[g_lane * 8 + 2 * q_lane + 1] = acc[sl][rt][1];
                rwt[(g_lane + 8) * 8 + 2 * q_lane] = acc[sl][rt][2];
                rwt[(g_lane + 8) * 8 + 2 * q_lane + 1] = acc[sl][rt][3];
            }
        }
        __syncthreads();
        for (int idx = t; idx < RT * 128; idx += threads) {
            const int rt = idx >> 7, rem = idx & 127;
            const int row = rem >> 3, tok = rem & 7;
            const int nrow = row_base + rt * 16 + row;
            if (tok >= m_valid || nrow >= N) continue;
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w)
                s += reinterpret_cast<const float*>(smem + w * TC_WARP_BUF)[idx];
            OutT* dst = y + (size_t)(m_base + tok) * ldy + nbase + nrow;
            if constexpr (sizeof(OutT) == 4) *reinterpret_cast<float*>(dst) = s;
            else *reinterpret_cast<__nv_bfloat16*>(dst) = __float2bfloat16_rn(s);
        }
    }
}

template <typename OutT, int WARPS, int RT, int NSLICES>
inline cudaError_t ensure_tc_wide_attr() {
    static bool done = false;
    if (done) return cudaSuccess;
    const int max_smem = WARPS * TC_WARP_BUF;
    cudaError_t e = cudaFuncSetAttribute(dec_fp4_gemv_tc_wide_kernel<OutT, WARPS, RT, NSLICES>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem);
    if (e == cudaSuccess) done = true;
    return e;
}

template <typename OutT, int WARPS, int RT>
inline cudaError_t launch_tc_wide_ns(const Mxfp4DecMat& w, const byte* xf, const byte* xs,
                                     OutT* y, int M, int groups, int ldx, int ldy, cudaStream_t s) {
    if (w.layout != 1) return cudaErrorInvalidValue;
    const int N = w.rows / groups, K = w.cols;
    const int max_smem = WARPS * TC_WARP_BUF;
    const int ns = (M + 7) >> 3;
    dim3 grid((N + 16 * RT - 1) / (16 * RT), groups, 1);
    auto run = [&](auto ns_tag) -> cudaError_t {
        constexpr int NS = decltype(ns_tag)::value;
        cudaError_t attr_err = ensure_tc_wide_attr<OutT, WARPS, RT, NS>();
        if (attr_err != cudaSuccess) return attr_err;
        dec_fp4_gemv_tc_wide_kernel<OutT, WARPS, RT, NS><<<grid, WARPS * 32, max_smem, s>>>(
            xf, xs, w.weight, w.scale, y, M, N, K, groups, ldx, ldy);
        return cudaGetLastError();
    };
    if (ns <= 3) return run(std::integral_constant<int, 3>{});
    if (ns == 4) return run(std::integral_constant<int, 4>{});
    if (ns == 5) return run(std::integral_constant<int, 5>{});
    return run(std::integral_constant<int, 6>{});
}

template <typename OutT, int WARPS, int RT>
inline cudaError_t launch_tc(const Mxfp4DecMat& w, const byte* xf, const byte* xs, OutT* y,
                             int M, int groups, int ldx, int ldy, cudaStream_t s) {
    if (M > 16) {
        if constexpr (RT > 2) return launch_tc_wide_ns<OutT, WARPS, 2>(w, xf, xs, y, M, groups, ldx, ldy, s);
        else return launch_tc_wide_ns<OutT, WARPS, RT>(w, xf, xs, y, M, groups, ldx, ldy, s);
    }
    if (w.layout != 1) return cudaErrorInvalidValue;
    const int N = w.rows / groups, K = w.cols;
    const int max_smem = WARPS * TC_WARP_BUF;
    cudaError_t attr_err = ensure_tc_attr<OutT, WARPS, RT>();
    if (attr_err != cudaSuccess) return attr_err;
    dim3 grid((N + 16 * RT - 1) / (16 * RT), groups, (M + 7) / 8);
    dec_fp4_gemv_tc_kernel<OutT, WARPS, RT><<<grid, WARPS * 32, max_smem, s>>>(
        xf, xs, w.weight, w.scale, y, M, N, K, groups, ldx, ldy);
    return cudaGetLastError();
}

// ---------------- Wave 12-B fused BF16-activation tensor-core decode GEMV ----------------
// Reads BF16 x directly and stages f16 in swizzled SMEM, eliminating the separate
// k_dec_quant_act_fp8 launch + global [M,K] FP8 scratch write/read on wqkv_a/wq_b/wo_b
// (37 layers x 3 = 111 fewer kernel launches/step). XMODE 0 = lossless BF16->FP16 in
// registers (0 activation quantization loss); XMODE 1 = emulates the production FP8
// E4M3 + UE8M0 block-32 grid rounding in registers (bit-faithful to the old path).
// Wave 17 (optional, bench-verified only; not wired in production): ROPE=1
// fuses the decode inverse-RoPE (tail 64 dims of each 512-dim head) into the
// BF16 activation staging of the grouped wo_a GEMM. XMODE=1 is bit-exact to
// k_inv_rope_to_fp8_act + dec_fp4_gemm_prequant_bf16_out for M=1..16.
template <typename OutT, int WARPS, int RT, int XMODE, int ROPE = 0>
__global__ __launch_bounds__(WARPS * 32, (WARPS >= 16 && RT >= 4) ? 1 : 2) void dec_fp4_gemv_bf16_tc_kernel(
    const BF* __restrict__ x, const byte* __restrict__ w, const byte* __restrict__ ws,
    OutT* __restrict__ y, const float* __restrict__ freq, const int32_t* __restrict__ dpos,
    int start_pos, int M, int N, int K, int groups, int ldx, int ldy) {
    extern __shared__ __align__(128) byte smem[];
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int g_lane = lane >> 2, q_lane = lane & 3;
    const int g = blockIdx.y;
    const int nbase = g * N;
    const int row_base = int(blockIdx.x) * 16 * RT;
    const int m_base = int(blockIdx.z) * 8;
    const int m_valid = min(8, M - m_base);
    byte* a_s = smem + warp * TC_WARP_BUF;
    byte* x_s = a_s + TC_ABUF;
    if (m_valid < 8) {
        constexpr int XROW_U4 = TC_STRIDE * 2 / 16;
        for (int idx = lane; idx < (8 - m_valid) * XROW_U4; idx += 32) {
            const int tok = m_valid + idx / XROW_U4;
            const int ci = idx % XROW_U4;
            *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + ci * 16) = make_uint4(0, 0, 0, 0);
        }
    }
    const int nb16 = K >> 4;
    const int nchunks = (nb16 + 3) >> 2;
    const int nchunks_all = K >> 6;
    float acc[RT][4];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        acc[rt][0] = 0.f; acc[rt][1] = 0.f; acc[rt][2] = 0.f; acc[rt][3] = 0.f;
    }
    for (int c = warp; c < nchunks; c += WARPS) {
        const int kb_start = c * 4;
        const int kblocks = min(4, nb16 - kb_start);
        const int kchunk = kblocks * 16;             // 16..64 elements
        // Wave 32: L2 prefetch next K64 chunk of the weight tiles (math unchanged).
        {
            const int c_next = c + WARPS;
            if (c_next < nchunks && (lane & 7) == 0) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    const int nrow0 = row_base + rt * 16;
                    if (nrow0 < N) {
                        const int g16 = (nbase + nrow0) >> 4;
                        const size_t chunk = ((size_t)g16 * nchunks_all + c_next);
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(w + chunk * 512 + (size_t)lane * 16));
                        if (lane == 0)
                            asm volatile("prefetch.global.L2 [%0];" :: "l"(ws + chunk * 64));
                    }
                }
            }
        }
        // Stage BF16 x (32 bytes/lane = 16 elements, one pass for all 8 tokens x K64).
        {
            const int tok = lane >> 2, ci4 = lane & 3;
            if (tok < m_valid && ci4 * 16 < kchunk) {
                const BF* src = x + (size_t)(m_base + tok) * ldx + (size_t)g * K +
                                kb_start * 16 + ci4 * 16;
                const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(src));
                const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(src + 8));
                uint32_t bf[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                if constexpr (ROPE) {
                    // 16-element block is either entirely inside or outside the
                    // tail-64 RoPE region (448..511) of each 512-dim head.
                    const int dim = (g * K + kb_start * 16 + ci4 * 16) & 511;
                    if (dim >= 448) {
                        const int row = m_base + tok;
                        const int pos = dpos ? dpos[row] : (start_pos + row);
                        const int pair_base = (dim - 448) >> 1;
                        const float* t = freq + (size_t)pos * 64;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float v0 = __uint_as_float((bf[i] & 0xffffu) << 16);
                            const float v1 = __uint_as_float(bf[i] & 0xffff0000u);
                            const int pi = pair_base + i;
                            const float c = t[2 * pi];
                            const float sn = -t[2 * pi + 1];
                            const float r0 = v0 * c - v1 * sn;
                            const float r1 = v0 * sn + v1 * c;
                            const uint32_t b0 = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(r0)));
                            const uint32_t b1 = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(r1)));
                            bf[i] = b0 | (b1 << 16);
                        }
                    }
                }
                uint32_t h[8];
                if constexpr (XMODE == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) h[i] = bf16x2_to_half2_bits(bf[i]);
                } else {
                    // Production FP8 E4M3 + UE8M0 block-32 activation grid, emulated in
                    // registers across the lane pair (ci4^1) sharing a 32-element block.
                    float vals[16];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t lo = (bf[i] & 0xffffu) << 16;
                        const uint32_t hi = bf[i] & 0xffff0000u;
                        vals[2 * i] = __uint_as_float(lo);
                        vals[2 * i + 1] = __uint_as_float(hi);
                    }
                    float amax = 0.f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));
                    const unsigned amask = __activemask();
                    amax = fmaxf(amax, __shfl_xor_sync(amask, amax, 1));
                    const uint8_t ue = ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
                    const float inv = 1.0f / ue8m0_to_f(ue);
                    const __half2 sh2 = __float2half2_rn(fminf(ue8m0_to_f(ue), 65504.f));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float q0 = fminf(fmaxf(vals[2 * i] * inv, -448.f), 448.f);
                        const float q1 = fminf(fmaxf(vals[2 * i + 1] * inv, -448.f), 448.f);
                        const uint16_t two = uint16_t(__nv_cvt_float_to_fp8(q0, __NV_SATFINITE, __NV_E4M3)) |
                                              (uint16_t(__nv_cvt_float_to_fp8(q1, __NV_SATFINITE, __NV_E4M3)) << 8);
                        h[i] = hmul2_bits(cvt_fp8x2(two), sh2);
                    }
                }
                const uint4 o0 = {h[0], h[1], h[2], h[3]};
                const uint4 o1 = {h[4], h[5], h[6], h[7]};
                const int tb = tok & 7;
                *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2) ^ tb) * 16)) = o0;
                *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2 + 1) ^ tb) * 16)) = o1;
            }
        }
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            const int nrow0 = row_base + rt * 16;
            // Stage 16 weight rows (dequantized + scaled f16) -> A tile.
            {
                const int row = lane >> 1, ci = lane & 1;
                const int nrow = nrow0 + row;
                uint4 v = make_uint4(0, 0, 0, 0);
                __half sh = __float2half_rn(0.f);
                if (nrow < N) {
                    const int g16 = (nbase + nrow0) >> 4;
                    const size_t chunk = ((size_t)g16 * nchunks_all + c);
                    v = v22_ld_stream_v4(w + chunk * 512 + (size_t)lane * 16);
                    uint16_t shb = v22_ld_stream_u16(ws + chunk * 64 + (size_t)lane * 2);
                    memcpy(&sh, &shb, 2);
                }
                const __half2 sh2 = __half2half2(sh);
                uint4 o0, o1, o2, o3;
                deq_scale_w32(v.x, sh2, o0);
                deq_scale_w32(v.y, sh2, o1);
                deq_scale_w32(v.z, sh2, o2);
                deq_scale_w32(v.w, sh2, o3);
                const int rb = row & 7;
                const uint4 oo[4] = {o0, o1, o2, o3};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int lc = ci * 4 + q;
                    *reinterpret_cast<uint4*>(a_s + row * TC_STRIDE * 2 + ((lc ^ rb) * 16)) = oo[q];
                }
            }
            __syncwarp();
            for (int kb = 0; kb < kblocks; ++kb) {
                const int h0 = kb * 2;
                const int arow = lane & 15;
                const int ah = h0 + (lane >> 4);
                const unsigned aaddr = (unsigned)__cvta_generic_to_shared(
                    a_s + arow * TC_STRIDE * 2 + ((ah ^ (arow & 7)) * 16));
                uint4 af;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(af.x), "=r"(af.y), "=r"(af.z), "=r"(af.w) : "r"(aaddr));
                const int brow = lane & 7;
                const int bh = h0 + ((lane >> 3) & 1);
                const unsigned baddr = (unsigned)__cvta_generic_to_shared(
                    x_s + brow * TC_STRIDE * 2 + ((bh ^ (brow & 7)) * 16));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(baddr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[rt][0]), "+f"(acc[rt][1]), "+f"(acc[rt][2]), "+f"(acc[rt][3])
                    : "r"(af.x), "r"(af.y), "r"(af.z), "r"(af.w), "r"(b0), "r"(b1));
            }
            __syncwarp();
        }
    }
    __syncthreads();
    {
        float* rw = reinterpret_cast<float*>(smem + warp * TC_WARP_BUF);
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            float* rwt = rw + rt * 128;
            rwt[g_lane * 8 + 2 * q_lane] = acc[rt][0];
            rwt[g_lane * 8 + 2 * q_lane + 1] = acc[rt][1];
            rwt[(g_lane + 8) * 8 + 2 * q_lane] = acc[rt][2];
            rwt[(g_lane + 8) * 8 + 2 * q_lane + 1] = acc[rt][3];
        }
    }
    __syncthreads();
    const int threads = WARPS * 32;
    for (int idx = t; idx < RT * 128; idx += threads) {
        const int rt = idx >> 7, rem = idx & 127;
        const int row = rem >> 3, tok = rem & 7;
        const int nrow = row_base + rt * 16 + row;
        if (tok >= m_valid || nrow >= N) continue;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w)
            s += reinterpret_cast<const float*>(smem + w * TC_WARP_BUF)[idx];
        OutT* dst = y + (size_t)(m_base + tok) * ldy + nbase + nrow;
        if constexpr (sizeof(OutT) == 4) *reinterpret_cast<float*>(dst) = s;
        else *reinterpret_cast<__nv_bfloat16*>(dst) = __float2bfloat16_rn(s);
    }
}

template <typename OutT, int WARPS, int RT, int XMODE, int ROPE = 0>
inline cudaError_t ensure_tc_bf16_attr() {
    static bool done = false;
    if (done) return cudaSuccess;
    const int max_smem = WARPS * TC_WARP_BUF;
    cudaError_t e = cudaFuncSetAttribute(dec_fp4_gemv_bf16_tc_kernel<OutT, WARPS, RT, XMODE, ROPE>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem);
    if (e == cudaSuccess) done = true;
    return e;
}
// ---------------- Wave 50: single-pass wide M<=48 fused BF16-act TC GEMV ----------------
// Loads each packed E2M1 weight tile + FP16 scale ONCE per CTA, dequantizes
// into a_s ONCE, and accumulates all NSLICES 8-row slices in registers!
// Zero extra SMEM, exact same per-(sl, c, kb, w) reduction order => 0-bit diff.
template <typename OutT, int WARPS, int RT, int XMODE, int NSLICES>
__global__ __launch_bounds__(WARPS * 32, (WARPS >= 16 && (RT >= 2 || NSLICES >= 5)) ? 1 : 2)
void dec_fp4_gemv_bf16_tc_wide_kernel(
    const BF* __restrict__ x, const byte* __restrict__ w, const byte* __restrict__ ws,
    OutT* __restrict__ y, int M, int N, int K, int groups, int ldx, int ldy) {
    extern __shared__ __align__(128) byte smem[];
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int g_lane = lane >> 2, q_lane = lane & 3;
    const int g = blockIdx.y;
    const int nbase = g * N;
    const int row_base = int(blockIdx.x) * 16 * RT;
    byte* a_s = smem + warp * TC_WARP_BUF;
    byte* x_s = a_s + TC_ABUF;
    const int nb16 = K >> 4;
    const int nchunks = (nb16 + 3) >> 2;
    const int nchunks_all = K >> 6;
    float acc[NSLICES][RT][4];
#pragma unroll
    for (int sl = 0; sl < NSLICES; ++sl) {
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            acc[sl][rt][0] = 0.f; acc[sl][rt][1] = 0.f;
            acc[sl][rt][2] = 0.f; acc[sl][rt][3] = 0.f;
        }
    }
    for (int c = warp; c < nchunks; c += WARPS) {
        const int kb_start = c * 4;
        const int kblocks = min(4, nb16 - kb_start);
        const int kchunk = kblocks * 16;
        {
            const int c_next = c + WARPS;
            if (c_next < nchunks && (lane & 7) == 0) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    const int nrow0 = row_base + rt * 16;
                    if (nrow0 < N) {
                        const int g16 = (nbase + nrow0) >> 4;
                        const size_t chunk = ((size_t)g16 * nchunks_all + c_next);
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(w + chunk * 512 + (size_t)lane * 16));
                        if (lane == 0)
                            asm volatile("prefetch.global.L2 [%0];" :: "l"(ws + chunk * 64));
                    }
                }
            }
        }
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            const int nrow0 = row_base + rt * 16;
            // Stage 16 weight rows ONCE per CTA chunk.
            {
                const int row = lane >> 1, ci = lane & 1;
                const int nrow = nrow0 + row;
                uint4 v = make_uint4(0, 0, 0, 0);
                __half sh = __float2half_rn(0.f);
                if (nrow < N) {
                    const int g16 = (nbase + nrow0) >> 4;
                    const size_t chunk = ((size_t)g16 * nchunks_all + c);
                    v = v22_ld_stream_v4(w + chunk * 512 + (size_t)lane * 16);
                    uint16_t shb = v22_ld_stream_u16(ws + chunk * 64 + (size_t)lane * 2);
                    memcpy(&sh, &shb, 2);
                }
                const __half2 sh2 = __half2half2(sh);
                uint4 o0, o1, o2, o3;
                deq_scale_w32(v.x, sh2, o0);
                deq_scale_w32(v.y, sh2, o1);
                deq_scale_w32(v.z, sh2, o2);
                deq_scale_w32(v.w, sh2, o3);
                const int rb = row & 7;
                const uint4 oo[4] = {o0, o1, o2, o3};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int lc = ci * 4 + q;
                    *reinterpret_cast<uint4*>(a_s + row * TC_STRIDE * 2 + ((lc ^ rb) * 16)) = oo[q];
                }
            }
            __syncwarp();
            // Reuse staged weight tile a_s across all NSLICES 8-row slices!
#pragma unroll
            for (int sl = 0; sl < NSLICES; ++sl) {
                const int m_base = sl * 8;
                const int m_valid = min(8, M - m_base);
                if (m_valid <= 0) break;
                {
                    const int tok = lane >> 2, ci4 = lane & 3;
                    if (tok < m_valid && ci4 * 16 < kchunk) {
                        const BF* src = x + (size_t)(m_base + tok) * ldx + (size_t)g * K +
                                        kb_start * 16 + ci4 * 16;
                        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(src));
                        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(src + 8));
                        uint32_t bf[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                        uint32_t h[8];
                        if constexpr (XMODE == 0) {
#pragma unroll
                            for (int i = 0; i < 8; ++i) h[i] = bf16x2_to_half2_bits(bf[i]);
                        } else {
                            float vals[16];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                vals[2 * i] = __uint_as_float((bf[i] & 0xffffu) << 16);
                                vals[2 * i + 1] = __uint_as_float(bf[i] & 0xffff0000u);
                            }
                            float amax = 0.f;
#pragma unroll
                            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));
                            const unsigned amask = __activemask();
                            amax = fmaxf(amax, __shfl_xor_sync(amask, amax, 1));
                            const uint8_t ue = ue8m0_ceil(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
                            const float inv = 1.0f / ue8m0_to_f(ue);
                            const __half2 sh2 = __float2half2_rn(fminf(ue8m0_to_f(ue), 65504.f));
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float q0 = fminf(fmaxf(vals[2 * i] * inv, -448.f), 448.f);
                                const float q1 = fminf(fmaxf(vals[2 * i + 1] * inv, -448.f), 448.f);
                                const uint16_t two = uint16_t(__nv_cvt_float_to_fp8(q0, __NV_SATFINITE, __NV_E4M3)) |
                                                      (uint16_t(__nv_cvt_float_to_fp8(q1, __NV_SATFINITE, __NV_E4M3)) << 8);
                                h[i] = hmul2_bits(cvt_fp8x2(two), sh2);
                            }
                        }
                        const uint4 o0 = {h[0], h[1], h[2], h[3]};
                        const uint4 o1 = {h[4], h[5], h[6], h[7]};
                        const int tb = tok & 7;
                        *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2) ^ tb) * 16)) = o0;
                        *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2 + 1) ^ tb) * 16)) = o1;
                    } else if (tok >= m_valid) {
                        const int tb = tok & 7;
                        const uint4 z = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2) ^ tb) * 16)) = z;
                        *reinterpret_cast<uint4*>(x_s + tok * TC_STRIDE * 2 + (((ci4 * 2 + 1) ^ tb) * 16)) = z;
                    }
                }
                __syncwarp();
                for (int kb = 0; kb < kblocks; ++kb) {
                    const int h0 = kb * 2;
                    const int arow = lane & 15;
                    const int ah = h0 + (lane >> 4);
                    const unsigned aaddr = (unsigned)__cvta_generic_to_shared(
                        a_s + arow * TC_STRIDE * 2 + ((ah ^ (arow & 7)) * 16));
                    uint4 af;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(af.x), "=r"(af.y), "=r"(af.z), "=r"(af.w) : "r"(aaddr));
                    const int brow = lane & 7;
                    const int bh = h0 + ((lane >> 3) & 1);
                    const unsigned baddr = (unsigned)__cvta_generic_to_shared(
                        x_s + brow * TC_STRIDE * 2 + ((bh ^ (brow & 7)) * 16));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b0), "=r"(b1) : "r"(baddr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[sl][rt][0]), "+f"(acc[sl][rt][1]),
                          "+f"(acc[sl][rt][2]), "+f"(acc[sl][rt][3])
                        : "r"(af.x), "r"(af.y), "r"(af.z), "r"(af.w), "r"(b0), "r"(b1));
                }
                __syncwarp();
            }
        }
    }
    const int threads = WARPS * 32;
#pragma unroll
    for (int sl = 0; sl < NSLICES; ++sl) {
        const int m_base = sl * 8;
        const int m_valid = min(8, M - m_base);
        if (m_valid <= 0) break;
        __syncthreads();
        {
            float* rw = reinterpret_cast<float*>(smem + warp * TC_WARP_BUF);
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                float* rwt = rw + rt * 128;
                rwt[g_lane * 8 + 2 * q_lane] = acc[sl][rt][0];
                rwt[g_lane * 8 + 2 * q_lane + 1] = acc[sl][rt][1];
                rwt[(g_lane + 8) * 8 + 2 * q_lane] = acc[sl][rt][2];
                rwt[(g_lane + 8) * 8 + 2 * q_lane + 1] = acc[sl][rt][3];
            }
        }
        __syncthreads();
        for (int idx = t; idx < RT * 128; idx += threads) {
            const int rt = idx >> 7, rem = idx & 127;
            const int row = rem >> 3, tok = rem & 7;
            const int nrow = row_base + rt * 16 + row;
            if (tok >= m_valid || nrow >= N) continue;
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w)
                s += reinterpret_cast<const float*>(smem + w * TC_WARP_BUF)[idx];
            OutT* dst = y + (size_t)(m_base + tok) * ldy + nbase + nrow;
            if constexpr (sizeof(OutT) == 4) *reinterpret_cast<float*>(dst) = s;
            else *reinterpret_cast<__nv_bfloat16*>(dst) = __float2bfloat16_rn(s);
        }
    }
}

template <typename OutT, int WARPS, int RT, int XMODE, int NSLICES>
inline cudaError_t ensure_tc_bf16_wide_attr() {
    static bool done = false;
    if (done) return cudaSuccess;
    const int max_smem = WARPS * TC_WARP_BUF;
    cudaError_t e = cudaFuncSetAttribute(dec_fp4_gemv_bf16_tc_wide_kernel<OutT, WARPS, RT, XMODE, NSLICES>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem);
    if (e == cudaSuccess) done = true;
    return e;
}

template <typename OutT, int WARPS, int RT, int XMODE>
inline cudaError_t launch_tc_bf16_wide_ns(const Mxfp4DecMat& w, const BF* x, OutT* y,
                                          int M, int groups, int ldx, int ldy, cudaStream_t s) {
    if (w.layout != 1) return cudaErrorInvalidValue;
    const int N = w.rows / groups, K = w.cols;
    const int max_smem = WARPS * TC_WARP_BUF;
    const int ns = (M + 7) >> 3;
    dim3 grid((N + 16 * RT - 1) / (16 * RT), groups, 1);
    auto run = [&](auto ns_tag) -> cudaError_t {
        constexpr int NS = decltype(ns_tag)::value;
        cudaError_t attr_err = ensure_tc_bf16_wide_attr<OutT, WARPS, RT, XMODE, NS>();
        if (attr_err != cudaSuccess) return attr_err;
        dec_fp4_gemv_bf16_tc_wide_kernel<OutT, WARPS, RT, XMODE, NS><<<grid, WARPS * 32, max_smem, s>>>(
            x, w.weight, w.scale, y, M, N, K, groups, ldx, ldy);
        return cudaGetLastError();
    };
    if (ns <= 3) return run(std::integral_constant<int, 3>{});
    if (ns == 4) return run(std::integral_constant<int, 4>{});
    if (ns == 5) return run(std::integral_constant<int, 5>{});
    return run(std::integral_constant<int, 6>{});
}

template <typename OutT, int WARPS, int RT, int XMODE = 0>
inline cudaError_t launch_tc_bf16(const Mxfp4DecMat& w, const BF* x, OutT* y,
                                  int M, int groups, int ldx, int ldy, cudaStream_t s) {
    if (M > 16) {
        if constexpr (RT > 2) return launch_tc_bf16_wide_ns<OutT, WARPS, 2, XMODE>(w, x, y, M, groups, ldx, ldy, s);
        else return launch_tc_bf16_wide_ns<OutT, WARPS, RT, XMODE>(w, x, y, M, groups, ldx, ldy, s);
    }
    if (w.layout != 1) return cudaErrorInvalidValue;
    const int N = w.rows / groups, K = w.cols;
    const int max_smem = WARPS * TC_WARP_BUF;
    cudaError_t attr_err = ensure_tc_bf16_attr<OutT, WARPS, RT, XMODE>();
    if (attr_err != cudaSuccess) return attr_err;
    dim3 grid((N + 16 * RT - 1) / (16 * RT), groups, (M + 7) / 8);
    dec_fp4_gemv_bf16_tc_kernel<OutT, WARPS, RT, XMODE><<<grid, WARPS * 32, max_smem, s>>>(
        x, w.weight, w.scale, y, nullptr, nullptr, 0, M, N, K, groups, ldx, ldy);
    return cudaGetLastError();
}
template <typename OutT, int WARPS, int RT, int XMODE>
inline cudaError_t launch_tc_bf16_rope(const Mxfp4DecMat& w, const BF* x, OutT* y,
                                       const float* freq, const int32_t* dpos, int start_pos,
                                       int M, int groups, int ldx, int ldy, cudaStream_t s) {
    if (w.layout != 1) return cudaErrorInvalidValue;
    const int N = w.rows / groups, K = w.cols;
    const int max_smem = WARPS * TC_WARP_BUF;
    cudaError_t attr_err = ensure_tc_bf16_attr<OutT, WARPS, RT, XMODE, 1>();
    if (attr_err != cudaSuccess) return attr_err;
    dim3 grid((N + 16 * RT - 1) / (16 * RT), groups, (M + 7) / 8);
    dec_fp4_gemv_bf16_tc_kernel<OutT, WARPS, RT, XMODE, 1><<<grid, WARPS * 32, max_smem, s>>>(
        x, w.weight, w.scale, y, freq, dpos, start_pos, M, N, K, groups, ldx, ldy);
    return cudaGetLastError();
}

inline cudaError_t ensure_dec_fp4_attrs() {
    cudaError_t e = cudaSuccess;
    auto fp8_all = [&](auto tag) -> cudaError_t {
        using T = decltype(tag);
        cudaError_t r = cudaSuccess;
        if ((r = ensure_tc_attr<T, 4, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 8, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 16, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 2, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 4, 2>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 8, 2>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 16, 2>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 2, 2>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 4, 4>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 8, 4>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 16, 4>()) != cudaSuccess) return r;
        if ((r = ensure_tc_attr<T, 2, 4>()) != cudaSuccess) return r;
        return r;
    };
    auto bf_all = [&](auto tag, auto xmode_tag) -> cudaError_t {
        using T = decltype(tag);
        constexpr int XM = decltype(xmode_tag)::value;
        cudaError_t r = cudaSuccess;
        if ((r = ensure_tc_bf16_attr<T, 4, 1, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 8, 1, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 16, 1, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 2, 1, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 4, 2, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 8, 2, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 16, 2, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 2, 2, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 4, 4, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 8, 4, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 16, 4, XM>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<T, 2, 4, XM>()) != cudaSuccess) return r;
        return r;
    };
    if ((e = fp8_all(BF{})) != cudaSuccess) return e;
    if ((e = fp8_all(float{})) != cudaSuccess) return e;
    if ((e = bf_all(BF{}, std::integral_constant<int, 0>{})) != cudaSuccess) return e;
    if ((e = bf_all(float{}, std::integral_constant<int, 0>{})) != cudaSuccess) return e;
    if ((e = bf_all(BF{}, std::integral_constant<int, 1>{})) != cudaSuccess) return e;
    if ((e = bf_all(float{}, std::integral_constant<int, 1>{})) != cudaSuccess) return e;
    return cudaSuccess;
}
// Optional fused inverse-RoPE attrs (bench/opt-in only; not called by production).
inline cudaError_t ensure_dec_fp4_rope_attrs() {
    cudaError_t e = cudaSuccess;
    auto bf_rope_all = [&](auto xmode_tag) -> cudaError_t {
        constexpr int XM = decltype(xmode_tag)::value;
        cudaError_t r = cudaSuccess;
        if ((r = ensure_tc_bf16_attr<BF, 4, 1, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 8, 1, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 16, 1, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 2, 1, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 4, 2, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 8, 2, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 16, 2, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 2, 2, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 4, 4, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 8, 4, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 16, 4, XM, 1>()) != cudaSuccess) return r;
        if ((r = ensure_tc_bf16_attr<BF, 2, 4, XM, 1>()) != cudaSuccess) return r;
        return r;
    };
    if ((e = bf_rope_all(std::integral_constant<int, 0>{})) != cudaSuccess) return e;
    if ((e = bf_rope_all(std::integral_constant<int, 1>{})) != cudaSuccess) return e;
    return cudaSuccess;
}
// Configs: WARPS, RPW.
template <typename OutT, int WARPS, int RPW, int MC>
inline cudaError_t launch_cfg_mc(const Mxfp4DecMat& w, const __half* xh, OutT* y,
                                 int M, int groups, int ldx, int ldy, cudaStream_t s) {
    const int N = w.rows / groups, K = w.cols;
    const int nb = K >> 5;
    const int smem = MC * nb * 34 * (int)sizeof(__half);
    const int max_smem = MC * 160 * 34 * (int)sizeof(__half);
    static const cudaError_t attr_err =
        cudaFuncSetAttribute(dec_fp4_gemv_kernel<OutT, WARPS, RPW, MC>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem);
    if (attr_err != cudaSuccess) return attr_err;
    const int wld = w.ld ? w.ld : w.cols / 2;
    const int sld = w.ld_scale ? w.ld_scale : w.cols / 32;
    const int gridz = M <= 8 ? 1 : (M + 7) / 8;
    const int rows_per_cta = WARPS * RPW;
    dim3 grid((N + rows_per_cta - 1) / rows_per_cta, groups, gridz);
    dec_fp4_gemv_kernel<OutT, WARPS, RPW, MC><<<grid, WARPS * 32, smem, s>>>(
        xh, w.weight, w.scale, y, M, N, K, groups, ldx, ldy, wld, sld);
    return cudaGetLastError();
}
template <typename OutT, int WARPS, int RPW>
inline cudaError_t launch_cfg_m(const Mxfp4DecMat& w, const __half* xh, OutT* y,
                                int M, int groups, int ldx, int ldy, cudaStream_t s) {
    switch (M) {
        case 1: return launch_cfg_mc<OutT, WARPS, RPW, 1>(w, xh, y, M, groups, ldx, ldy, s);
        case 2: return launch_cfg_mc<OutT, WARPS, RPW, 2>(w, xh, y, M, groups, ldx, ldy, s);
        case 3: return launch_cfg_mc<OutT, WARPS, RPW, 3>(w, xh, y, M, groups, ldx, ldy, s);
        case 4: return launch_cfg_mc<OutT, WARPS, RPW, 4>(w, xh, y, M, groups, ldx, ldy, s);
        case 5: return launch_cfg_mc<OutT, WARPS, RPW, 5>(w, xh, y, M, groups, ldx, ldy, s);
        case 6: return launch_cfg_mc<OutT, WARPS, RPW, 6>(w, xh, y, M, groups, ldx, ldy, s);
        case 7: return launch_cfg_mc<OutT, WARPS, RPW, 7>(w, xh, y, M, groups, ldx, ldy, s);
        case 8: return launch_cfg_mc<OutT, WARPS, RPW, 8>(w, xh, y, M, groups, ldx, ldy, s);
        default:
            if (M <= 16) return launch_cfg_mc<OutT, WARPS, RPW, 8>(w, xh, y, M, groups, ldx, ldy, s);
            return cudaErrorInvalidValue;
    }
}
// Generic prequantized-activation launcher with explicit config id.
// cfg: 0=(8,2) 1=(4,2) 2=(8,1) 3=(4,1) 4=(4,4) 5=(8,4)
template <typename OutT>
inline cudaError_t launch_dec_fp4_gemm_half_cfg(const Mxfp4DecMat& w, const __half* xh, OutT* y,
                                                int M, int groups, int ldx, int ldy,
                                                int cfg, cudaStream_t s = 0) {
    if (!w.weight || !w.scale || !xh || !y || M <= 0 || M > 16 || groups <= 0 ||
        w.rows <= 0 || w.rows % groups || w.cols <= 0 || (w.cols & 31))
        return cudaErrorInvalidValue;
    if (w.layout != 0) return cudaErrorInvalidValue;
    switch (cfg) {
        case 0: return launch_cfg_m<OutT, 8, 2>(w, xh, y, M, groups, ldx, ldy, s);
        case 1: return launch_cfg_m<OutT, 4, 2>(w, xh, y, M, groups, ldx, ldy, s);
        case 2: return launch_cfg_m<OutT, 8, 1>(w, xh, y, M, groups, ldx, ldy, s);
        case 3: return launch_cfg_m<OutT, 4, 1>(w, xh, y, M, groups, ldx, ldy, s);
        case 4: return launch_cfg_m<OutT, 4, 4>(w, xh, y, M, groups, ldx, ldy, s);
        case 5: return launch_cfg_m<OutT, 8, 4>(w, xh, y, M, groups, ldx, ldy, s);
        default: return cudaErrorInvalidValue;
    }
}
template <typename OutT>
inline cudaError_t launch_dec_fp4_gemm_fp8_cfg(const Mxfp4DecMat& w, const byte* xf,
                                               const byte* xs, OutT* y, int M, int groups,
                                               int ldx, int ldy, int cfg, cudaStream_t s = 0) {
    if (!w.weight || !w.scale || !xf || !xs || !y || M <= 0 || M > 48 || groups <= 0 ||
        w.rows <= 0 || w.rows % groups || w.cols <= 0 || (w.cols & 31))
        return cudaErrorInvalidValue;
    if (w.layout != 1) return cudaErrorInvalidValue;
    switch (cfg) {
        case 6: return launch_tc<OutT, 8, 1>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 7: return launch_tc<OutT, 4, 1>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 8: return launch_tc<OutT, 16, 1>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 9: return launch_tc<OutT, 16, 2>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 10: return launch_tc<OutT, 8, 2>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 11: return launch_tc<OutT, 4, 2>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 12: return launch_tc<OutT, 2, 1>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 13: return launch_tc<OutT, 2, 2>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 14: return launch_tc<OutT, 8, 4>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 15: return launch_tc<OutT, 16, 4>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 16: return launch_tc<OutT, 4, 4>(w, xf, xs, y, M, groups, ldx, ldy, s);
        case 17: return launch_tc<OutT, 2, 4>(w, xf, xs, y, M, groups, ldx, ldy, s);
        default: return cudaErrorInvalidValue;
    }
}
// Wave 12-B fused BF16-activation config dispatch (same cfg ids 6..17).
// xmode: 0 = lossless BF16->FP16 registers; 1 = in-register production FP8
// E4M3+UE8M0 grid rounding (bit-faithful to the old separate-quant path).
template <typename OutT>
inline cudaError_t launch_dec_fp4_gemm_bf16_cfg(const Mxfp4DecMat& w, const BF* x, OutT* y,
                                                int M, int groups, int ldx, int ldy,
                                                int cfg, int xmode, cudaStream_t s = 0) {
    if (!w.weight || !w.scale || !x || !y || M <= 0 || M > 48 || groups <= 0 ||
        w.rows <= 0 || w.rows % groups || w.cols <= 0 || (w.cols & 31))
        return cudaErrorInvalidValue;
    if (w.layout != 1) return cudaErrorInvalidValue;
    if (xmode == 1) {
        switch (cfg) {
            case 6: return launch_tc_bf16<OutT, 8, 1, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 7: return launch_tc_bf16<OutT, 4, 1, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 8: return launch_tc_bf16<OutT, 16, 1, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 9: return launch_tc_bf16<OutT, 16, 2, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 10: return launch_tc_bf16<OutT, 8, 2, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 11: return launch_tc_bf16<OutT, 4, 2, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 12: return launch_tc_bf16<OutT, 2, 1, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 13: return launch_tc_bf16<OutT, 2, 2, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 14: return launch_tc_bf16<OutT, 8, 4, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 15: return launch_tc_bf16<OutT, 16, 4, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 16: return launch_tc_bf16<OutT, 4, 4, 1>(w, x, y, M, groups, ldx, ldy, s);
            case 17: return launch_tc_bf16<OutT, 2, 4, 1>(w, x, y, M, groups, ldx, ldy, s);
            default: return cudaErrorInvalidValue;
        }
    }
    switch (cfg) {
        case 6: return launch_tc_bf16<OutT, 8, 1, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 7: return launch_tc_bf16<OutT, 4, 1, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 8: return launch_tc_bf16<OutT, 16, 1, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 9: return launch_tc_bf16<OutT, 16, 2, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 10: return launch_tc_bf16<OutT, 8, 2, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 11: return launch_tc_bf16<OutT, 4, 2, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 12: return launch_tc_bf16<OutT, 2, 1, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 13: return launch_tc_bf16<OutT, 2, 2, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 14: return launch_tc_bf16<OutT, 8, 4, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 15: return launch_tc_bf16<OutT, 16, 4, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 16: return launch_tc_bf16<OutT, 4, 4, 0>(w, x, y, M, groups, ldx, ldy, s);
        case 17: return launch_tc_bf16<OutT, 2, 4, 0>(w, x, y, M, groups, ldx, ldy, s);
        default: return cudaErrorInvalidValue;
    }
}
// Wave 17 optional fused inverse-RoPE launcher (BF16 output; cfg ids 6..17).
template <int WARPS, int RT, int XMODE>
inline cudaError_t launch_rope_cfg(const Mxfp4DecMat& w, const BF* x, BF* y,
                                   const float* freq, const int32_t* dpos, int start_pos,
                                   int M, int groups, int ldx, int ldy, cudaStream_t s) {
    return launch_tc_bf16_rope<BF, WARPS, RT, XMODE>(
        w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
}
inline cudaError_t launch_dec_fp4_gemm_bf16_rope_cfg(const Mxfp4DecMat& w, const BF* x, BF* y,
                                                     const float* freq, const int32_t* dpos,
                                                     int start_pos, int M, int groups, int ldx,
                                                     int ldy, int cfg, int xmode,
                                                     cudaStream_t s = 0) {
    if (!w.weight || !w.scale || !x || !y || !freq || M <= 0 || M > 16 || groups <= 0 ||
        w.rows <= 0 || w.rows % groups || w.cols <= 0 || (w.cols & 31) || (w.cols & 511))
        return cudaErrorInvalidValue;
    if (w.layout != 1) return cudaErrorInvalidValue;
    if (xmode == 1) {
        switch (cfg) {
            case 6: return launch_rope_cfg<8, 1, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 7: return launch_rope_cfg<4, 1, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 8: return launch_rope_cfg<16, 1, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 9: return launch_rope_cfg<16, 2, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 10: return launch_rope_cfg<8, 2, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 11: return launch_rope_cfg<4, 2, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 12: return launch_rope_cfg<2, 1, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 13: return launch_rope_cfg<2, 2, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 14: return launch_rope_cfg<8, 4, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 15: return launch_rope_cfg<16, 4, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 16: return launch_rope_cfg<4, 4, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            case 17: return launch_rope_cfg<2, 4, 1>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
            default: return cudaErrorInvalidValue;
        }
    }
    switch (cfg) {
        case 6: return launch_rope_cfg<8, 1, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 7: return launch_rope_cfg<4, 1, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 8: return launch_rope_cfg<16, 1, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 9: return launch_rope_cfg<16, 2, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 10: return launch_rope_cfg<8, 2, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 11: return launch_rope_cfg<4, 2, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 12: return launch_rope_cfg<2, 1, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 13: return launch_rope_cfg<2, 2, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 14: return launch_rope_cfg<8, 4, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 15: return launch_rope_cfg<16, 4, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 16: return launch_rope_cfg<4, 4, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        case 17: return launch_rope_cfg<2, 4, 0>(w, x, y, freq, dpos, start_pos, M, groups, ldx, ldy, s);
        default: return cudaErrorInvalidValue;
    }
}
// Default config chooser: small-N shapes benefit from more CTAs; large N from
// x reuse per CTA. Can be overridden with DSV41_DEC_FP4_CFG for experiments.
inline int dec_fp4_default_cfg(int N, int K, int M, int groups) {
    const char* e = std::getenv("DSV41_DEC_FP4_CFG");
    if (e && e[0] >= '0' && e[1] >= '0' && e[1] <= '9' && !e[2]) return (e[0]-'0')*10 + (e[1]-'0');
    if (e && e[0] >= '0' && e[0] <= '9' && !e[1]) return e[0] - '0';
    (void)M;
    // Wave 12-B: SM-aware config. 48-SM GB10 (sm_121a) has 100 KiB shared/SM
    // and 1536 threads/SM; the RTX-tuned 16-warp default wastes warps on
    // K=576..1280 shapes and limits resident CTAs. 4/8-warp CTAs with RT=1..2
    // measured 15-45% faster in a captured decode graph on real GB10:
    //   shared_w2 (K<=768)      -> cfg 7  (W4, RT1)   ~3.6 us vs 6.0
    //   wq_b (N>=6144)          -> cfg 11 (W4, RT2)   ~7.2-7.9 us vs 9.0-10.5
    //   wo_b (N>=4096)          -> cfg 10 (W8, RT2)   ~7.9-8.5 us vs 10.4-14.2
    //   wo_a/wqkv_a (rest)      -> cfg 6  (W8, RT1)   ~7.5-9.2 us vs 8.4-13.2
    //   shared_w13 (N<=1280,g=1)-> cfg 8  (W16, RT1)  (already K=5120/tight grid)
    static const int sms = []() {
        int dev = 0, n = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
            return n;
        return 0;
    }();
    if (sms > 0 && sms <= 64) {
        if (K <= 768) return 7;
        if (N >= 6144) return 11;
        if (N >= 4096) return 10;
        if (N <= 1280 && groups == 1) return 8;
        return 6;
    }
    // RTX / large-SM fallback (Wave 10 measured optimum): 16 K-split warps for
    // smaller N, 8 warps for large-N grids.
    return N <= 5120 ? 8 : 6;
}
template <typename OutT>
inline cudaError_t launch_dec_fp4_gemm_half(const Mxfp4DecMat& w, const __half* xh, OutT* y,
                                            int M, int groups, int ldx, int ldy,
                                            cudaStream_t s = 0) {
    const int N = w.rows / groups;
    const int cfg = dec_fp4_default_cfg(N, w.cols, M, groups);
    if (cfg >= 6) return cudaErrorInvalidValue; // tensor path consumes FP8 activations
    return launch_dec_fp4_gemm_half_cfg<OutT>(w, xh, y, M, groups, ldx, ldy, cfg, s);
}
// End-to-end: quantize BF16 x on the fly into scratch xh, then MXFP4 GEMV.
// scratch_xh must hold M * w.cols * groups halves (M<=16: <=256 KiB).
template <typename OutT>
inline cudaError_t dec_fp4_gemm_out(const Mxfp4DecMat& w, const BF* x, OutT* y, int M,
                                    int groups, __half* scratch_xh, cudaStream_t s = 0,
                                    int cfg = -1) {
    if (!x || !y) return cudaErrorInvalidValue;
    const int Ktot = w.cols * groups;
    int cfg_eff = cfg;
    if (cfg_eff < 0) {
        const int N = w.rows / groups;
        cfg_eff = (w.layout == 1) ? dec_fp4_default_cfg(N, w.cols, M, groups) : 1;
    }
    if (cfg_eff >= 6) {
        // Default to the proven 2/2 needle-exact FP8-act tensor path (r27b_needle);
        // DSV41_DEC_FP4_FUSE_BF16=1 enables the fused BF16->FP16 path (now clamped).
        // Wave 32 GB10 A/B: on <=64-SM parts (48-SM GB10) fused XMODE=1 is
        // bit-exact (identical hashes M=1/3/5/8) and 5.5% faster on the 6 dense
        // shapes (wqkv 29.3->26.9 us, wo_b 34.8->31.5 us per call); on large-SM
        // parts keep the legacy default. Env always overrides.
        if (w.layout == 1) {
            const char* fm = std::getenv("DSV41_DEC_FP4_FUSE_BF16");
            bool fused = false;
            if (fm && *fm) {
                fused = std::atoi(fm) != 0;
            } else {
                static const bool small_sm = []() {
                    int dev = 0, n = 0;
                    return cudaGetDevice(&dev) == cudaSuccess &&
                           cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                           n > 0 && n <= 64;
                }();
                fused = small_sm;
            }
            if (fused) {
                const char* xm = std::getenv("DSV41_DEC_FP4_XMODE");
                const int xmode = (xm && *xm) ? (std::atoi(xm) == 1 ? 1 : 0) : 1;
                return launch_dec_fp4_gemm_bf16_cfg<OutT>(
                    w, x, y, M, groups, Ktot, w.rows, cfg_eff, xmode, s);
            }
        }
        if (!scratch_xh) return cudaErrorInvalidValue;
        // Legacy tensor path: scratch_xh (2 B/elem) holds [FP8 Ktot][UE8M0 Ktot/32].
        byte* base = reinterpret_cast<byte*>(scratch_xh);
        byte* xf = base;
        byte* xs = base + (size_t)M * Ktot;
        cudaError_t e = quantize_act_to_fp8(x, xf, xs, M, Ktot, s);
        if (e != cudaSuccess) return e;
        return launch_dec_fp4_gemm_fp8_cfg<OutT>(w, xf, xs, y, M, groups, Ktot, w.rows, cfg_eff, s);
    }
    if (!scratch_xh) return cudaErrorInvalidValue;
    cudaError_t e = quantize_act_to_half(x, scratch_xh, M, Ktot, s);
    if (e != cudaSuccess) return e;
    return launch_dec_fp4_gemm_half_cfg<OutT>(w, scratch_xh, y, M, groups, Ktot, w.rows, cfg_eff, s);
}
inline cudaError_t dec_fp4_gemm_bf16_out(const Mxfp4DecMat& w, const BF* x, BF* y, int M,
                                         int groups, __half* scratch_xh, cudaStream_t s = 0,
                                         int cfg = -1) {
    return dec_fp4_gemm_out<BF>(w, x, y, M, groups, scratch_xh, s, cfg);
}
// Wave 17 optional fused inverse-RoPE + BF16 wo_a GEMV (bench-verified only).
inline cudaError_t dec_fp4_gemm_bf16_rope_out(const Mxfp4DecMat& w, const BF* x, BF* y, int M,
                                              int groups, const float* freq,
                                              const int32_t* dpos, int start_pos,
                                              __half* scratch_xh, cudaStream_t s = 0,
                                              int cfg = -1) {
    (void)scratch_xh;
    if (!x || !y || !freq) return cudaErrorInvalidValue;
    const int Ktot = w.cols * groups;
    int cfg_eff = cfg;
    if (cfg_eff < 0) {
        const int N = w.rows / groups;
        cfg_eff = (w.layout == 1) ? dec_fp4_default_cfg(N, w.cols, M, groups) : 1;
    }
    if (cfg_eff < 6) return cudaErrorInvalidValue;
    const char* xm = std::getenv("DSV41_DEC_FP4_XMODE");
    const int xmode = (xm && std::atoi(xm) == 1) ? 1 : 0;
    return launch_dec_fp4_gemm_bf16_rope_cfg(w, x, y, freq, dpos, start_pos, M, groups,
                                             Ktot, w.rows, cfg_eff, xmode, s);
}
inline cudaError_t dec_fp4_gemm_f32_out(const Mxfp4DecMat& w, const BF* x, float* y, int M,
                                        int groups, __half* scratch_xh, cudaStream_t s = 0,
                                        int cfg = -1) {
    return dec_fp4_gemm_out<float>(w, x, y, M, groups, scratch_xh, s, cfg);
}

// Convenience wrappers when the activation is already quantized in the
// production Fp8GemmWorkspace layout ([M,Ktot] E4M3 + [M,Ktot/32] UE8M0; Ktot=cols*groups).
inline cudaError_t dec_fp4_gemm_prequant_bf16_out(const Mxfp4DecMat& w, const byte* xf,
                                                  const byte* xs, BF* y, int M, int groups,
                                                  cudaStream_t s = 0, int cfg = -1) {
    int c = cfg;
    if (c < 0) c = dec_fp4_default_cfg(w.rows / groups, w.cols, M, groups);
    return launch_dec_fp4_gemm_fp8_cfg<BF>(w, xf, xs, y, M, groups, w.cols * groups, w.rows, c, s);
}
inline cudaError_t dec_fp4_gemm_prequant_f32_out(const Mxfp4DecMat& w, const byte* xf,
                                                 const byte* xs, float* y, int M, int groups,
                                                 cudaStream_t s = 0, int cfg = -1) {
    int c = cfg;
    if (c < 0) c = dec_fp4_default_cfg(w.rows / groups, w.cols, M, groups);
    return launch_dec_fp4_gemm_fp8_cfg<float>(w, xf, xs, y, M, groups, w.cols * groups, w.rows, c, s);
}

// ---------------- per-layer load-time conversion helper ----------------
struct DecFp4DenseLayer {
    Mxfp4DecMat wqkv_a, wq_b, wo_a, wo_b, shared_w13, shared_w2;
    bool active = false;
};
inline void free_dec_fp4_layer(DecFp4DenseLayer& l) {
    free_mxfp4_dec_mat(l.wqkv_a); free_mxfp4_dec_mat(l.wq_b);
    free_mxfp4_dec_mat(l.wo_a);   free_mxfp4_dec_mat(l.wo_b);
    free_mxfp4_dec_mat(l.shared_w13); free_mxfp4_dec_mat(l.shared_w2);
    l.active = false;
}
// Call after loading layer weights. No-op (active=false) unless
// DSV41_DEC_FP4=1/DSV41_FP4_MODE=1 and skip <= layer <= NUM_LAYERS-2.
inline cudaError_t convert_dec_fp4_layer(int layer,
                                         const aldrise_dsv41::LayerAttnWeights& attn,
                                         const aldrise_dsv41::LayerMoeWeights& moe,
                                         DecFp4DenseLayer& out, cudaStream_t s = 0) {
    out.active = false;
    if (!dec_fp4_enabled() || !dec_fp4_layer_allowed(layer)) return cudaSuccess;
    const aldrise_dsv41::Fp8Block32Mat* srcs[6] = {
        &attn.wqkv_a, &attn.wq_b, &attn.wo_a, &attn.wo_b, &moe.shared_w13, &moe.shared_w2};
    Mxfp4DecMat* dsts[6] = {&out.wqkv_a, &out.wq_b, &out.wo_a, &out.wo_b, &out.shared_w13, &out.shared_w2};
    for (int i = 0; i < 6; ++i) {
        if (!srcs[i]->weight || !srcs[i]->scale || srcs[i]->rows <= 0 || srcs[i]->cols <= 0) {
            free_dec_fp4_layer(out);
            return cudaErrorInvalidValue;
        }
        // Tiled layout is required by the tensor-core decode GEMV.
        const bool tiled_ok = ((srcs[i]->rows & 15) == 0 && (srcs[i]->cols & 63) == 0);
        const bool use_pc = dec_fp4_env_native();
        char pc_name[64];
        std::snprintf(pc_name, sizeof(pc_name), "dec_fp4.L%02d.m%d", layer, i);
        cudaError_t e = convert_fp8_to_mxfp4_dec(*srcs[i], *dsts[i], s, tiled_ok ? 1 : 0,
                                                 use_pc ? pc_name : nullptr);
        if (e != cudaSuccess) { free_dec_fp4_layer(out); return e; }
    }
    out.active = true;
    return cudaSuccess;
}
#undef V2_DEC_D
} // namespace v2_dec_fp4
