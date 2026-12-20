// D1 decode surgery diagnostic probe (Spark 4, real 1214 weights).
#include "dsv41_aldrise.cuh"
#include "v2_decode_moe.cuh"
#include "v2_tma_moe.cuh"
#include "v2_prefill_kernels.cuh"
#include "v2_decode_plan.cuh"
#include "v2_sp64_attn.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace aldrise_dsv41;
using namespace v2_moe;
using namespace v2_moe::decode;

static void require(bool ok, const char* what) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", what); std::exit(2); }
}
#define CHECK(a) do { cudaError_t e_=(a); if(e_!=cudaSuccess){fprintf(stderr,"CUDA line %d %s: %s\n",__LINE__,#a,cudaGetErrorString(e_));std::exit(2);} } while(0)

static void upload(void* dst, const void* src, size_t n) { CHECK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); }
static void readback(void* dst, const void* src, size_t n) { CHECK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost)); }

static double now_us() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(C::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// FP8 dequant helper (exact fp8 * power-of-two scale -> BF16)
__device__ __forceinline__ float ue8m0f(uint8_t e) {
    if (e == 255) return __int_as_float(0x7fc00000);
    return __int_as_float(uint32_t(e) << 23);
}
__global__ void dequant_fp8_bf16(const uint8_t* w, const uint8_t* s, __nv_bfloat16* out,
                                 int rows, int cols, int lds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int r = i / cols, c = i % cols;
    int blk = (r / 32) * (cols / 32) + c / 32;
    float v = __half2float(__nv_cvt_fp8_to_halfraw(w[(size_t)r * cols + c], __NV_E4M3)) * ue8m0f(s[blk]);
    out[i] = __float2bfloat16_rn(v);
}

// ---------------------------------------------------------------------------
// Module 3 scalar oracle (copied from modules/m3_decode_moe/bench_v2_decode_moe.cu)
struct Raw { u8 *w1, *w3, *w2, *s1, *s3, *s2; };
struct Pairs { int expert[MaxPairs], by_token[MaxPairs]; };
__device__ float raw_fp4(int u) {
    float m = (u & 7) == 0 ? 0.f : (u & 7) == 1 ? .5f : (u & 7) == 2 ? 1.f :
              (u & 7) == 3 ? 1.5f : (u & 7) == 4 ? 2.f : (u & 7) == 5 ? 3.f :
              (u & 7) == 6 ? 4.f : 6.f;
    return u & 8 ? -m : m;
}
__device__ float raw_fp8(int u) {
    int e = (u >> 3) & 15;
    float m = ldexpf(float((u & 7) + (e ? 8 : 0)), max(e, 1) - 10);
    return u & 128 ? -m : m;
}
__device__ float exponent_u8(u8 b) {
    if (b == 255) return __int_as_float(0x7fc00000);
    return ldexpf(1.f, int(b) - 127);
}
template <int K>
__device__ float scalar_dot(const u8* w, const u8* s, const u8* x, const u8* xs, int row, int token) {
    float sum = 0;
    for (int b = 0; b < K / 32; b++) {
        int j = row * (K / 32) + b, i = token * (K / 32) + b;
        float sw = exponent_u8(s[j]), sx = exponent_u8(xs[i]);
#pragma unroll 4
        for (int k = 0; k < 32; k++) {
            int u = (w[j * 16 + k / 2] >> (4 * (k & 1))) & 15;
            float wv = raw_fp4(u) * sw, xv = raw_fp8(x[i * 32 + k]) * sx;
            sum = __fmaf_rn(wv, xv, sum);
        }
    }
    return sum;
}
__global__ void ref_gate(Params p, Raw raw, const Pairs* pairs) {
    int q = blockIdx.y, t = p.plan->token[q], e = pairs->expert[q];
    int h = blockIdx.x * 128 + threadIdx.x;
    __shared__ float vals[128];
    if (h < I) {
        float a = scalar_dot<H>(raw.w1, raw.s1, p.x, p.xs, e * I + h, t);
        float b = scalar_dot<H>(raw.w3, raw.s3, p.x, p.xs, e * I + h, t);
        float g = fminf(10.f, float(bf16(a))), u = fminf(10.f, fmaxf(-10.f, float(bf16(b))));
        vals[threadIdx.x] = float(bf16(g / (1.f + expf(-g)) * u * p.plan->route[q]));
    }
    __syncthreads();
    if (h < I && threadIdx.x % 32 == 0) {
        float maxv = 1e-4f;
        for (int j = 0; j < 32; j++) maxv = fmaxf(maxv, fabsf(vals[threadIdx.x + j]));
        u32 v = __float_as_uint(maxv * (1.f / 448.f));
        int ex = min(254, int(v >> 23) + int((v & 0x7fffff) != 0));
        p.ys[q * N2 + h / 32] = ex;
        for (int j = 0; j < 32; j++)
            p.y[q * I + h + j] =
                __nv_cvt_float_to_fp8(vals[threadIdx.x + j] / exponent_u8(ex), __NV_SATFINITE, __NV_E4M3);
    }
}
__global__ void ref_down(Params p, Raw raw, const Pairs* pairs) {
    int h = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    float total = 0.f;
    for (int j = 0; j < TopK; j++) {
        int q = pairs->by_token[t * TopK + j], e = pairs->expert[q];
        total = __fadd_rn(total, scalar_dot<I>(raw.w2, raw.s2, p.y, p.ys, e * H + h, q));
    }
    int idx = t * H + h;
    p.out[idx] = bf16(__fadd_rn(total, p.shared ? p.shared[idx] : 0.f));
}


struct Timed { double us; };

template <class F>
static double bench_us(F f, int iters = 50, int warm = 5) {
    if (std::getenv("DSV41_PROBE_SKIP_BENCH")) { f(); return 0.0; }
    for (int i = 0; i < warm; ++i) f();
    cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms = 0; CHECK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return 1000.0 * ms / iters;
}

static void make_random_bf16(std::vector<__nv_bfloat16>& v, size_t n, uint32_t seed, float scale = 1.f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.f, scale);
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(d(rng));
}

static void copy_to_contig(Fp8Block32Mat& dst_view, uint8_t* wbuf, uint8_t* sbuf, int rows, int cols) {
    int ld = dst_view.ld ? dst_view.ld : cols;
    int lds = dst_view.ld_scale ? dst_view.ld_scale : cols / 32;
    for (int r = 0; r < rows; ++r)
        CHECK(cudaMemcpy(wbuf + (size_t)r * cols, dst_view.weight + (size_t)r * ld, cols, cudaMemcpyDeviceToDevice));
    int sr = rows / 32;
    for (int r = 0; r < sr; ++r)
        CHECK(cudaMemcpy(sbuf + (size_t)r * (cols / 32), dst_view.scale + (size_t)r * lds, cols / 32,
                         cudaMemcpyDeviceToDevice));
}

static double cosine_diff(const void* a, const void* b, size_t n, bool bf) {
    std::vector<float> ha(n), hb(n);
    if (bf) {
        std::vector<__nv_bfloat16> xa(n), xb(n);
        readback(xa.data(), a, n * 2); readback(xb.data(), b, n * 2);
        for (size_t i = 0; i < n; ++i) { ha[i] = __bfloat162float(xa[i]); hb[i] = __bfloat162float(xb[i]); }
    } else {
        readback(ha.data(), a, n * 4); readback(hb.data(), b, n * 4);
    }
    double dot = 0, na = 0, nb = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)ha[i] * hb[i]; na += (double)ha[i] * ha[i]; nb += (double)hb[i] * hb[i];
        mx = std::max(mx, (double)std::fabs(ha[i] - hb[i]));
    }
    double den = std::sqrt(na * nb);
    if (den == 0) return mx == 0 ? 1.0 : 0.0;
    return dot / den;
}

// ---------------------------------------------------------------------------
static void test_wo_b(ResidentModelWeights& w, Fp8GemmWorkspace& fp8, int layer) {
    auto& attn = w.layers[layer].attn;
    if (!attn.wo_b_full.weight) { printf("wo_b_full missing\n"); return; }
    printf("\n=== wo_b strided (ld=8192, ld_scale=256) vs contiguous slice ===\n");
    Fp8Block32Mat full = attn.wo_b_full;
    const int src_cols = O_GROUPS * O_LORA_RANK;
    const int ws_rows = HIDDEN_DIM;
    const int cols = 2 * O_LORA_RANK; // 2048
    uint8_t *cw, *cs;
    CHECK(cudaMalloc(&cw, (size_t)ws_rows * cols));
    CHECK(cudaMalloc(&cs, (size_t)(ws_rows / 32) * (cols / 32)));
    std::vector<__nv_bfloat16> hx;
    make_random_bf16(hx, (size_t)128 * cols, 1234);
    __nv_bfloat16 *dx, *y1, *y2;
    CHECK(cudaMalloc(&dx, (size_t)128 * cols * 2));
    CHECK(cudaMalloc(&y1, (size_t)128 * HIDDEN_DIM * 2));
    CHECK(cudaMalloc(&y2, (size_t)128 * HIDDEN_DIM * 2));
    upload(dx, hx.data(), hx.size() * 2);
    for (int rank = 0; rank < 4; ++rank) {
        int col_start = tp_o_groups_start(rank, 4) * O_LORA_RANK;
        Fp8Block32Mat sv = full;
        sv.rows = ws_rows; sv.cols = cols;
        sv.weight = full.weight + col_start;
        sv.scale = full.scale + col_start / 32;
        sv.lt_scale = nullptr;
        sv.ld = src_cols; sv.ld_scale = src_cols / 32;
        Fp8Block32Mat cv = sv;
        cv.weight = cw; cv.scale = cs; cv.lt_scale = nullptr; cv.ld = 0; cv.ld_scale = 0;
        copy_to_contig(sv, cw, cs, ws_rows, cols);
        printf("rank %d:", rank);
        for (int M : {1, 4, 6, 8, 16, 32, 64, 128}) {
            CHECK(fp8.gemm_bf16_out(dx, sv, y1, M, 0));
            CHECK(fp8.gemm_bf16_out(dx, cv, y2, M, 0));
            CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> a((size_t)M * HIDDEN_DIM), b((size_t)M * HIDDEN_DIM);
            readback(a.data(), y1, a.size() * 2);
            readback(b.data(), y2, b.size() * 2);
            int diff = 0; double mx = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                int ai = __bfloat16_as_ushort(a[i]), bi = __bfloat16_as_ushort(b[i]);
                if (ai != bi) ++diff;
                mx = std::max(mx, (double)std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
            }
            double us_s = bench_us([&] { CHECK(fp8.gemm_bf16_out(dx, sv, y1, M, 0)); }, 30, 3);
            double us_c = bench_us([&] { CHECK(fp8.gemm_bf16_out(dx, cv, y2, M, 0)); }, 30, 3);
            printf(" M=%d diff=%d/%zu max=%.3g us=%.1f/%.1f |", M, diff, a.size(), mx, us_s, us_c);
        }
        printf("\n");
    }
    // wo_a slice (contiguous rows with lt_scale offset) vs copy, grouped path
    printf("=== wo_a slice grouped (M<=16) ===\n");
    auto& woa = attn.wo_a;
    if (woa.weight) {
        int K = woa.cols; // 4096
        int groups = tp_o_groups_count(0, 4); // 2
        int Ktot = K * groups;
        std::vector<__nv_bfloat16> hxa;
        make_random_bf16(hxa, (size_t)128 * Ktot, 987, 0.5f);
        __nv_bfloat16 *dxa, *ya1, *ya2; uint8_t *cwa;
        CHECK(cudaMalloc(&dxa, (size_t)128 * Ktot * 2));
        CHECK(cudaMalloc(&ya1, (size_t)128 * woa.rows * 2));
        CHECK(cudaMalloc(&ya2, (size_t)128 * woa.rows * 2));
        CHECK(cudaMalloc(&cwa, (size_t)woa.rows * K));
        upload(dxa, hxa.data(), hxa.size() * 2);
        CHECK(cudaMemcpy(cwa, woa.weight, (size_t)woa.rows * K, cudaMemcpyDeviceToDevice));
        // temporarily null lt_scale of copy
        U_again:;
        Fp8Block32Mat cv = woa; cv.weight = cwa; cv.lt_scale = nullptr;
        printf("groups=%d rows=%d K=%d:", groups, woa.rows, K);
        for (int M : {1, 4, 6, 8, 16, 32, 64, 128}) {
            CHECK(fp8.grouped_woa_bf16(dxa, woa, ya1, M, groups, 0));
            CHECK(fp8.grouped_woa_bf16(dxa, cv, ya2, M, groups, 0));
            CHECK(cudaDeviceSynchronize());
            size_t n = (size_t)M * woa.rows;
            std::vector<__nv_bfloat16> a(n), b(n);
            readback(a.data(), ya1, n * 2); readback(b.data(), ya2, n * 2);
            int diff = 0; double mx = 0;
            for (size_t i = 0; i < n; ++i) {
                if (__bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i])) ++diff;
                mx = std::max(mx, (double)std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
            }
            double us_s = bench_us([&] { CHECK(fp8.grouped_woa_bf16(dxa, woa, ya1, M, groups, 0)); }, 30, 3);
            printf(" M=%d diff=%d/%zu max=%.3g us=%.1f |", M, diff, n, mx, us_s);
        }
        printf("\n");
        cudaFree(dxa); cudaFree(ya1); cudaFree(ya2); cudaFree(cwa);
    }
    // wq_b slice (M=128 lt_scale offset check)
    printf("=== wq_b slice vs copy (M=128) ===\n");
    auto& wqb = attn.wq_b;
    if (wqb.weight) {
        int cols_q = wqb.cols, rows_q = wqb.rows;
        std::vector<__nv_bfloat16> hxb;
        make_random_bf16(hxb, (size_t)128 * cols_q, 555, 0.5f);
        __nv_bfloat16 *dxb, *yb1, *yb2;
        uint8_t *cwb, *csb;
        CHECK(cudaMalloc(&dxb, (size_t)128 * cols_q * 2));
        CHECK(cudaMalloc(&yb1, (size_t)128 * rows_q * 2));
        CHECK(cudaMalloc(&yb2, (size_t)128 * rows_q * 2));
        CHECK(cudaMalloc(&cwb, (size_t)rows_q * cols_q));
        CHECK(cudaMalloc(&csb, (size_t)(rows_q / 32) * (cols_q / 32)));
        upload(dxb, hxb.data(), hxb.size() * 2);
        copy_to_contig(wqb, cwb, csb, rows_q, cols_q);
        Fp8Block32Mat cv = wqb; cv.weight = cwb; cv.scale = csb; cv.lt_scale = nullptr;
        for (int M : {1, 4, 8, 16, 64, 128}) {
            CHECK(fp8.gemm_bf16_out(dxb, wqb, yb1, M, 0));
            CHECK(fp8.gemm_bf16_out(dxb, cv, yb2, M, 0));
            CHECK(cudaDeviceSynchronize());
            size_t n = (size_t)M * rows_q;
            std::vector<__nv_bfloat16> a(n), b(n);
            readback(a.data(), yb1, n * 2); readback(b.data(), yb2, n * 2);
            int diff = 0; double mx = 0;
            for (size_t i = 0; i < n; ++i) {
                if (__bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i])) ++diff;
                mx = std::max(mx, (double)std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
            }
            double us = bench_us([&] { CHECK(fp8.gemm_bf16_out(dxb, wqb, yb1, M, 0)); }, 30, 3);
            printf(" M=%d diff=%d/%zu max=%.3g us=%.1f\n", M, diff, n, mx, us);
        }
        cudaFree(dxb); cudaFree(yb1); cudaFree(yb2); cudaFree(cwb); cudaFree(csb);
    }
    cudaFree(dx); cudaFree(y1); cudaFree(y2); cudaFree(cw); cudaFree(cs);
}

static void test_shared(ResidentModelWeights& w, Fp8GemmWorkspace& fp8, Mxfp4MoeWorkspace& moe_ws, int layer) {
    printf("\n=== shared expert v2_shared_fp32 ===\n");
    auto& moe = w.layers[layer].moe;
    if (!moe.shared_w13.weight) { printf("no shared\n"); return; }
    const int maxM = 8;
    std::vector<__nv_bfloat16> hx;
    make_random_bf16(hx, (size_t)maxM * HIDDEN_DIM, 777, 1.0f);
    __nv_bfloat16* dx; CHECK(cudaMalloc(&dx, hx.size() * 2));
    upload(dx, hx.data(), hx.size() * 2);
    uint8_t *xf, *xs;
    CHECK(cudaMalloc(&xf, (size_t)maxM * HIDDEN_DIM));
    CHECK(cudaMalloc(&xs, (size_t)maxM * (HIDDEN_DIM / 32)));
    float* shared; CHECK(cudaMalloc(&shared, (size_t)maxM * HIDDEN_DIM * 4));
    float* tmp_out; CHECK(cudaMalloc(&tmp_out, (size_t)maxM * HIDDEN_DIM * 4));
    // dequantized reference weights
    __nv_bfloat16 *w13_ref, *w2_ref;
    size_t n13 = (size_t)moe.shared_w13.rows * HIDDEN_DIM;
    size_t n2 = (size_t)moe.shared_w2.rows * moe.shared_w2.cols;
    CHECK(cudaMalloc(&w13_ref, n13 * 2));
    CHECK(cudaMalloc(&w2_ref, n2 * 2));
    dequant_fp8_bf16<<<(n13 + 255) / 256, 256>>>(moe.shared_w13.weight, moe.shared_w13.scale,
                                                 w13_ref, moe.shared_w13.rows, HIDDEN_DIM, 0);
    dequant_fp8_bf16<<<(n2 + 255) / 256, 256>>>(moe.shared_w2.weight, moe.shared_w2.scale,
                                                w2_ref, moe.shared_w2.rows, moe.shared_w2.cols, 0);
    CHECK(cudaGetLastError());
    __nv_bfloat16 *dx_ref;
    CHECK(cudaMalloc(&dx_ref, (size_t)maxM * HIDDEN_DIM * 2));
    float *l13_ref, *l2_ref;
    CHECK(cudaMalloc(&l13_ref, (size_t)maxM * moe.shared_w13.rows * 4));
    CHECK(cudaMalloc(&l2_ref, (size_t)maxM * HIDDEN_DIM * 4));
    cublasHandle_t h; require(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS, "cublasCreate");
    for (int M : {1, 4, 6, 8}) {
        CHECK(fp8.quantize_act(dx, xf, xs, M, HIDDEN_DIM, 0));
        CHECK(moe_ws.v2_shared_fp32(xf, xs, moe, fp8, shared, M, 0));
        CHECK(cudaDeviceSynchronize());
        double us_total = bench_us([&] { CHECK(moe_ws.v2_shared_fp32(xf, xs, moe, fp8, shared, M, 0)); }, 50, 5);
        double us_g13 = bench_us([&] {
            CHECK(fp8.gemm_prequant_f32_out(xf, xs, moe.shared_w13, tmp_out, M, 0));
        }, 50, 5);
        // copy the shared activation buffer produced by a fresh call, then time W2
        CHECK(moe_ws.v2_shared_fp32(xf, xs, moe, fp8, shared, M, 0));
        CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> af((size_t)M * 576), as((size_t)M * 18);
        readback(af.data(), fp8.act_fp8_buf(), af.size());
        readback(as.data(), fp8.act_scale_buf(), as.size());
        uint8_t *afd, *asd;
        CHECK(cudaMalloc(&afd, af.size())); CHECK(cudaMalloc(&asd, as.size()));
        upload(afd, af.data(), af.size()); upload(asd, as.data(), as.size());
        double us_g2 = bench_us([&] {
            CHECK(fp8.gemm_prequant_f32_out(afd, asd, moe.shared_w2, tmp_out, M, 0));
        }, 50, 5);
        cudaFree(afd); cudaFree(asd);
        // reference: dequant x_fp8*xs -> BF16, cublas gemm, swiglu, gemm
        std::vector<uint8_t> hxf(M * HIDDEN_DIM), hxs(M * 160);
        readback(hxf.data(), xf, hxf.size()); readback(hxs.data(), xs, hxs.size());
        std::vector<__nv_bfloat16> hxr(M * HIDDEN_DIM);
        for (int i = 0; i < M * HIDDEN_DIM; ++i) {
            int row = i / HIDDEN_DIM, blk = (row * 160) + (i % HIDDEN_DIM) / 32;
            float v = __half2float(__nv_cvt_fp8_to_halfraw(hxf[i], __NV_E4M3)) *
                      ldexpf(1.f, int(hxs[blk]) - 127);
            hxr[i] = __float2bfloat16_rn(v);
        }
        upload(dx_ref, hxr.data(), hxr.size() * 2);
        float alpha = 1, beta = 0;
        require(cublasSetStream(h, 0)==CUBLAS_STATUS_SUCCESS, "cublasSetStream");
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, moe.shared_w13.rows, M, HIDDEN_DIM, &alpha,
                     w13_ref, CUDA_R_16BF, HIDDEN_DIM, dx_ref, CUDA_R_16BF, HIDDEN_DIM, &beta,
                     l13_ref, CUDA_R_32F, moe.shared_w13.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        std::vector<float> hl(M * moe.shared_w13.rows);
        readback(hl.data(), l13_ref, hl.size() * 4);
        std::vector<__nv_bfloat16> mid(M * 576), act(M * 576);
        std::vector<uint8_t> asq(M * 18);
        for (int t = 0; t < M; ++t) {
            const float* row = &hl[t * 1152];
            for (int c = 0; c < 576; ++c) {
                float g = std::min(10.f, __bfloat162float(__float2bfloat16_rn(row[c])));
                float u = std::min(10.f, std::max(-10.f, __bfloat162float(__float2bfloat16_rn(row[576 + c]))));
                float y = __bfloat162float(__float2bfloat16_rn(g / (1.f + expf(-g)) * u));
                mid[t * 576 + c] = __float2bfloat16_rn(y);
            }
            for (int bl = 0; bl < 18; ++bl) {
                float amax = 1e-4f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(__bfloat162float(mid[t * 576 + bl * 32 + j])));
                float tmpf = amax * (1.f / 448.f); uint32_t bits; memcpy(&bits, &tmpf, 4);
                int e = std::min(254, int((bits >> 23) & 255) + ((bits & 0x7fffff) != 0));
                asq[t * 18 + bl] = uint8_t(e);
                float sc = ldexpf(1.f, e - 127);
                for (int j = 0; j < 32; ++j) {
                    float q = std::min(448.f, std::max(-448.f, __bfloat162float(mid[t * 576 + bl * 32 + j]) / sc));
                    __nv_fp8_storage_t fp = __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
                    __half hv = __half(__nv_cvt_fp8_to_halfraw(fp, __NV_E4M3));
                    act[t * 576 + bl * 32 + j] = __float2bfloat16_rn(__half2float(hv) * sc);
                }
            }
        }
        __nv_bfloat16 *dact; CHECK(cudaMalloc(&dact, act.size() * 2));
        upload(dact, act.data(), act.size() * 2);
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, HIDDEN_DIM, M, 576, &alpha,
                     w2_ref, CUDA_R_16BF, 576, dact, CUDA_R_16BF, 576, &beta,
                     l2_ref, CUDA_R_32F, HIDDEN_DIM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        CHECK(cudaDeviceSynchronize());
        size_t n = (size_t)M * HIDDEN_DIM;
        std::vector<float> go(n);
        readback(go.data(), shared, n * 4);
        std::vector<float> ref(n);
        readback(ref.data(), l2_ref, n * 4);
        double dot = 0, na = 0, nb = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) {
            dot += (double)go[i] * ref[i]; na += (double)go[i] * go[i]; nb += (double)ref[i] * ref[i];
            mx = std::max(mx, (double)std::fabs(go[i] - ref[i]));
        }
        double cs = dot / std::sqrt(na * nb);
        printf("M=%d total=%.1f us (g13=%.1f g2=%.1f) cos=%.9f max=%.4g  -> 40L total=%.2f ms\n",
               M, us_total, us_g13, us_g2, cs, mx, us_total * 40.0 / 1000.0);
        cudaFree(dact);
    }
    cudaFree(dx); cudaFree(xf); cudaFree(xs); cudaFree(shared); cudaFree(tmp_out);
    cudaFree(w13_ref); cudaFree(w2_ref); cudaFree(dx_ref); cudaFree(l13_ref); cudaFree(l2_ref);
    cublasDestroy(h);
}

static void test_moe(ResidentModelWeights& w, Fp8GemmWorkspace& fp8, Mxfp4MoeWorkspace& moe_ws, int layer) {
    printf("\n=== decode MoE integration (layer %d) ===\n", layer);
    auto& moe = w.layers[layer].moe;
    auto& r = moe.routed;
    if (!r.w1_weight || r.num_experts != E) { printf("ineligible\n"); return; }
    const size_t w1bytes = (size_t)E * I * (H / 2);
    const size_t sbytes = (size_t)E * I * (H / 32);
    const size_t w2bytes = (size_t)E * H * (I / 2);
    const size_t s2bytes = (size_t)E * H * (I / 32);
    Raw raw{};
    CHECK(cudaMalloc(&raw.w1, w1bytes)); CHECK(cudaMalloc(&raw.w3, w1bytes)); CHECK(cudaMalloc(&raw.w2, w2bytes));
    CHECK(cudaMalloc(&raw.s1, sbytes)); CHECK(cudaMalloc(&raw.s3, sbytes)); CHECK(cudaMalloc(&raw.s2, s2bytes));
    CHECK(cudaMemcpy(raw.w1, r.w1_weight, w1bytes, cudaMemcpyDeviceToDevice));
    CHECK(cudaMemcpy(raw.w3, r.w3_weight, w1bytes, cudaMemcpyDeviceToDevice));
    CHECK(cudaMemcpy(raw.w2, r.w2_weight, w2bytes, cudaMemcpyDeviceToDevice));
    CHECK(cudaMemcpy(raw.s1, r.w1_scale, sbytes, cudaMemcpyDeviceToDevice));
    CHECK(cudaMemcpy(raw.s3, r.w3_scale, sbytes, cudaMemcpyDeviceToDevice));
    CHECK(cudaMemcpy(raw.s2, r.w2_scale, s2bytes, cudaMemcpyDeviceToDevice));

    // Build decode scale tables exactly as v2_pack_routed + pack in place.
    using C13 = v2_decode_moe::C13;
    using C2 = v2_decode_moe::C2;
    uint8_t *sarena; int* snext;
    const size_t arena_bytes = (size_t)E * std::max(C13::cap, C2::cap);
    CHECK(cudaMalloc(&sarena, arena_bytes));
    CHECK(cudaMalloc(&snext, sizeof(int) * E));
    auto encode_one = [&](auto tag, const uint8_t* src, const uint8_t* up, uint8_t** dst,
                          int* stride) -> cudaError_t {
        using C = v2_decode_moe::Codec<decltype(tag)::value>;
        cudaError_t err = prepare_scales<decltype(tag)::value>(sarena, src, up, snext, nullptr, 0);
        if (err != cudaSuccess) return err;
        CHECK(cudaStreamSynchronize(0));
        std::vector<int> nh(E);
        CHECK(cudaMemcpy(nh.data(), snext, sizeof(int) * E, cudaMemcpyDeviceToHost));
        int words = *std::max_element(nh.begin(), nh.end());
        int st = C::fixed + 4 * words;
        printf("encode N=%d words=%d stride=%d cap=%d\n", decltype(tag)::value, words, st, C::cap);
        uint8_t* d; CHECK(cudaMalloc(&d, (size_t)E * st));
        CHECK(cudaMemcpy2D(d, st, sarena, C::cap, st, E, cudaMemcpyDeviceToDevice));
        *dst = d; *stride = st;
        return cudaSuccess;
    };
    uint8_t *z13 = nullptr, *z2 = nullptr; int s13 = 0, s2 = 0;
    CHECK(encode_one(std::integral_constant<int, N13>{}, raw.s1, raw.s3, &z13, &s13));
    CHECK(encode_one(std::integral_constant<int, N2>{}, raw.s2, nullptr, &z2, &s2));
    CHECK(cudaDeviceSynchronize());

    // Pack in place (same staging reuse as v2_pack_routed).
    uint8_t *tw, *ts;
    CHECK(cudaMalloc(&tw, std::max(w1bytes, w2bytes)));
    CHECK(cudaMalloc(&ts, sbytes));
    uint8_t* w1 = const_cast<uint8_t*>(r.w1_weight);
    uint8_t* s1 = const_cast<uint8_t*>(r.w1_scale);
    uint8_t* w3 = const_cast<uint8_t*>(r.w3_weight);
    uint8_t* s3 = const_cast<uint8_t*>(r.w3_scale);
    uint8_t* w2 = const_cast<uint8_t*>(r.w2_weight);
    for (int which = 0; which < 3; ++which) {
        if (which != 1) {
            CHECK(pack_w13(which == 0 ? w1 : w3, which == 0 ? s1 : s3, tw, ts, 0));
            CHECK(cudaMemcpyAsync(which == 0 ? w1 : w3, tw, w1bytes, cudaMemcpyDeviceToDevice, 0));
            CHECK(cudaMemcpyAsync(which == 0 ? s1 : s3, ts, sbytes, cudaMemcpyDeviceToDevice, 0));
        } else {
            CHECK(pack_w2(w2, tw, 0));
            CHECK(cudaMemcpyAsync(w2, tw, w2bytes, cudaMemcpyDeviceToDevice, 0));
        }
    }
    CHECK(cudaStreamSynchronize(0));

    // Scratch
    const int maxM = 8;
    const size_t pairs = (size_t)maxM * K;
    uint8_t *y, *ys, *routes, *xf, *xs;
    bf16 *out;
    float *shared;
    v2_decode_moe::Plan* dplan;
    CHECK(cudaMalloc(&y, pairs * I));
    CHECK(cudaMalloc(&ys, pairs * N2));
    CHECK(cudaMalloc(&routes, (size_t)64 * 48));
    CHECK(cudaMalloc(&xf, (size_t)64 * H));
    CHECK(cudaMalloc(&xs, (size_t)64 * N13));
    CHECK(cudaMalloc(&out, (size_t)64 * H * 2));
    CHECK(cudaMalloc(&shared, (size_t)64 * H * 4));
    CHECK(cudaMalloc(&dplan, sizeof(v2_decode_moe::Plan)));

    // Oracle scratch
    u8 *ry, *rys, *ref_out;
    float* rshared_dummy = nullptr;
    CHECK(cudaMalloc(&ry, pairs * I)); CHECK(cudaMalloc(&rys, pairs * N2));
    CHECK(cudaMalloc(&ref_out, (size_t)maxM * H * 2));
    Pairs* dmap; CHECK(cudaMalloc(&dmap, sizeof(Pairs)));

    std::vector<__nv_bfloat16> hx;
    make_random_bf16(hx, (size_t)maxM * HIDDEN_DIM, 4242, 1.f);
    __nv_bfloat16* dx; CHECK(cudaMalloc(&dx, hx.size() * 2));
    upload(dx, hx.data(), hx.size() * 2);

    for (int M : {1, 4, 6, 8}) {
        CHECK(moe_ws.route_sp(dx, moe, routes, M, 0));
        CHECK(fp8.quantize_act(dx, xf, xs, M, HIDDEN_DIM, 0));
        k_v2_build_decode_plan<<<1, 512, 0, 0>>>(dplan,
            reinterpret_cast<const v2_decode_plan_detail::Route48*>(routes), M);
        CHECK(cudaGetLastError());
        CHECK(moe_ws.v2_shared_fp32(xf, xs, moe, fp8, shared, M, 0));
        Params p{};
        p.w1_packed = w1; p.w3_packed = w3; p.w2_packed = w2;
        p.z13 = {z13, s13}; p.z2 = {z2, s2};
        p.plan = dplan; p.x = xf; p.xs = xs; p.y = y; p.ys = ys;
        p.shared = shared; p.out = out; p.m = M;
        CHECK(launch_v2_decode_moe(p, 0));
        CHECK(cudaDeviceSynchronize());

        // Copy plan + validate against host built from routes.
        v2_decode_moe::Plan hp{}; Pairs index{};
        readback(&hp, dplan, sizeof(hp));
        std::vector<v2_prefill_detail::Route48> hr(M);
        readback(hr.data(), routes, (size_t)M * 48);
        v2_decode_moe::Plan exp{};
        int counts[E] = {}; int off = 0;
        for (int t = 0; t < M; ++t) for (int j = 0; j < K; ++j) counts[hr[t].ids[j]]++;
        for (int e = 0; e < E; ++e) if (counts[e]) { exp.append(e, off, counts[e]); off += counts[e]; }
        bool okfin = exp.finish(M);
        int cursor[E]; for (int e = 0, o = 0; e < E; ++e) { cursor[e] = o; o += counts[e]; }
        for (int t = 0; t < M; ++t) for (int j = 0; j < K; ++j) {
            int e = hr[t].ids[j]; int sl = cursor[e]++;
            exp.token[sl] = t; exp.route[sl] = hr[t].w[j];
        }
        int plan_diff = (memcmp(&hp, &exp, sizeof(exp)) != 0);
        bool plan_fields = hp.active == exp.active && hp.tile_count == exp.tile_count && okfin;
        for (int i = 0; i < hp.tile_count && plan_fields; ++i) {
            auto a = hp.groups[i], b = exp.groups[i];
            if (a.expert != b.expert || a.begin != b.begin || a.count != b.count) plan_fields = false;
        }
        for (int i = 0; i < hp.active * K && plan_fields; ++i) {
            if (hp.order[i] != exp.order[i]) plan_fields = false;
        }
        // Oracle pairs from device plan.
        int seen[MaxM] = {};
        for (int i = 0; i < hp.tile_count; ++i) {
            auto g = hp.groups[i];
            for (int k = g.begin; k < g.begin + g.count; ++k) {
                int t = hp.token[k];
                index.expert[k] = g.expert;
                index.by_token[TopK * t + seen[t]++] = k;
            }
        }
        CHECK(cudaMemcpy(dmap, &index, sizeof(index), cudaMemcpyHostToDevice));
        Params rp = p; rp.y = ry; rp.ys = rys; rp.out = reinterpret_cast<bf16*>(ref_out);
        ref_gate<<<dim3((I + 127) / 128, M * K), 128, 0, 0>>>(rp, raw, dmap);
        ref_down<<<dim3(H / 128, M), 128, 0, 0>>>(rp, raw, dmap);
        CHECK(cudaDeviceSynchronize());
        int diff = 0; double mx = 0; double cos = cosine_diff(out, ref_out, (size_t)M * H, true);
        std::vector<__nv_bfloat16> a((size_t)M * H), b((size_t)M * H);
        readback(a.data(), out, a.size() * 2); readback(b.data(), ref_out, b.size() * 2);
        for (size_t i = 0; i < a.size(); ++i) {
            if (__bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i])) ++diff;
            mx = std::max(mx, (double)std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
        }
        printf("M=%d active=%d tiles=%d plan_memcmp_diff=%d plan_fields=%d bf16_diff=%d/%zu cos=%.9f max=%.4g\n",
               M, hp.active, hp.tile_count, plan_diff, int(plan_fields), diff, a.size(), cos, mx);

        // Stage timings
        double t_route = bench_us([&] { CHECK(moe_ws.route_sp(dx, moe, routes, M, 0)); }, 60, 5);
        double t_quant = bench_us([&] { CHECK(fp8.quantize_act(dx, xf, xs, M, HIDDEN_DIM, 0)); }, 60, 5);
        double t_plan = bench_us([&] { k_v2_build_decode_plan<<<1, 512, 0, 0>>>(dplan,
            reinterpret_cast<const v2_decode_plan_detail::Route48*>(routes), M); }, 60, 5);
        double t_shared = bench_us([&] { CHECK(moe_ws.v2_shared_fp32(xf, xs, moe, fp8, shared, M, 0)); }, 60, 5);
        // restore plan (stable)
        k_v2_build_decode_plan<<<1, 512, 0, 0>>>(dplan,
            reinterpret_cast<const v2_decode_plan_detail::Route48*>(routes), M);
        double t_dec = bench_us([&] { CHECK(launch_v2_decode_moe(p, 0)); }, 60, 5);
        double sum = t_route + t_quant + t_plan + t_shared + t_dec;
        printf("  uv/layer: route=%.1f quant=%.1f plan=%.1f shared=%.1f decode=%.1f total=%.1f -> 40L=%.2f ms\n",
               t_route, t_quant, t_plan, t_shared, t_dec, sum, sum * 40.0 / 1000.0);
    }
    cudaFree(raw.w1); cudaFree(raw.w2); cudaFree(raw.w3);
    cudaFree(raw.s1); cudaFree(raw.s2); cudaFree(raw.s3);
    cudaFree(sarena); cudaFree(snext); cudaFree(z13); cudaFree(z2);
    cudaFree(tw); cudaFree(ts); cudaFree(y); cudaFree(ys); cudaFree(routes);
    cudaFree(xf); cudaFree(xs); cudaFree(out); cudaFree(shared); cudaFree(dplan);
    cudaFree(ry); cudaFree(rys); cudaFree(ref_out); cudaFree(dmap); cudaFree(dx);
}


// Compare V2 full-64-head prefill attention (v2_attn_apply) against the sum of
// the four V1 16-head rank partial outputs on real layer weights.
static void run_prefill_attn_M(ResidentModelWeights& w, Fp8GemmWorkspace& fp8, int layer, int M) {
    auto& attn = w.layers[layer].attn;
    const int M_pad = (M + 3) & ~3, local_pad = M_pad / 4;
    std::vector<__nv_bfloat16> hx;
    make_random_bf16(hx, (size_t)M * HIDDEN_DIM, 8181 + M, 0.8f);
    __nv_bfloat16* dx; CHECK(cudaMalloc(&dx, (size_t)M * HIDDEN_DIM * 2));
    upload(dx, hx.data(), hx.size() * 2);
    std::vector<__nv_bfloat16> sum_out((size_t)M * HIDDEN_DIM, __float2bfloat16(0.f));
    __nv_bfloat16 *out_r, *out_v2;
    CHECK(cudaMalloc(&out_r, (size_t)M * HIDDEN_DIM * 2));
    CHECK(cudaMalloc(&out_v2, (size_t)local_pad * HIDDEN_DIM * 2));
    for (int r = 0; r < 4; ++r) {
        LayerAttnWeights ar = attn;
        Fp8Block32Mat wb = attn.wq_b_full;
        wb.rows = 16 * HEAD_DIM; wb.cols = Q_LORA_RANK;
        wb.weight = attn.wq_b_full.weight + (size_t)r * 16 * HEAD_DIM * Q_LORA_RANK;
        wb.scale = attn.wq_b_full.scale + (size_t)(r * 16 * HEAD_DIM / 32) * (Q_LORA_RANK / 32);
        wb.lt_scale = attn.wq_b_full.lt_scale
            ? attn.wq_b_full.lt_scale + Fp8GemmWorkspace::lt_packed_scale_bytes(r * 16 * HEAD_DIM, Q_LORA_RANK)
            : nullptr;
        wb.ld = 0; wb.ld_scale = 0;
        ar.wq_b = wb;
        Fp8Block32Mat wa = attn.wo_a_full;
        wa.rows = 2 * O_LORA_RANK; wa.cols = attn.wo_a_full.cols;
        wa.weight = attn.wo_a_full.weight + (size_t)r * 2 * O_LORA_RANK * wa.cols;
        wa.scale = attn.wo_a_full.scale + (size_t)(r * 2 * O_LORA_RANK / 32) * (wa.cols / 32);
        wa.lt_scale = attn.wo_a_full.lt_scale
            ? attn.wo_a_full.lt_scale + Fp8GemmWorkspace::lt_packed_scale_bytes(r * 2 * O_LORA_RANK, wa.cols)
            : nullptr;
        wa.ld = 0; wa.ld_scale = 0;
        ar.wo_a = wa;
        Fp8Block32Mat ob = attn.wo_b_full;
        ob.rows = HIDDEN_DIM; ob.cols = 2 * O_LORA_RANK;
        int col_start = r * 2 * O_LORA_RANK;
        ob.weight = attn.wo_b_full.weight + col_start;
        ob.scale = attn.wo_b_full.scale + col_start / 32;
        ob.lt_scale = nullptr; ob.ld = O_GROUPS * O_LORA_RANK; ob.ld_scale = (O_GROUPS * O_LORA_RANK) / 32;
        ar.wo_b = ob;
        ar.attn_sink = attn.attn_sink_full ? attn.attn_sink_full + r * 16 : attn.attn_sink;
        NsaMhcState sr; CHECK(sr.init(0, 4096, 1024, 4)); CHECK(sr.reset(0));
        CHECK(sr.attention_prefill(layer, dx, ar, fp8, 0, M, out_r, 0));
        CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hr((size_t)M * HIDDEN_DIM);
        readback(hr.data(), out_r, hr.size() * 2);
        for (int i = 0; i < M * HIDDEN_DIM; ++i)
            sum_out[i] = __float2bfloat16_rn(__bfloat162float(sum_out[i]) + __bfloat162float(hr[i]));
        sr.shutdown();
    }
    NsaMhcState sb; CHECK(sb.init(0, 4096, 1024, 4)); CHECK(sb.reset(0));
    const NsaMhcState::V2Buffers nv = sb.v2_buffers();
    std::vector<__nv_bfloat16> kv_glob((size_t)M_pad * HEAD_DIM, __float2bfloat16(0.f));
    std::vector<__nv_bfloat16> xloc_buf; __nv_bfloat16* dloc;
    CHECK(cudaMalloc(&dloc, (size_t)local_pad * HIDDEN_DIM * 2));
    std::vector<__nv_bfloat16> kvloc((size_t)local_pad * HEAD_DIM);
    auto fill_xloc = [&](int r) {
        xloc_buf.assign((size_t)local_pad * HIDDEN_DIM, __float2bfloat16(0.f));
        int lv = (r < M) ? (M - r + 3) / 4 : 0;
        for (int j = 0; j < lv; ++j) {
            int g = 4 * j + r;
            memcpy(&xloc_buf[(size_t)j * HIDDEN_DIM], &hx[(size_t)g * HIDDEN_DIM], HIDDEN_DIM * 2);
        }
        upload(dloc, xloc_buf.data(), xloc_buf.size() * 2);
        return lv;
    };
    for (int r = 0; r < 4; ++r) {
        int lv = fill_xloc(r);
        CHECK(sb.v2_attn_prep(layer, attn, fp8, 0, r, lv, local_pad, false, dloc, 0));
        CHECK(cudaDeviceSynchronize());
        readback(kvloc.data(), nv.kv_local, kvloc.size() * 2);
        for (int j = 0; j < lv; ++j)
            memcpy(&kv_glob[(size_t)(4 * j + r) * HEAD_DIM], &kvloc[(size_t)j * HEAD_DIM], HEAD_DIM * 2);
    }
    CHECK(cudaMemcpy(nv.kv_full, kv_glob.data(), kv_glob.size() * 2, cudaMemcpyHostToDevice));
    CHECK(sb.v2_attn_state(layer, attn, fp8, 0, 0, M, M_pad, local_pad, local_pad, false, true, 0));
    CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> v2_sum((size_t)M * HIDDEN_DIM);
    for (int r = 0; r < 4; ++r) {
        int lv = fill_xloc(r);
        CHECK(sb.v2_attn_prep(layer, attn, fp8, 0, r, lv, local_pad, false, dloc, 0));
        CHECK(sb.v2_attn_apply(layer, attn, fp8, 0, r, lv, out_v2, 0));
        CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> lr((size_t)local_pad * HIDDEN_DIM);
        readback(lr.data(), out_v2, lr.size() * 2);
        for (int j = 0; j < lv; ++j)
            memcpy(&v2_sum[(size_t)(4 * j + r) * HIDDEN_DIM], &lr[(size_t)j * HIDDEN_DIM], HIDDEN_DIM * 2);
    }
    int diff = 0; double mx = 0, dot = 0, na = 0, nb = 0, err2 = 0;
    for (int i = 0; i < M * HIDDEN_DIM; ++i) {
        float a = __bfloat162float(v2_sum[i]), b = __bfloat162float(sum_out[i]);
        if (__bfloat16_as_ushort(v2_sum[i]) != __bfloat16_as_ushort(sum_out[i])) ++diff;
        mx = std::max(mx, (double)std::fabs(a - b));
        dot += (double)a * b; na += (double)a * a; nb += (double)b * b;
        err2 += (double)(a - b) * (a - b);
    }
    double rms_a = std::sqrt(na / (M * HIDDEN_DIM)), rms_e = std::sqrt(err2 / (M * HIDDEN_DIM));
    printf("v2_attn_apply M=%d vs V1 summed: bf16_diff=%d/%zu max=%.4g cos=%.9f rel=%.4g\n",
           M, diff, v2_sum.size(), mx, dot / std::sqrt(na * nb), rms_e / std::max(rms_a, 1e-9));
    cudaFree(dloc); cudaFree(out_v2); cudaFree(out_r); cudaFree(dx);
    sb.shutdown();
}

static void test_prefill_attn(ResidentModelWeights& w, Fp8GemmWorkspace& fp8, int layer) {
    printf("\n=== V2 prefill attention (v2_attn_apply) vs V1 summed 4-rank partials (layer %d) ===\n", layer);
    auto& attn = w.layers[layer].attn;
    if (!attn.wq_b_full.weight || !attn.wo_a_full.weight || !attn.wo_b_full.weight) return;
    for (int M : {18, 47, 515}) run_prefill_attn_M(w, fp8, layer, M);
}


template<int NT>
__global__ void old_router_mma_probe(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                     float* logits, int M, int E) {
    const int lane = threadIdx.x & 31;
    const int g = lane / 4, col = 2 * (lane & 3);
    const int e0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8 * NT;
    if (e0 >= E) return;
    const int r = blockIdx.y * 16 + g;
    constexpr int KS = HIDDEN_DIM / 2;
    const auto* a = reinterpret_cast<const unsigned*>(x);
    const auto* b = reinterpret_cast<const unsigned*>(w);
    const auto* ar = a + min(r, M - 1) * KS;
    const auto* ah = a + min(r + 8, M - 1) * KS;
    float d[NT][4] = {};
    #pragma unroll 4
    for (int k = 0; k < KS; k += 8) {
        const int h = k + (lane & 3);
        const unsigned a0 = ar[h], a1 = ah[h], a2 = ar[h + 4], a3 = ah[h + 4];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            const unsigned* wr = b + min(e0 + 8 * j + g, E - 1) * KS;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wr[h]), "r"(wr[h + 4]));
        }
    }
    #pragma unroll
    for (int j = 0; j < NT; ++j)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r + (i / 2) * 8;
            const int e = e0 + j * 8 + col + (i & 1);
            if (row < M && e < E) logits[row * E + e] = d[j][i];
        }
}

static void test_router_real(ResidentModelWeights& w, Mxfp4MoeWorkspace& moe_ws, int nl) {
    printf("\n=== real-weight router top-6: fast decode path vs original router_mma<1> ===\n");
    __nv_bfloat16* dx; float *dlog, *dbias; uint8_t* droutes;
    CHECK(cudaMalloc(&dx, (size_t)16 * HIDDEN_DIM * 2));
    CHECK(cudaMalloc(&dlog, (size_t)16 * E * 4));
    CHECK(cudaMalloc(&dbias, (size_t)E * 4));
    CHECK(cudaMemset(dbias, 0, (size_t)E * 4));
    CHECK(cudaMalloc(&droutes, (size_t)64 * 48));
    std::vector<__nv_bfloat16> hx;
    for (int smp = 0; smp < 3; ++smp) {
        make_random_bf16(hx, (size_t)16 * HIDDEN_DIM, 7100 + smp, 1.0f);
        for (int l = 0; l < std::min(nl, 3); ++l) {
            auto& moe = w.layers[l].moe;
            if (!moe.gate_weight) continue;
            LayerMoeWeights lw = moe; lw.gate_bias = dbias;
            for (int M : {1, 4, 6, 8, 16}) {
                upload(dx, hx.data(), (size_t)M * HIDDEN_DIM * 2);
                CHECK(moe_ws.route_sp(dx, lw, droutes, M, 0));
                old_router_mma_probe<1><<<dim3((E + 7) / 8, 1), 32, 0>>>(
                    dx, moe.gate_weight, dlog, M, E);
                CHECK(cudaDeviceSynchronize());
                std::vector<float> ol((size_t)M * E);
                readback(ol.data(), dlog, ol.size() * 4);
                std::vector<v2_prefill_detail::Route48> hr(M);
                readback(hr.data(), droutes, (size_t)M * 48);
                int mism = 0; int max_row_mism = 0;
                for (int t = 0; t < M; ++t) {
                    const float* row = &ol[(size_t)t * E];
                    std::vector<int> idx(E);
                    for (int e = 0; e < E; ++e) idx[e] = e;
                    auto sc = [&](int e) {
                        float z = row[e];
                        float sp = z > 20.f ? z : log1pf(expf(z));
                        return sqrtf(sp);
                    };
                    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                        [&](int a, int b) { float sa = sc(a), sb = sc(b); return sa != sb ? sa > sb : a < b; });
                    std::vector<int> ref(idx.begin(), idx.begin() + K);
                    std::sort(ref.begin(), ref.end());
                    std::vector<int> got(K);
                    for (int j = 0; j < K; ++j) got[j] = hr[t].ids[j];
                    if (ref != got) { ++mism; max_row_mism = std::max(max_row_mism, 1); }
                }
                printf("layer=%d smp=%d M=%d top6_mismatch=%d\n", l, smp, M, mism);
            }
        }
    }
    cudaFree(dx); cudaFree(dlog); cudaFree(dbias); cudaFree(droutes);
}

// ---------------------------------------------------------------------------
static NsaMhcState* g_nsa_a = nullptr;
static NsaMhcState* g_nsa_b = nullptr;
static void test_kv(ResidentModelWeights& w, Fp8GemmWorkspace& fp8, int layer) {
    printf("\n=== KV/compressor/index handoff: V1 sequential vs V2 cyclic (layer %d, M=1032) ===\n", layer);
    auto& attn = w.layers[layer].attn;
    const int M = []{ const char* e = std::getenv("DSV41_PROBE_KV_M"); return (e && *e) ? std::atoi(e) : 1032; }();
    const int M_pad = (M + 3) & ~3, chunk_start = 0;
    const int max_rows = 2048, max_seq = 4096;
    std::vector<__nv_bfloat16> hx;
    make_random_bf16(hx, (size_t)M * HIDDEN_DIM, 31337, 0.7f);
    __nv_bfloat16 *dx; CHECK(cudaMalloc(&dx, hx.size() * 2));
    upload(dx, hx.data(), hx.size() * 2);
    __nv_bfloat16 *outA, *outB;
    CHECK(cudaMalloc(&outA, (size_t)M * HIDDEN_DIM * 2));
    CHECK(cudaMalloc(&outB, (size_t)M * HIDDEN_DIM * 2));

    NsaMhcState sA, sB;
    CHECK(sA.init(0, max_seq, max_rows, 4));
    CHECK(sB.init(0, max_seq, max_rows, 4));
    CHECK(sA.reset(0));
    CHECK(sB.reset(0));

    // V1 reference: sequential prefill rows at start_pos=0.
    CHECK(sA.attention_prefill(layer, dx, attn, fp8, 0, M, outA, 0));
    CHECK(cudaDeviceSynchronize());

    // V2 emulation: run cyclic local prep on one GPU for all four ranks, assemble,
    // then run v2_attn_state.
    const NsaMhcState::V2Buffers nv = sB.v2_buffers();
    const int local_pad = M_pad / 4;
    std::vector<__nv_bfloat16> kv_glob((size_t)M_pad * HEAD_DIM, __float2bfloat16(0.f));
    const bool has_comp = attn.has_compressor;
    const int nwhich = (attn.compress_ratio == 2) ? 2 : 1;
    std::vector<float> cglob[2];
    for (int q = 0; q < 2; ++q) cglob[q].assign((size_t)M_pad * HEAD_DIM, 0.f);
    std::vector<__nv_bfloat16> xloc_buf;
    __nv_bfloat16* dloc = nullptr;
    CHECK(cudaMalloc(&dloc, (size_t)local_pad * HIDDEN_DIM * 2));
    std::vector<__nv_bfloat16> kvloc((size_t)local_pad * HEAD_DIM);
    std::vector<uint8_t> agloc((size_t)local_pad * 1024);
    for (int r = 0; r < 4; ++r) {
        int lv = (r < M) ? (M - r + 3) / 4 : 0;
        xloc_buf.clear();
        for (int j = 0; j < local_pad; ++j) {
            int g = 4 * j + r;
            if (j < lv) xloc_buf.insert(xloc_buf.end(), hx.begin() + (size_t)g * HIDDEN_DIM,
                                        hx.begin() + (size_t)(g + 1) * HIDDEN_DIM);
            else xloc_buf.insert(xloc_buf.end(), HIDDEN_DIM, __float2bfloat16(0.f));
        }
        upload(dloc, xloc_buf.data(), xloc_buf.size() * 2);
        CHECK(sB.v2_attn_prep(layer, attn, fp8, chunk_start, r, lv, local_pad, false, dloc, 0));
        CHECK(cudaDeviceSynchronize());
        readback(kvloc.data(), nv.kv_local, kvloc.size() * 2);
        for (int j = 0; j < local_pad; ++j) {
            int g = 4 * j + r;
            if (g < M_pad) memcpy(&kv_glob[(size_t)g * HEAD_DIM], &kvloc[(size_t)j * HEAD_DIM], HEAD_DIM * 2);
        }
        if (has_comp) {
            for (int which = 0; which < nwhich; ++which) {
                for (int half = 0; half < 2; ++half) {
                    CHECK(sB.v2_comp_pack(which, half, lv, local_pad, 0));
                    CHECK(cudaDeviceSynchronize());
                    readback(agloc.data(), nv.ag_local, agloc.size());
                    const float* f = reinterpret_cast<const float*>(agloc.data());
                    for (int j = 0; j < local_pad; ++j) {
                        int g = 4 * j + r;
                        if (g < M_pad)
                            memcpy(&cglob[which][(size_t)g * 512 + half * 256], &f[(size_t)j * 256], 256 * 4);
                    }
                }
            }
        }
    }
    CHECK(cudaMemcpy(nv.kv_full, kv_glob.data(), kv_glob.size() * 2, cudaMemcpyHostToDevice));
    if (has_comp) {
        for (int which = 0; which < nwhich; ++which) {
            for (int half = 0; half < 2; ++half) {
                std::vector<float> packed((size_t)M_pad * 256, 0.f);
                for (int g = 0; g < M; ++g)
                    memcpy(&packed[(size_t)g * 256], &cglob[which][(size_t)g * 512 + half * 256], 256 * 4);
                upload(nv.ag_full, packed.data(), packed.size() * 4);
                CHECK(sB.v2_comp_unpack(which, half, M, M_pad, 0));
            }
        }
    }
    CHECK(sB.v2_attn_state(layer, attn, fp8, chunk_start, 0, M, M_pad,
                           (M + 3) / 4, local_pad, false, true, 0));
    CHECK(cudaDeviceSynchronize());
    cudaFree(dloc);

    // Compare rings / tails / comp_kv / index_k.
    auto pa = sA.prefix_buffers();
    auto pb = sB.prefix_buffers();
    auto sa = sA.v2_state_buffers();
    auto sb = sB.v2_state_buffers();
    int bank = layer_kv_bank(layer);
    size_t ring_bytes = (size_t)32 * WINDOW_SIZE * HEAD_DIM * 2; // check all layers ring? just layer's slice
    std::vector<__nv_bfloat16> ra((size_t)WINDOW_SIZE * HEAD_DIM), rb((size_t)WINDOW_SIZE * HEAD_DIM);
    readback(ra.data(), pa.windows + (size_t)layer * WINDOW_SIZE * HEAD_DIM, ra.size() * 2);
    readback(rb.data(), pb.windows + (size_t)layer * WINDOW_SIZE * HEAD_DIM, rb.size() * 2);
    int rdiff = 0;
    for (size_t i = 0; i < ra.size(); ++i)
        rdiff += __bfloat16_as_ushort(ra[i]) != __bfloat16_as_ushort(rb[i]);
    std::vector<float> ta(6 * HEAD_DIM), tb(6 * HEAD_DIM);
    readback(ta.data(), pa.kv_tail, ta.size() * 4); readback(tb.data(), pb.kv_tail, tb.size() * 4);
    int ktdiff = 0;
    for (size_t i = 0; i < ta.size(); ++i) ktdiff += memcmp(&ta[i], &tb[i], 4) != 0;
    readback(ta.data(), pa.score_tail, ta.size() * 4); readback(tb.data(), pb.score_tail, tb.size() * 4);
    int stdiff = 0;
    for (size_t i = 0; i < ta.size(); ++i) stdiff += memcmp(&ta[i], &tb[i], 4) != 0;
    int cdiff = 0, icdiff = 0;
    if (bank >= 0 && sa.comp_kv[bank]) {
        int ng = (M + attn.compress_ratio - 1) / attn.compress_ratio + 2;
        std::vector<__nv_bfloat16> ca((size_t)ng * HEAD_DIM), cb((size_t)ng * HEAD_DIM);
        readback(ca.data(), sa.comp_kv[bank], ca.size() * 2);
        readback(cb.data(), sb.comp_kv[bank], cb.size() * 2);
        for (size_t i = 0; i < ca.size(); ++i)
            cdiff += __bfloat16_as_ushort(ca[i]) != __bfloat16_as_ushort(cb[i]);
        std::vector<__nv_bfloat16> ia((size_t)ng * INDEX_HEAD_DIM), ib((size_t)ng * INDEX_HEAD_DIM);
        readback(ia.data(), sa.index_k[bank], ia.size() * 2);
        readback(ib.data(), sb.index_k[bank], ib.size() * 2);
        for (size_t i = 0; i < ia.size(); ++i)
            icdiff += __bfloat16_as_ushort(ia[i]) != __bfloat16_as_ushort(ib[i]);
    }
    printf("state diffs: ring=%d kv_tail=%d score_tail=%d comp_kv=%d index_k=%d\n",
           rdiff, ktdiff, stdiff, cdiff, icdiff);

    // Decode step outputs from both states: build d_step on host/device and compare
    // attention_decode_graph outputs for M=1,4,6 at pos=M.
    auto* d_step = reinterpret_cast<DeviceStepState*>(0);
    CHECK(cudaMalloc((void**)&d_step, sizeof(DeviceStepState)));
    __nv_bfloat16 *xstep, *oA, *oB;
    CHECK(cudaMalloc(&xstep, (size_t)8 * HIDDEN_DIM * 2));
    CHECK(cudaMalloc(&oA, (size_t)8 * HIDDEN_DIM * 2));
    CHECK(cudaMalloc(&oB, (size_t)8 * HIDDEN_DIM * 2));
    std::vector<__nv_bfloat16> hxs;
    make_random_bf16(hxs, (size_t)8 * HIDDEN_DIM, 9191, 0.8f);
    upload(xstep, hxs.data(), hxs.size() * 2);
    for (int MS : {1, 4, 6}) {
        DeviceStepState hs{};
        hs.start_pos = M;
        hs.rows = MS;
        for (int r = 0; r < MS; ++r) {
            hs.tokens[r] = 100 + r;
            hs.positions[r] = M + r;
            hs.parent[r] = r - 1;
            hs.anc_mask[r] = (r == 63) ? ~0ull : ((1ull << (r + 1)) - 1);
        }
        upload(d_step, &hs, sizeof(hs));
        CHECK(sA.attention_decode_graph(layer, xstep, attn, fp8, d_step, MS, oA, 0));
        CHECK(sB.attention_decode_graph(layer, xstep, attn, fp8, d_step, MS, oB, 0));
        CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> a((size_t)MS * HIDDEN_DIM), b((size_t)MS * HIDDEN_DIM);
        readback(a.data(), oA, a.size() * 2); readback(b.data(), oB, b.size() * 2);
        int diff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            diff += __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]);
        double cos = cosine_diff(oA, oB, (size_t)MS * HIDDEN_DIM, true);
        printf("decode attention from stateA vs stateB M=%d bf16_diff=%d/%zu cos=%.9f\n",
               MS, diff, a.size(), cos);
        // timing
        double us = bench_us([&] { CHECK(sA.attention_decode_graph(layer, xstep, attn, fp8,
                                                                   d_step, MS, oA, 0)); }, 30, 3);
        printf("  attention_decode_graph M=%d: %.1f us/layer -> 40L=%.2f ms\n", MS, us, us * 40.0 / 1000.0);
    }
    cudaFree((void*)d_step); cudaFree(xstep); cudaFree(oA); cudaFree(oB);
    cudaFree(dx); cudaFree(outA); cudaFree(outB);
    sA.shutdown(); sB.shutdown();
}

// Profile decode attention with V1-style contiguous weight views vs V2 strided views.
static void test_attn_variants(ResidentModelWeights& w, Fp8GemmWorkspace& fp8, int layer) {
    printf("\n=== decode attention: V2 strided wo_b views vs contiguous copies (layer %d) ===\n", layer);
    auto& attn = w.layers[layer].attn;
    if (!attn.wo_b_full.weight) return;
    const int Mpre = 40;
    const int max_rows = 1024, max_seq = 2048;
    std::vector<__nv_bfloat16> hx;
    make_random_bf16(hx, (size_t)Mpre * HIDDEN_DIM, 6161, 0.7f);
    std::vector<__nv_bfloat16> hxs;
    make_random_bf16(hxs, (size_t)8 * HIDDEN_DIM, 7171, 0.8f);
    __nv_bfloat16 *dx, *xstep, *o1, *o2, *o3;
    CHECK(cudaMalloc(&dx, hx.size() * 2)); upload(dx, hx.data(), hx.size() * 2);
    CHECK(cudaMalloc(&xstep, hxs.size() * 2)); upload(xstep, hxs.data(), hxs.size() * 2);
    CHECK(cudaMalloc(&o1, (size_t)8 * HIDDEN_DIM * 2));
    CHECK(cudaMalloc(&o2, (size_t)8 * HIDDEN_DIM * 2));
    CHECK(cudaMalloc(&o3, (size_t)8 * HIDDEN_DIM * 2));
    NsaMhcState s; CHECK(s.init(0, max_seq, max_rows, 4)); CHECK(s.reset(0));
    CHECK(s.attention_prefill(layer, dx, attn, fp8, 0, Mpre, o1, 0));
    CHECK(cudaDeviceSynchronize());

    // Build contiguous rank-0 copies of wq_b/wo_a/wo_b views.
    LayerAttnWeights cv = attn;
    uint8_t *wb_w, *wb_s, *wa_w, *wa_s, *ob_w, *ob_s;
    const int wqb_rows = attn.wq_b.rows, wqb_cols = attn.wq_b.cols;
    const int woa_rows = attn.wo_a.rows, woa_cols = attn.wo_a.cols;
    const int wob_rows = attn.wo_b.rows, wob_cols = attn.wo_b.cols;
    CHECK(cudaMalloc(&wb_w, (size_t)wqb_rows * wqb_cols));
    CHECK(cudaMalloc(&wb_s, (size_t)(wqb_rows / 32) * (wqb_cols / 32)));
    CHECK(cudaMalloc(&wa_w, (size_t)woa_rows * woa_cols));
    CHECK(cudaMalloc(&wa_s, (size_t)(woa_rows / 32) * (woa_cols / 32)));
    CHECK(cudaMalloc(&ob_w, (size_t)wob_rows * wob_cols));
    CHECK(cudaMalloc(&ob_s, (size_t)(wob_rows / 32) * (wob_cols / 32)));
    copy_to_contig(attn.wq_b, wb_w, wb_s, wqb_rows, wqb_cols);
    copy_to_contig(attn.wo_a, wa_w, wa_s, woa_rows, woa_cols);
    copy_to_contig(attn.wo_b, ob_w, ob_s, wob_rows, wob_cols);
    cv.wq_b = attn.wq_b; cv.wq_b.weight = wb_w; cv.wq_b.scale = wb_s; cv.wq_b.lt_scale = nullptr;
    cv.wo_a = attn.wo_a; cv.wo_a.weight = wa_w; cv.wo_a.scale = wa_s; cv.wo_a.lt_scale = nullptr;
    cv.wo_b = attn.wo_b; cv.wo_b.weight = ob_w; cv.wo_b.scale = ob_s; cv.wo_b.lt_scale = nullptr;
    cv.wo_b.ld = 0; cv.wo_b.ld_scale = 0;

    DeviceStepState* d_step; CHECK(cudaMalloc((void**)&d_step, sizeof(DeviceStepState)));
    for (int MS : {1, 4, 6, 8}) {
        DeviceStepState hs{};
        hs.start_pos = Mpre; hs.rows = MS;
        for (int r = 0; r < MS; ++r) {
            hs.tokens[r] = 200 + r; hs.positions[r] = Mpre + r; hs.parent[r] = r - 1;
            hs.anc_mask[r] = (r == 63) ? ~0ull : ((1ull << (r + 1)) - 1);
        }
        upload(d_step, &hs, sizeof(hs));
        CHECK(s.attention_decode_graph(layer, xstep, attn, fp8, d_step, MS, o1, 0));
        CHECK(s.attention_decode_graph(layer, xstep, cv, fp8, d_step, MS, o2, 0));
        CHECK(cudaDeviceSynchronize());
        size_t n = (size_t)MS * HIDDEN_DIM;
        std::vector<__nv_bfloat16> a(n), b(n);
        readback(a.data(), o1, n * 2); readback(b.data(), o2, n * 2);
        int diff = 0; double mx = 0;
        for (size_t i = 0; i < n; ++i) {
            if (__bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i])) ++diff;
            mx = std::max(mx, (double)std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
        }
        double us_s = bench_us([&] { CHECK(s.attention_decode_graph(layer, xstep, attn, fp8,
                                                                    d_step, MS, o1, 0)); }, 30, 3);
        double us_c = bench_us([&] { CHECK(s.attention_decode_graph(layer, xstep, cv, fp8,
                                                                    d_step, MS, o2, 0)); }, 30, 3);
        printf("M=%d strided-vs-contig bf16_diff=%d/%zu max=%.3g  us strided=%.1f contig=%.1f -> 40L strided=%.2f ms\n",
               MS, diff, n, mx, us_s, us_c, us_s * 40.0 / 1000.0);
    }
    cudaFree((void*)d_step); cudaFree(dx); cudaFree(xstep); cudaFree(o1); cudaFree(o2); cudaFree(o3);
    cudaFree(wb_w); cudaFree(wb_s); cudaFree(wa_w); cudaFree(wa_s); cudaFree(ob_w); cudaFree(ob_s);
    s.shutdown();
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "gemm";
    int nl = argc > 2 ? std::atoi(argv[2]) : 3;
    int rank = argc > 3 ? std::atoi(argv[3]) : 0;
    std::string model_dir = argc > 4 ? argv[4]
        : "/home/btgs_spark/models/aldrise_dsv41_1214/deepseek-ai--DeepSeek-V4.1-Flash-1214";
    printf("mode=%s nl=%d rank=%d model=%s\n", mode.c_str(), nl, rank, model_dir.c_str());
    cudaFree(0);
    ResidentModelWeights w;
    Tp3WeightLoader loader;
    auto t0 = now_us();
    require(loader.load(model_dir.c_str(), rank, &w, 0, nl, false, 4.0, 4),
            "weight loader failed");
    CHECK(cudaDeviceSynchronize());
    printf("loaded %d layers in %.2f s\n", nl, (now_us() - t0) * 1e-6);
    Fp8GemmWorkspace fp8;
    CHECK(fp8.init(2048, 32768, 32768));
    printf("fp8 ws %zu MB\n", fp8.allocated_bytes() >> 20);
    if (mode == "gemm" || mode == "all") {
        test_wo_b(w, fp8, 0);
    }
    if (mode == "shared" || mode == "moe" || mode == "all" || mode == "router") {
        Mxfp4MoeWorkspace moe_ws;
        CHECK(moe_ws.init(64, 4));
        if (mode == "shared" || mode == "all") test_shared(w, fp8, moe_ws, 0);
        if (mode == "moe" || mode == "all") test_moe(w, fp8, moe_ws, 0);
        if (mode == "router") test_router_real(w, moe_ws, nl);
        moe_ws.shutdown();
    }
    if ((mode == "kv" || mode == "all") && nl > 2) {
        test_kv(w, fp8, 2);
    }
    if ((mode == "attn" || mode == "all") && nl > 0) {
        test_attn_variants(w, fp8, 0);
    }
    if ((mode == "prefill_attn" || mode == "all") && nl > 0) {
        test_prefill_attn(w, fp8, 0);
    }
    loader.free_all();
    fp8.shutdown();
    CHECK(cudaDeviceSynchronize());
    return 0;
}
