// Compare V2 sp64 fused attention kernel against V1 tp4fast p16 fused kernel
// on identical synthetic inputs (heads 0..15) for ratio 0/2/1.
#include "dsv41_aldrise.cuh"
#include "nsa_rope_quant_impl.cuh"
#include "tp4_fast_attn.cuh"
#include "v2_sp64_attn.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace aldrise_dsv41;
#define CHECK(a) do { cudaError_t e_=(a); if(e_!=cudaSuccess){fprintf(stderr,"CUDA %d %s: %s\n",__LINE__,#a,cudaGetErrorString(e_));exit(2);} } while(0)

static void run_case(int start_pos, int ratio, int M) {
    const int max_pos = start_pos + M + 4;
    std::vector<__nv_bfloat16> hq64((size_t)M * 64 * 512), hq16((size_t)M * 16 * 512);
    std::vector<__nv_bfloat16> hwin((size_t)(start_pos + M + 128) * 512);
    std::vector<__nv_bfloat16> hcomp((size_t)(max_pos + 2) * 512);
    std::vector<float> hsink64(64), hsink16(16);
    std::mt19937 rng(12345 + start_pos * 7 + ratio);
    std::normal_distribution<float> nd(0.f, 0.5f);
    for (auto& v : hq64) v = __float2bfloat16_rn(nd(rng));
    for (int r = 0; r < M; ++r)
        for (int h = 0; h < 16; ++h)
            for (int d = 0; d < 512; ++d)
                hq16[((size_t)r * 16 + h) * 512 + d] = hq64[((size_t)r * 64 + h) * 512 + d];
    for (auto& v : hwin) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : hcomp) v = __float2bfloat16_rn(nd(rng));
    for (int i = 0; i < 64; ++i) hsink64[i] = 0.5f + 0.01f * i;
    for (int i = 0; i < 16; ++i) hsink16[i] = hsink64[i];
    std::vector<int32_t> htopk;
    if (ratio > 0) {
        htopk.assign((size_t)M * 512, -1);
        for (int r = 0; r < M; ++r) {
            int pos = start_pos + r;
            int vis = (pos + 1) / ratio;
            int cnt = std::min(512, vis);
            for (int j = 0; j < cnt; ++j) htopk[(size_t)r * 512 + j] = j;
        }
    }
    std::vector<float> hfreq((size_t)max_pos * 64);
    nsa_detail::build_yarn_cos_sin_host(hfreq, max_pos, ratio > 0);
    __nv_bfloat16 *dq64, *dq16, *dwin_full, *dwin_v2, *dcomp;
    float *dsink64, *dsink16, *dfreq;
    int32_t* dtopk = nullptr;
    uint8_t *o64, *s64, *o16, *s16;
    CHECK(cudaMalloc(&dq64, hq64.size() * 2)); CHECK(cudaMalloc(&dq16, hq16.size() * 2));
    CHECK(cudaMalloc(&dwin_full, (size_t)(128 + M) * 512 * 2));
    CHECK(cudaMalloc(&dwin_v2, (size_t)(128 + M) * 512 * 2));
    CHECK(cudaMalloc(&dcomp, hcomp.size() * 2));
    CHECK(cudaMalloc(&dsink64, 64 * 4)); CHECK(cudaMalloc(&dsink16, 16 * 4));
    CHECK(cudaMalloc(&dfreq, hfreq.size() * 4));
    CHECK(cudaMalloc(&o64, (size_t)M * 64 * 512)); CHECK(cudaMalloc(&s64, (size_t)M * 64 * 16));
    CHECK(cudaMalloc(&o16, (size_t)M * 16 * 512)); CHECK(cudaMalloc(&s16, (size_t)M * 16 * 16));
    CHECK(cudaMemcpy(dq64, hq64.data(), hq64.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dq16, hq16.data(), hq16.size() * 2, cudaMemcpyHostToDevice));
    // V1 cat layout: [0..127] past ring positions (absolute p<start_pos at p&127), [128 + r] current rows.
    std::vector<__nv_bfloat16> cat((size_t)(128 + M) * 512, __float2bfloat16(0.f));
    std::vector<__nv_bfloat16> win((size_t)(128 + M) * 512, __float2bfloat16(0.f));
    for (int r = 0; r < M; ++r) {
        // window rows: random "old" for past, current row r = hwin[r]
        for (int d = 0; d < 512; ++d) {
            cat[(size_t)(128 + r) * 512 + d] = hwin[(size_t)(start_pos + r) * 512 + d];
        }
    }
    // Put "past" tokens (if start_pos>0) in both: V1 ring slots p&127; V2 win indexed by abs pos - win_lo.
    int lo = std::max(0, start_pos - 127);
    int win_lo = lo;
    int old = start_pos - lo;
    for (int p = lo; p < start_pos; ++p) {
        int slot = p & 127;
        for (int d = 0; d < 512; ++d) cat[(size_t)slot * 512 + d] = hwin[(size_t)p * 512 + d];
        for (int d = 0; d < 512; ++d) win[(size_t)(p - lo) * 512 + d] = hwin[(size_t)p * 512 + d];
    }
    for (int r = 0; r < M; ++r)
        for (int d = 0; d < 512; ++d) win[(size_t)(old + r) * 512 + d] = hwin[(size_t)(start_pos + r) * 512 + d];
    CHECK(cudaMemcpy(dwin_full, cat.data(), cat.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dwin_v2, win.data(), win.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dcomp, hcomp.data(), hcomp.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dsink64, hsink64.data(), 64 * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dsink16, hsink16.data(), 16 * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dfreq, hfreq.data(), hfreq.size() * 4, cudaMemcpyHostToDevice));
    if (ratio > 0) {
        CHECK(cudaMalloc(&dtopk, htopk.size() * 4));
        CHECK(cudaMemcpy(dtopk, htopk.data(), htopk.size() * 4, cudaMemcpyHostToDevice));
    }
    // V1 p16 fused: window_kv past/current indexing uses slot = p<start_pos ? p&127 : 128+p-start_pos.
    // For start_pos=0 that is 128+p, matches cat. For start_pos>0, our cat has current rows at 128+r = 128+p-start_pos. good.
    tp4fast::sparse_attn_p16_fused_fp8(dq16, dwin_full, dcomp, dtopk, dsink16, dfreq,
                                        M, start_pos, o16, s16, 0, false);
    CHECK(cudaDeviceSynchronize());
    CHECK(sp64::sparse_attn_p64_fused_fp8<false>(dq64, dwin_v2, dcomp, dtopk, dsink64, dfreq,
                                                 M, start_pos, o64, s64, 0, 1, win_lo));
    CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> a16((size_t)M * 16 * 512), a64((size_t)M * 16 * 512);
    std::vector<uint8_t> sc16((size_t)M * 16 * 16), sc64((size_t)M * 16 * 16);
    CHECK(cudaMemcpy(a16.data(), o16, a16.size(), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(sc16.data(), s16, sc16.size(), cudaMemcpyDeviceToHost));
    // gather V2 heads 0..15
    {
        std::vector<uint8_t> full((size_t)M * 64 * 512), fs((size_t)M * 64 * 16);
        CHECK(cudaMemcpy(full.data(), o64, full.size(), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(fs.data(), s64, fs.size(), cudaMemcpyDeviceToHost));
        for (int r = 0; r < M; ++r) {
            memcpy(&a64[(size_t)r * 16 * 512], &full[(size_t)r * 64 * 512], 16 * 512);
            memcpy(&sc64[(size_t)r * 16 * 16], &fs[(size_t)r * 64 * 16], 16 * 16);
        }
    }
    int diff = 0, sdiff = 0; double mx = 0, dot = 0, na = 0, nb = 0, err2 = 0;
    auto un = [](uint8_t u) { float f = __half2float(__nv_cvt_fp8_to_halfraw(u, __NV_E4M3)); return f; };
    auto ue = [](uint8_t e) { return ldexpf(1.f, int(e) - 127); };
    for (int r = 0; r < M; ++r) for (int h = 0; h < 16; ++h) for (int d = 0; d < 512; ++d) {
        size_t i = ((size_t)r * 16 + h) * 512 + d;
        if (a16[i] != a64[i]) ++diff;
        int blk = d / 32;
        size_t si = ((size_t)r * 16 + h) * 16 + blk;
        if (sc16[si] != sc64[si]) ++sdiff;
        float va = un(a16[i]) * ue(sc16[si]);
        float vb = un(a64[i]) * ue(sc64[si]);
        mx = std::max(mx, (double)std::fabs(va - vb));
        dot += (double)va * vb; na += (double)va * va; nb += (double)vb * vb;
        err2 += (double)(va - vb) * (va - vb);
    }
    printf("start=%d ratio=%d M=%d: fp8_diff=%d/%zu scale_diff=%d/%zu cos=%.9f max=%.4g rms_a=%.4g rms_err=%.4g\n",
           start_pos, ratio, M, diff, a16.size(), sdiff, sc16.size(),
           dot / std::sqrt(na * nb), mx, std::sqrt(na / a16.size()),
           std::sqrt(err2 / a16.size()));
    cudaFree(dq64); cudaFree(dq16); cudaFree(dwin_full); cudaFree(dwin_v2); cudaFree(dcomp);
    cudaFree(dsink64); cudaFree(dsink16); cudaFree(dfreq); cudaFree(o64); cudaFree(s64);
    cudaFree(o16); cudaFree(s16); if (dtopk) cudaFree(dtopk);
}
int main() {
    run_case(0, 0, 64);
    run_case(0, 2, 64);
    run_case(64, 2, 64);
    run_case(64, 1, 64);
    run_case(300, 1, 64);
    return 0;
}
