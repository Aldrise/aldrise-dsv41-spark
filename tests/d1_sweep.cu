// D1 full 40-layer sweep probe (Spark 4, real 1214 weights).
#include "dsv41_aldrise.cuh"
#include "v2_decode_moe.cuh"
#include "v2_tma_moe.cuh"
#include "v2_prefill_kernels.cuh"
#include "v2_decode_plan.cuh"
#include <cublas_v2.h>
#include <algorithm>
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

static cudaStream_t g_st = nullptr;
static void require(bool ok, const char* what) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", what); std::exit(2); }
}
#define CHECK(a) do { cudaError_t e_=(a); if(e_!=cudaSuccess){fprintf(stderr,"CUDA line %d %s: %s\n",__LINE__,#a,cudaGetErrorString(e_));std::exit(2);} } while(0)


static void make_random_bf16(std::vector<__nv_bfloat16>& v, size_t n, uint32_t seed, float scale = 1.f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.f, scale);
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(d(rng));
}

template <class F>
static double bench_us(F f, int iters = 10, int warm = 2) {
    for (int i = 0; i < warm; ++i) f();
    cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    CHECK(cudaStreamSynchronize(g_st));
    CHECK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms = 0; CHECK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return 1000.0 * ms / iters;
}


template <class F>
static double bench_graph(F f, cudaStream_t st, int iters = 5) {
    cudaGraph_t g; cudaGraphExec_t ex;
    CHECK(cudaStreamSynchronize(st));
    CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    f();
    CHECK(cudaStreamEndCapture(st, &g));
    CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    CHECK(cudaGraphDestroy(g));
    for (int i = 0; i < 2; ++i) CHECK(cudaGraphLaunch(ex, st));
    cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    CHECK(cudaStreamSynchronize(st));
    CHECK(cudaEventRecord(a, st));
    for (int i = 0; i < iters; ++i) CHECK(cudaGraphLaunch(ex, st));
    CHECK(cudaEventRecord(b, st));
    CHECK(cudaEventSynchronize(b));
    float ms = 0; CHECK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a); cudaEventDestroy(b); cudaGraphExecDestroy(ex);
    return 1000.0 * ms / iters;
}

int main(int argc, char** argv) {
    int nl = argc > 1 ? std::atoi(argv[1]) : 40;
    int rank = argc > 2 ? std::atoi(argv[2]) : 0;
    std::string model_dir = argc > 3 ? argv[3]
        : "/home/btgs_spark/models/aldrise_dsv41_1214/deepseek-ai--DeepSeek-V4.1-Flash-1214";
    cudaFree(0);
    CHECK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking));
    ResidentModelWeights w;
    Tp3WeightLoader loader;
    auto t0 = cudaEventCreate(&(cudaEvent_t&)*(new cudaEvent_t));
    (void)t0;
    require(loader.load(model_dir.c_str(), rank, &w, 0, nl, false, 4.0, 4), "loader failed");
    CHECK(cudaStreamSynchronize(g_st));
    printf("loaded %d layers slab=%.2f GiB\n", nl, w.total_device_bytes / double(1ull << 30));

    // ---- Pack routed weights in place + build decode scale tables ----
    using C13 = v2_decode_moe::C13;
    using C2 = v2_decode_moe::C2;
    const size_t w1bytes = (size_t)E * I * (H / 2);
    const size_t sbytes = (size_t)E * I * (H / 32);
    const size_t w2bytes = (size_t)E * H * (I / 2);
    uint8_t *tw, *ts, *sarena; int* snext;
    CHECK(cudaMalloc(&tw, std::max(w1bytes, w2bytes)));
    CHECK(cudaMalloc(&ts, sbytes));
    CHECK(cudaMalloc(&sarena, (size_t)E * std::max(C13::cap, C2::cap)));
    CHECK(cudaMalloc(&snext, sizeof(int) * E));
    struct Scale { uint8_t *z13 = nullptr, *z2 = nullptr; int s13 = 0, s2 = 0; };
    std::vector<Scale> scales(nl);
    auto encode_one = [&](auto tag, const uint8_t* src, const uint8_t* up, uint8_t** dst,
                          int* stride) -> cudaError_t {
        using C = v2_decode_moe::Codec<decltype(tag)::value>;
        cudaError_t err = prepare_scales<decltype(tag)::value>(sarena, src, up, snext, nullptr, g_st);
        if (err != cudaSuccess) return err;
        CHECK(cudaStreamSynchronize(g_st));
        std::vector<int> nh(E);
        CHECK(cudaMemcpy(nh.data(), snext, sizeof(int) * E, cudaMemcpyDeviceToHost));
        int words = *std::max_element(nh.begin(), nh.end());
        int st = C::fixed + 4 * words;
        uint8_t* d; CHECK(cudaMalloc(&d, (size_t)E * st));
        CHECK(cudaMemcpy2D(d, st, sarena, C::cap, st, E, cudaMemcpyDeviceToDevice));
        *dst = d; *stride = st;
        return cudaSuccess;
    };
    auto ck0 = [](cudaError_t e, const char* wh) { if (e != cudaSuccess) { fprintf(stderr, "err %s: %s\n", wh, cudaGetErrorString(e)); std::exit(2); } };
    for (int l = 0; l < nl; ++l) {
        auto& moe = w.layers[l].moe;
        auto& r = moe.routed;
        if (!r.w1_weight || r.num_experts != E || r.inter_dim != I) continue;
        ck0(encode_one(std::integral_constant<int, N13>{}, r.w1_scale, r.w3_scale, &scales[l].z13, &scales[l].s13), "z13");
        ck0(encode_one(std::integral_constant<int, N2>{}, r.w2_scale, nullptr, &scales[l].z2, &scales[l].s2), "z2");
        uint8_t* w1 = const_cast<uint8_t*>(r.w1_weight);
        uint8_t* s1 = const_cast<uint8_t*>(r.w1_scale);
        uint8_t* w3 = const_cast<uint8_t*>(r.w3_weight);
        uint8_t* s3 = const_cast<uint8_t*>(r.w3_scale);
        uint8_t* w2 = const_cast<uint8_t*>(r.w2_weight);
        CHECK(pack_w13(w1, s1, tw, ts, g_st));
        CHECK(cudaMemcpyAsync(w1, tw, w1bytes, cudaMemcpyDeviceToDevice, g_st));
        CHECK(cudaMemcpyAsync(s1, ts, sbytes, cudaMemcpyDeviceToDevice, g_st));
        CHECK(pack_w13(w3, s3, tw, ts, g_st));
        CHECK(cudaMemcpyAsync(w3, tw, w1bytes, cudaMemcpyDeviceToDevice, g_st));
        CHECK(cudaMemcpyAsync(s3, ts, sbytes, cudaMemcpyDeviceToDevice, g_st));
        CHECK(pack_w2(w2, tw, g_st));
        CHECK(cudaMemcpyAsync(w2, tw, w2bytes, cudaMemcpyDeviceToDevice, g_st));
    }
    CHECK(cudaStreamSynchronize(g_st));
    printf("packed routed + scale tables\n");

    // ---- Attention sweep ----
    {
        Fp8GemmWorkspace fp8;
        CHECK(fp8.init(128, 32768, 32768));
        NsaMhcState nsa;
        CHECK(nsa.init(0, 135168, 128, 4));
        CHECK(nsa.reset(g_st));
        const int maxM = 8;
        std::vector<__nv_bfloat16> hx, hxs;
        make_random_bf16(hx, (size_t)maxM * HIDDEN_DIM, 5150, 0.8f);
        make_random_bf16(hxs, (size_t)maxM * HIDDEN_DIM, 6161, 0.8f);
        __nv_bfloat16 *xstep, *out;
        DeviceStepState* d_step;
        CHECK(cudaMalloc(&xstep, hx.size() * 2));
        CHECK(cudaMalloc(&out, (size_t)maxM * HIDDEN_DIM * 2));
        CHECK(cudaMalloc((void**)&d_step, sizeof(DeviceStepState)));
        for (int pos0 : {48, 1032}) {
        for (int M : {1, 4, 6, 8}) {
            DeviceStepState hs{};
            hs.start_pos = pos0; hs.rows = M;
            for (int r = 0; r < M; ++r) {
                hs.tokens[r] = 300 + r; hs.positions[r] = pos0 + r; hs.parent[r] = r - 1;
                hs.anc_mask[r] = (r == 63) ? ~0ull : ((1ull << (r + 1)) - 1);
            }
            CHECK(cudaMemcpy(d_step, &hs, sizeof(hs), cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(xstep, hxs.data(), hxs.size() * 2, cudaMemcpyHostToDevice));
            auto run_all = [&] {
                for (int l = 0; l < nl; ++l)
                    CHECK(nsa.attention_decode_graph(l, xstep, w.layers[l].attn, fp8, d_step, M, out, g_st));
            };
            double us = bench_graph(run_all, g_st, 5);
            printf("ATTN sweep pos=%d M=%d: %.2f us/40L = %.2f ms/step (%.1f us/layer)\n",
                   pos0, M, us, us / 1000.0, us / nl);
        }
        }
        // GEMM breakdown across 40 layers (captured graph, cold layer weights)
        {
            __nv_bfloat16 *xq, *xqr, *xatt, *yqkv, *yq, *yog, *yout;
            CHECK(cudaMalloc(&xq, (size_t)maxM * HIDDEN_DIM * 2));
            CHECK(cudaMalloc(&xqr, (size_t)maxM * Q_LORA_RANK * 2));
            CHECK(cudaMalloc(&xatt, (size_t)maxM * 16 * HEAD_DIM * 2));
            CHECK(cudaMalloc(&yqkv, (size_t)maxM * (Q_LORA_RANK + HEAD_DIM) * 2));
            CHECK(cudaMalloc(&yq, (size_t)maxM * 16 * HEAD_DIM * 2));
            CHECK(cudaMalloc(&yog, (size_t)maxM * 2 * O_LORA_RANK * 2));
            CHECK(cudaMalloc(&yout, (size_t)maxM * HIDDEN_DIM * 2));
            CHECK(cudaMemset(xq, 0, (size_t)maxM * HIDDEN_DIM * 2));
            CHECK(cudaMemset(xqr, 0, (size_t)maxM * Q_LORA_RANK * 2));
            CHECK(cudaMemset(xatt, 0, (size_t)maxM * 16 * HEAD_DIM * 2));
            for (int M : {4, 8}) {
                double t_qkv = bench_graph([&] {
                    for (int l = 0; l < nl; ++l)
                        CHECK(fp8.gemm_bf16_out(xq, w.layers[l].attn.wqkv_a, yqkv, M, g_st));
                }, g_st, 5);
                double t_qb = bench_graph([&] {
                    for (int l = 0; l < nl; ++l)
                        CHECK(fp8.gemm_bf16_out(xqr, w.layers[l].attn.wq_b, yq, M, g_st));
                }, g_st, 5);
                double t_oa = bench_graph([&] {
                    for (int l = 0; l < nl; ++l)
                        CHECK(fp8.grouped_woa_bf16(xatt, w.layers[l].attn.wo_a, yog, M, 2, g_st));
                }, g_st, 5);
                double t_ob = bench_graph([&] {
                    for (int l = 0; l < nl; ++l)
                        CHECK(fp8.gemm_bf16_out(yog, w.layers[l].attn.wo_b, yout, M, g_st));
                }, g_st, 5);
                printf("ATTN GEMMs M=%d: wqkv=%.2f wq_b=%.2f wo_a=%.2f wo_b=%.2f sum=%.2f ms/40L\n",
                       M, t_qkv/1000, t_qb/1000, t_oa/1000, t_ob/1000,
                       (t_qkv+t_qb+t_oa+t_ob)/1000);
            }
            cudaFree(xq); cudaFree(xqr); cudaFree(xatt); cudaFree(yqkv); cudaFree(yq); cudaFree(yog); cudaFree(yout);
        }
        {
            const int M = 4;
            __nv_bfloat16 *hbuf, *hnorm;
            float *pre, *post, *comb;
            CHECK(cudaMalloc(&hbuf, (size_t)M * HC_FLAT_DIM * 2));
            CHECK(cudaMalloc(&hnorm, (size_t)M * HIDDEN_DIM * 2));
            CHECK(cudaMalloc(&pre, (size_t)M * HC_MULT * 4));
            CHECK(cudaMalloc(&post, (size_t)M * HC_MULT * 4));
            CHECK(cudaMalloc(&comb, (size_t)M * HC_MULT * HC_MULT * 4));
            CHECK(cudaMemset(hbuf, 0, (size_t)M * HC_FLAT_DIM * 2));
            double t_mhc = bench_graph([&] {
                for (int l = 0; l < nl; ++l) {
                    const auto& m = w.layers[l].mhc;
                    CHECK(nsa.mhc_compute_coeffs(hbuf, m.hc_attn_fn, m.hc_attn_scale, m.hc_attn_base,
                                                 pre, post, comb, M, g_st));
                    CHECK(nsa.mhc_compute_coeffs(hbuf, m.hc_ffn_fn, m.hc_ffn_scale, m.hc_ffn_base,
                                                 pre, post, comb, M, g_st));
                }
            }, g_st, 5);
            double t_post = bench_graph([&] {
                for (int l = 0; l < nl; ++l)
                    CHECK(nsa.mhc_post_expand(hnorm, hbuf, post, comb, hbuf, M, g_st));
            }, g_st, 5);
            printf("MHC 80 coeffs=%.2f ms/step, 40 post_expand=%.2f ms\n", t_mhc / 1000, t_post / 1000);
            cudaFree(hbuf); cudaFree(hnorm); cudaFree(pre); cudaFree(post); cudaFree(comb);
        }
        cudaFree(xstep); cudaFree(out); cudaFree((void*)d_step);
        nsa.shutdown(); fp8.shutdown();
    }

    // ---- MoE sweep ----
    {
        Fp8GemmWorkspace fp8;
        CHECK(fp8.init(64, 32768, 32768));
        Mxfp4MoeWorkspace moe_ws;
        CHECK(moe_ws.init(64, 4));
        const int maxM = 8;
        const size_t pairs = (size_t)maxM * K;
        uint8_t *y, *ys, *xf, *xs;
        bf16* out; float* shared;
        CHECK(cudaMalloc(&y, pairs * I)); CHECK(cudaMalloc(&ys, pairs * N2));
        CHECK(cudaMalloc(&xf, (size_t)64 * H)); CHECK(cudaMalloc(&xs, (size_t)64 * N13));
        CHECK(cudaMalloc(&out, (size_t)64 * H * 2));
        CHECK(cudaMalloc(&shared, (size_t)64 * H * 4));
        std::vector<v2_decode_moe::Plan*> plans(nl);
        std::vector<uint8_t*> routes_v(nl);
        for (int l = 0; l < nl; ++l) {
            CHECK(cudaMalloc((void**)&plans[l], sizeof(v2_decode_moe::Plan)));
            CHECK(cudaMalloc((void**)&routes_v[l], (size_t)64 * 48));
        }
        __nv_bfloat16* dx;
        CHECK(cudaMalloc(&dx, (size_t)maxM * H * 2));
        for (int correlated = 0; correlated < 2; ++correlated) {
            printf("\n--- MoE sweep (%s routing) ---\n", correlated ? "correlated" : "random");
            std::vector<__nv_bfloat16> base;
            make_random_bf16(base, (size_t)maxM * H, 4242 + correlated, 1.f);
            if (correlated) {
                std::vector<__nv_bfloat16> row0(base.begin(), base.begin() + H);
                std::mt19937 rng(99); std::normal_distribution<float> nd(0.f, 0.03f);
                for (int r = 1; r < maxM; ++r)
                    for (int c = 0; c < H; ++c)
                        base[r * H + c] = __float2bfloat16_rn(
                            __bfloat162float(row0[c]) * (1.f + nd(rng)));
            }
            for (int M : {1, 3, 4, 6, 8}) {
                CHECK(cudaMemcpy(dx, base.data(), (size_t)M * H * 2, cudaMemcpyHostToDevice));
                CHECK(fp8.quantize_act(dx, xf, xs, M, HIDDEN_DIM, g_st));
                // Prebuild plans for all layers and count active experts.
                int sum_active = 0;
                for (int l = 0; l < nl; ++l) {
                    CHECK(moe_ws.route_sp(dx, w.layers[l].moe, routes_v[l], M, g_st));
                    k_v2_build_decode_plan<<<1, 512, 0, g_st>>>(plans[l],
                        reinterpret_cast<const v2_decode_plan_detail::Route48*>(routes_v[l]), M);
                    if (l == 0) CHECK(cudaGetLastError());
                    CHECK(cudaStreamSynchronize(g_st));
                    v2_decode_moe::Plan hp{};
                    CHECK(cudaMemcpy(&hp, plans[l], sizeof(hp), cudaMemcpyDeviceToHost));
                    sum_active += hp.active;
                }
                CHECK(cudaStreamSynchronize(g_st));
                double t_route = bench_graph([&] {
                    for (int l = 0; l < nl; ++l)
                        CHECK(moe_ws.route_sp(dx, w.layers[l].moe, routes_v[l], M, g_st));
                }, g_st, 5);
                double t_quant = bench_graph([&] {
                    for (int l = 0; l < nl; ++l)
                        CHECK(fp8.quantize_act(dx, xf, xs, M, HIDDEN_DIM, g_st));
                }, g_st, 5);
                double t_plan = bench_graph([&] {
                    for (int l = 0; l < nl; ++l)
                        k_v2_build_decode_plan<<<1, 512, 0, g_st>>>(plans[l],
                            reinterpret_cast<const v2_decode_plan_detail::Route48*>(routes_v[l]), M);
                }, g_st, 5);
                double t_shared = bench_graph([&] {
                    for (int l = 0; l < nl; ++l)
                        CHECK(moe_ws.v2_shared_fp32(xf, xs, w.layers[l].moe, fp8, shared, M, g_st));
                }, g_st, 5);
                auto run_decode = [&] {
                    for (int l = 0; l < nl; ++l) {
                        const auto& r = w.layers[l].moe.routed;
                        Params p{};
                        p.w1_packed = const_cast<uint8_t*>(r.w1_weight);
                        p.w3_packed = const_cast<uint8_t*>(r.w3_weight);
                        p.w2_packed = const_cast<uint8_t*>(r.w2_weight);
                        p.z13 = {scales[l].z13, scales[l].s13};
                        p.z2 = {scales[l].z2, scales[l].s2};
                        p.plan = plans[l];
                        p.x = xf; p.xs = xs; p.y = y; p.ys = ys;
                        p.shared = shared; p.out = out; p.m = M;
                        CHECK(launch_v2_decode_moe(p, g_st));
                    }
                };
                double t_dec = bench_graph(run_decode, g_st, 5);
                double sum = t_route + t_quant + t_plan + t_shared + t_dec;
                double mb = sum_active * (2.0 * I * H / 2 + H * I / 2) / 1e6;
                printf("M=%d active_avg=%.1f bytes/layer=%.1f MB | route=%.2f quant=%.2f plan=%.2f shared=%.2f decode=%.2f TOTAL=%.2f ms/step (%.0f GB/s dec)\n",
                       M, double(sum_active) / nl, mb / nl,
                       t_route / 1000, t_quant / 1000, t_plan / 1000, t_shared / 1000, t_dec / 1000,
                       sum / 1000, mb / (t_dec * 1e-3) / 1e3);
            }
        }
        for (int l = 0; l < nl; ++l) { cudaFree(plans[l]); cudaFree(routes_v[l]); }
        cudaFree(dx); cudaFree(y); cudaFree(ys); cudaFree(xf); cudaFree(xs);
        cudaFree(out); cudaFree(shared); moe_ws.shutdown(); fp8.shutdown();
    }
    for (auto& s : scales) { if (s.z13) cudaFree(s.z13); if (s.z2) cudaFree(s.z2); }
    cudaFree(tw); cudaFree(ts); cudaFree(sarena); cudaFree(snext);
    loader.free_all();
    CHECK(cudaStreamSynchronize(g_st));
    return 0;
}
