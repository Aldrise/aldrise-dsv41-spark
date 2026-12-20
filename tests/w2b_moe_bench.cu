// W2-B decode MoE benchmark: scalar v2_decode_moe vs TMA W13 + flat W2
// on real DeepSeek-V4.1-Flash-1214 weights (Spark 4). Reports per-40-layer
// graph timing, active experts, effective GB/s, cosine vs scalar, 0-ULP replay.
#include "dsv41_aldrise.cuh"
#include "v2_decode_moe.cuh"
#include "v2_tma_moe.cuh"
#include "v2_prefill_kernels.cuh"
#include "v2_decode_plan.cuh"
#include "v2_decode_tma.cuh"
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

static void make_bf16(std::vector<__nv_bfloat16>& v, size_t n, uint32_t seed, float scale = 1.f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.f, scale);
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(d(rng));
}

template <class F>
static double bench_graph(F f, int iters = 5) {
    cudaGraph_t g; cudaGraphExec_t ex;
    CHECK(cudaStreamSynchronize(g_st));
    CHECK(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal));
    f();
    CHECK(cudaStreamEndCapture(g_st, &g));
    CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    CHECK(cudaGraphDestroy(g));
    for (int i = 0; i < 2; ++i) CHECK(cudaGraphLaunch(ex, g_st));
    cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    CHECK(cudaStreamSynchronize(g_st));
    CHECK(cudaEventRecord(a, g_st));
    for (int i = 0; i < iters; ++i) CHECK(cudaGraphLaunch(ex, g_st));
    CHECK(cudaEventRecord(b, g_st));
    CHECK(cudaEventSynchronize(b));
    float ms = 0; CHECK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a); cudaEventDestroy(b); cudaGraphExecDestroy(ex);
    return 1000.0 * ms / iters;
}

template <class F>
static cudaGraphExec_t capture_exec(F f) {
    cudaGraph_t g; cudaGraphExec_t ex;
    CHECK(cudaStreamSynchronize(g_st));
    CHECK(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal));
    f();
    CHECK(cudaStreamEndCapture(g_st, &g));
    CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    CHECK(cudaGraphDestroy(g));
    return ex;
}

struct Packed {
    uint8_t* z13 = nullptr; int s13 = 0;
    uint8_t* z2 = nullptr; int s2 = 0;
    W13Maps w13{};
    std::vector<W2Maps> w2maps; // per rows_pad index (0..64/4)
};

int main(int argc, char** argv) {
    int nl = argc > 1 ? std::atoi(argv[1]) : 40;
    int rank = argc > 2 ? std::atoi(argv[2]) : 0;
    std::string model_dir = argc > 3 ? argv[3]
        : "/home/btgs_spark/models/aldrise_dsv41_1214/deepseek-ai--DeepSeek-V4.1-Flash-1214";
    int Ms[8] = {24, 32, 48, 64, 0, 0, 0, 0};
    int nMs = 4;
    if (argc > 4) {
        nMs = std::min(argc - 4, 8);
        for (int i = 0; i < nMs; ++i) Ms[i] = std::atoi(argv[4 + i]);
    }
    cudaFree(0);
    CHECK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking));
    ResidentModelWeights w;
    Tp3WeightLoader loader;
    require(loader.load(model_dir.c_str(), rank, &w, g_st, nl, false, 4.0, 4), "loader failed");
    CHECK(cudaStreamSynchronize(g_st));
    printf("loaded %d layers slab=%.2f GiB\n", nl, w.total_device_bytes / double(1ull << 30));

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
    std::vector<Packed> pk(nl);
    for (int l = 0; l < nl; ++l) {
        auto& r = w.layers[l].moe.routed;
        if (!r.w1_weight || r.num_experts != E || r.inter_dim != I) continue;
        CHECK(encode_one(std::integral_constant<int, N13>{}, r.w1_scale, r.w3_scale, &pk[l].z13, &pk[l].s13));
        CHECK(encode_one(std::integral_constant<int, N2>{}, r.w2_scale, nullptr, &pk[l].z2, &pk[l].s2));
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
        CHECK(prepare_w13(pk[l].w13, r.w1_weight, r.w1_scale, r.w3_weight, r.w3_scale));
    }
    CHECK(cudaStreamSynchronize(g_st));
    printf("packed routed weights + decode scales + W13 maps\n");

    Fp8GemmWorkspace fp8; CHECK(fp8.init(64, 32768, 32768));
    Mxfp4MoeWorkspace moe_ws; CHECK(moe_ws.init(64, 4));

    constexpr int MaxM = 64;
    uint8_t *y, *ys, *xf, *xs;
    __nv_bfloat16 *out, *out2;
    float *shared, *tmpbuf;
    int32_t *routes, *tokens_d, *pair_d, *nt_dev;
    Tile *tiles_d;
    v2_decode_moe::Plan* plan_d;
    CHECK(cudaMalloc(&y, (size_t)MaxM * K * I));
    CHECK(cudaMalloc(&ys, (size_t)MaxM * K * N2));
    CHECK(cudaMalloc(&xf, (size_t)MaxM * H));
    CHECK(cudaMalloc(&xs, (size_t)MaxM * N13));
    CHECK(cudaMalloc(&out, (size_t)nl * MaxM * H * 2));
    CHECK(cudaMalloc(&out2, (size_t)nl * MaxM * H * 2));
    CHECK(cudaMalloc(&shared, (size_t)MaxM * H * 4));
    CHECK(cudaMalloc(&tmpbuf, scratch_bytes(MaxM) + 1024));
    CHECK(cudaMalloc(&routes, (size_t)MaxM * 48));
    CHECK(cudaMalloc(&tokens_d, (size_t)MaxM * K * sizeof(int32_t)));
    CHECK(cudaMalloc(&pair_d, (size_t)MaxM * K * sizeof(int32_t)));
    CHECK(cudaMalloc(&nt_dev, sizeof(int32_t)));
    CHECK(cudaMalloc(&tiles_d, (size_t)(E + 4) * sizeof(Tile)));
    CHECK(cudaMalloc(&plan_d, sizeof(v2_decode_moe::Plan)));
    __nv_bfloat16* dx;
    CHECK(cudaMalloc(&dx, (size_t)MaxM * H * 2));
    float* weights_d;
    CHECK(cudaMalloc(&weights_d, MaxM * K * sizeof(float)));

    const char* only_env = std::getenv("DSV41_ONLY_CORR");
    const bool only_corr = only_env && std::atoi(only_env) != 0;
    const char* noise_env = std::getenv("DSV41_NOISE");
    const float noise_amp = noise_env ? std::atof(noise_env) : 0.03f;
    for (int correlated = only_corr ? 1 : 0; correlated < 2; ++correlated) {
        printf("\n==== %s routing ====\n", correlated ? "correlated (tree-like activations)" : "independent random activations");
        for (int mi = 0; mi < nMs; ++mi) {
            const int M = Ms[mi];
            const int rows_pad = (M + 3) & ~3;
            std::vector<__nv_bfloat16> base;
            make_bf16(base, (size_t)M * H, 4242 + correlated, 1.f);
            if (correlated) {
                std::vector<__nv_bfloat16> row0(base.begin(), base.begin() + H);
                std::mt19937 rng(99); std::normal_distribution<float> nd(0.f, noise_amp);
                for (int r = 1; r < M; ++r)
                    for (int c = 0; c < H; ++c)
                        base[r * H + c] = __float2bfloat16_rn(
                            __bfloat162float(row0[c]) * (1.f + nd(rng)));
            }
            CHECK(cudaMemcpy(dx, base.data(), (size_t)M * H * 2, cudaMemcpyHostToDevice));
            // count active experts with real router on layer 0..nl-1
            int sum_active = 0;
            {
                std::vector<int32_t> rts((size_t)M * 12);
                std::vector<int> counts(E);
                for (int l = 0; l < nl; ++l) {
                    CHECK(moe_ws.route_sp(dx, w.layers[l].moe, routes, M, g_st));
                    CHECK(cudaStreamSynchronize(g_st));
                    CHECK(cudaMemcpy(rts.data(), routes, (size_t)M * 48, cudaMemcpyDeviceToHost));
                    auto* rr = reinterpret_cast<const v2_decode_plan_detail::Route48*>(rts.data());
                    std::fill(counts.begin(), counts.end(), 0);
                    for (int t = 0; t < M; ++t) for (int j = 0; j < K; ++j) counts[rr[t].ids[j]]++;
                    for (int e = 0; e < E; ++e) sum_active += counts[e] > 0;
                }
            }
            printf("\n-- M=%d active_avg=%.1f --\n", M, double(sum_active) / nl);

            // ---- scalar reference graph (route, quant, plan, shared, scalar decode) ----
            auto scalar_body = [&](bool write_out) {
                for (int l = 0; l < nl; ++l) {
                    const auto& r = w.layers[l].moe.routed;
                    CHECK(moe_ws.route_sp(dx, w.layers[l].moe, routes, M, g_st));
                    CHECK(fp8.quantize_act(dx, xf, xs, M, HIDDEN_DIM, g_st));
                    k_v2_build_decode_plan<<<1, 512, 0, g_st>>>(plan_d,
                        reinterpret_cast<const v2_decode_plan_detail::Route48*>(routes), M);
                    CHECK(cudaGetLastError());
                    CHECK(moe_ws.v2_shared_fp32(xf, xs, w.layers[l].moe, fp8, shared, M, g_st));
                    Params p{};
                    p.w1_packed = const_cast<uint8_t*>(r.w1_weight);
                    p.w3_packed = const_cast<uint8_t*>(r.w3_weight);
                    p.w2_packed = const_cast<uint8_t*>(r.w2_weight);
                    p.z13 = {pk[l].z13, pk[l].s13};
                    p.z2 = {pk[l].z2, pk[l].s2};
                    p.plan = plan_d;
                    p.x = xf; p.xs = xs; p.y = y; p.ys = ys;
                    p.shared = shared;
                    p.out = out + (size_t)(write_out ? l : 0) * M * H;
                    p.m = M;
                    CHECK(launch_v2_decode_moe(p, g_st));
                }
            };
            printf("  [stage] scalar bench\n"); fflush(stdout);
            double t_scalar = bench_graph([&] { scalar_body(false); }, 3);
            // diagnostic: scalar decode only (no route/quant/plan/shared)
            printf("  [stage] scalar dec bench\n"); fflush(stdout);
            double t_scalar_dec = bench_graph([&] {
                for (int l = 0; l < nl; ++l) {
                    const auto& r = w.layers[l].moe.routed;
                    Params p{};
                    p.w1_packed = const_cast<uint8_t*>(r.w1_weight);
                    p.w3_packed = const_cast<uint8_t*>(r.w3_weight);
                    p.w2_packed = const_cast<uint8_t*>(r.w2_weight);
                    p.z13 = {pk[l].z13, pk[l].s13};
                    p.z2 = {pk[l].z2, pk[l].s2};
                    p.plan = plan_d;
                    p.x = xf; p.xs = xs; p.y = y; p.ys = ys;
                    p.shared = shared; p.out = out; p.m = M;
                    CHECK(launch_v2_decode_moe(p, g_st));
                }
            }, 3);
            printf("  [stage] scalar ref\n"); fflush(stdout);
            scalar_body(true); CHECK(cudaStreamSynchronize(g_st));

            printf("  [stage] TMA maps\n"); fflush(stdout);
            // ---- TMA graph ----
            // prebuild W2 maps for this rows_pad
            for (int l = 0; l < nl; ++l) {
                W2Maps m{};
                CHECK(prepare_w2(m, y, w.layers[l].moe.routed.w2_weight, rows_pad));
                pk[l].w2maps.push_back(m);
            }
            auto tma_body = [&](bool write_out) {
                static bool dbg_first = true; bool dbg = dbg_first && std::getenv("DSV41_W2B_DEBUG"); dbg_first = false;
                for (int l = 0; l < nl; ++l) {
                    const auto& r = w.layers[l].moe.routed;
                    CHECK(moe_ws.route_sp(dx, w.layers[l].moe, routes, M, g_st));
                    CHECK(fp8.quantize_act(dx, xf, xs, M, HIDDEN_DIM, g_st));
                    v2_decode_tma::k_build_plan<<<1, 512, 0, g_st>>>(
                        reinterpret_cast<const v2_decode_tma::Route48*>(routes), M,
                        tiles_d, tokens_d, weights_d, pair_d, nt_dev);
                    CHECK(cudaGetLastError());
                    if (dbg) { CHECK(cudaStreamSynchronize(g_st)); int ntd=0; CHECK(cudaMemcpy(&ntd, nt_dev, 4, cudaMemcpyDeviceToHost)); printf("    plan nt=%d\n", ntd); fflush(stdout);
                        std::vector<Tile> ht(ntd); std::vector<int32_t> hp2(M*K), htoks(M*K); std::vector<float> hw(M*K);
                        CHECK(cudaMemcpy(ht.data(), tiles_d, ntd*sizeof(Tile), cudaMemcpyDeviceToHost));
                        CHECK(cudaMemcpy(hp2.data(), pair_d, M*K*4, cudaMemcpyDeviceToHost));
                        CHECK(cudaMemcpy(htoks.data(), tokens_d, M*K*4, cudaMemcpyDeviceToHost));
                        CHECK(cudaMemcpy(hw.data(), weights_d, M*K*4, cudaMemcpyDeviceToHost));
                        int bad=0; int last_begin=-1;
                        for(int ti=0;ti<ntd;ti++){ if(ht[ti].e<=((ti>0)?ht[ti-1].e:-1))bad++; if(ht[ti].begin<ht[ti-1].begin && ti)bad++; if(ht[ti].count<1||ht[ti].count>64)bad++; if(ti>0 && ht[ti].begin!=ht[ti-1].begin+ht[ti-1].count) bad++; }
                        std::vector<int> ords(M*K,-1);
                        for(int p=0;p<M*K;p++){ int row=hp2[p]/K, ord=hp2[p]%K; if(row<0||row>=M||ord<0||ord>=K)bad++; else { if(ords[row*K+ord]!=-1) bad++; ords[row*K+ord]=p; } }
                        for(int i=0;i<M*K;i++) if(ords[i]<0)bad++;
                        bool sorted_ord=true;
                        for(int t=0;t<M;t++){ std::vector<int> es(K); for(int j=0;j<K;j++) es[j]=reinterpret_cast<const v2_decode_tma::Route48*>(hp2.data())[0].ids[0]; }
                        printf("    plan check bad=%d nt=%d tiles0=(%d,%d,%d) last=(%d,%d,%d)\n", bad, ntd, ht[0].e, ht[0].begin, ht[0].count, ht[ntd-1].e, ht[ntd-1].begin, ht[ntd-1].count); fflush(stdout);
                        // print first route and its pair positions
                        std::vector<int32_t> hr(M*12); CHECK(cudaMemcpy(hr.data(), routes, M*48, cudaMemcpyDeviceToHost));
                        auto* rr=reinterpret_cast<const v2_decode_tma::Route48*>(hr.data());
                        printf("    route0 ids=%d,%d,%d,%d,%d,%d  w=%.4f,%.4f\n", rr[0].ids[0],rr[0].ids[1],rr[0].ids[2],rr[0].ids[3],rr[0].ids[4],rr[0].ids[5],rr[0].w[0],rr[0].w[1]); fflush(stdout);
                        for(int j=0;j<K;j++){ int found=-1; for(int p=0;p<M*K;p++) if(hp2[p]==0*K+j) found=p; printf("    pair for row0 ord%d at slot %d (tok=%d)\n", j, found, found>=0?htoks[found]:-1); }
                    }
                    CHECK(moe_ws.v2_shared_fp32(xf, xs, w.layers[l].moe, fp8, shared, M, g_st));
                    if (dbg) { CHECK(cudaStreamSynchronize(g_st)); printf("    shared ok\n"); fflush(stdout); }
                    CHECK(launch_v2_tma_w13_dev(pk[l].w13, xf, xs, tiles_d, nt_dev, tokens_d,
                                                weights_d, y, ys, HIDDEN_DIM, HIDDEN_DIM / 32, 48, g_st));
                    if (dbg) { CHECK(cudaStreamSynchronize(g_st)); printf("    w13 ok\n"); fflush(stdout); }
                    if (dbg) { printf("    flat launch m=%d rows_pad=%d maprows=%d nt=%d\n", M, rows_pad, pk[l].w2maps.back().rows, 0); fflush(stdout); }
                    cudaError_t we = launch_v2_flat_w2_dev(pk[l].w2maps.back(), ys, r.w2_scale,
                                                tiles_d, nt_dev, pair_d, rows_pad, shared, tmpbuf,
                                                out2 + (size_t)(write_out ? l : 0) * M * H, 4, g_st);
                    if (dbg) { printf("    flat launched: %s\n", cudaGetErrorString(we)); fflush(stdout); }
                    CHECK(we);
                    if (dbg) { CHECK(cudaStreamSynchronize(g_st)); printf("    w2 ok\n"); fflush(stdout); }
                }
            };
            // warmup eager once (fills y/ys/etc.) then graph
            printf("  [stage] TMA eager\n"); fflush(stdout);
            tma_body(true); CHECK(cudaStreamSynchronize(g_st));
            printf("  [stage] TMA graph bench\n"); fflush(stdout);
            double t_tma = bench_graph([&] { tma_body(false); }, 3);
            printf("  [stage] TMA replay check\n"); fflush(stdout);
            // replay twice for 0-ULP
            cudaGraphExec_t ex = capture_exec([&] { tma_body(true); });
            CHECK(cudaGraphLaunch(ex, g_st)); CHECK(cudaStreamSynchronize(g_st));
            std::vector<__nv_bfloat16> o1((size_t)nl * M * H), o2((size_t)nl * M * H), os((size_t)nl * M * H);
            CHECK(cudaMemcpy(o1.data(), out2, o1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(cudaGraphLaunch(ex, g_st)); CHECK(cudaStreamSynchronize(g_st));
            CHECK(cudaMemcpy(o2.data(), out2, o2.size() * 2, cudaMemcpyDeviceToHost));
            cudaGraphExecDestroy(ex);
            CHECK(cudaMemcpy(os.data(), out, os.size() * 2, cudaMemcpyDeviceToHost));
            int diffs = 0; for (size_t i = 0; i < o1.size(); ++i) if (memcmp(&o1[i], &o2[i], 2)) diffs++;
            double min_cos = 1.0, max_rel = 0.0; int worst_l = -1;
            for (int l = 0; l < nl; ++l) {
                double dot = 0, na = 0, nb = 0, mx = 0;
                for (size_t i = 0; i < (size_t)M * H; ++i) {
                    double a = __bfloat162float(os[(size_t)l * M * H + i]);
                    double b = __bfloat162float(o1[(size_t)l * M * H + i]);
                    dot += a * b; na += a * a; nb += b * b;
                    double d = fabs(a - b); if (d > mx) mx = d;
                }
                double cos = dot / sqrt(na * nb + 1e-30);
                double rel = mx / (sqrt(na / ((size_t)M * H)) + 1e-9);
                if (cos < min_cos) { min_cos = cos; worst_l = l; }
                if (rel > max_rel) max_rel = rel;
            }
            double bytes_mb = (double(sum_active) / nl) * (2.0 * I * H / 2 + H * I / 2) / 1e6;
            double sl_ms = t_scalar / (1000.0 * nl), sd_ms = t_scalar_dec / (1000.0 * nl);
            double tm_ms = t_tma / (1000.0 * nl);
            int scalar_diffs = 0;
            for (size_t i = 0; i < o1.size(); ++i) if (memcmp(&o1[i], &os[i], 2)) scalar_diffs++;
            printf("M=%d scalar=%.2f ms/L (dec-only=%.2f) | TMA=%.2f ms/L = %.1f ms/40L | "
                   "speedup=%.2fx | TMA GB/s=%.0f | replay_diffs=%d | scalar_bitdiffs=%d | "
                   "min_cos=%.12f (L%d) max_rel=%.4g\n",
                   M, sl_ms, sd_ms, tm_ms, tm_ms * 40.0,
                   sl_ms / tm_ms, bytes_mb / (tm_ms * 1e-3) / 1e3,
                   diffs, scalar_diffs, min_cos, worst_l, max_rel);
            fflush(stdout);
        }
    }
    return 0;
}
