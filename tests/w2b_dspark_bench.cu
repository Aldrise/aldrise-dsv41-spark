// W2-B DSpark drafter benchmark on Spark 4 real MTP weights.
// mode sim: rank 0 with single-process loopback comm (local kernels timing).
// mode v2 : 4 virtual ranks on one GB10 via v2 Ring loopback, real MTP shards.
#include "dsv41_aldrise.cuh"
#include "v2_lean_rdma.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
using namespace aldrise_dsv41;
#define CK(a) do{cudaError_t e_=(a); if(e_!=cudaSuccess){fprintf(stderr,"line %d %s: %s\n",__LINE__,#a,cudaGetErrorString(e_));exit(2);}}while(0)

static double now_ms(){ using C=std::chrono::steady_clock; return std::chrono::duration<double,std::milli>(C::now().time_since_epoch()).count(); }

struct Ctx {
    cudaStream_t s{};
    ResidentModelWeights w;
    Tp3WeightLoader loader;
    NsaMhcState nsa;
    Fp8GemmWorkspace fp8;
    Mxfp4MoeWorkspace moe;
    Tp3RdmaComm comm;
    DSparkTp3Drafter dr;
    __nv_bfloat16* taps = nullptr;
    int rank = 0;
    bool ok = false;
};

static bool setup_ctx(Ctx& c, int rank, const char* model_dir, dsv41_v2::Ring* ring) {
    c.rank = rank;
    CK(cudaSetDevice(0));
    int lp=0, gp=0; cudaDeviceGetStreamPriorityRange(&lp,&gp);
    CK(cudaStreamCreateWithPriority(&c.s, cudaStreamNonBlocking, gp));
    if (!c.loader.load(model_dir, rank, &c.w, c.s, 0, true, 0.5, 4)) { fprintf(stderr,"rank %d load failed\n",rank); return false; }
    if (!c.comm.init(rank, "", 0, true, 4)) { fprintf(stderr,"rank %d comm sim init failed\n",rank); return false; }
    if (c.nsa.init(rank, 4096, 64, 4) != cudaSuccess) { fprintf(stderr,"nsa init\n"); return false; }
    CK(c.nsa.reset(c.s));
    if (c.fp8.init(64, 32768, 32768) != cudaSuccess) { fprintf(stderr,"fp8 init\n"); return false; }
    if (c.moe.init(64, 4) != cudaSuccess) { fprintf(stderr,"moe init\n"); return false; }
    if (c.dr.init(rank, 4096, 4) != cudaSuccess) { fprintf(stderr,"dr init\n"); return false; }
    if (ring) {
        DSparkV2Comm vc; vc.ring = ring; vc.amax_local = nullptr; vc.amax_global = nullptr;
        if (c.dr.set_v2_comm(vc) != cudaSuccess) { fprintf(stderr,"set_v2_comm\n"); return false; }
    }
    bool svd_ready = false;
    if (c.w.lm_head_bf16_tp) {
        if (c.dr.init_low_rank(c.w.lm_head_bf16_tp, c.s) == cudaSuccess) svd_ready = true;
    }
    CK(cudaMalloc(&c.taps, (size_t)8 * 15360 * 2));
    std::vector<__nv_bfloat16> htaps((size_t)8 * 15360);
    std::mt19937 rng(77 + rank); std::normal_distribution<float> nd(0.f, 0.5f);
    for (auto& v : htaps) v = __float2bfloat16_rn(nd(rng));
    CK(cudaMemcpyAsync(c.taps, htaps.data(), htaps.size()*2, cudaMemcpyHostToDevice, c.s));
    CK(c.dr.seed_rings(c.taps, c.w, c.nsa, c.fp8, 90, 8, c.s));
    CK(cudaStreamSynchronize(c.s));
    c.ok = true;
    printf("rank %d setup ok svd=%d layers40.moe.E=%d I=%d K=%d\n", rank, int(svd_ready),
           c.w.layers[40].moe.num_experts, c.w.layers[40].moe.routed.inter_dim, c.w.layers[40].moe.topk);
    fflush(stdout);
    return true;
}

static void teardown(Ctx& c) {
    if (c.taps) cudaFree(c.taps);
    c.dr.shutdown(); c.moe.shutdown(); c.fp8.shutdown(); c.nsa.shutdown(); c.comm.shutdown(); c.loader.free_all();
    if (c.s) cudaStreamDestroy(c.s);
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "sim";
    const char* model_dir = argc > 2 ? argv[2]
        : "/home/btgs_spark/models/aldrise_dsv41_1214/deepseek-ai--DeepSeek-V4.1-Flash-1214";
    const int iters = argc > 3 ? std::atoi(argv[3]) : 20;
    if (!strcmp(mode, "parts")) {
        Ctx c;
        if (!setup_ctx(c, 0, model_dir, nullptr)) return 2;
        const int M = DSPARK_BLOCK_SIZE;
        __nv_bfloat16 *dx; float* dout;
        CK(cudaMalloc(&dx, (size_t)M * HIDDEN_DIM * 2));
        CK(cudaMalloc(&dout, (size_t)M * HIDDEN_DIM * 4));
        std::vector<__nv_bfloat16> hx((size_t)M * HIDDEN_DIM);
        std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 0.5f);
        for (auto& v : hx) v = __float2bfloat16_rn(nd(rng));
        CK(cudaMemcpyAsync(dx, hx.data(), hx.size()*2, cudaMemcpyHostToDevice, c.s));
        auto bench_graph = [&](auto fn) {
            CK(cudaStreamSynchronize(c.s));
            cudaGraph_t g; cudaGraphExec_t ex;
            CK(cudaStreamBeginCapture(c.s, cudaStreamCaptureModeThreadLocal));
            fn();
            CK(cudaStreamEndCapture(c.s, &g));
            CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
            for (int i=0;i<2;i++) CK(cudaGraphLaunch(ex, c.s));
            cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            CK(cudaEventRecord(a, c.s));
            for (int i=0;i<10;i++) CK(cudaGraphLaunch(ex, c.s));
            CK(cudaEventRecord(b, c.s)); CK(cudaEventSynchronize(b));
            float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
            cudaEventDestroy(a); cudaEventDestroy(b); cudaGraphExecDestroy(ex);
            return 1000.0*ms/10.0;
        };
        double t_moe = bench_graph([&]{
            for (int l = NUM_LAYERS; l < TOTAL_LAYERS; ++l)
                CK(c.moe.forward_mtp(dx, c.w.layers[l].moe, c.fp8, dout, M, c.s, false));
        });
        printf("parts: MTP MoE 3 layers=%.3f ms\n", t_moe/1000);
        fflush(stdout);
        cudaFree(dx); cudaFree(dout);
        teardown(c);
        return 0;
    }
    if (!strcmp(mode, "sim")) {
        Ctx c;
        if (!setup_ctx(c, 0, model_dir, nullptr)) return 2;
        for (int svd = 0; svd < 2; ++svd) {
            int32_t toks[DSPARK_BLOCK_SIZE]; float conf[DSPARK_BLOCK_SIZE];
            int32_t top2[DSPARK_BLOCK_SIZE], n2[DSPARK_BLOCK_SIZE], n3[DSPARK_BLOCK_SIZE];
            float gap[DSPARK_BLOCK_SIZE], gaps[3*DSPARK_BLOCK_SIZE];
            double t0 = now_ms();
            CK(c.dr.draft_block5(42, 104, c.taps + 15360*4, c.w, c.nsa, c.fp8, c.moe, c.comm,
                                 toks, conf, c.s, top2, gap, n2, n2, n3, gaps, 3, 0, 0.f, svd != 0));
            double first = now_ms() - t0;
            double t1 = now_ms();
            for (int i = 0; i < iters; ++i) {
                CK(c.dr.draft_block5(42, 104, c.taps + 15360*4, c.w, c.nsa, c.fp8, c.moe, c.comm,
                                     toks, conf, c.s, top2, gap, n2, n2, n3, gaps, 3, 0, 0.f, svd != 0));
            }
            double avg = (now_ms() - t1) / iters;
            printf("mode=sim svd=%d first=%.3f ms avg=%.3f ms/step toks=%d,%d,%d,%d,%d,%d,%d conf=%.3f,%.3f\n",
                   svd, first, avg, toks[0],toks[1],toks[2],toks[3],toks[4],toks[5],toks[6], conf[0], conf[1]);
            fflush(stdout);
        }
        teardown(c);
        return 0;
    }
    if (!strcmp(mode, "v2proc")) {
        // One process per virtual rank (separate CUDA contexts), virtual
        // catalogs over the local 4 RoCE ports for single-GPU loopback.
        int rank = argc > 4 ? std::atoi(argv[4]) : 0;
        int port = argc > 5 ? std::atoi(argv[5]) : 34555;
        int i = rank == 0 ? 0 : rank == 2 ? 1 : rank == 1 ? 2 : 3;
        auto ports = dsv41_v2::detail::discover();
        std::sort(ports.begin(), ports.end(), [](auto a, auto b){ return a.subnet < b.subnet; });
        auto cat = ports;
        for (int j = 0; j < 4; ++j) { int edge = ((i & 1) == j/2) ? i : (i+3)%4; cat[j].subnet = 2*edge + (j&1); }
        auto rings = std::make_unique<dsv41_v2::Ring>();
        rings->init(rank, "127.0.0.1", port, 16+rank, cat);
        static Ctx c;
        if (!setup_ctx(c, rank, model_dir, rings.get())) return 2;
        int32_t toks[DSPARK_BLOCK_SIZE]; float conf[DSPARK_BLOCK_SIZE];
        int32_t top2[DSPARK_BLOCK_SIZE], n2[DSPARK_BLOCK_SIZE], n3[DSPARK_BLOCK_SIZE];
        float gap[DSPARK_BLOCK_SIZE], gaps[3*DSPARK_BLOCK_SIZE];
        double t0 = now_ms();
        CK(c.dr.draft_block5(42, 104, c.taps + 15360*4, c.w, c.nsa, c.fp8, c.moe, c.comm,
                             toks, conf, c.s, top2, gap, n2, n2, n3, gaps, 3, 0, 0.f, true));
        double first = now_ms() - t0;
        double t1 = now_ms();
        for (int it = 0; it < iters; ++it) {
            CK(c.dr.draft_block5(42, 104, c.taps + 15360*4, c.w, c.nsa, c.fp8, c.moe, c.comm,
                                 toks, conf, c.s, top2, gap, n2, n2, n3, gaps, 3, 0, 0.f, true));
        }
        double avg = (now_ms() - t1) / iters;
        printf("mode=v2proc rank=%d first=%.3f avg=%.3f ms/step toks=%d,%d,%d,%d,%d,%d,%d conf=%.3f,%.3f\n",
               rank, first, avg, toks[0],toks[1],toks[2],toks[3],toks[4],toks[5],toks[6], conf[0], conf[1]);
        fflush(stdout);
        teardown(c);
        return 0;
    }
    // mode v2: 4 virtual ranks with real Ring loopback
    auto ports = dsv41_v2::detail::discover();
    std::sort(ports.begin(), ports.end(), [](auto a, auto b){ return a.subnet < b.subnet; });
    int cycle[4] = {0,2,1,3};
    const int port = 34000 + getpid() % 10000;
    std::vector<Ctx> ctx(4);
    std::vector<dsv41_v2::Ring> rings(4);
    std::exception_ptr errors[4];
    std::thread th[4];
    for (int i = 0; i < 4; ++i) th[i] = std::thread([&, i]{
        try {
            auto cat = ports;
            for (int j = 0; j < 4; ++j) { int edge = ((i & 1) == j/2) ? i : (i+3)%4; cat[j].subnet = 2*edge + (j&1); }
            int r = cycle[i];
            rings[r].init(r, "127.0.0.1", port, 16+r, cat);
        } catch (...) { errors[i] = std::current_exception(); }
    });
    for (auto& t : th) t.join();
    for (auto& e : errors) if (e) std::rethrow_exception(e);
    // setup contexts concurrently (4 threads sharing GPU)
    for (int i = 0; i < 4; ++i) th[i] = std::thread([&, i]{
        try {
            int r = cycle[i];
            if (!setup_ctx(ctx[r], r, model_dir, &rings[r])) throw std::runtime_error("setup");
        } catch (...) { errors[i] = std::current_exception(); }
    });
    for (auto& t : th) t.join();
    for (auto& e : errors) if (e) { try { std::rethrow_exception(e); } catch (const std::exception& ex) { printf("setup exception: %s\n", ex.what()); return 3; } }
    for (int svd = 1; svd >= 0; svd -= 2) {
        double times[4] = {};
        bool done[4] = {};
        double t0 = now_ms();
        for (int i = 0; i < 4; ++i) th[i] = std::thread([&, i]{
            int r = cycle[i];
            try {
                int32_t toks[DSPARK_BLOCK_SIZE]; float conf[DSPARK_BLOCK_SIZE];
                int32_t top2[DSPARK_BLOCK_SIZE], n2[DSPARK_BLOCK_SIZE], n3[DSPARK_BLOCK_SIZE];
                float gap[DSPARK_BLOCK_SIZE], gaps[3*DSPARK_BLOCK_SIZE];
                CK(ctx[r].dr.draft_block5(42, 104, ctx[r].taps + 15360*4, ctx[r].w, ctx[r].nsa,
                                          ctx[r].fp8, ctx[r].moe, ctx[r].comm, toks, conf, ctx[r].s,
                                          top2, gap, n2, n2, n3, gaps, 3, 0, 0.f, svd != 0));
                double st = now_ms();
                for (int it = 0; it < iters; ++it) {
                    CK(ctx[r].dr.draft_block5(42, 104, ctx[r].taps + 15360*4, ctx[r].w, ctx[r].nsa,
                                              ctx[r].fp8, ctx[r].moe, ctx[r].comm, toks, conf, ctx[r].s,
                                              top2, gap, n2, n2, n3, gaps, 3, 0, 0.f, svd != 0));
                }
                times[r] = (now_ms() - st) / iters;
                done[r] = true;
                if (r == 0) {
                    printf("mode=v2 svd=%d rank0 avg=%.3f ms/step toks=%d,%d,%d,%d,%d,%d,%d conf=%.3f,%.3f\n",
                           svd, times[r], toks[0],toks[1],toks[2],toks[3],toks[4],toks[5],toks[6], conf[0], conf[1]);
                    fflush(stdout);
                }
            } catch (const std::exception& ex) { printf("rank %d thread exception: %s\n", r, ex.what()); fflush(stdout); }
        });
        for (auto& t : th) t.join();
        printf("mode=v2 svd=%d wall=%.3f ms/step\n", svd, (now_ms() - t0) / (iters + 1));
        fflush(stdout);
    }
    for (int r = 0; r < 4; ++r) teardown(ctx[r]);
    return 0;
}
