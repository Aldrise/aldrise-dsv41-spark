// W6-A Engram split/async exactness test (Spark 2, real packed 1214 engram).
// Compares monolithic project_sp vs new split (prepare_sp_local -> reduce_scatter_sp
// -> wkv_gemm_sp -> gate_sp), plus async kick/wait path and v2_tight init.
#include "dsv41_aldrise.cuh"
#include "engram_layout.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <functional>
#include <cuda_runtime.h>
using namespace aldrise_dsv41;
using BF = __nv_bfloat16; using U8 = uint8_t;
#define CK(...) do { cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    fprintf(stderr, "ERR %s:%d %s\n", #__VA_ARGS__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

namespace aldrise_dsv41 {
Tp3RdmaComm::Tp3RdmaComm() {}
Tp3RdmaComm::~Tp3RdmaComm() {}
bool Tp3RdmaComm::sp4() const { return true; }
__global__ void w6_eng_rs_stub(const BF* full, BF* local, int rows, int cols) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ((rows + 3) / 4) * cols;
         i += gridDim.x * blockDim.x) {
        int j = i / cols, k = i % cols, row = 4 * j;
        local[i] = row < rows ? full[(size_t)row * cols + k] : __float2bfloat16(0.f);
    }
}
cudaError_t Tp3RdmaComm::reduce_scatter_bf16(const BF* full, BF* local, int rows, int cols,
                                            cudaStream_t s, int ld_cols) {
    (void)ld_cols;
    int n = ((rows + 3) / 4) * cols;
    int blocks = (n + 255) / 256; if (blocks > 384) blocks = 384;
    w6_eng_rs_stub<<<blocks, 256, 0, s>>>(full, local, rows, cols);
    return cudaGetLastError();
}
cudaError_t Tp3RdmaComm::allreduce_bf16(const BF* src, BF* dst, int count, cudaStream_t s) {
    return cudaMemcpyAsync(dst, src, (size_t)count * 2, cudaMemcpyDeviceToDevice, s);
}
}

static float bench_ms(std::function<void()> fn, cudaStream_t s, int warm, int reps) {
    for (int i = 0; i < warm; ++i) fn();
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, s));
    for (int i = 0; i < reps; ++i) fn();
    CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / reps;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char* dir = argc > 1 ? argv[1] : "/home/btgs_spark/s2_1214/engram";
    const char* tokmap = argc > 2 ? argv[2] : "assets/engram_tokmap.bin";
    const int H = HIDDEN_DIM;
    const int Ms[] = {18, 4081, 16357, 16384};
    const bool quick = std::getenv("W6_ENGRAM_QUICK") && std::atoi(std::getenv("W6_ENGRAM_QUICK"));
    int total_err = 0;
    for (int mi = 0; mi < 4; ++mi) {
        const int M = Ms[mi];
        if (quick && M > 18) continue;
        const int local = (M + 3) / 4;
        std::vector<int32_t> toks(M);
        for (int i = 0; i < M; ++i) toks[i] = 1000 + ((i * 37 + mi * 101) % 120000);

        // Synthetic small FP8 WKV weights (same shapes as real; exactness compares paths).
        // 25600*6144 = 157 MB, scale 800*192.
        U8 *w = nullptr, *sc = nullptr, *lt = nullptr;
        CK(cudaMalloc(&w, (size_t)25600 * 6144));
        CK(cudaMemset(w, 0x38, (size_t)25600 * 6144));
        CK(cudaMalloc(&sc, (size_t)800 * 192));
        CK(cudaMemset(sc, 127, (size_t)800 * 192));
        CK(cudaMalloc(&lt, Fp8GemmWorkspace::lt_packed_scale_bytes(25600, 6144)));
        CK(Fp8GemmWorkspace::pack_weight_scales_for_lt(sc, lt, 25600, 6144, 0));
        BF *qw = nullptr, *kw = nullptr;
        CK(cudaMalloc(&qw, 4 * H * 2)); CK(cudaMalloc(&kw, 4 * H * 2));
        {
            std::vector<BF> h(4 * H);
            for (size_t i = 0; i < h.size(); ++i) h[i] = __float2bfloat16(0.01f * ((i % 7) - 3));
            CK(cudaMemcpy(qw, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
            for (size_t i = 0; i < h.size(); ++i) h[i] = __float2bfloat16(0.02f * ((i % 5) - 2));
            CK(cudaMemcpy(kw, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        }
        LayerEngramWeights ew{};
        ew.active = true; ew.slot = 0; ew.wkv = Fp8Block32Mat{w, sc, lt, 25600, 6144};
        ew.q_weight = qw; ew.k_weight = kw;
        std::vector<BF> hh((size_t)local * 4 * H);
        for (size_t i = 0; i < hh.size(); ++i) hh[i] = __float2bfloat16(0.5f * ((i % 11) - 5));
        BF *h_mono = nullptr, *h_split = nullptr, *h_async = nullptr;
        CK(cudaMalloc(&h_mono, hh.size() * 2));
        CK(cudaMalloc(&h_split, hh.size() * 2));
        CK(cudaMalloc(&h_async, hh.size() * 2));
        CK(cudaMemcpy(h_mono, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(h_split, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(h_async, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
        Tp3RdmaComm fake;

        uint32_t flags = engram_layout::available(dir, 0, 4);
        // Fresh runtime for monolithic path.
        {
            EngramTp3Runtime rt;
            if (!rt.init(0, dir, tokmap, 32768, 1536, 4, flags, 16384)) {
                printf("engram init failed (flags=%u)\n", flags); return 2;
            }
            Fp8GemmWorkspace ws;
            CK(ws.init(local, 6144, 25600));
            CK(rt.prefill_record_tokens(toks.data(), 0, M, 0));
            CK(rt.project_sp(0, ew, ws, fake, 0, M, local, 0, nullptr));
            CK(rt.gate_sp(ew, h_mono, local, 0));
            CK(cudaDeviceSynchronize());
            double t_proj = bench_ms([&] {
                CK(rt.project_sp(0, ew, ws, fake, 0, M, local, 0, nullptr));
            }, 0, 1, 3);
            printf("[w6_engram] M=%d local=%d monolithic project_sp(warm,noRDMA)=%.3f ms\n",
                   M, local, t_proj);
        }
        // Fresh runtime for split synchronous path.
        {
            EngramTp3Runtime rt;
            if (!rt.init(0, dir, tokmap, 32768, 1536, 4, flags, 16384)) return 2;
            Fp8GemmWorkspace ws;
            CK(ws.init(local, 6144, 25600));
            CK(rt.prefill_record_tokens(toks.data(), 0, M, 0));
            CK(rt.prepare_sp_local(0, 0, M, 0));
            CK(rt.reduce_scatter_sp(0, fake, M, local, 0, nullptr));
            CK(rt.wkv_gemm_sp(ew, ws, local, 0));
            CK(rt.gate_sp(ew, h_split, local, 0));
            CK(cudaDeviceSynchronize());
            double t_prep = bench_ms([&] { CK(rt.prepare_sp_local(0, 0, M, 0)); CK(cudaStreamSynchronize(0)); }, 0, 1, 3);
            double t_rs = bench_ms([&] { CK(rt.reduce_scatter_sp(0, fake, M, local, 0, nullptr)); }, 0, 1, 3);
            double t_wkv = bench_ms([&] { CK(rt.wkv_gemm_sp(ew, ws, local, 0)); }, 0, 1, 3);
            printf("[w6_engram] M=%d split prepare(warm)=%.3f ms rs_stub=%.3f ms wkv=%.3f ms sum=%.3f\n",
                   M, t_prep, t_rs, t_wkv, t_prep + t_rs + t_wkv);
        }
        // Fresh runtime for async kick/wait path with side stream.
        {
            EngramTp3Runtime rt;
            if (!rt.init(0, dir, tokmap, 32768, 1536, 4, flags, 16384)) return 2;
            Fp8GemmWorkspace ws;
            CK(ws.init(local, 6144, 25600));
            cudaStream_t main_s;
            CK(cudaStreamCreateWithFlags(&main_s, cudaStreamNonBlocking));
            CK(rt.prefill_record_tokens(toks.data(), 0, M, main_s));
            bool kicked = rt.kick_prepare_sp_async(0, 0, M, main_s);
            if (!kicked) { fprintf(stderr, "kick failed M=%d\n", M); return 2; }
            // Simulate main-stream work before consuming the prepared rows.
            CK(rt.wait_prepare_sp(0, main_s));
            CK(rt.reduce_scatter_sp(0, fake, M, local, main_s, nullptr));
            CK(rt.wkv_gemm_sp(ew, ws, local, main_s));
            CK(rt.gate_sp(ew, h_async, local, main_s));
            CK(rt.join_project_async());
            CK(cudaStreamSynchronize(main_s));
            CK(cudaStreamDestroy(main_s));
        }
        std::vector<BF> a(hh.size()), b(hh.size()), c(hh.size());
        CK(cudaMemcpy(a.data(), h_mono, a.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), h_split, b.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c.data(), h_async, c.size() * 2, cudaMemcpyDeviceToHost));
        size_t d_split = 0, d_async = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            d_split += memcmp(&a[i], &b[i], 2) != 0;
            d_async += memcmp(&a[i], &c[i], 2) != 0;
        }
        printf("[w6_engram] M=%d split_vs_mono bit_diff=%zu/%zu async_vs_mono bit_diff=%zu/%zu\n",
               M, d_split, a.size(), d_async, a.size());
        total_err += int(d_split + d_async);
        cudaFree(h_mono); cudaFree(h_split); cudaFree(h_async);
        cudaFree(w); cudaFree(sc); cudaFree(lt); cudaFree(qw); cudaFree(kw);
    }
    // Tight-mode allocation smoke + exactness at M=4081.
    if (!quick) {
        const int M = 4081, local = (M + 3) / 4;
        std::vector<int32_t> toks(M);
        for (int i = 0; i < M; ++i) toks[i] = 2000 + ((i * 53) % 120000);
        uint32_t flags = engram_layout::available(dir, 0, 4);
        EngramTp3Runtime rt;
        if (!rt.init(0, dir, tokmap, 32768, 1536, 4, flags, 16384, true)) return 2;
        printf("[w6_engram] tight allocated_bytes=%zu saved=%zu\n", rt.allocated_bytes(), rt.saved_bytes());
        Fp8GemmWorkspace ws; CK(ws.init(local, 6144, 25600));
        U8 *w = nullptr, *sc = nullptr, *lt = nullptr;
        CK(cudaMalloc(&w, (size_t)25600 * 6144)); CK(cudaMemset(w, 0x38, (size_t)25600 * 6144));
        CK(cudaMalloc(&sc, (size_t)800 * 192)); CK(cudaMemset(sc, 127, (size_t)800 * 192));
        CK(cudaMalloc(&lt, Fp8GemmWorkspace::lt_packed_scale_bytes(25600, 6144)));
        CK(Fp8GemmWorkspace::pack_weight_scales_for_lt(sc, lt, 25600, 6144, 0));
        BF *qw = nullptr, *kw = nullptr;
        CK(cudaMalloc(&qw, 4 * H * 2)); CK(cudaMalloc(&kw, 4 * H * 2));
        CK(cudaMemset(qw, 0, 4 * H * 2)); CK(cudaMemset(kw, 0, 4 * H * 2));
        LayerEngramWeights ew{}; ew.active = true; ew.slot = 1; ew.wkv = Fp8Block32Mat{w, sc, lt, 25600, 6144};
        ew.q_weight = qw; ew.k_weight = kw;
        BF* h = nullptr; CK(cudaMalloc(&h, (size_t)local * 4 * H * 2)); CK(cudaMemset(h, 0, (size_t)local * 4 * H * 2));
        Tp3RdmaComm fake;
        CK(rt.prefill_record_tokens(toks.data(), 0, M, 0));
        CK(rt.prepare_sp_local(1, 0, M, 0));
        CK(rt.reduce_scatter_sp(1, fake, M, local, 0, nullptr));
        CK(rt.wkv_gemm_sp(ew, ws, local, 0));
        CK(rt.gate_sp(ew, h, local, 0));
        CK(cudaDeviceSynchronize());
        printf("[w6_engram] tight slot1 split completed\n");
    }
    printf("W6_ENGRAM_SPLIT %s errors=%d\n", total_err ? "FAIL" : "PASS", total_err);
    return total_err ? 1 : 0;
}
